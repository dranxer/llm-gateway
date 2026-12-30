"""Async retry helper with exponential backoff, full jitter, and Retry-After support."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from llm_gateway.providers.base import GatewayProviderError

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Controls retry attempts and exponential backoff timing."""

    max_retries: int = 2
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 8.0
    jitter: bool = True

    def compute_delay(
        self,
        attempt: int,
        *,
        retry_after: float | None = None,
        rng: Callable[[], float] = random.random,
    ) -> float:
        """Return backoff delay in seconds for the given 0-indexed retry attempt."""
        if retry_after is not None and retry_after >= 0:
            return min(self.max_delay_seconds, retry_after)

        exp_delay: float = min(
            self.max_delay_seconds, self.base_delay_seconds * float(2**attempt)
        )
        if self.jitter:
            # Full jitter: uniform(0, exp_delay) prevents thundering-herd retry spikes
            return float(rng() * exp_delay)
        return exp_delay


async def retry_async(
    operation: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: Callable[[], float] = random.random,
) -> tuple[T, int]:
    """Execute `operation` with retries on retryable GatewayProviderError.

    Returns (result, total_attempts).
    """
    attempts = 0
    while True:
        attempts += 1
        try:
            result = await operation()
            return result, attempts
        except GatewayProviderError as exc:
            if not exc.retryable or attempts > policy.max_retries:
                raise
            delay = policy.compute_delay(
                attempt=attempts - 1,
                retry_after=exc.retry_after,
                rng=rng,
            )
            if delay > 0:
                await sleep_fn(delay)
