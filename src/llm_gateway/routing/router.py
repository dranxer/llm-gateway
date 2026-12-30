"""Smart multi-provider router with fallback, weighted, lowest-latency & lowest-cost routing."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

from llm_gateway.observability.logging import get_logger
from llm_gateway.providers.base import (
    BaseProvider,
    GatewayProviderError,
    ProviderBadRequestError,
    ProviderUnavailableError,
)
from llm_gateway.providers.registry import (
    ModelNotFoundError,
    ModelPricing,
    ModelRegistry,
    ResolvedTarget,
)
from llm_gateway.routing.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerRegistry,
    CircuitState,
)
from llm_gateway.routing.retry import RetryPolicy, retry_async
from llm_gateway.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)

logger = get_logger(__name__)


class LatencyTracker:
    """Tracks per-target latency using an Exponentially Weighted Moving Average (EWMA)."""

    def __init__(self, alpha: float = 0.3) -> None:
        self.alpha = alpha
        self._ewma_ms: dict[str, float] = {}

    def record(self, target_key: str, latency_ms: float) -> None:
        prev = self._ewma_ms.get(target_key)
        if prev is None:
            self._ewma_ms[target_key] = latency_ms
        else:
            self._ewma_ms[target_key] = (self.alpha * latency_ms) + ((1.0 - self.alpha) * prev)

    def get(self, target_key: str) -> float | None:
        return self._ewma_ms.get(target_key)

    def snapshot(self) -> dict[str, float]:
        return {k: round(v, 2) for k, v in self._ewma_ms.items()}


@dataclass(slots=True)
class RoutedCompletion:
    response: ChatCompletionResponse
    provider_name: str
    upstream_model: str
    pricing: ModelPricing
    attempts: int
    fallback_used: bool
    latency_ms: float


@dataclass(slots=True)
class RoutedStream:
    first_chunk: ChatCompletionChunk | None
    stream_iter: AsyncIterator[ChatCompletionChunk]
    provider_name: str
    upstream_model: str
    pricing: ModelPricing
    attempts: int
    fallback_used: bool
    ttft_ms: float


class SmartRouter:
    """Selects targets, enforces circuit breakers, retries transient errors, and fails over."""

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        retry_policy: RetryPolicy | None = None,
        circuit_breakers: CircuitBreakerRegistry | None = None,
        latency_tracker: LatencyTracker | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.registry = registry
        self.retry_policy = retry_policy or RetryPolicy()
        self.circuit_breakers = circuit_breakers or CircuitBreakerRegistry()
        self.latency_tracker = latency_tracker or LatencyTracker()
        self._sleep_fn = sleep_fn
        self._rng = rng

    @staticmethod
    def target_key(target: ResolvedTarget) -> str:
        return f"{target.provider_name}:{target.upstream_model}"

    def _order_targets(self, strategy: str, targets: list[ResolvedTarget]) -> list[ResolvedTarget]:
        if len(targets) <= 1 or strategy == "fallback":
            return list(targets)

        if strategy == "weighted":
            remaining = list(targets)
            ordered: list[ResolvedTarget] = []
            while len(remaining) > 1:
                total_weight = sum(max(1, t.weight) for t in remaining)
                pick = self._rng() * total_weight
                acc = 0.0
                chosen_idx = len(remaining) - 1
                for idx, item in enumerate(remaining):
                    acc += max(1, item.weight)
                    if pick <= acc:
                        chosen_idx = idx
                        break
                ordered.append(remaining.pop(chosen_idx))
            ordered.extend(remaining)
            return ordered

        if strategy == "lowest_latency":
            # Cold targets (no samples yet) sort first so we discover their latency.
            def latency_sort_key(t: ResolvedTarget) -> tuple[int, float]:
                ewma = self.latency_tracker.get(self.target_key(t))
                return (0, 0.0) if ewma is None else (1, ewma)

            return sorted(targets, key=latency_sort_key)

        if strategy == "lowest_cost":
            return sorted(
                targets,
                key=lambda t: t.pricing.input_per_1m + t.pricing.output_per_1m,
            )

        return list(targets)

    def _resolve_candidates(self, model_id: str) -> list[ResolvedTarget]:
        group, err = self.registry.resolve_group(model_id)
        if err == "model_not_found":
            raise ModelNotFoundError(model_id)
        if err == "provider_unavailable" or group is None:
            raise ProviderUnavailableError(
                f"No enabled providers available for model '{model_id}'",
                provider="gateway",
            )
        return self._order_targets(group.strategy, group.targets)

    def _effective_retry_policy(self, breaker: CircuitBreaker) -> RetryPolicy:
        # In HALF_OPEN state, send only a single probe (no retries) so failures re-open fast.
        if breaker.state == CircuitState.HALF_OPEN:
            return RetryPolicy(max_retries=0)
        return self.retry_policy

    async def route_completion(
        self,
        request: ChatCompletionRequest,
        request_id: str,
    ) -> RoutedCompletion:
        candidates = self._resolve_candidates(request.model)

        total_attempts = 0
        last_error: GatewayProviderError | None = None
        skipped_open = 0

        for idx, target in enumerate(candidates):
            key = self.target_key(target)
            breaker = self.circuit_breakers.get(key)
            if not breaker.allow_request():
                skipped_open += 1
                logger.warning("circuit_open_skip", target=key, model=request.model)
                continue

            policy = self._effective_retry_policy(breaker)
            start = time.perf_counter()
            attempts_for_target = 0

            async def _call(
                prov: BaseProvider = target.provider,
                up_model: str = target.upstream_model,
            ) -> ChatCompletionResponse:
                nonlocal attempts_for_target
                attempts_for_target += 1
                return await prov.chat_completion(
                    request, upstream_model=up_model, request_id=request_id
                )

            try:
                response, _ = await retry_async(
                    _call,
                    policy,
                    sleep_fn=self._sleep_fn,
                    rng=self._rng,
                )
                total_attempts += attempts_for_target
                latency_ms = (time.perf_counter() - start) * 1000.0
                breaker.record_success()
                self.latency_tracker.record(key, latency_ms)
                return RoutedCompletion(
                    response=response,
                    provider_name=target.provider_name,
                    upstream_model=target.upstream_model,
                    pricing=target.pricing,
                    attempts=total_attempts,
                    fallback_used=idx > 0 or skipped_open > 0,
                    latency_ms=round(latency_ms, 2),
                )
            except ProviderBadRequestError:
                breaker.release_without_recording()
                raise
            except GatewayProviderError as exc:
                total_attempts += attempts_for_target
                breaker.record_failure()
                last_error = exc
                logger.warning(
                    "target_failed_attempting_fallback",
                    target=key,
                    model=request.model,
                    attempts=attempts_for_target,
                    error=exc.message,
                    status_code=exc.status_code,
                    circuit_state=breaker.state.value,
                )

        if last_error is not None:
            raise last_error
        raise ProviderUnavailableError(
            f"All upstream circuits are open for model '{request.model}'",
            provider="gateway",
        )

    async def route_stream(
        self,
        request: ChatCompletionRequest,
        request_id: str,
    ) -> RoutedStream:
        """Open a stream with pre-first-token retries and automatic failover."""
        candidates = self._resolve_candidates(request.model)

        total_attempts = 0
        last_error: GatewayProviderError | None = None
        skipped_open = 0

        for idx, target in enumerate(candidates):
            key = self.target_key(target)
            breaker = self.circuit_breakers.get(key)
            if not breaker.allow_request():
                skipped_open += 1
                logger.warning("circuit_open_skip_stream", target=key, model=request.model)
                continue

            policy = self._effective_retry_policy(breaker)
            start = time.perf_counter()
            attempts_for_target = 0

            async def _open(
                prov: BaseProvider = target.provider,
                up_model: str = target.upstream_model,
            ) -> tuple[ChatCompletionChunk | None, AsyncIterator[ChatCompletionChunk]]:
                nonlocal attempts_for_target
                attempts_for_target += 1
                stream_iter = prov.chat_completion_stream(
                    request, upstream_model=up_model, request_id=request_id
                ).__aiter__()
                try:
                    first_chunk = await stream_iter.__anext__()
                    return first_chunk, stream_iter
                except StopAsyncIteration:
                    return None, stream_iter

            try:
                (first_chunk, raw_iter), _ = await retry_async(
                    _open,
                    policy,
                    sleep_fn=self._sleep_fn,
                    rng=self._rng,
                )
                total_attempts += attempts_for_target
                ttft_ms = (time.perf_counter() - start) * 1000.0
                self.latency_tracker.record(key, ttft_ms)

                wrapped_iter = self._wrap_stream_for_breaker(raw_iter, breaker)
                return RoutedStream(
                    first_chunk=first_chunk,
                    stream_iter=wrapped_iter,
                    provider_name=target.provider_name,
                    upstream_model=target.upstream_model,
                    pricing=target.pricing,
                    attempts=total_attempts,
                    fallback_used=idx > 0 or skipped_open > 0,
                    ttft_ms=round(ttft_ms, 2),
                )
            except ProviderBadRequestError:
                breaker.release_without_recording()
                raise
            except GatewayProviderError as exc:
                total_attempts += attempts_for_target
                breaker.record_failure()
                last_error = exc
                logger.warning(
                    "stream_target_failed_attempting_fallback",
                    target=key,
                    model=request.model,
                    attempts=attempts_for_target,
                    error=exc.message,
                    status_code=exc.status_code,
                    circuit_state=breaker.state.value,
                )

        if last_error is not None:
            raise last_error
        raise ProviderUnavailableError(
            f"All upstream circuits are open for model '{request.model}'",
            provider="gateway",
        )

    @staticmethod
    async def _wrap_stream_for_breaker(
        stream_iter: AsyncIterator[ChatCompletionChunk],
        breaker: CircuitBreaker,
    ) -> AsyncIterator[ChatCompletionChunk]:
        try:
            async for chunk in stream_iter:
                yield chunk
        except GatewayProviderError:
            breaker.record_failure()
            raise
        else:
            breaker.record_success()
