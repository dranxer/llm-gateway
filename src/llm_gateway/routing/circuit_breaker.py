"""Three-state Circuit Breaker (CLOSED -> OPEN -> HALF_OPEN) for upstream LLM protection."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True, slots=True)
class CircuitSnapshot:
    target: str
    state: CircuitState
    consecutive_failures: int
    consecutive_successes: int
    total_trips: int
    cooldown_remaining_seconds: float


class CircuitBreaker:
    """Protects an upstream provider/model target from cascading failures."""

    def __init__(
        self,
        target: str,
        *,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 30.0,
        half_open_max_calls: int = 1,
        success_threshold: int = 2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.target = target
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_timeout_seconds = max(0.0, recovery_timeout_seconds)
        self.half_open_max_calls = max(1, half_open_max_calls)
        self.success_threshold = max(1, success_threshold)
        self._clock = clock

        self._state: CircuitState = CircuitState.CLOSED
        self._consecutive_failures: int = 0
        self._consecutive_successes: int = 0
        self._opened_at: float | None = None
        self._half_open_in_flight: int = 0
        self._total_trips: int = 0

    @property
    def state(self) -> CircuitState:
        self._maybe_transition_to_half_open()
        return self._state

    def _maybe_transition_to_half_open(self) -> None:
        if self._state == CircuitState.OPEN and self._opened_at is not None:
            elapsed = self._clock() - self._opened_at
            if elapsed >= self.recovery_timeout_seconds:
                self._state = CircuitState.HALF_OPEN
                self._consecutive_successes = 0
                self._half_open_in_flight = 0

    def allow_request(self) -> bool:
        """Return True if a call is allowed through right now."""
        self._maybe_transition_to_half_open()

        if self._state == CircuitState.CLOSED:
            return True

        if self._state == CircuitState.OPEN:
            return False

        # HALF_OPEN: allow limited probe traffic
        if self._half_open_in_flight < self.half_open_max_calls:
            self._half_open_in_flight += 1
            return True
        return False

    def record_success(self) -> None:
        """Record a successful upstream call."""
        if self._state == CircuitState.HALF_OPEN:
            self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            self._consecutive_successes += 1
            if self._consecutive_successes >= self.success_threshold:
                self._state = CircuitState.CLOSED
                self._consecutive_failures = 0
                self._consecutive_successes = 0
                self._opened_at = None
        else:
            self._consecutive_failures = 0

    def record_failure(self) -> None:
        """Record a retryable/upstream failure (5xx, timeout, 429, connection drop)."""
        if self._state == CircuitState.HALF_OPEN:
            self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            self._trip()
            return

        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._trip()

    def release_without_recording(self) -> None:
        """Release a half-open slot when a client error (e.g., 400) shouldn't penalize health."""
        if self._state == CircuitState.HALF_OPEN:
            self._half_open_in_flight = max(0, self._half_open_in_flight - 1)

    def _trip(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = self._clock()
        self._consecutive_successes = 0
        self._half_open_in_flight = 0
        self._total_trips += 1

    def reset(self) -> None:
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._opened_at = None
        self._half_open_in_flight = 0

    def snapshot(self) -> CircuitSnapshot:
        current = self.state
        cooldown = 0.0
        if current == CircuitState.OPEN and self._opened_at is not None:
            cooldown = max(0.0, self.recovery_timeout_seconds - (self._clock() - self._opened_at))
        return CircuitSnapshot(
            target=self.target,
            state=current,
            consecutive_failures=self._consecutive_failures,
            consecutive_successes=self._consecutive_successes,
            total_trips=self._total_trips,
            cooldown_remaining_seconds=round(cooldown, 3),
        )


class CircuitBreakerRegistry:
    """Manages one CircuitBreaker per (provider, upstream_model) target."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 30.0,
        half_open_max_calls: int = 1,
        success_threshold: int = 2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self.half_open_max_calls = half_open_max_calls
        self.success_threshold = success_threshold
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, target_key: str) -> CircuitBreaker:
        breaker = self._breakers.get(target_key)
        if breaker is None:
            breaker = CircuitBreaker(
                target_key,
                failure_threshold=self.failure_threshold,
                recovery_timeout_seconds=self.recovery_timeout_seconds,
                half_open_max_calls=self.half_open_max_calls,
                success_threshold=self.success_threshold,
                clock=self._clock,
            )
            self._breakers[target_key] = breaker
        return breaker

    def snapshots(self) -> dict[str, CircuitSnapshot]:
        return {key: breaker.snapshot() for key, breaker in self._breakers.items()}
