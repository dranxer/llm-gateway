"""Phase 3 tests: circuit breakers, retries, smart routing strategies, and chaos failover."""

from __future__ import annotations

import httpx
import pytest

from llm_gateway.config import (
    CircuitBreakerConfig,
    GatewayConfig,
    ModelRouteConfig,
    ModelTargetConfig,
    ProviderConfig,
    ResilienceConfig,
    RetryConfig,
)
from llm_gateway.main import create_app
from llm_gateway.providers import (
    MockProvider,
    ModelRegistry,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderUnavailableError,
)
from llm_gateway.routing import (
    CircuitBreaker,
    CircuitBreakerRegistry,
    CircuitState,
    RetryPolicy,
    SmartRouter,
    retry_async,
)
from llm_gateway.schemas.openai import ChatCompletionChunk, ChatCompletionRequest, ChatMessage


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def _noop_sleep(_: float) -> None:
    return None


def _chat_req(model: str = "ha-model", *, stream: bool = False) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content="test chaos")],
        stream=stream,
    )


# ---------------------------------------------------------------------------
# Circuit Breaker Unit Tests
# ---------------------------------------------------------------------------


def test_circuit_breaker_full_lifecycle() -> None:
    clock = FakeClock()
    cb = CircuitBreaker(
        "openai:gpt-4o-mini",
        failure_threshold=3,
        recovery_timeout_seconds=10.0,
        half_open_max_calls=1,
        success_threshold=2,
        clock=clock,
    )

    assert cb.snapshot().state == CircuitState.CLOSED
    assert cb.allow_request() is True

    # Two failures keep circuit closed; success resets counter
    cb.record_failure()
    cb.record_failure()
    assert cb.snapshot().state == CircuitState.CLOSED
    cb.record_success()
    assert cb.snapshot().consecutive_failures == 0

    # Three consecutive failures trip CLOSED -> OPEN
    for _ in range(3):
        cb.record_failure()
    assert cb.snapshot().state == CircuitState.OPEN
    assert cb.allow_request() is False
    assert cb.snapshot().total_trips == 1
    assert cb.snapshot().cooldown_remaining_seconds == 10.0

    # Still open before recovery timeout
    clock.advance(5.0)
    assert cb.snapshot().state == CircuitState.OPEN
    assert cb.allow_request() is False
    assert cb.snapshot().cooldown_remaining_seconds == 5.0

    # Recovery timeout elapsed -> HALF_OPEN allows only 1 concurrent probe
    clock.advance(5.0)
    assert cb.snapshot().state == CircuitState.HALF_OPEN
    assert cb.allow_request() is True
    assert cb.allow_request() is False

    # Failed probe immediately re-opens circuit
    cb.record_failure()
    assert cb.snapshot().state == CircuitState.OPEN
    assert cb.snapshot().total_trips == 2

    # Advance again -> 2 consecutive successes close the circuit
    clock.advance(10.0)
    assert cb.allow_request() is True
    cb.record_success()
    assert cb.snapshot().state == CircuitState.HALF_OPEN
    assert cb.allow_request() is True
    cb.record_success()
    assert cb.snapshot().state == CircuitState.CLOSED


# ---------------------------------------------------------------------------
# Retry Engine Tests
# ---------------------------------------------------------------------------


async def test_retry_succeeds_after_transient_errors_and_respects_retry_after() -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    attempts = 0

    async def flaky_op() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ProviderRateLimitError("429", provider="openai", retry_after=1.5)
        if attempts == 2:
            raise ProviderServerError("503", provider="openai", status_code=503)
        return "ok"

    policy = RetryPolicy(max_retries=2, base_delay_seconds=0.5, max_delay_seconds=5.0, jitter=False)
    result, count = await retry_async(flaky_op, policy, sleep_fn=fake_sleep)

    assert result == "ok"
    assert count == 3
    # Attempt 1 used Retry-After=1.5; attempt 2 used base * 2^1 = 1.0
    assert sleeps == [1.5, 1.0]


async def test_retry_does_not_retry_non_retryable_errors() -> None:
    calls = 0

    async def auth_fail() -> str:
        nonlocal calls
        calls += 1
        raise ProviderAuthError("bad key", provider="openai")

    policy = RetryPolicy(max_retries=3, base_delay_seconds=0.1)
    with pytest.raises(ProviderAuthError):
        await retry_async(auth_fail, policy, sleep_fn=_noop_sleep)

    assert calls == 1


# ---------------------------------------------------------------------------
# Chaos Failover & Circuit Recovery Tests
# ---------------------------------------------------------------------------


async def test_fallback_chain_trips_circuit_and_recovers() -> None:
    clock = FakeClock()
    primary = MockProvider(name="primary", latency_ms=0.0, token_delay_ms=0.0, fixed_response="P")
    backup = MockProvider(name="backup", latency_ms=0.0, token_delay_ms=0.0, fixed_response="B")

    routes = {
        "ha-chat": ModelRouteConfig(
            strategy="fallback",
            targets=[
                ModelTargetConfig(provider="primary", upstream_model="p-1"),
                ModelTargetConfig(provider="backup", upstream_model="b-1"),
            ],
        )
    }
    registry = ModelRegistry(routes, {"primary": primary, "backup": backup})
    breakers = CircuitBreakerRegistry(
        failure_threshold=2,
        recovery_timeout_seconds=15.0,
        half_open_max_calls=1,
        success_threshold=1,
        clock=clock,
    )
    router = SmartRouter(
        registry,
        retry_policy=RetryPolicy(max_retries=1, base_delay_seconds=0.0, jitter=False),
        circuit_breakers=breakers,
        sleep_fn=_noop_sleep,
    )

    # Make primary fail persistently (enough for 2 requests * 2 attempts each)
    primary.fail_next_n = 10
    primary.fail_error = ProviderServerError("primary down", provider="primary", status_code=503)

    # Request 1: primary tries 2x, fails over to backup (total attempts = 3)
    r1 = await router.route_completion(_chat_req("ha-chat"), request_id="r1")
    assert r1.provider_name == "backup"
    assert r1.fallback_used is True
    assert r1.attempts == 3
    assert breakers.get("primary:p-1").state == CircuitState.CLOSED

    # Request 2: primary fails again -> trips circuit to OPEN, backup still serves
    r2 = await router.route_completion(_chat_req("ha-chat"), request_id="r2")
    assert r2.provider_name == "backup"
    assert r2.fallback_used is True
    assert breakers.get("primary:p-1").state == CircuitState.OPEN

    calls_before_open = primary.call_count

    # Request 3: circuit is OPEN -> primary is skipped completely!
    r3 = await router.route_completion(_chat_req("ha-chat"), request_id="r3")
    assert r3.provider_name == "backup"
    assert r3.fallback_used is True
    assert r3.attempts == 1
    assert primary.call_count == calls_before_open

    # Primary heals + cooldown passes -> HALF_OPEN probe succeeds -> back to CLOSED!
    primary.fail_next_n = 0
    clock.advance(15.0)
    r4 = await router.route_completion(_chat_req("ha-chat"), request_id="r4")
    assert r4.provider_name == "primary"
    assert r4.fallback_used is False
    assert r4.response.choices[0].message.content == "P"
    assert breakers.get("primary:p-1").state == CircuitState.CLOSED


async def test_streaming_pre_first_token_failover_via_http() -> None:
    primary = MockProvider(name="primary", latency_ms=0.0, token_delay_ms=0.0)
    backup = MockProvider(
        name="backup", latency_ms=0.0, token_delay_ms=0.0, fixed_response="Backup stream works"
    )
    primary.fail_next_n = 5
    primary.fail_error = ProviderRateLimitError("429 storm", provider="primary")

    cfg = GatewayConfig(
        resilience=ResilienceConfig(
            retry=RetryConfig(max_retries=1, base_delay_seconds=0.0, jitter=False),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=2),
        ),
        providers={
            "primary": ProviderConfig(type="mock"),
            "backup": ProviderConfig(type="mock"),
        },
        models={
            "stream-ha": ModelRouteConfig(
                strategy="fallback",
                targets=[
                    ModelTargetConfig(provider="primary", upstream_model="p-1"),
                    ModelTargetConfig(provider="backup", upstream_model="b-1"),
                ],
            )
        },
    )
    app = create_app(config=cfg, providers_override={"primary": primary, "backup": backup})
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac,
    ):
        resp = await ac.post(
            "/v1/chat/completions",
            json={
                "model": "stream-ha",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )
        assert resp.status_code == 200
        assert resp.headers["x-gateway-provider"] == "backup"
        assert resp.headers["x-gateway-fallback-used"] == "true"
        assert int(resp.headers["x-gateway-attempts"]) == 3

        data_lines = [
            line[len("data:") :].strip()
            for line in resp.text.splitlines()
            if line.startswith("data:")
        ]
        assert data_lines[-1] == "[DONE]"
        chunks = [ChatCompletionChunk.model_validate_json(d) for d in data_lines[:-1]]
        assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Backup stream works"

        # /healthz exposes live circuit snapshots
        health = await ac.get("/healthz")
        assert health.status_code == 200
        assert "primary:p-1" in health.json()["circuits"]


async def test_bad_request_400_does_not_failover_or_trip_circuit() -> None:
    primary = MockProvider(name="primary", latency_ms=0.0, token_delay_ms=0.0)
    backup = MockProvider(name="backup", latency_ms=0.0, token_delay_ms=0.0)
    primary.fail_next_n = 1
    primary.fail_error = ProviderBadRequestError("invalid message", provider="primary")

    routes = {
        "ha": ModelRouteConfig(
            strategy="fallback",
            targets=[
                ModelTargetConfig(provider="primary", upstream_model="p-1"),
                ModelTargetConfig(provider="backup", upstream_model="b-1"),
            ],
        )
    }
    registry = ModelRegistry(routes, {"primary": primary, "backup": backup})
    breakers = CircuitBreakerRegistry(failure_threshold=1)
    router = SmartRouter(
        registry,
        retry_policy=RetryPolicy(max_retries=2, base_delay_seconds=0.0),
        circuit_breakers=breakers,
        sleep_fn=_noop_sleep,
    )

    with pytest.raises(ProviderBadRequestError):
        await router.route_completion(_chat_req("ha"), request_id="bad_1")

    assert backup.call_count == 0
    assert breakers.get("primary:p-1").state == CircuitState.CLOSED


async def test_all_circuits_open_returns_503() -> None:
    primary = MockProvider(name="primary", latency_ms=0.0, token_delay_ms=0.0)
    routes = {"m": ModelRouteConfig(provider="primary", upstream_model="p-1")}
    registry = ModelRegistry(routes, {"primary": primary})
    breakers = CircuitBreakerRegistry(failure_threshold=1, recovery_timeout_seconds=60.0)
    breakers.get("primary:p-1").record_failure()

    router = SmartRouter(registry, circuit_breakers=breakers)
    with pytest.raises(ProviderUnavailableError, match="All upstream circuits are open"):
        await router.route_completion(_chat_req("m"), request_id="all_open")


# ---------------------------------------------------------------------------
# Routing Strategy Tests (weighted, lowest_latency, lowest_cost)
# ---------------------------------------------------------------------------


async def test_weighted_routing_distribution() -> None:
    p_a = MockProvider(name="a", latency_ms=0.0, token_delay_ms=0.0)
    p_b = MockProvider(name="b", latency_ms=0.0, token_delay_ms=0.0)
    routes = {
        "ab": ModelRouteConfig(
            strategy="weighted",
            targets=[
                ModelTargetConfig(provider="a", upstream_model="m-a", weight=80),
                ModelTargetConfig(provider="b", upstream_model="m-b", weight=20),
            ],
        )
    }
    registry = ModelRegistry(routes, {"a": p_a, "b": p_b})
    # Deterministic sequence: 0.1 -> a, 0.5 -> a, 0.9 -> b
    values = iter([0.1, 0.5, 0.9, 0.2])
    router = SmartRouter(registry, rng=lambda: next(values, 0.0))

    picked = []
    for i in range(4):
        res = await router.route_completion(_chat_req("ab"), request_id=f"w-{i}")
        picked.append(res.provider_name)

    assert picked == ["a", "a", "b", "a"]


async def test_lowest_latency_routing_prefers_faster_target() -> None:
    slow = MockProvider(name="slow", latency_ms=0.0, token_delay_ms=0.0)
    fast = MockProvider(name="fast", latency_ms=0.0, token_delay_ms=0.0)
    routes = {
        "ll": ModelRouteConfig(
            strategy="lowest_latency",
            targets=[
                ModelTargetConfig(provider="slow", upstream_model="s-1"),
                ModelTargetConfig(provider="fast", upstream_model="f-1"),
            ],
        )
    }
    registry = ModelRegistry(routes, {"slow": slow, "fast": fast})
    router = SmartRouter(registry)

    # Seed EWMA observations
    router.latency_tracker.record("slow:s-1", 450.0)
    router.latency_tracker.record("fast:f-1", 35.0)

    res = await router.route_completion(_chat_req("ll"), request_id="ll-1")
    assert res.provider_name == "fast"
    assert res.fallback_used is False


async def test_lowest_cost_routing_picks_cheapest_and_fails_over() -> None:
    expensive = MockProvider(name="exp", latency_ms=0.0, token_delay_ms=0.0)
    cheap = MockProvider(name="cheap", latency_ms=0.0, token_delay_ms=0.0)
    routes = {
        "eco": ModelRouteConfig(
            strategy="lowest_cost",
            targets=[
                ModelTargetConfig(
                    provider="exp",
                    upstream_model="big-model",
                    input_cost_per_1m=3.0,
                    output_cost_per_1m=15.0,
                ),
                ModelTargetConfig(
                    provider="cheap",
                    upstream_model="tiny-model",
                    input_cost_per_1m=0.10,
                    output_cost_per_1m=0.40,
                ),
            ],
        )
    }
    registry = ModelRegistry(routes, {"exp": expensive, "cheap": cheap})
    router = SmartRouter(
        registry,
        retry_policy=RetryPolicy(max_retries=0),
        sleep_fn=_noop_sleep,
    )

    r1 = await router.route_completion(_chat_req("eco"), request_id="eco-1")
    assert r1.provider_name == "cheap"

    # If cheap goes down, automatically falls back to expensive!
    cheap.fail_next_n = 1
    r2 = await router.route_completion(_chat_req("eco"), request_id="eco-2")
    assert r2.provider_name == "exp"
    assert r2.fallback_used is True
