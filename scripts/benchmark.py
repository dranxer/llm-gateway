"""Load & overhead benchmark suite for llm-gateway.

Measures:
  1. Pure gateway proxy overhead (P50 / P95 / P99 ms & req/s) against a 0ms upstream.
  2. Two-tier cache speedup (25ms simulated LLM vs L1 Exact Hit vs L2 Semantic Hit).
  3. Circuit breaker fast-fail latency (primary down -> circuit OPEN -> instant backup).

Usage:
  .venv/bin/python scripts/benchmark.py
"""

from __future__ import annotations

import asyncio
import statistics
import time

import httpx

from llm_gateway.config import (
    CacheConfig,
    CircuitBreakerConfig,
    GatewayConfig,
    ModelRouteConfig,
    ModelTargetConfig,
    ProviderConfig,
    ResilienceConfig,
    RetryConfig,
)
from llm_gateway.main import create_app
from llm_gateway.observability.logging import configure_logging
from llm_gateway.providers import MockProvider, ProviderServerError


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


async def bench_proxy_overhead(total_requests: int = 300, concurrency: int = 24) -> None:
    mock = MockProvider(name="mock", latency_ms=0.0, token_delay_ms=0.0, fixed_response="ok")
    cfg = GatewayConfig(
        cache=CacheConfig(enabled=False),
        resilience=ResilienceConfig(retry=RetryConfig(max_retries=0)),
        providers={"mock": ProviderConfig(type="mock")},
        models={"bench": ModelRouteConfig(provider="mock", upstream_model="bench-1")},
    )
    app = create_app(config=cfg, providers_override={"mock": mock})
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bench") as ac,
    ):
        async def _one(i: int) -> None:
            async with sem:
                t0 = time.perf_counter()
                r = await ac.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bench",
                        "messages": [{"role": "user", "content": f"prompt {i}"}],
                    },
                )
                assert r.status_code == 200
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Warmup
        await _one(-1)
        latencies_ms.clear()

        wall_start = time.perf_counter()
        await asyncio.gather(*(_one(i) for i in range(total_requests)))
        wall_sec = time.perf_counter() - wall_start

    rps = total_requests / wall_sec
    print(
        f"[1] Pure Proxy Overhead ({total_requests} reqs, conc={concurrency}): "
        f"throughput={rps:.1f} req/s | "
        f"P50={_percentile(latencies_ms, 50):.2f}ms | "
        f"P95={_percentile(latencies_ms, 95):.2f}ms | "
        f"P99={_percentile(latencies_ms, 99):.2f}ms"
    )


async def bench_cache_speedup(iterations: int = 50) -> None:
    slow_llm = MockProvider(
        name="slow", latency_ms=25.0, token_delay_ms=0.0, fixed_response="Cached explanation"
    )
    cfg = GatewayConfig(
        cache=CacheConfig(
            enabled=True,
            semantic_enabled=True,
            ttl_seconds=300.0,
            semantic_threshold=0.78,
        ),
        providers={"slow": ProviderConfig(type="mock")},
        models={"cached": ModelRouteConfig(provider="slow", upstream_model="slow-1")},
    )
    app = create_app(config=cfg, providers_override={"slow": slow_llm})

    miss_ms: list[float] = []
    exact_ms: list[float] = []
    semantic_ms: list[float] = []

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bench") as ac,
    ):
        base_prompt = "Explain how circuit breakers protect distributed microservices"
        para_prompt = "Explain how circuit breakers protect distributed microservice systems"

        # 5 misses (with bypass)
        for _ in range(5):
            t0 = time.perf_counter()
            r = await ac.post(
                "/v1/chat/completions",
                headers={"Cache-Control": "no-cache"},
                json={"model": "cached", "messages": [{"role": "user", "content": base_prompt}]},
            )
            assert r.headers["x-cache"] == "MISS"
            miss_ms.append((time.perf_counter() - t0) * 1000.0)

        # Populate cache once
        r_seed = await ac.post(
            "/v1/chat/completions",
            json={"model": "cached", "messages": [{"role": "user", "content": base_prompt}]},
        )
        assert r_seed.headers["x-cache"] == "MISS"

        # L1 Exact hits
        for _ in range(iterations):
            t0 = time.perf_counter()
            r = await ac.post(
                "/v1/chat/completions",
                json={"model": "cached", "messages": [{"role": "user", "content": base_prompt}]},
            )
            assert r.headers["x-cache"] == "HIT-EXACT"
            exact_ms.append((time.perf_counter() - t0) * 1000.0)

        # L2 Semantic hits
        for _ in range(iterations):
            t0 = time.perf_counter()
            r = await ac.post(
                "/v1/chat/completions",
                json={"model": "cached", "messages": [{"role": "user", "content": para_prompt}]},
            )
            assert r.headers["x-cache"] == "HIT-SEMANTIC"
            semantic_ms.append((time.perf_counter() - t0) * 1000.0)

    miss_avg = statistics.mean(miss_ms)
    exact_avg = statistics.mean(exact_ms)
    sem_avg = statistics.mean(semantic_ms)
    print(
        f"[2] Cache Speedup (25ms upstream): "
        f"MISS={miss_avg:.2f}ms | "
        f"L1 HIT-EXACT={exact_avg:.2f}ms ({miss_avg / exact_avg:.1f}x faster) | "
        f"L2 HIT-SEMANTIC={sem_avg:.2f}ms ({miss_avg / sem_avg:.1f}x faster)"
    )


async def bench_circuit_breaker_failover() -> None:
    primary = MockProvider(name="primary", latency_ms=20.0, token_delay_ms=0.0)
    backup = MockProvider(name="backup", latency_ms=1.0, token_delay_ms=0.0, fixed_response="ok")
    primary.fail_next_n = 100
    primary.fail_error = ProviderServerError("upstream outage", provider="primary", status_code=503)

    cfg = GatewayConfig(
        cache=CacheConfig(enabled=False),
        resilience=ResilienceConfig(
            retry=RetryConfig(max_retries=1, base_delay_seconds=0.005, jitter=False),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=2, recovery_timeout_seconds=60),
        ),
        providers={
            "primary": ProviderConfig(type="mock"),
            "backup": ProviderConfig(type="mock"),
        },
        models={
            "ha": ModelRouteConfig(
                strategy="fallback",
                targets=[
                    ModelTargetConfig(provider="primary", upstream_model="p1"),
                    ModelTargetConfig(provider="backup", upstream_model="b1"),
                ],
            )
        },
    )
    app = create_app(config=cfg, providers_override={"primary": primary, "backup": backup})

    pre_open_ms: list[float] = []
    post_open_ms: list[float] = []

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bench") as ac,
    ):
        # First 2 calls hit failing primary (20ms x2 + retry) before tripping circuit
        for _ in range(2):
            t0 = time.perf_counter()
            r = await ac.post(
                "/v1/chat/completions",
                json={"model": "ha", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.status_code == 200
            assert r.headers["x-gateway-provider"] == "backup"
            pre_open_ms.append((time.perf_counter() - t0) * 1000.0)

        # Next 10 calls skip OPEN primary completely in 0ms!
        for _ in range(10):
            t0 = time.perf_counter()
            r = await ac.post(
                "/v1/chat/completions",
                json={"model": "ha", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.status_code == 200
            assert r.headers["x-gateway-attempts"] == "1"
            post_open_ms.append((time.perf_counter() - t0) * 1000.0)

    print(
        f"[3] Circuit Breaker Fast-Fail (20ms failing primary -> 1ms backup): "
        f"Before OPEN={statistics.mean(pre_open_ms):.2f}ms | "
        f"After OPEN={statistics.mean(post_open_ms):.2f}ms "
        f"({statistics.mean(pre_open_ms) / statistics.mean(post_open_ms):.1f}x faster failover)"
    )


async def main() -> None:
    configure_logging(level="ERROR")
    print("=== llm-gateway Benchmark Suite ===")
    await bench_proxy_overhead()
    await bench_cache_speedup()
    await bench_circuit_breaker_failover()


if __name__ == "__main__":
    asyncio.run(main())
