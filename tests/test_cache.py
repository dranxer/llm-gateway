"""Phase 5 tests: L1 exact cache, L2 semantic cache, TTL/LRU, bypass, and SSE stream replay."""

from __future__ import annotations

import httpx

from llm_gateway.cache import (
    InMemoryLRUCacheStore,
    SemanticCacheIndex,
    TwoTierCacheManager,
)
from llm_gateway.config import (
    CacheConfig,
    GatewayConfig,
    ModelRouteConfig,
    ProviderConfig,
)
from llm_gateway.main import create_app
from llm_gateway.providers import MockProvider
from llm_gateway.schemas.openai import ChatCompletionChunk


class FakeClock:
    def __init__(self, now: float = 500.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _cache_config() -> GatewayConfig:
    return GatewayConfig(
        cache=CacheConfig(
            enabled=True,
            semantic_enabled=True,
            ttl_seconds=60.0,
            semantic_threshold=0.80,
            max_temperature=0.0,
        ),
        providers={"mock": ProviderConfig(type="mock")},
        models={
            "mock-a": ModelRouteConfig(provider="mock", upstream_model="a1"),
            "mock-b": ModelRouteConfig(provider="mock", upstream_model="b1"),
        },
    )


async def test_l1_exact_and_l2_semantic_cache_hits_and_isolation() -> None:
    clock = FakeClock()
    cache = TwoTierCacheManager(
        enabled=True,
        exact_store=InMemoryLRUCacheStore(max_entries=16, clock=clock),
        semantic_index=SemanticCacheIndex(similarity_threshold=0.78, max_entries=16, clock=clock),
        semantic_enabled=True,
        ttl_seconds=60.0,
        max_temperature=0.0,
    )
    mock = MockProvider(name="mock", latency_ms=0.0, token_delay_ms=0.0)
    app = create_app(
        config=_cache_config(),
        providers_override={"mock": mock},
        cache_override=cache,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac,
    ):
        prompt = "Explain how circuit breakers protect distributed microservices"
        # 1. Cold request -> MISS
        r1 = await ac.post(
            "/v1/chat/completions",
            json={"model": "mock-a", "messages": [{"role": "user", "content": prompt}]},
        )
        assert r1.status_code == 200
        assert r1.headers["x-cache"] == "MISS"
        assert mock.call_count == 1

        # 2. Identical request -> L1 HIT-EXACT (upstream not called!)
        r2 = await ac.post(
            "/v1/chat/completions",
            json={"model": "mock-a", "messages": [{"role": "user", "content": prompt}]},
        )
        assert r2.status_code == 200
        assert r2.headers["x-cache"] == "HIT-EXACT"
        assert r2.headers["x-gateway-provider"] == "cache"
        assert mock.call_count == 1
        assert r2.json()["choices"][0]["message"]["content"] == (
            r1.json()["choices"][0]["message"]["content"]
        )

        # 3. Near-duplicate paraphrase -> L2 HIT-SEMANTIC
        paraphrase = "Explain how circuit breakers protect distributed microservice systems"
        r3 = await ac.post(
            "/v1/chat/completions",
            json={"model": "mock-a", "messages": [{"role": "user", "content": paraphrase}]},
        )
        assert r3.status_code == 200
        assert r3.headers["x-cache"] == "HIT-SEMANTIC"
        assert float(r3.headers["x-cache-similarity"]) >= 0.78
        assert mock.call_count == 1

        # 4. Unrelated prompt -> MISS
        r4 = await ac.post(
            "/v1/chat/completions",
            json={
                "model": "mock-a",
                "messages": [{"role": "user", "content": "Write a SQL window function query"}],
            },
        )
        assert r4.headers["x-cache"] == "MISS"
        assert mock.call_count == 2

        # 5. Same prompt on a DIFFERENT model -> isolated namespace -> MISS
        r5 = await ac.post(
            "/v1/chat/completions",
            json={"model": "mock-b", "messages": [{"role": "user", "content": prompt}]},
        )
        assert r5.headers["x-cache"] == "MISS"
        assert mock.call_count == 3

        # 6. TTL expiry -> MISS after 61s
        clock.advance(61.0)
        r6 = await ac.post(
            "/v1/chat/completions",
            json={"model": "mock-a", "messages": [{"role": "user", "content": prompt}]},
        )
        assert r6.headers["x-cache"] == "MISS"
        assert mock.call_count == 4


async def test_cache_bypass_temperature_and_sse_stream_replay() -> None:
    mock = MockProvider(
        name="mock", latency_ms=0.0, token_delay_ms=0.0, fixed_response="Cached stream hello"
    )
    app = create_app(config=_cache_config(), providers_override={"mock": mock})

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac,
    ):
        req_body = {
            "model": "mock-a",
            "messages": [{"role": "user", "content": "Deterministic prompt"}],
            "temperature": 0.0,
        }

        # Populate cache via sync request
        r1 = await ac.post("/v1/chat/completions", json=req_body)
        assert r1.headers["x-cache"] == "MISS"
        assert mock.call_count == 1

        # Cache-Control: no-cache bypasses cache
        r_bypass = await ac.post(
            "/v1/chat/completions",
            headers={"Cache-Control": "no-cache"},
            json=req_body,
        )
        assert r_bypass.headers["x-cache"] == "MISS"
        assert mock.call_count == 2

        # High temperature (0.9 > max_temperature=0.0) is not cached by default
        r_hot = await ac.post(
            "/v1/chat/completions",
            json={**req_body, "temperature": 0.9},
        )
        assert r_hot.headers["x-cache"] == "MISS"
        assert mock.call_count == 3

        # Streaming request matching cached prompt replays SSE cleanly without hitting upstream!
        r_stream = await ac.post(
            "/v1/chat/completions",
            json={
                **req_body,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert r_stream.status_code == 200
        assert r_stream.headers["x-cache"] == "HIT-EXACT"
        assert r_stream.headers["content-type"].startswith("text/event-stream")
        assert mock.call_count == 3  # Upstream was NOT called!

        data_lines = [
            line[len("data:") :].strip()
            for line in r_stream.text.splitlines()
            if line.startswith("data:")
        ]
        assert data_lines[-1] == "[DONE]"
        chunks = [ChatCompletionChunk.model_validate_json(d) for d in data_lines[:-1]]
        assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Cached stream hello"
        assert chunks[-1].choices[0].finish_reason == "stop"
        assert chunks[-1].usage is not None


async def test_in_memory_lru_eviction() -> None:
    store = InMemoryLRUCacheStore(max_entries=2)
    await store.set("k1", "v1", ttl_seconds=60.0)
    await store.set("k2", "v2", ttl_seconds=60.0)
    # Touch k1 so k2 becomes least-recently used
    assert await store.get("k1") == "v1"
    await store.set("k3", "v3", ttl_seconds=60.0)

    assert await store.get("k2") is None
    assert await store.get("k1") == "v1"
    assert await store.get("k3") == "v3"
