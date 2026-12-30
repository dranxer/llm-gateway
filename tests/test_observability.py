"""Phase 6 tests: Prometheus /metrics, TTFT/TPOT telemetry, async audit logs, and /ui."""

from __future__ import annotations

import httpx

from llm_gateway.config import (
    AuthConfig,
    CacheConfig,
    GatewayConfig,
    ModelRouteConfig,
    ProviderConfig,
)
from llm_gateway.main import create_app
from llm_gateway.providers import MockProvider


async def test_prometheus_metrics_async_audit_log_and_ui() -> None:
    mock = MockProvider(
        name="mock", latency_ms=2.0, token_delay_ms=1.0, fixed_response="Observability works great"
    )
    cfg = GatewayConfig(
        auth=AuthConfig(enabled=False, admin_key="obs-admin"),
        cache=CacheConfig(enabled=True, semantic_enabled=False, ttl_seconds=60.0),
        providers={"mock": ProviderConfig(type="mock")},
        models={
            "obs-model": ModelRouteConfig(
                provider="mock",
                upstream_model="obs-1",
                input_cost_per_1m=1.0,
                output_cost_per_1m=2.0,
            )
        },
    )
    app = create_app(config=cfg, providers_override={"mock": mock})

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac,
    ):
        # 1. Sync request (MISS)
        r1 = await ac.post(
            "/v1/chat/completions",
            json={"model": "obs-model", "messages": [{"role": "user", "content": "hello"}]},
        )
        assert r1.status_code == 200

        # 2. Same request again (HIT-EXACT)
        r2 = await ac.post(
            "/v1/chat/completions",
            json={"model": "obs-model", "messages": [{"role": "user", "content": "hello"}]},
        )
        assert r2.headers["x-cache"] == "HIT-EXACT"

        # 3. Streaming request (MISS -> records TTFT + TPOT!)
        r3 = await ac.post(
            "/v1/chat/completions",
            json={
                "model": "obs-model",
                "messages": [{"role": "user", "content": "stream telemetry check"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert r3.status_code == 200

        # Flush non-blocking background audit log writer
        await app.state.usage_logger.flush()

        # Verify /metrics exposes Prometheus counters, histograms, and circuit gauges
        metrics_resp = await ac.get("/metrics")
        assert metrics_resp.status_code == 200
        text = metrics_resp.text
        assert "llm_gateway_requests_total" in text
        assert "llm_gateway_request_latency_seconds_count" in text
        assert "llm_gateway_ttft_seconds_count" in text
        assert "llm_gateway_tpot_seconds_count" in text
        assert "llm_gateway_tokens_total" in text
        assert "llm_gateway_cost_usd_total" in text
        assert "llm_gateway_cache_events_total" in text
        assert 'llm_gateway_circuit_breaker_state{target="mock:obs-1"} 0.0' in text

        # Verify /admin/usage reflects all 3 requests + cache hit ratio + TTFT
        usage_resp = await ac.get("/admin/usage", headers={"X-Admin-Key": "obs-admin"})
        assert usage_resp.status_code == 200
        usage = usage_resp.json()
        assert usage["total_requests"] == 3
        assert usage["total_tokens"] > 0
        assert usage["cache_hit_rate"] > 0.0
        assert any(req["ttft_ms"] is not None for req in usage["recent_requests"])

        # Verify /admin/providers/health
        health_resp = await ac.get("/admin/providers/health", headers={"X-Admin-Key": "obs-admin"})
        assert health_resp.status_code == 200
        assert health_resp.json()["providers"]["mock"] is True
        assert "mock:obs-1" in health_resp.json()["circuits"]

        # Verify /ui returns HTML control plane
        ui_resp = await ac.get("/ui")
        assert ui_resp.status_code == 200
        assert "text/html" in ui_resp.headers["content-type"]
        assert "LLM Gateway" in ui_resp.text
