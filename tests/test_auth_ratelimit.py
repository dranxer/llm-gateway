"""Phase 4 tests: virtual API keys, model allowlists, RPM/TPM rate limits, and USD budgets."""

from __future__ import annotations

import httpx
import pytest

from llm_gateway.auth import InMemoryRateLimiter, hash_api_key
from llm_gateway.config import (
    AuthConfig,
    GatewayConfig,
    ModelRouteConfig,
    ProviderConfig,
    ResilienceConfig,
    RetryConfig,
)
from llm_gateway.main import create_app
from llm_gateway.providers import MockProvider


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _auth_config() -> GatewayConfig:
    return GatewayConfig(
        auth=AuthConfig(enabled=True, admin_key="secret-admin-key"),
        resilience=ResilienceConfig(retry=RetryConfig(max_retries=0)),
        providers={"mock": ProviderConfig(type="mock")},
        models={
            "priced-mock": ModelRouteConfig(
                provider="mock",
                upstream_model="m1",
                input_cost_per_1m=100_000.0,   # $0.10 per token -> easy deterministic budget test
                output_cost_per_1m=100_000.0,
            ),
            "restricted-mock": ModelRouteConfig(provider="mock", upstream_model="m2"),
        },
    )


async def test_admin_auth_and_virtual_key_lifecycle() -> None:
    mock = MockProvider(name="mock", latency_ms=0.0, token_delay_ms=0.0)
    app = create_app(config=_auth_config(), providers_override={"mock": mock})

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac,
    ):
        # Missing/wrong admin key -> 401
        r_no_admin = await ac.get("/admin/keys")
        assert r_no_admin.status_code == 401

        # Create virtual key
        create_res = await ac.post(
            "/admin/keys",
            headers={"X-Admin-Key": "secret-admin-key"},
            json={
                "name": "backend-service",
                "allowed_models": ["priced-mock"],
                "rpm_limit": 10,
                "tpm_limit": 50_000,
                "max_budget_usd": 100.0,
            },
        )
        assert create_res.status_code == 201
        created = create_res.json()
        raw_key = created["api_key"]
        key_id = created["key"]["id"]
        assert raw_key.startswith("vk_live_")

        # Ensure plaintext key is NOT stored in DB, only its SHA-256 hash
        stored = await app.state.db.get_key_by_id(key_id)
        assert stored is not None
        assert stored.key_hash == hash_api_key(raw_key)
        assert raw_key not in stored.key_prefix

        # Missing Bearer token on chat -> 401
        r_unauth = await ac.post(
            "/v1/chat/completions",
            json={"model": "priced-mock", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_unauth.status_code == 401

        # Disallowed model -> 403
        r_forbid = await ac.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={"model": "restricted-mock", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_forbid.status_code == 403
        assert r_forbid.json()["error"]["code"] == "model_not_allowed"

        # Allowed model -> 200 with rate-limit headers
        r_ok = await ac.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={"model": "priced-mock", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_ok.status_code == 200
        assert r_ok.headers["x-ratelimit-limit-requests"] == "10"
        assert r_ok.headers["x-ratelimit-remaining-requests"] == "9"

        # Revoke key -> subsequent calls fail with 401
        rev_res = await ac.delete(
            f"/admin/keys/{key_id}", headers={"X-Admin-Key": "secret-admin-key"}
        )
        assert rev_res.status_code == 200

        r_after_revoke = await ac.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={"model": "priced-mock", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_after_revoke.status_code == 401


async def test_rpm_and_tpm_sliding_window_rate_limiting() -> None:
    clock = FakeClock()
    limiter = InMemoryRateLimiter(window_seconds=60.0, clock=clock)
    mock = MockProvider(name="mock", latency_ms=0.0, token_delay_ms=0.0)
    app = create_app(
        config=_auth_config(),
        providers_override={"mock": mock},
        rate_limiter_override=limiter,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac,
    ):
        # Create key with strict RPM=2
        res = await ac.post(
            "/admin/keys",
            headers={"X-Admin-Key": "secret-admin-key"},
            json={"name": "rpm-test", "rpm_limit": 2, "tpm_limit": 100_000},
        )
        rpm_key = res.json()["api_key"]

        for _ in range(2):
            ok = await ac.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {rpm_key}"},
                json={"model": "priced-mock", "messages": [{"role": "user", "content": "ping"}]},
            )
            assert ok.status_code == 200

        # 3rd request within 60s window -> 429 rpm_limit_exceeded
        blocked = await ac.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {rpm_key}"},
            json={"model": "priced-mock", "messages": [{"role": "user", "content": "ping"}]},
        )
        assert blocked.status_code == 429
        assert blocked.json()["error"]["code"] == "rpm_limit_exceeded"
        assert int(blocked.headers["retry-after"]) >= 1

        # Advance clock past 60s window -> quota refills!
        clock.advance(61.0)
        recovered = await ac.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {rpm_key}"},
            json={"model": "priced-mock", "messages": [{"role": "user", "content": "ping"}]},
        )
        assert recovered.status_code == 200

        # Create key with strict TPM=10
        res2 = await ac.post(
            "/admin/keys",
            headers={"X-Admin-Key": "secret-admin-key"},
            json={"name": "tpm-test", "rpm_limit": 100, "tpm_limit": 10},
        )
        tpm_key = res2.json()["api_key"]
        tpm_blocked = await ac.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {tpm_key}"},
            json={
                "model": "priced-mock",
                "messages": [{"role": "user", "content": "A " * 50}],
            },
        )
        assert tpm_blocked.status_code == 429
        assert tpm_blocked.json()["error"]["code"] == "tpm_limit_exceeded"


async def test_usd_budget_enforcement_blocks_once_spent() -> None:
    mock = MockProvider(name="mock", latency_ms=0.0, token_delay_ms=0.0, fixed_response="short ok")
    app = create_app(config=_auth_config(), providers_override={"mock": mock})

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac,
    ):
        # Budget of $0.05 -> 1st request costs >$0.05 -> 2nd request blocked with 402!
        res = await ac.post(
            "/admin/keys",
            headers={"X-Admin-Key": "secret-admin-key"},
            json={"name": "tight-budget", "max_budget_usd": 0.05},
        )
        key = res.json()["api_key"]
        key_id = res.json()["key"]["id"]

        r1 = await ac.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "priced-mock", "messages": [{"role": "user", "content": "hello world"}]},
        )
        assert r1.status_code == 200
        assert float(r1.headers["x-gateway-cost-usd"]) > 0.05

        r2 = await ac.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "priced-mock", "messages": [{"role": "user", "content": "second call"}]},
        )
        assert r2.status_code == 402
        assert r2.json()["error"]["code"] == "budget_exceeded"

        # Verify spend reflected in /admin/keys
        keys_list = (
            await ac.get("/admin/keys", headers={"X-Admin-Key": "secret-admin-key"})
        ).json()
        entry = next(k for k in keys_list if k["id"] == key_id)
        expected_cost = float(r1.headers["x-gateway-cost-usd"])
        assert entry["spent_usd"] == pytest.approx(expected_cost, rel=1e-3)
