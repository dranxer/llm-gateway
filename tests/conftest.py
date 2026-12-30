"""Shared pytest fixtures for llm-gateway tests."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI

from llm_gateway.config import (
    GatewayConfig,
    ModelRouteConfig,
    ProviderConfig,
    ResilienceConfig,
    RetryConfig,
)
from llm_gateway.main import create_app
from llm_gateway.providers.mock import MockProvider


@pytest.fixture
def mock_provider() -> MockProvider:
    return MockProvider(name="mock", latency_ms=0.0, token_delay_ms=0.0)


@pytest.fixture
def test_config() -> GatewayConfig:
    return GatewayConfig(
        resilience=ResilienceConfig(retry=RetryConfig(max_retries=0)),
        providers={
            "mock": ProviderConfig(type="mock", enabled=True),
            "openai": ProviderConfig(
                type="openai",
                enabled=True,
                base_url="https://api.openai.com/v1",
                api_key="sk-test-key",
            ),
        },
        models={
            "mock-gpt": ModelRouteConfig(provider="mock", upstream_model="mock-gpt-1"),
            "gpt-4o-mini": ModelRouteConfig(provider="openai", upstream_model="gpt-4o-mini"),
        },
    )


@pytest.fixture
def test_app(test_config: GatewayConfig, mock_provider: MockProvider) -> FastAPI:
    return create_app(
        config=test_config,
        providers_override={"mock": mock_provider},
    )


@pytest.fixture
async def client(test_app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with test_app.router.lifespan_context(test_app):
        transport = httpx.ASGITransport(app=test_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac
