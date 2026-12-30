"""FastAPI application factory, lifecycle management, middleware, and error handlers."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from llm_gateway import __version__
from llm_gateway.api.chat import router as chat_router
from llm_gateway.config import GatewayConfig, ProviderConfig, load_config
from llm_gateway.observability.logging import configure_logging, get_logger
from llm_gateway.providers import (
    AnthropicProvider,
    BaseProvider,
    GatewayProviderError,
    GeminiProvider,
    MockProvider,
    ModelRegistry,
    OllamaProvider,
    OpenAIProvider,
)
from llm_gateway.schemas.openai import ErrorDetail, ErrorResponse

logger = get_logger(__name__)


def build_providers(
    provider_configs: dict[str, ProviderConfig],
) -> dict[str, BaseProvider]:
    """Instantiate enabled provider adapters from configuration."""
    providers: dict[str, BaseProvider] = {}
    for name, cfg in provider_configs.items():
        if not cfg.enabled:
            continue

        if cfg.type == "mock":
            providers[name] = MockProvider(
                name=name,
                latency_ms=float(cfg.extra.get("latency_ms", 10.0)),
                token_delay_ms=float(cfg.extra.get("token_delay_ms", 5.0)),
            )
        elif cfg.type == "openai":
            providers[name] = OpenAIProvider(
                name=name,
                api_key=cfg.resolve_api_key(),
                base_url=cfg.base_url or "https://api.openai.com/v1",
                timeout_seconds=cfg.timeout_seconds,
                max_connections=cfg.max_connections,
            )
        elif cfg.type == "anthropic":
            providers[name] = AnthropicProvider(
                name=name,
                api_key=cfg.resolve_api_key(),
                base_url=cfg.base_url or "https://api.anthropic.com",
                api_version=str(cfg.extra.get("api_version", "2023-06-01")),
                default_max_tokens=int(cfg.extra.get("default_max_tokens", 1024)),
                timeout_seconds=cfg.timeout_seconds,
                max_connections=cfg.max_connections,
            )
        elif cfg.type == "gemini":
            providers[name] = GeminiProvider(
                name=name,
                api_key=cfg.resolve_api_key(),
                base_url=cfg.base_url or "https://generativelanguage.googleapis.com",
                timeout_seconds=cfg.timeout_seconds,
                max_connections=cfg.max_connections,
            )
        elif cfg.type == "ollama":
            providers[name] = OllamaProvider(
                name=name,
                base_url=cfg.base_url or "http://localhost:11434",
                timeout_seconds=cfg.timeout_seconds,
                max_connections=cfg.max_connections,
            )
    return providers


def create_app(
    config: GatewayConfig | None = None,
    *,
    providers_override: dict[str, BaseProvider] | None = None,
) -> FastAPI:
    """Create and wire the LLM Gateway FastAPI application."""
    if config is None:
        config, env = load_config()
        configure_logging(level=env.log_level, json_logs=env.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.config = config
        app.state.providers = (
            providers_override
            if providers_override is not None
            else build_providers(config.providers)
        )
        app.state.registry = ModelRegistry(config.models, app.state.providers)
        logger.info(
            "gateway_started",
            version=__version__,
            providers=list(app.state.providers.keys()),
            models=list(config.models.keys()),
        )
        try:
            yield
        finally:
            for provider in app.state.providers.values():
                await provider.aclose()
            logger.info("gateway_stopped")

    app = FastAPI(
        title="LLM Gateway",
        version=__version__,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = request_id

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )

        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)

        response.headers.setdefault("X-Request-ID", request_id)
        logger.info(
            "http_request_completed",
            status_code=response.status_code,
            duration_ms=duration_ms,
        )
        return response

    @app.exception_handler(GatewayProviderError)
    async def handle_provider_error(
        request: Request, exc: GatewayProviderError
    ) -> JSONResponse:
        request_id: str = getattr(request.state, "request_id", "req_unknown")
        logger.warning(
            "provider_error",
            provider=exc.provider,
            status_code=exc.status_code,
            error_type=exc.error_type,
            message=exc.message,
        )
        err = ErrorResponse(
            error=ErrorDetail(
                message=exc.message,
                type=exc.error_type,
                code=exc.code,
            )
        )
        headers = {
            "X-Request-ID": request_id,
            "X-Gateway-Provider": exc.provider,
        }
        if exc.retry_after is not None:
            headers["Retry-After"] = str(exc.retry_after)
        return JSONResponse(
            status_code=exc.status_code,
            content=err.model_dump(),
            headers=headers,
        )

    app.include_router(chat_router)
    return app


app = create_app()
