"""FastAPI application factory, lifecycle management, middleware, and error handlers."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from llm_gateway import __version__
from llm_gateway.api.admin import router as admin_router
from llm_gateway.api.chat import router as chat_router
from llm_gateway.api.ui import router as ui_router
from llm_gateway.auth import (
    BaseRateLimiter,
    BudgetEnforcer,
    InMemoryRateLimiter,
    KeyManager,
    RedisRateLimiter,
)
from llm_gateway.cache import (
    BaseCacheStore,
    InMemoryLRUCacheStore,
    RedisCacheStore,
    SemanticCacheIndex,
    TwoTierCacheManager,
)
from llm_gateway.config import GatewayConfig, ProviderConfig, load_config
from llm_gateway.observability.logging import configure_logging, get_logger
from llm_gateway.observability.metrics import GatewayMetrics
from llm_gateway.observability.usage import AsyncUsageLogger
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
from llm_gateway.routing import CircuitBreakerRegistry, RetryPolicy, SmartRouter
from llm_gateway.schemas.openai import ErrorDetail, ErrorResponse
from llm_gateway.storage.db import GatewayDB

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


def _build_redis_client(redis_url: str) -> Any:
    import redis.asyncio as aioredis

    return aioredis.from_url(redis_url, decode_responses=False)  # type: ignore[no-untyped-call]


def create_app(
    config: GatewayConfig | None = None,
    *,
    providers_override: dict[str, BaseProvider] | None = None,
    router_override: SmartRouter | None = None,
    rate_limiter_override: BaseRateLimiter | None = None,
    cache_override: TwoTierCacheManager | None = None,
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

        # Storage (SQLite) + Auth & Budget services
        db = GatewayDB(db_path=config.storage.db_path)
        await db.connect()
        app.state.db = db
        app.state.key_manager = KeyManager(db)
        app.state.budget_enforcer = BudgetEnforcer(app.state.key_manager)

        # Optional Redis client shared by Rate Limiter and Cache Store
        redis_client: Any = None
        if config.storage.redis_url:
            redis_client = _build_redis_client(config.storage.redis_url)

        if rate_limiter_override is not None:
            app.state.rate_limiter = rate_limiter_override
        elif redis_client is not None:
            app.state.rate_limiter = RedisRateLimiter(
                redis_client,
                window_seconds=config.auth.rate_limit_window_seconds,
            )
        else:
            app.state.rate_limiter = InMemoryRateLimiter(
                window_seconds=config.auth.rate_limit_window_seconds
            )

        if cache_override is not None:
            app.state.cache = cache_override
        else:
            exact_store: BaseCacheStore = (
                RedisCacheStore(redis_client)
                if redis_client is not None
                else InMemoryLRUCacheStore(max_entries=config.cache.max_entries)
            )
            app.state.cache = TwoTierCacheManager(
                enabled=config.cache.enabled,
                exact_store=exact_store,
                semantic_index=SemanticCacheIndex(
                    similarity_threshold=config.cache.semantic_threshold,
                    max_entries=config.cache.max_entries,
                ),
                semantic_enabled=config.cache.semantic_enabled,
                ttl_seconds=config.cache.ttl_seconds,
                max_temperature=config.cache.max_temperature,
            )

        if router_override is not None:
            app.state.router = router_override
        else:
            retry_cfg = config.resilience.retry
            cb_cfg = config.resilience.circuit_breaker
            app.state.router = SmartRouter(
                app.state.registry,
                retry_policy=RetryPolicy(
                    max_retries=retry_cfg.max_retries,
                    base_delay_seconds=retry_cfg.base_delay_seconds,
                    max_delay_seconds=retry_cfg.max_delay_seconds,
                    jitter=retry_cfg.jitter,
                ),
                circuit_breakers=CircuitBreakerRegistry(
                    failure_threshold=cb_cfg.failure_threshold,
                    recovery_timeout_seconds=cb_cfg.recovery_timeout_seconds,
                    half_open_max_calls=cb_cfg.half_open_max_calls,
                    success_threshold=cb_cfg.success_threshold,
                ),
            )

        app.state.metrics = GatewayMetrics()
        usage_logger = AsyncUsageLogger(db)
        usage_logger.start()
        app.state.usage_logger = usage_logger

        logger.info(
            "gateway_started",
            version=__version__,
            providers=list(app.state.providers.keys()),
            models=list(config.models.keys()),
            auth_enabled=config.auth.enabled,
            cache_enabled=config.cache.enabled,
        )
        try:
            yield
        finally:
            await usage_logger.aclose()
            await app.state.cache.aclose()
            await app.state.rate_limiter.aclose()
            if redis_client is not None:
                await redis_client.aclose()
            for provider in app.state.providers.values():
                await provider.aclose()
            await db.close()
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
    app.include_router(admin_router)
    app.include_router(ui_router)
    return app


app = create_app()
