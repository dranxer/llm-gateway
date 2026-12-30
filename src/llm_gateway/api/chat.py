"""OpenAI-compatible Chat Completions, Models, and Health endpoints."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from llm_gateway.auth import (
    BaseRateLimiter,
    BudgetEnforcer,
    BudgetExceededError,
    KeyManager,
    estimate_prompt_tokens,
)
from llm_gateway.cache import TwoTierCacheManager, replay_response_as_sse
from llm_gateway.config import GatewayConfig
from llm_gateway.observability.logging import get_logger
from llm_gateway.observability.metrics import GatewayMetrics
from llm_gateway.observability.usage import AsyncUsageLogger
from llm_gateway.providers.base import BaseProvider, GatewayProviderError
from llm_gateway.providers.registry import ModelNotFoundError
from llm_gateway.routing import SmartRouter
from llm_gateway.schemas.openai import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ErrorDetail,
    ErrorResponse,
    ModelCard,
    ModelListResponse,
    UsageInfo,
)
from llm_gateway.storage.db import UsageLogRow, VirtualKeyRow

logger = get_logger(__name__)
router = APIRouter()


def _format_sse(chunk: ChatCompletionChunk) -> str:
    return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"


def _error_response(
    status_code: int,
    message: str,
    *,
    error_type: str,
    code: str,
    param: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    err = ErrorResponse(
        error=ErrorDetail(message=message, type=error_type, param=param, code=code)
    )
    return JSONResponse(status_code=status_code, content=err.model_dump(), headers=headers)


def _extract_bearer_token(request: Request) -> str | None:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


@router.get("/healthz")
async def healthz(request: Request) -> dict[str, Any]:
    providers: dict[str, BaseProvider] = request.app.state.providers
    smart_router: SmartRouter = request.app.state.router

    provider_status: dict[str, bool] = {}
    for name, provider in providers.items():
        provider_status[name] = await provider.health_check()

    circuits = {
        key: {**asdict(snap), "state": snap.state.value}
        for key, snap in smart_router.circuit_breakers.snapshots().items()
    }

    return {
        "status": "ok",
        "providers": provider_status,
        "models_configured": len(request.app.state.config.models),
        "circuits": circuits,
        "latency_ewma_ms": smart_router.latency_tracker.snapshot(),
    }


@router.get("/v1/models", response_model=ModelListResponse)
async def list_models(request: Request) -> ModelListResponse:
    config: GatewayConfig = request.app.state.config
    cards = [
        ModelCard(id=model_id, owned_by=route.primary_provider)
        for model_id, route in config.models.items()
    ]
    return ModelListResponse(data=cards)


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    response: Response,
) -> Response:
    req_start = time.perf_counter()
    config: GatewayConfig = request.app.state.config
    smart_router: SmartRouter = request.app.state.router
    cache_mgr: TwoTierCacheManager = request.app.state.cache
    metrics: GatewayMetrics = request.app.state.metrics
    usage_logger: AsyncUsageLogger = request.app.state.usage_logger
    request_id: str = getattr(request.state, "request_id", "req_unknown")

    # 1. Virtual Key Authentication, Allowlist, Budget & Rate Limits
    active_key: VirtualKeyRow | None = None
    rl_headers: dict[str, str] = {}
    estimated_prompt_tokens = estimate_prompt_tokens(payload)

    if config.auth.enabled:
        key_manager: KeyManager = request.app.state.key_manager
        budget_enforcer: BudgetEnforcer = request.app.state.budget_enforcer
        rate_limiter: BaseRateLimiter = request.app.state.rate_limiter

        raw_token = _extract_bearer_token(request)
        if not raw_token:
            metrics.record_rejection("missing_api_key")
            return _error_response(
                401,
                "Missing Authorization Bearer virtual API key.",
                error_type="authentication_error",
                code="missing_api_key",
            )

        active_key = await key_manager.authenticate(raw_token)
        if active_key is None:
            metrics.record_rejection("invalid_api_key")
            return _error_response(
                401,
                "Invalid or revoked virtual API key.",
                error_type="authentication_error",
                code="invalid_api_key",
            )

        if not key_manager.is_model_allowed(active_key, payload.model):
            metrics.record_rejection("model_not_allowed")
            return _error_response(
                403,
                f"Virtual key '{active_key.name}' cannot access model '{payload.model}'.",
                error_type="permission_error",
                code="model_not_allowed",
                param="model",
            )

        try:
            budget_enforcer.check_budget(active_key)
        except BudgetExceededError as exc:
            metrics.record_rejection("budget_exceeded")
            return _error_response(
                402,
                str(exc),
                error_type="insufficient_quota",
                code="budget_exceeded",
            )

        rl = await rate_limiter.check_and_consume(
            active_key.id,
            rpm_limit=active_key.rpm_limit,
            tpm_limit=active_key.tpm_limit,
            estimated_tokens=estimated_prompt_tokens,
        )
        rl_headers = rl.to_headers()
        if not rl.allowed:
            reason = rl.reason or "rate_limit_exceeded"
            metrics.record_rejection(reason)
            return _error_response(
                429,
                f"Rate limit exceeded ({reason}).",
                error_type="rate_limit_error",
                code=reason,
                headers=rl_headers,
            )

    # 2. Two-Tier Response Cache Lookup (L1 Exact -> L2 Semantic)
    cache_hit = await cache_mgr.lookup(payload, headers=request.headers)
    if cache_hit is not None:
        latency_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
        cache_headers = {
            **rl_headers,
            "X-Cache": cache_hit.status,
            "X-Cache-Similarity": f"{cache_hit.similarity:.4f}",
            "X-Gateway-Provider": "cache",
            "X-Gateway-Cost-USD": "0.00000000",
            "X-Request-ID": request_id,
        }
        metrics.record_completion(
            model=payload.model,
            provider="cache",
            status_code=200,
            cache_status=cache_hit.status,
            stream=payload.stream,
            latency_ms=latency_ms,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            fallback_used=False,
            ttft_ms=latency_ms if payload.stream else None,
        )
        usage_logger.enqueue(
            UsageLogRow(
                request_id=request_id,
                key_id=active_key.id if active_key else None,
                model=payload.model,
                provider="cache",
                upstream_model="cache",
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                cost_usd=0.0,
                latency_ms=latency_ms,
                ttft_ms=latency_ms if payload.stream else None,
                cache_status=cache_hit.status,
                fallback_used=False,
                status_code=200,
                created_at=time.time(),
            )
        )

        if not payload.stream:
            return JSONResponse(
                content=cache_hit.response.model_dump(exclude_none=True),
                headers=cache_headers,
            )

        include_usage = bool(payload.stream_options and payload.stream_options.include_usage)

        async def cached_sse_generator() -> AsyncIterator[str]:
            async for chunk in replay_response_as_sse(
                cache_hit.response, include_usage=include_usage
            ):
                yield _format_sse(chunk)
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            cached_sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                **cache_headers,
            },
        )

    # 3. Cache MISS -> Route to Upstream via SmartRouter
    try:
        if not payload.stream:
            routed = await smart_router.route_completion(payload, request_id=request_id)
            cost_usd = routed.pricing.calculate_cost_usd(
                routed.response.usage.prompt_tokens,
                routed.response.usage.completion_tokens,
            )
            await cache_mgr.store(payload, routed.response, headers=request.headers)

            if active_key is not None:
                budget_enforcer = request.app.state.budget_enforcer
                rate_limiter = request.app.state.rate_limiter
                await budget_enforcer.record_cost(active_key, cost_usd)
                extra_tokens = max(
                    0, routed.response.usage.total_tokens - estimated_prompt_tokens
                )
                await rate_limiter.record_additional_tokens(active_key.id, extra_tokens)

            total_latency_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
            metrics.record_completion(
                model=payload.model,
                provider=routed.provider_name,
                status_code=200,
                cache_status="MISS",
                stream=False,
                latency_ms=total_latency_ms,
                prompt_tokens=routed.response.usage.prompt_tokens,
                completion_tokens=routed.response.usage.completion_tokens,
                cost_usd=cost_usd,
                fallback_used=routed.fallback_used,
            )
            usage_logger.enqueue(
                UsageLogRow(
                    request_id=request_id,
                    key_id=active_key.id if active_key else None,
                    model=payload.model,
                    provider=routed.provider_name,
                    upstream_model=routed.upstream_model,
                    prompt_tokens=routed.response.usage.prompt_tokens,
                    completion_tokens=routed.response.usage.completion_tokens,
                    total_tokens=routed.response.usage.total_tokens,
                    cost_usd=cost_usd,
                    latency_ms=total_latency_ms,
                    ttft_ms=None,
                    cache_status="MISS",
                    fallback_used=routed.fallback_used,
                    status_code=200,
                    created_at=time.time(),
                )
            )
            return JSONResponse(
                content=routed.response.model_dump(exclude_none=True),
                headers={
                    **rl_headers,
                    "X-Cache": "MISS",
                    "X-Gateway-Provider": routed.provider_name,
                    "X-Gateway-Upstream-Model": routed.upstream_model,
                    "X-Gateway-Attempts": str(routed.attempts),
                    "X-Gateway-Fallback-Used": "true" if routed.fallback_used else "false",
                    "X-Gateway-Cost-USD": f"{cost_usd:.8f}",
                    "X-Request-ID": request_id,
                },
            )

        routed_stream = await smart_router.route_stream(payload, request_id=request_id)
    except ModelNotFoundError as exc:
        return _error_response(
            404,
            str(exc),
            error_type="invalid_request_error",
            code="model_not_found",
            param="model",
        )

    async def sse_event_generator() -> AsyncIterator[str]:
        assembled_parts: list[str] = []
        output_chunks = 0
        final_usage: UsageInfo | None = None
        stream_status = 200

        def _inspect_chunk(chunk: ChatCompletionChunk) -> None:
            nonlocal output_chunks, final_usage
            if chunk.choices and chunk.choices[0].delta.content:
                assembled_parts.append(chunk.choices[0].delta.content)
                output_chunks += 1
            if chunk.usage is not None:
                final_usage = chunk.usage

        try:
            if routed_stream.first_chunk is not None:
                _inspect_chunk(routed_stream.first_chunk)
                yield _format_sse(routed_stream.first_chunk)
            async for chunk in routed_stream.stream_iter:
                _inspect_chunk(chunk)
                yield _format_sse(chunk)
            yield "data: [DONE]\n\n"
        except GatewayProviderError as exc:
            stream_status = exc.status_code
            logger.error(
                "stream_interrupted",
                provider=exc.provider,
                status_code=exc.status_code,
                error=exc.message,
            )
            error_payload = {
                "error": {
                    "message": exc.message,
                    "type": exc.error_type,
                    "code": exc.code,
                }
            }
            yield f"data: {json.dumps(error_payload)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            total_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
            full_text = "".join(assembled_parts)
            if final_usage is not None:
                prompt_toks = final_usage.prompt_tokens
                comp_toks = final_usage.completion_tokens
            else:
                prompt_toks = estimated_prompt_tokens
                comp_toks = max(0, len(full_text.split()))

            cost_usd = routed_stream.pricing.calculate_cost_usd(prompt_toks, comp_toks)
            gen_ms = max(0.0, total_ms - routed_stream.ttft_ms)
            tpot_ms = (gen_ms / output_chunks) if output_chunks > 1 else None

            if stream_status == 200 and full_text:
                assembled_resp = ChatCompletionResponse(
                    id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
                    created=int(time.time()),
                    model=payload.model,
                    choices=[
                        ChatCompletionChoice(
                            index=0,
                            message=ChatMessage(role="assistant", content=full_text),
                            finish_reason="stop",
                        )
                    ],
                    usage=UsageInfo(
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        total_tokens=prompt_toks + comp_toks,
                    ),
                )
                await cache_mgr.store(payload, assembled_resp, headers=request.headers)

            if active_key is not None and stream_status == 200:
                budget_enforcer = request.app.state.budget_enforcer
                rate_limiter = request.app.state.rate_limiter
                await budget_enforcer.record_cost(active_key, cost_usd)
                extra_tokens = max(0, (prompt_toks + comp_toks) - estimated_prompt_tokens)
                await rate_limiter.record_additional_tokens(active_key.id, extra_tokens)

            metrics.record_completion(
                model=payload.model,
                provider=routed_stream.provider_name,
                status_code=stream_status,
                cache_status="MISS",
                stream=True,
                latency_ms=total_ms,
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                cost_usd=cost_usd,
                fallback_used=routed_stream.fallback_used,
                ttft_ms=routed_stream.ttft_ms,
                tpot_ms=tpot_ms,
            )
            usage_logger.enqueue(
                UsageLogRow(
                    request_id=request_id,
                    key_id=active_key.id if active_key else None,
                    model=payload.model,
                    provider=routed_stream.provider_name,
                    upstream_model=routed_stream.upstream_model,
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    total_tokens=prompt_toks + comp_toks,
                    cost_usd=cost_usd,
                    latency_ms=total_ms,
                    ttft_ms=routed_stream.ttft_ms,
                    cache_status="MISS",
                    fallback_used=routed_stream.fallback_used,
                    status_code=stream_status,
                    created_at=time.time(),
                )
            )

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            **rl_headers,
            "X-Cache": "MISS",
            "X-Gateway-Provider": routed_stream.provider_name,
            "X-Gateway-Upstream-Model": routed_stream.upstream_model,
            "X-Gateway-Attempts": str(routed_stream.attempts),
            "X-Gateway-Fallback-Used": "true" if routed_stream.fallback_used else "false",
            "X-Request-ID": request_id,
        },
    )
