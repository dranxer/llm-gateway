"""OpenAI-compatible Chat Completions, Models, and Health endpoints."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from llm_gateway.config import GatewayConfig
from llm_gateway.observability.logging import get_logger
from llm_gateway.providers.base import BaseProvider, GatewayProviderError
from llm_gateway.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ErrorDetail,
    ErrorResponse,
    ModelCard,
    ModelListResponse,
)

logger = get_logger(__name__)
router = APIRouter()


def _resolve_route(
    request: Request, model_name: str
) -> tuple[BaseProvider, str] | JSONResponse:
    config: GatewayConfig = request.app.state.config
    providers: dict[str, BaseProvider] = request.app.state.providers

    route = config.models.get(model_name)
    if route is None:
        err = ErrorResponse(
            error=ErrorDetail(
                message=f"The model '{model_name}' does not exist in gateway config.",
                type="invalid_request_error",
                param="model",
                code="model_not_found",
            )
        )
        return JSONResponse(status_code=404, content=err.model_dump())

    provider = providers.get(route.provider)
    if provider is None:
        err = ErrorResponse(
            error=ErrorDetail(
                message=f"Provider '{route.provider}' is disabled or unavailable.",
                type="service_unavailable",
                code="provider_unavailable",
            )
        )
        return JSONResponse(status_code=503, content=err.model_dump())

    return provider, route.upstream_model


def _format_sse(chunk: ChatCompletionChunk) -> str:
    return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"


@router.get("/healthz")
async def healthz(request: Request) -> dict[str, Any]:
    providers: dict[str, BaseProvider] = request.app.state.providers
    provider_status: dict[str, bool] = {}
    for name, provider in providers.items():
        provider_status[name] = await provider.health_check()

    return {
        "status": "ok",
        "providers": provider_status,
        "models_configured": len(request.app.state.config.models),
    }


@router.get("/v1/models", response_model=ModelListResponse)
async def list_models(request: Request) -> ModelListResponse:
    config: GatewayConfig = request.app.state.config
    cards = [
        ModelCard(id=model_id, owned_by=route.provider)
        for model_id, route in config.models.items()
    ]
    return ModelListResponse(data=cards)


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    response: Response,
) -> Response:
    resolved = _resolve_route(request, payload.model)
    if isinstance(resolved, JSONResponse):
        return resolved

    provider, upstream_model = resolved
    request_id: str = getattr(request.state, "request_id", "req_unknown")

    if not payload.stream:
        completion = await provider.chat_completion(
            payload, upstream_model=upstream_model, request_id=request_id
        )
        return JSONResponse(
            content=completion.model_dump(exclude_none=True),
            headers={
                "X-Gateway-Provider": provider.name,
                "X-Gateway-Upstream-Model": upstream_model,
                "X-Request-ID": request_id,
            },
        )

    # Pull the first chunk BEFORE starting HTTP 200 StreamingResponse so
    # connection/auth/429 errors still return proper HTTP error status codes.
    stream_iter = provider.chat_completion_stream(
        payload, upstream_model=upstream_model, request_id=request_id
    ).__aiter__()

    first_chunk: ChatCompletionChunk | None = None
    try:
        first_chunk = await stream_iter.__anext__()
    except StopAsyncIteration:
        first_chunk = None

    async def sse_event_generator() -> AsyncIterator[str]:
        try:
            if first_chunk is not None:
                yield _format_sse(first_chunk)
            async for chunk in stream_iter:
                yield _format_sse(chunk)
            yield "data: [DONE]\n\n"
        except GatewayProviderError as exc:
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

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Gateway-Provider": provider.name,
            "X-Gateway-Upstream-Model": upstream_model,
            "X-Request-ID": request_id,
        },
    )
