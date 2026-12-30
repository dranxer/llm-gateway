"""Phase 1 tests: core OpenAI-compatible proxy, SSE streaming, errors, and OpenAI adapter."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from llm_gateway.config import GatewayConfig, ModelRouteConfig, ProviderConfig
from llm_gateway.main import create_app
from llm_gateway.providers import (
    GatewayProviderError,
    MockProvider,
    OpenAIProvider,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
)
from llm_gateway.schemas.openai import ChatCompletionChunk, ChatCompletionRequest, ChatMessage


async def test_healthz(client: httpx.AsyncClient) -> None:
    resp = await client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["providers"]["mock"] is True
    assert body["models_configured"] == 2
    assert resp.headers["x-request-id"].startswith("req_")


async def test_list_models(client: httpx.AsyncClient) -> None:
    resp = await client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    model_ids = {m["id"] for m in data["data"]}
    assert model_ids == {"mock-gpt", "gpt-4o-mini"}


async def test_request_id_propagation(client: httpx.AsyncClient) -> None:
    resp = await client.get("/healthz", headers={"X-Request-ID": "trace-abc-123"})
    assert resp.status_code == 200
    assert resp.headers["x-request-id"] == "trace-abc-123"


async def test_unknown_model_returns_openai_404(client: httpx.AsyncClient) -> None:
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "does-not-exist",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert resp.status_code == 404
    err = resp.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert err["code"] == "model_not_found"
    assert err["param"] == "model"


async def test_chat_completion_non_streaming(client: httpx.AsyncClient) -> None:
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-gpt",
            "messages": [{"role": "user", "content": "Explain circuit breakers"}],
        },
    )
    assert resp.status_code == 200
    assert resp.headers["x-gateway-provider"] == "mock"
    assert resp.headers["x-gateway-upstream-model"] == "mock-gpt-1"

    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "mock-gpt"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert "Explain circuit breakers" in body["choices"][0]["message"]["content"]
    assert body["usage"]["total_tokens"] == (
        body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    )


async def test_chat_completion_sse_streaming(client: httpx.AsyncClient) -> None:
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-gpt",
            "messages": [{"role": "user", "content": "Hello streaming world"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["x-gateway-provider"] == "mock"

    lines = [line for line in resp.text.splitlines() if line.startswith("data:")]
    assert lines[-1] == "data: [DONE]"

    chunks = [
        ChatCompletionChunk.model_validate_json(line[len("data:") :].strip())
        for line in lines[:-1]
    ]
    assert len(chunks) >= 3
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert chunks[-1].usage is not None
    assert chunks[-1].usage.total_tokens > 0

    full_text = "".join(c.choices[0].delta.content or "" for c in chunks)
    assert "Hello streaming world" in full_text


async def test_pre_stream_error_returns_proper_http_status(
    client: httpx.AsyncClient,
    mock_provider: MockProvider,
) -> None:
    mock_provider.fail_next_n = 1
    mock_provider.fail_error = ProviderRateLimitError(
        "Rate limit hit", provider="mock", retry_after=2.5
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-gpt",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "2.5"
    assert resp.json()["error"]["code"] == "rate_limit_exceeded"


async def test_mid_stream_error_emits_sse_error_and_done(
    client: httpx.AsyncClient,
    mock_provider: MockProvider,
) -> None:
    mock_provider.fail_mid_stream = True
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-gpt",
            "messages": [{"role": "user", "content": "one two three four five"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200
    data_lines = [
        line[len("data:") :].strip()
        for line in resp.text.splitlines()
        if line.startswith("data:")
    ]
    assert data_lines[-1] == "[DONE]"
    error_frame = json.loads(data_lines[-2])
    assert "error" in error_frame
    assert error_frame["error"]["code"] == "upstream_server_error"


@respx.mock
async def test_openai_provider_sync_and_stream() -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-oai-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi from OpenAI"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 4,
                    "total_tokens": 9,
                },
            },
        )
    )

    provider = OpenAIProvider(api_key="sk-live-test")
    try:
        req = ChatCompletionRequest(
            model="fast-alias",
            messages=[ChatMessage(role="user", content="hello")],
        )
        res = await provider.chat_completion(req, upstream_model="gpt-4o-mini", request_id="req_1")
        assert res.model == "fast-alias"
        assert res.choices[0].message.content == "Hi from OpenAI"
        assert res.usage.total_tokens == 9
    finally:
        await provider.aclose()


@respx.mock
async def test_openai_provider_streaming_via_app() -> None:
    c_role = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": None,
            }
        ],
    }
    c_hello = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}],
    }
    c_world = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {"content": "world!"}, "finish_reason": None}],
    }
    c_stop = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    sse_body = (
        f"data: {json.dumps(c_role)}\n\n"
        f"data: {json.dumps(c_hello)}\n\n"
        f"data: {json.dumps(c_world)}\n\n"
        f"data: {json.dumps(c_stop)}\n\n"
        "data: [DONE]\n\n"
    )
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )
    )

    cfg = GatewayConfig(
        providers={
            "openai": ProviderConfig(
                type="openai",
                enabled=True,
                base_url="https://api.openai.com/v1",
                api_key="sk-test",
            )
        },
        models={"gpt-4o-mini": ModelRouteConfig(provider="openai", upstream_model="gpt-4o-mini")},
    )
    app = create_app(config=cfg)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            resp = await ac.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert resp.status_code == 200
            data_lines = [
                line[len("data:") :].strip()
                for line in resp.text.splitlines()
                if line.startswith("data:")
            ]
            assert data_lines[-1] == "[DONE]"
            chunks = [ChatCompletionChunk.model_validate_json(d) for d in data_lines[:-1]]
            assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Hello world!"


@respx.mock
@pytest.mark.parametrize(
    ("status", "headers", "expected_cls", "expected_retryable"),
    [
        (401, {}, ProviderAuthError, False),
        (400, {}, ProviderBadRequestError, False),
        (429, {"Retry-After": "4"}, ProviderRateLimitError, True),
        (502, {}, ProviderServerError, True),
    ],
)
async def test_openai_error_mapping(
    status: int,
    headers: dict[str, str],
    expected_cls: type[GatewayProviderError],
    expected_retryable: bool,
) -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            status,
            headers=headers,
            json={"error": {"message": "upstream boom"}},
        )
    )
    provider = OpenAIProvider(api_key="sk-test")
    req = ChatCompletionRequest(
        model="gpt-4o-mini",
        messages=[ChatMessage(role="user", content="hi")],
    )
    try:
        with pytest.raises(expected_cls) as exc_info:
            await provider.chat_completion(req, upstream_model="gpt-4o-mini", request_id="req_err")
        assert exc_info.value.retryable is expected_retryable
        if status == 429:
            assert exc_info.value.retry_after == 4.0
    finally:
        await provider.aclose()


@respx.mock
async def test_openai_timeout_mapping() -> None:
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=httpx.ReadTimeout("timed out")
    )
    provider = OpenAIProvider(api_key="sk-test")
    req = ChatCompletionRequest(
        model="gpt-4o-mini",
        messages=[ChatMessage(role="user", content="hi")],
    )
    try:
        with pytest.raises(ProviderTimeoutError) as exc_info:
            await provider.chat_completion(req, upstream_model="gpt-4o-mini", request_id="req_to")
        assert exc_info.value.retryable is True
    finally:
        await provider.aclose()
