"""Phase 2 tests: Anthropic, Gemini, Ollama adapters, protocol translation & ModelRegistry."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from llm_gateway.config import GatewayConfig, ModelRouteConfig, ProviderConfig
from llm_gateway.main import create_app
from llm_gateway.providers import (
    AnthropicProvider,
    GatewayProviderError,
    GeminiProvider,
    ModelPricing,
    ModelRegistry,
    OllamaProvider,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderUnavailableError,
)
from llm_gateway.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatMessage,
    StreamOptions,
)


def _sample_request(*, model: str = "test-model", stream: bool = False) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[
            ChatMessage(role="system", content="You are concise."),
            ChatMessage(role="user", content="Say hello"),
            ChatMessage(role="assistant", content="Hi!"),
            ChatMessage(role="user", content="How are you?"),
        ],
        temperature=0.2,
        top_p=0.9,
        max_tokens=128,
        stop="END",
        stream=stream,
        stream_options=StreamOptions(include_usage=True) if stream else None,
    )


# ---------------------------------------------------------------------------
# Anthropic Adapter Tests
# ---------------------------------------------------------------------------


@respx.mock
async def test_anthropic_sync_translation() -> None:
    route = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_01ABC",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-sonnet-20241022",
                "content": [
                    {"type": "text", "text": "Doing "},
                    {"type": "text", "text": "great!"},
                ],
                "stop_reason": "max_tokens",
                "usage": {"input_tokens": 25, "output_tokens": 10},
            },
        )
    )

    provider = AnthropicProvider(api_key="sk-ant-test")
    try:
        req = _sample_request(model="claude-3-5-sonnet")
        res = await provider.chat_completion(
            req, upstream_model="claude-3-5-sonnet-20241022", request_id="req_ant_1"
        )
    finally:
        await provider.aclose()

    assert route.called
    sent_req = route.calls.last.request
    assert sent_req.headers["x-api-key"] == "sk-ant-test"
    assert sent_req.headers["anthropic-version"] == "2023-06-01"

    sent_body = json.loads(sent_req.content)
    assert sent_body["system"] == "You are concise."
    assert sent_body["max_tokens"] == 128
    assert sent_body["stop_sequences"] == ["END"]
    assert [m["role"] for m in sent_body["messages"]] == ["user", "assistant", "user"]

    assert res.id == "msg_01ABC"
    assert res.model == "claude-3-5-sonnet"
    assert res.choices[0].message.content == "Doing great!"
    assert res.choices[0].finish_reason == "length"
    assert res.usage.prompt_tokens == 25
    assert res.usage.completion_tokens == 10
    assert res.usage.total_tokens == 35


@respx.mock
async def test_anthropic_sse_stream_translation() -> None:
    ev_start = json.dumps(
        {"type": "message_start", "message": {"id": "msg_stream_1", "usage": {"input_tokens": 14}}}
    )
    ev_d1 = json.dumps(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hello "},
        }
    )
    ev_d2 = json.dumps(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Claude!"},
        }
    )
    ev_md = json.dumps(
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 6},
        }
    )
    sse_payload = (
        f"event: message_start\ndata: {ev_start}\n\n"
        f"event: content_block_delta\ndata: {ev_d1}\n\n"
        f"event: content_block_delta\ndata: {ev_d2}\n\n"
        f"event: message_delta\ndata: {ev_md}\n\n"
        'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    )
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload.encode("utf-8"),
        )
    )

    provider = AnthropicProvider(api_key="sk-ant-test")
    chunks: list[ChatCompletionChunk] = []
    try:
        req = _sample_request(model="smart", stream=True)
        async for chunk in provider.chat_completion_stream(
            req, upstream_model="claude-3-5-sonnet-20241022", request_id="req_ant_2"
        ):
            chunks.append(chunk)
    finally:
        await provider.aclose()

    assert chunks[0].id == "msg_stream_1"
    assert chunks[0].choices[0].delta.role == "assistant"
    text = "".join(c.choices[0].delta.content or "" for c in chunks)
    assert text == "Hello Claude!"
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert chunks[-1].usage is not None
    assert chunks[-1].usage.prompt_tokens == 14
    assert chunks[-1].usage.completion_tokens == 6
    assert chunks[-1].usage.total_tokens == 20


@respx.mock
@pytest.mark.parametrize(
    ("status", "expected_cls", "retryable"),
    [
        (401, ProviderAuthError, False),
        (400, ProviderBadRequestError, False),
        (429, ProviderRateLimitError, True),
        (529, ProviderUnavailableError, True),
        (500, ProviderServerError, True),
    ],
)
async def test_anthropic_error_mapping(
    status: int,
    expected_cls: type[GatewayProviderError],
    retryable: bool,
) -> None:
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            status,
            json={"type": "error", "error": {"type": "api_error", "message": "ant error"}},
        )
    )
    provider = AnthropicProvider(api_key="sk-ant-test")
    try:
        with pytest.raises(expected_cls) as exc_info:
            await provider.chat_completion(
                _sample_request(), upstream_model="claude-3-5-sonnet-20241022", request_id="r"
            )
        assert exc_info.value.retryable is retryable
    finally:
        await provider.aclose()


# ---------------------------------------------------------------------------
# Gemini Adapter Tests
# ---------------------------------------------------------------------------


@respx.mock
async def test_gemini_sync_translation() -> None:
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    route = respx.post(url).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Hello from Gemini!"}],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 18,
                    "candidatesTokenCount": 7,
                    "totalTokenCount": 25,
                },
            },
        )
    )

    provider = GeminiProvider(api_key="gem-secret-key")
    try:
        req = _sample_request(model="fast")
        res = await provider.chat_completion(
            req, upstream_model="gemini-2.0-flash", request_id="req_gem_1"
        )
    finally:
        await provider.aclose()

    assert route.called
    sent_req = route.calls.last.request
    assert sent_req.headers["x-goog-api-key"] == "gem-secret-key"
    assert "gem-secret-key" not in str(sent_req.url)

    body = json.loads(sent_req.content)
    assert body["systemInstruction"] == {"parts": [{"text": "You are concise."}]}
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["generationConfig"]["maxOutputTokens"] == 128
    assert body["generationConfig"]["topP"] == 0.9
    assert body["generationConfig"]["stopSequences"] == ["END"]

    assert res.model == "fast"
    assert res.choices[0].message.content == "Hello from Gemini!"
    assert res.choices[0].finish_reason == "stop"
    assert res.usage.total_tokens == 25


@respx.mock
async def test_gemini_sse_stream_translation() -> None:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.0-flash:streamGenerateContent?alt=sse"
    )
    frame_1 = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Fast "}]}}],
    }
    frame_2 = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "response!"}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 5,
            "totalTokenCount": 15,
        },
    }
    sse_payload = f"data: {json.dumps(frame_1)}\n\ndata: {json.dumps(frame_2)}\n\n"
    respx.post(url).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload.encode("utf-8"),
        )
    )

    provider = GeminiProvider(api_key="gem-secret-key")
    chunks: list[ChatCompletionChunk] = []
    try:
        req = _sample_request(model="gemini-2.0-flash", stream=True)
        async for chunk in provider.chat_completion_stream(
            req, upstream_model="gemini-2.0-flash", request_id="req_gem_2"
        ):
            chunks.append(chunk)
    finally:
        await provider.aclose()

    assert chunks[0].choices[0].delta.role == "assistant"
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Fast response!"
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert chunks[-1].usage is not None
    assert chunks[-1].usage.total_tokens == 15


# ---------------------------------------------------------------------------
# Ollama Adapter Tests
# ---------------------------------------------------------------------------


@respx.mock
async def test_ollama_sync_and_ndjson_stream_translation() -> None:
    respx.post("http://localhost:11434/api/chat").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "model": "llama3.2",
                    "message": {"role": "assistant", "content": "Local llama reply"},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 12,
                    "eval_count": 4,
                },
            ),
            httpx.Response(
                200,
                content=(
                    b'{"message":{"role":"assistant","content":"Local "},"done":false}\n'
                    b'{"message":{"role":"assistant","content":"stream!"},"done":false}\n'
                    b'{"message":{"role":"assistant","content":""},"done":true,'
                    b'"done_reason":"stop","prompt_eval_count":9,"eval_count":3}\n'
                ),
            ),
        ]
    )

    provider = OllamaProvider(base_url="http://localhost:11434")
    try:
        sync_res = await provider.chat_completion(
            _sample_request(model="local"), upstream_model="llama3.2", request_id="req_oll_1"
        )
        assert sync_res.choices[0].message.content == "Local llama reply"
        assert sync_res.usage.prompt_tokens == 12
        assert sync_res.usage.completion_tokens == 4

        chunks: list[ChatCompletionChunk] = []
        async for chunk in provider.chat_completion_stream(
            _sample_request(model="local", stream=True),
            upstream_model="llama3.2",
            request_id="req_oll_2",
        ):
            chunks.append(chunk)
        assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Local stream!"
        assert chunks[-1].choices[0].finish_reason == "stop"
        assert chunks[-1].usage is not None
        assert chunks[-1].usage.total_tokens == 12
    finally:
        await provider.aclose()


# ---------------------------------------------------------------------------
# ModelRegistry Pricing & End-to-End Multi-Provider Contract Tests
# ---------------------------------------------------------------------------


def test_model_registry_pricing_and_overrides() -> None:
    pricing = ModelPricing(input_per_1m=0.15, output_per_1m=0.60)
    assert pricing.calculate_cost_usd(1_000_000, 1_000_000) == pytest.approx(0.75)

    routes = {
        "gpt-4o-mini": ModelRouteConfig(provider="openai", upstream_model="gpt-4o-mini"),
        "custom-cheap": ModelRouteConfig(
            provider="openai",
            upstream_model="gpt-4o-mini",
            input_cost_per_1m=0.05,
            output_cost_per_1m=0.10,
        ),
        "local": ModelRouteConfig(provider="ollama", upstream_model="llama3.2"),
    }
    registry = ModelRegistry(routes, providers={})
    assert registry.calculate_cost_usd("gpt-4o-mini", 1000, 500) == pytest.approx(0.00045)
    assert registry.calculate_cost_usd("custom-cheap", 1_000_000, 1_000_000) == pytest.approx(0.15)
    assert registry.calculate_cost_usd("local", 50_000, 10_000) == 0.0


@respx.mock
async def test_multi_provider_gateway_end_to_end() -> None:
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_e2e",
                "content": [{"type": "text", "text": "Anthropic OK"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1000, "output_tokens": 500},
            },
        )
    )
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Gemini OK"}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {
                    "promptTokenCount": 1000,
                    "candidatesTokenCount": 500,
                    "totalTokenCount": 1500,
                },
            },
        )
    )
    respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "Ollama OK"},
                "done": True,
                "prompt_eval_count": 100,
                "eval_count": 50,
            },
        )
    )

    cfg = GatewayConfig(
        providers={
            "anthropic": ProviderConfig(type="anthropic", api_key="sk-ant"),
            "gemini": ProviderConfig(type="gemini", api_key="gem-key"),
            "ollama": ProviderConfig(type="ollama", base_url="http://localhost:11434"),
        },
        models={
            "smart": ModelRouteConfig(
                provider="anthropic", upstream_model="claude-3-5-sonnet-20241022"
            ),
            "fast": ModelRouteConfig(provider="gemini", upstream_model="gemini-2.0-flash"),
            "local": ModelRouteConfig(provider="ollama", upstream_model="llama3.2"),
        },
    )
    app = create_app(config=cfg)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac,
    ):
        for alias, expected_provider, expected_text, expected_cost in [
            ("smart", "anthropic", "Anthropic OK", 0.0105),
            ("fast", "gemini", "Gemini OK", 0.0003),
            ("local", "ollama", "Ollama OK", 0.0),
        ]:
            resp = await ac.post(
                "/v1/chat/completions",
                json={
                    "model": alias,
                    "messages": [{"role": "user", "content": "ping"}],
                },
            )
            assert resp.status_code == 200
            assert resp.headers["x-gateway-provider"] == expected_provider
            assert float(resp.headers["x-gateway-cost-usd"]) == pytest.approx(expected_cost)
            data = resp.json()
            assert data["object"] == "chat.completion"
            assert data["model"] == alias
            assert data["choices"][0]["message"]["content"] == expected_text
