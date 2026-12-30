"""Deterministic, chaos-injectable mock LLM provider for offline dev and testing."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator

from llm_gateway.providers.base import BaseProvider, GatewayProviderError, ProviderServerError
from llm_gateway.schemas.openai import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    DeltaMessage,
    UsageInfo,
)


def _extract_last_user_text(request: ChatCompletionRequest) -> str:
    for msg in reversed(request.messages):
        if msg.role == "user":
            if isinstance(msg.content, str):
                return msg.content
            if isinstance(msg.content, list):
                parts = [
                    str(part.get("text", ""))
                    for part in msg.content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                return " ".join(p for p in parts if p)
    return "Hello!"


def _approx_tokens(text: str) -> int:
    words = text.split()
    return max(1, int(len(words) * 1.3)) if words else 1


class MockProvider(BaseProvider):
    """In-process provider with configurable latency, streaming cadence, and fault injection."""

    def __init__(
        self,
        name: str = "mock",
        *,
        latency_ms: float = 10.0,
        token_delay_ms: float = 5.0,
        fixed_response: str | None = None,
    ) -> None:
        super().__init__(name)
        self.latency_ms = latency_ms
        self.token_delay_ms = token_delay_ms
        self.fixed_response = fixed_response

        # Chaos controls (also used in Phase 3 fault-injection tests)
        self.fail_next_n: int = 0
        self.fail_error: GatewayProviderError | None = None
        self.fail_mid_stream: bool = False
        self.call_count: int = 0

    def _maybe_raise_chaos(self) -> None:
        if self.fail_next_n > 0:
            self.fail_next_n -= 1
            if self.fail_error is not None:
                raise self.fail_error
            raise ProviderServerError("Injected mock provider failure", provider=self.name)

    def _build_reply(self, request: ChatCompletionRequest, upstream_model: str) -> str:
        if self.fixed_response is not None:
            reply = self.fixed_response
        else:
            prompt = _extract_last_user_text(request)
            reply = f"[{self.name}/{upstream_model}] Echo: {prompt}"

        if request.max_tokens is not None:
            words = reply.split()
            reply = " ".join(words[: max(1, request.max_tokens)])
        return reply

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        request_id: str,
    ) -> ChatCompletionResponse:
        self.call_count += 1
        if self.latency_ms > 0:
            await asyncio.sleep(self.latency_ms / 1000.0)
        self._maybe_raise_chaos()

        reply = self._build_reply(request, upstream_model)
        prompt_text = " ".join(
            m.content for m in request.messages if isinstance(m.content, str)
        )
        prompt_tokens = _approx_tokens(prompt_text)
        completion_tokens = _approx_tokens(reply)

        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=reply),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    async def chat_completion_stream(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        request_id: str,
    ) -> AsyncIterator[ChatCompletionChunk]:
        self.call_count += 1
        if self.latency_ms > 0:
            await asyncio.sleep(self.latency_ms / 1000.0)
        self._maybe_raise_chaos()

        reply = self._build_reply(request, upstream_model)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        # Initial role chunk (matches OpenAI SSE streaming spec)
        yield ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    index=0,
                    delta=DeltaMessage(role="assistant", content=""),
                    finish_reason=None,
                )
            ],
        )

        words = reply.split(" ")
        for idx, word in enumerate(words):
            if self.fail_mid_stream and idx == max(1, len(words) // 2):
                raise ProviderServerError("Injected mid-stream failure", provider=self.name)

            if self.token_delay_ms > 0:
                await asyncio.sleep(self.token_delay_ms / 1000.0)

            piece = word if idx == 0 else f" {word}"
            yield ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=request.model,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0,
                        delta=DeltaMessage(content=piece),
                        finish_reason=None,
                    )
                ],
            )

        # Final stop chunk
        prompt_text = " ".join(
            m.content for m in request.messages if isinstance(m.content, str)
        )
        prompt_tokens = _approx_tokens(prompt_text)
        completion_tokens = _approx_tokens(reply)
        include_usage = bool(
            request.stream_options and request.stream_options.include_usage
        )

        yield ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    index=0,
                    delta=DeltaMessage(),
                    finish_reason="stop",
                )
            ],
            usage=(
                UsageInfo(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                )
                if include_usage
                else None
            ),
        )
