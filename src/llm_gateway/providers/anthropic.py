"""Anthropic Messages API adapter with OpenAI request/response & SSE translation."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from llm_gateway.providers.base import (
    BaseProvider,
    GatewayProviderError,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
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

_STOP_REASON_MAP: dict[str, str] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}


def _extract_text(content: str | list[dict[str, Any]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = [
        str(block.get("text", ""))
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    return "\n".join(p for p in parts if p)


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        return float(header_value)
    except ValueError:
        return None


def _extract_error_message(body: bytes) -> str:
    try:
        payload = json.loads(body.decode("utf-8", errors="replace"))
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                msg = err.get("message")
                if isinstance(msg, str):
                    return msg
            top_msg = payload.get("message")
            if isinstance(top_msg, str):
                return top_msg
    except json.JSONDecodeError:
        pass
    text = body.decode("utf-8", errors="replace").strip()
    return text[:300] if text else "Anthropic API returned an error"


class AnthropicProvider(BaseProvider):
    """Translates OpenAI chat completions to Anthropic Messages API (/v1/messages)."""

    def __init__(
        self,
        name: str = "anthropic",
        *,
        api_key: str | None,
        base_url: str = "https://api.anthropic.com",
        api_version: str = "2023-06-01",
        default_max_tokens: int = 1024,
        timeout_seconds: float = 60.0,
        max_connections: int = 100,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(name)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.api_version = api_version
        self.default_max_tokens = default_max_tokens
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(
                connect=10.0,
                read=timeout_seconds,
                write=10.0,
                pool=5.0,
            ),
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=min(20, max_connections),
            ),
        )

    def _headers(self, request_id: str) -> dict[str, str]:
        if not self.api_key:
            raise ProviderAuthError(
                f"API key not configured for provider '{self.name}'",
                provider=self.name,
            )
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self.api_version,
            "content-type": "application/json",
            "X-Client-Request-Id": request_id,
        }

    def _build_payload(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        messages: list[dict[str, Any]] = []

        for msg in request.messages:
            text = _extract_text(msg.content)
            if msg.role in ("system", "developer"):
                if text:
                    system_parts.append(text)
            elif msg.role in ("user", "assistant"):
                messages.append({"role": msg.role, "content": text})
            else:
                # Tool outputs are passed as user messages for plain chat fallback
                messages.append({"role": "user", "content": text})

        payload: dict[str, Any] = {
            "model": upstream_model,
            "max_tokens": request.max_tokens or self.default_max_tokens,
            "messages": messages,
            "stream": stream,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop is not None:
            payload["stop_sequences"] = (
                [request.stop] if isinstance(request.stop, str) else list(request.stop)
            )
        return payload

    def _map_http_error(self, response: httpx.Response, body: bytes) -> GatewayProviderError:
        msg = _extract_error_message(body)
        status = response.status_code

        if status in (401, 403):
            return ProviderAuthError(msg, provider=self.name, status_code=status)
        if status == 400:
            return ProviderBadRequestError(msg, provider=self.name)
        if status == 429:
            retry_after = _parse_retry_after(response.headers.get("retry-after"))
            return ProviderRateLimitError(msg, provider=self.name, retry_after=retry_after)
        if status in (503, 529):
            return ProviderUnavailableError(msg, provider=self.name)
        if status >= 500:
            return ProviderServerError(msg, provider=self.name, status_code=status)
        return GatewayProviderError(msg, provider=self.name, status_code=status)

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        request_id: str,
    ) -> ChatCompletionResponse:
        payload = self._build_payload(request, upstream_model, stream=False)
        try:
            response = await self._client.post(
                "/v1/messages",
                headers=self._headers(request_id),
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Request to '{self.name}' timed out", provider=self.name
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(
                f"Network error calling '{self.name}': {exc}", provider=self.name
            ) from exc

        if response.status_code >= 400:
            raise self._map_http_error(response, response.content)

        data = response.json()
        blocks = data.get("content", [])
        content_text = "".join(
            block.get("text", "")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        )

        usage_raw = data.get("usage", {})
        prompt_tokens = int(usage_raw.get("input_tokens", 0))
        completion_tokens = int(usage_raw.get("output_tokens", 0))
        stop_reason = data.get("stop_reason")
        finish_reason = _STOP_REASON_MAP.get(stop_reason, "stop") if stop_reason else "stop"

        return ChatCompletionResponse(
            id=str(data.get("id") or f"chatcmpl-{uuid.uuid4().hex[:24]}"),
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content_text),
                    finish_reason=finish_reason,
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
        payload = self._build_payload(request, upstream_model, stream=True)
        headers = self._headers(request_id)

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        input_tokens = 0
        output_tokens = 0
        finish_reason = "stop"
        sent_role = False
        include_usage = bool(
            request.stream_options and request.stream_options.include_usage
        )

        try:
            async with self._client.stream(
                "POST",
                "/v1/messages",
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    raise self._map_http_error(response, body)

                current_event: str | None = None
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line:
                        current_event = None
                        continue
                    if line.startswith("event:"):
                        current_event = line[len("event:") :].strip()
                        continue
                    if not line.startswith("data:"):
                        continue

                    data_str = line[len("data:") :].strip()
                    event_data = json.loads(data_str)
                    event_type = current_event or event_data.get("type")

                    if event_type == "message_start":
                        msg_obj = event_data.get("message", {})
                        if isinstance(msg_obj.get("id"), str):
                            completion_id = msg_obj["id"]
                        usage_obj = msg_obj.get("usage", {})
                        input_tokens = int(usage_obj.get("input_tokens", 0))
                        sent_role = True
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
                    elif event_type == "content_block_delta":
                        delta_obj = event_data.get("delta", {})
                        if delta_obj.get("type") == "text_delta":
                            text = str(delta_obj.get("text", ""))
                            if not sent_role:
                                sent_role = True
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
                            if text:
                                yield ChatCompletionChunk(
                                    id=completion_id,
                                    created=created,
                                    model=request.model,
                                    choices=[
                                        ChatCompletionChunkChoice(
                                            index=0,
                                            delta=DeltaMessage(content=text),
                                            finish_reason=None,
                                        )
                                    ],
                                )
                    elif event_type == "message_delta":
                        delta_obj = event_data.get("delta", {})
                        raw_reason = delta_obj.get("stop_reason")
                        if isinstance(raw_reason, str):
                            finish_reason = _STOP_REASON_MAP.get(raw_reason, "stop")
                        usage_obj = event_data.get("usage", {})
                        if "output_tokens" in usage_obj:
                            output_tokens = int(usage_obj["output_tokens"])
                    elif event_type == "message_stop":
                        yield ChatCompletionChunk(
                            id=completion_id,
                            created=created,
                            model=request.model,
                            choices=[
                                ChatCompletionChunkChoice(
                                    index=0,
                                    delta=DeltaMessage(),
                                    finish_reason=finish_reason,
                                )
                            ],
                            usage=(
                                UsageInfo(
                                    prompt_tokens=input_tokens,
                                    completion_tokens=output_tokens,
                                    total_tokens=input_tokens + output_tokens,
                                )
                                if include_usage
                                else None
                            ),
                        )
                        break
                    elif event_type == "error":
                        err_obj = event_data.get("error", {})
                        err_msg = str(err_obj.get("message", "Anthropic stream error"))
                        if err_obj.get("type") == "overloaded_error":
                            raise ProviderUnavailableError(err_msg, provider=self.name)
                        raise ProviderServerError(err_msg, provider=self.name)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Streaming request to '{self.name}' timed out", provider=self.name
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(
                f"Network error streaming from '{self.name}': {exc}", provider=self.name
            ) from exc

    async def health_check(self) -> bool:
        return bool(self.api_key)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
