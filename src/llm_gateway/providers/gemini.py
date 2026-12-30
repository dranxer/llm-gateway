"""Google Gemini API adapter with OpenAI request/response & SSE translation."""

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

_FINISH_REASON_MAP: dict[str, str] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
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


def _extract_error_message(body: bytes) -> str:
    try:
        payload = json.loads(body.decode("utf-8", errors="replace"))
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                msg = err.get("message")
                if isinstance(msg, str):
                    return msg
    except json.JSONDecodeError:
        pass
    text = body.decode("utf-8", errors="replace").strip()
    return text[:300] if text else "Gemini API returned an error"


class GeminiProvider(BaseProvider):
    """Translates OpenAI chat completions to Gemini generateContent / streamGenerateContent."""

    def __init__(
        self,
        name: str = "gemini",
        *,
        api_key: str | None,
        base_url: str = "https://generativelanguage.googleapis.com",
        timeout_seconds: float = 60.0,
        max_connections: int = 100,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(name)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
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
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
            "X-Client-Request-Id": request_id,
        }

    def _build_payload(self, request: ChatCompletionRequest) -> dict[str, Any]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in request.messages:
            text = _extract_text(msg.content)
            if msg.role in ("system", "developer"):
                if text:
                    system_parts.append(text)
            elif msg.role == "assistant":
                contents.append({"role": "model", "parts": [{"text": text}]})
            else:
                contents.append({"role": "user", "parts": [{"text": text}]})

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        gen_config: dict[str, Any] = {}
        if request.temperature is not None:
            gen_config["temperature"] = request.temperature
        if request.top_p is not None:
            gen_config["topP"] = request.top_p
        if request.max_tokens is not None:
            gen_config["maxOutputTokens"] = request.max_tokens
        if request.stop is not None:
            gen_config["stopSequences"] = (
                [request.stop] if isinstance(request.stop, str) else list(request.stop)
            )
        if gen_config:
            payload["generationConfig"] = gen_config

        return payload

    def _map_http_error(self, response: httpx.Response, body: bytes) -> GatewayProviderError:
        msg = _extract_error_message(body)
        status = response.status_code

        if status in (401, 403):
            return ProviderAuthError(msg, provider=self.name, status_code=status)
        if status == 400:
            return ProviderBadRequestError(msg, provider=self.name)
        if status == 429:
            retry_after_raw = response.headers.get("retry-after")
            retry_after: float | None = None
            if retry_after_raw:
                try:
                    retry_after = float(retry_after_raw)
                except ValueError:
                    retry_after = None
            return ProviderRateLimitError(msg, provider=self.name, retry_after=retry_after)
        if status == 503:
            return ProviderUnavailableError(msg, provider=self.name)
        if status >= 500:
            return ProviderServerError(msg, provider=self.name, status_code=status)
        return GatewayProviderError(msg, provider=self.name, status_code=status)

    @staticmethod
    def _extract_candidate_text(candidate: dict[str, Any]) -> str:
        content = candidate.get("content", {})
        parts = content.get("parts", [])
        return "".join(
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, dict) and "text" in part
        )

    @staticmethod
    def _parse_usage(data: dict[str, Any]) -> UsageInfo:
        meta = data.get("usageMetadata", {})
        prompt = int(meta.get("promptTokenCount", 0))
        completion = int(meta.get("candidatesTokenCount", 0))
        total = int(meta.get("totalTokenCount", prompt + completion))
        return UsageInfo(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
        )

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        request_id: str,
    ) -> ChatCompletionResponse:
        payload = self._build_payload(request)
        path = f"/v1beta/models/{upstream_model}:generateContent"
        try:
            response = await self._client.post(
                path,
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
        candidates = data.get("candidates", [])
        first = candidates[0] if candidates else {}
        text = self._extract_candidate_text(first)
        raw_reason = first.get("finishReason")
        finish_reason = _FINISH_REASON_MAP.get(raw_reason, "stop") if raw_reason else "stop"

        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=text),
                    finish_reason=finish_reason,
                )
            ],
            usage=self._parse_usage(data),
        )

    async def chat_completion_stream(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        request_id: str,
    ) -> AsyncIterator[ChatCompletionChunk]:
        payload = self._build_payload(request)
        path = f"/v1beta/models/{upstream_model}:streamGenerateContent"
        headers = self._headers(request_id)

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        sent_role = False
        final_reason = "stop"
        latest_usage: UsageInfo | None = None
        include_usage = bool(
            request.stream_options and request.stream_options.include_usage
        )

        try:
            async with self._client.stream(
                "POST",
                path,
                params={"alt": "sse"},
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    raise self._map_http_error(response, body)

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue

                    data_str = line[len("data:") :].strip()
                    if not data_str or data_str == "[DONE]":
                        continue

                    frame = json.loads(data_str)
                    if "usageMetadata" in frame:
                        latest_usage = self._parse_usage(frame)

                    candidates = frame.get("candidates", [])
                    if not candidates:
                        continue
                    first = candidates[0]
                    raw_reason = first.get("finishReason")
                    if isinstance(raw_reason, str):
                        final_reason = _FINISH_REASON_MAP.get(raw_reason, "stop")

                    text = self._extract_candidate_text(first)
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

            yield ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=request.model,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0,
                        delta=DeltaMessage(),
                        finish_reason=final_reason,
                    )
                ],
                usage=latest_usage if include_usage else None,
            )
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
