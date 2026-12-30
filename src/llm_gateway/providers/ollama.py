"""Local Ollama adapter translating NDJSON streams to OpenAI SSE chunks."""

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
    ProviderBadRequestError,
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


class OllamaProvider(BaseProvider):
    """Connects to a local or self-hosted Ollama daemon (/api/chat)."""

    def __init__(
        self,
        name: str = "ollama",
        *,
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 120.0,
        max_connections: int = 50,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(name)
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(
                connect=5.0,
                read=timeout_seconds,
                write=10.0,
                pool=5.0,
            ),
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=min(10, max_connections),
            ),
        )

    def _build_payload(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        messages = [
            {
                "role": "system" if m.role == "developer" else m.role,
                "content": _extract_text(m.content),
            }
            for m in request.messages
        ]
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.top_p is not None:
            options["top_p"] = request.top_p
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.stop is not None:
            options["stop"] = (
                [request.stop] if isinstance(request.stop, str) else list(request.stop)
            )

        payload: dict[str, Any] = {
            "model": upstream_model,
            "messages": messages,
            "stream": stream,
        }
        if options:
            payload["options"] = options
        return payload

    def _map_http_error(self, response: httpx.Response, body: bytes) -> GatewayProviderError:
        text = body.decode("utf-8", errors="replace").strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
                text = parsed["error"]
        except json.JSONDecodeError:
            pass

        status = response.status_code
        if status == 400 or status == 404:
            return ProviderBadRequestError(text or "Ollama bad request", provider=self.name)
        if status == 503:
            return ProviderUnavailableError(text or "Ollama unavailable", provider=self.name)
        if status >= 500:
            return ProviderServerError(
                text or "Ollama server error", provider=self.name, status_code=status
            )
        return GatewayProviderError(
            text or "Ollama error", provider=self.name, status_code=status
        )

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        request_id: str,
    ) -> ChatCompletionResponse:
        payload = self._build_payload(request, upstream_model, stream=False)
        try:
            response = await self._client.post(
                "/api/chat",
                headers={"X-Client-Request-Id": request_id},
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Request to '{self.name}' timed out", provider=self.name
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(
                f"Cannot reach Ollama at {self.base_url}: {exc}", provider=self.name
            ) from exc

        if response.status_code >= 400:
            raise self._map_http_error(response, response.content)

        data = response.json()
        msg_obj = data.get("message", {})
        content_text = str(msg_obj.get("content", ""))
        prompt_tokens = int(data.get("prompt_eval_count", 0))
        completion_tokens = int(data.get("eval_count", 0))
        finish_reason = "length" if data.get("done_reason") == "length" else "stop"

        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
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
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        sent_role = False
        include_usage = bool(
            request.stream_options and request.stream_options.include_usage
        )

        try:
            async with self._client.stream(
                "POST",
                "/api/chat",
                headers={"X-Client-Request-Id": request_id},
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    raise self._map_http_error(response, body)

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    frame = json.loads(line)
                    msg_obj = frame.get("message", {})
                    text = str(msg_obj.get("content", ""))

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

                    if frame.get("done") is True:
                        prompt_tokens = int(frame.get("prompt_eval_count", 0))
                        completion_tokens = int(frame.get("eval_count", 0))
                        finish_reason = (
                            "length" if frame.get("done_reason") == "length" else "stop"
                        )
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
                                    prompt_tokens=prompt_tokens,
                                    completion_tokens=completion_tokens,
                                    total_tokens=prompt_tokens + completion_tokens,
                                )
                                if include_usage
                                else None
                            ),
                        )
                        break
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Streaming request to '{self.name}' timed out", provider=self.name
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(
                f"Cannot reach Ollama at {self.base_url}: {exc}", provider=self.name
            ) from exc

    async def health_check(self) -> bool:
        return bool(self.base_url)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
