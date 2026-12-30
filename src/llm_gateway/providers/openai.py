"""Async OpenAI provider adapter with HTTP connection pooling and SSE streaming."""

from __future__ import annotations

import json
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
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)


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
                err_msg = err.get("message")
                if isinstance(err_msg, str):
                    return err_msg
            top_msg = payload.get("message")
            if isinstance(top_msg, str):
                return top_msg
    except json.JSONDecodeError:
        pass
    text = body.decode("utf-8", errors="replace").strip()
    return text[:300] if text else "Upstream provider returned an error"


class OpenAIProvider(BaseProvider):
    """Calls OpenAI (or any OpenAI-compatible endpoint) using a pooled async httpx client."""

    def __init__(
        self,
        name: str = "openai",
        *,
        api_key: str | None,
        base_url: str = "https://api.openai.com/v1",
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
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Client-Request-Id": request_id,
        }

    def _build_payload(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        payload = request.model_dump(exclude_none=True)
        payload["model"] = upstream_model
        payload["stream"] = stream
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
        if status == 503:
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
                "/chat/completions",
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
        parsed = ChatCompletionResponse.model_validate(data)
        parsed.model = request.model
        return parsed

    async def chat_completion_stream(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        request_id: str,
    ) -> AsyncIterator[ChatCompletionChunk]:
        payload = self._build_payload(request, upstream_model, stream=True)
        headers = self._headers(request_id)

        try:
            async with self._client.stream(
                "POST",
                "/chat/completions",
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    raise self._map_http_error(response, body)

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue

                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break

                    chunk_dict = json.loads(data_str)
                    chunk = ChatCompletionChunk.model_validate(chunk_dict)
                    chunk.model = request.model
                    yield chunk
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
