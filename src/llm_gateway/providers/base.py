"""BaseProvider contract and normalized upstream error hierarchy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from llm_gateway.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)


class GatewayProviderError(Exception):
    """Base normalized error raised by any provider adapter."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int = 502,
        error_type: str = "provider_error",
        code: str | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.retryable = retryable
        self.retry_after = retry_after


class ProviderRateLimitError(GatewayProviderError):
    def __init__(
        self,
        message: str,
        *,
        provider: str,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=429,
            error_type="rate_limit_error",
            code="rate_limit_exceeded",
            retryable=True,
            retry_after=retry_after,
        )


class ProviderTimeoutError(GatewayProviderError):
    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=504,
            error_type="timeout_error",
            code="upstream_timeout",
            retryable=True,
        )


class ProviderServerError(GatewayProviderError):
    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int = 502,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=status_code,
            error_type="server_error",
            code="upstream_server_error",
            retryable=True,
        )


class ProviderUnavailableError(GatewayProviderError):
    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=503,
            error_type="service_unavailable",
            code="provider_unavailable",
            retryable=True,
        )


class ProviderAuthError(GatewayProviderError):
    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int = 401,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=status_code,
            error_type="authentication_error",
            code="invalid_api_key",
            retryable=False,
        )


class ProviderBadRequestError(GatewayProviderError):
    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=400,
            error_type="invalid_request_error",
            code="bad_request",
            retryable=False,
        )


class BaseProvider(ABC):
    """Unified async interface implemented by every LLM provider adapter."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        request_id: str,
    ) -> ChatCompletionResponse:
        """Execute a non-streaming chat completion."""

    @abstractmethod
    def chat_completion_stream(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        request_id: str,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Execute a streaming chat completion yielding OpenAI-compatible chunks."""

    async def health_check(self) -> bool:
        """Return True if the provider is configured and ready to serve requests."""
        return True

    async def aclose(self) -> None:
        """Release underlying HTTP pools or resources."""
        return None
