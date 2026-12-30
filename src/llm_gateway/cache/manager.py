"""Two-tier cache orchestrator (L1 Exact + L2 Semantic) with SSE stream replay."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass

from llm_gateway.cache.exact import build_exact_cache_key, is_request_cacheable
from llm_gateway.cache.semantic import SemanticCacheIndex
from llm_gateway.cache.store import BaseCacheStore, InMemoryLRUCacheStore
from llm_gateway.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    DeltaMessage,
)


@dataclass(frozen=True, slots=True)
class CacheHit:
    status: str  # "HIT-EXACT" | "HIT-SEMANTIC"
    response: ChatCompletionResponse
    similarity: float


async def replay_response_as_sse(
    response: ChatCompletionResponse,
    *,
    include_usage: bool = False,
) -> AsyncIterator[ChatCompletionChunk]:
    """Replay a cached ChatCompletionResponse as OpenAI SSE chunks."""
    completion_id = f"chatcmpl-cache-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    content = ""
    if response.choices and isinstance(response.choices[0].message.content, str):
        content = response.choices[0].message.content

    yield ChatCompletionChunk(
        id=completion_id,
        created=created,
        model=response.model,
        choices=[
            ChatCompletionChunkChoice(
                index=0,
                delta=DeltaMessage(role="assistant", content=""),
                finish_reason=None,
            )
        ],
    )

    if content:
        words = content.split(" ")
        for idx, word in enumerate(words):
            piece = word if idx == 0 else f" {word}"
            yield ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=response.model,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0,
                        delta=DeltaMessage(content=piece),
                        finish_reason=None,
                    )
                ],
            )

    yield ChatCompletionChunk(
        id=completion_id,
        created=created,
        model=response.model,
        choices=[
            ChatCompletionChunkChoice(
                index=0,
                delta=DeltaMessage(),
                finish_reason="stop",
            )
        ],
        usage=response.usage if include_usage else None,
    )


class TwoTierCacheManager:
    """Checks L1 exact SHA-256 cache, then L2 semantic similarity cache."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        exact_store: BaseCacheStore | None = None,
        semantic_index: SemanticCacheIndex | None = None,
        semantic_enabled: bool = True,
        ttl_seconds: float = 300.0,
        max_temperature: float = 0.0,
    ) -> None:
        self.enabled = enabled
        self.exact_store = exact_store or InMemoryLRUCacheStore()
        self.semantic_index = semantic_index or SemanticCacheIndex()
        self.semantic_enabled = semantic_enabled
        self.ttl_seconds = ttl_seconds
        self.max_temperature = max_temperature

    async def lookup(
        self,
        request: ChatCompletionRequest,
        headers: Mapping[str, str] | None = None,
    ) -> CacheHit | None:
        if not self.enabled:
            return None
        if not is_request_cacheable(request, headers, max_temperature=self.max_temperature):
            return None

        exact_key = build_exact_cache_key(request)
        cached_json = await self.exact_store.get(exact_key)
        if cached_json is not None:
            resp = ChatCompletionResponse.model_validate_json(cached_json)
            resp.model = request.model
            return CacheHit(status="HIT-EXACT", response=resp, similarity=1.0)

        if self.semantic_enabled:
            sem_hit = await self.semantic_index.lookup(request)
            if sem_hit is not None:
                resp, sim = sem_hit
                resp.model = request.model
                return CacheHit(status="HIT-SEMANTIC", response=resp, similarity=sim)

        return None

    async def store(
        self,
        request: ChatCompletionRequest,
        response: ChatCompletionResponse,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        if not self.enabled:
            return
        if not is_request_cacheable(request, headers, max_temperature=self.max_temperature):
            return

        exact_key = build_exact_cache_key(request)
        await self.exact_store.set(
            exact_key,
            response.model_dump_json(),
            ttl_seconds=self.ttl_seconds,
        )
        if self.semantic_enabled:
            await self.semantic_index.store(
                exact_key,
                request,
                response,
                ttl_seconds=self.ttl_seconds,
            )

    async def clear(self) -> None:
        await self.exact_store.clear()
        await self.semantic_index.clear()

    async def aclose(self) -> None:
        await self.exact_store.aclose()
        await self.semantic_index.aclose()
