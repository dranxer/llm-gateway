"""L2 semantic cache using pluggable embeddings and cosine similarity search."""

from __future__ import annotations

import hashlib
import math
import re
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from llm_gateway.schemas.openai import ChatCompletionRequest, ChatCompletionResponse

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class BaseEmbedder(ABC):
    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """Return an embedding vector for `text`."""

    async def aclose(self) -> None:
        return None


class HashingNgramEmbedder(BaseEmbedder):
    """Zero-dependency, deterministic local feature-hashing embedder (words + char n-grams).

    Fast (<0.2ms) and requires no model downloads; captures lexical overlap and minor
    paraphrases/typos reliably for local development and CI.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = max(32, dim)

    def _add_feature(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % self.dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    async def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        normalized = " ".join(_TOKEN_RE.findall(text.lower()))
        if not normalized:
            return vec

        words = normalized.split()
        for w in words:
            self._add_feature(vec, f"w:{w}", 2.0)
            if len(w) >= 4:
                # Root prefix helps match morphological variants (e.g., microservice/microservices)
                self._add_feature(vec, f"p:{w[:5]}", 1.2)

        for i in range(len(words) - 1):
            self._add_feature(vec, f"bg:{words[i]}_{words[i + 1]}", 1.5)

        padded = f" {normalized} "
        for i in range(len(padded) - 2):
            self._add_feature(vec, f"c3:{padded[i : i + 3]}", 0.5)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


class OpenAIEmbedder(BaseEmbedder):
    """Production embedder calling OpenAI /v1/embeddings."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 15.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_seconds,
        )

    async def embed(self, text: str) -> list[float]:
        resp = await self._client.post(
            "/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": text},
        )
        resp.raise_for_status()
        data = resp.json()
        raw_vec = data["data"][0]["embedding"]
        return [float(x) for x in raw_vec]

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


@dataclass(slots=True)
class _SemanticEntry:
    namespace: str
    embedding: list[float]
    response_json: str
    expires_at: float


def extract_prompt_for_embedding(request: ChatCompletionRequest) -> tuple[str, str]:
    """Return (namespace, prompt_text). Namespace isolates model & system prompt."""
    system_parts: list[str] = []
    conv_parts: list[str] = []
    for msg in request.messages:
        text = msg.content if isinstance(msg.content, str) else ""
        if msg.role in ("system", "developer"):
            system_parts.append(text)
        else:
            conv_parts.append(f"{msg.role}: {text}")

    sys_hash = hashlib.sha256("\n".join(system_parts).encode("utf-8")).hexdigest()[:12]
    namespace = f"{request.model}:{sys_hash}"
    return namespace, "\n".join(conv_parts)


class SemanticCacheIndex:
    """Bounded LRU+TTL vector index for L2 semantic similarity lookup."""

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        *,
        similarity_threshold: float = 0.88,
        max_entries: int = 512,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.embedder = embedder or HashingNgramEmbedder()
        self.similarity_threshold = similarity_threshold
        self.max_entries = max(1, max_entries)
        self._clock = clock
        self._entries: OrderedDict[str, _SemanticEntry] = OrderedDict()

    async def lookup(
        self, request: ChatCompletionRequest
    ) -> tuple[ChatCompletionResponse, float] | None:
        namespace, text = extract_prompt_for_embedding(request)
        if not text.strip():
            return None

        query_vec = await self.embedder.embed(text)
        now = self._clock()

        best_key: str | None = None
        best_score = -1.0
        expired_keys: list[str] = []

        for key, entry in self._entries.items():
            if now >= entry.expires_at:
                expired_keys.append(key)
                continue
            if entry.namespace != namespace:
                continue
            score = cosine_similarity(query_vec, entry.embedding)
            if score > best_score:
                best_score = score
                best_key = key

        for k in expired_keys:
            self._entries.pop(k, None)

        if best_key is not None and best_score >= self.similarity_threshold:
            self._entries.move_to_end(best_key)
            resp = ChatCompletionResponse.model_validate_json(self._entries[best_key].response_json)
            return resp, round(best_score, 4)

        return None

    async def store(
        self,
        key: str,
        request: ChatCompletionRequest,
        response: ChatCompletionResponse,
        *,
        ttl_seconds: float,
    ) -> None:
        if ttl_seconds <= 0:
            return
        namespace, text = extract_prompt_for_embedding(request)
        if not text.strip():
            return
        vec = await self.embedder.embed(text)
        self._entries[key] = _SemanticEntry(
            namespace=namespace,
            embedding=vec,
            response_json=response.model_dump_json(),
            expires_at=self._clock() + ttl_seconds,
        )
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    async def clear(self) -> None:
        self._entries.clear()

    async def aclose(self) -> None:
        await self.embedder.aclose()
