"""Two-tier response caching (L1 Exact SHA-256 + L2 Semantic Cosine Similarity)."""

from llm_gateway.cache.exact import build_exact_cache_key, is_request_cacheable
from llm_gateway.cache.manager import CacheHit, TwoTierCacheManager, replay_response_as_sse
from llm_gateway.cache.semantic import (
    BaseEmbedder,
    HashingNgramEmbedder,
    OpenAIEmbedder,
    SemanticCacheIndex,
    cosine_similarity,
)
from llm_gateway.cache.store import BaseCacheStore, InMemoryLRUCacheStore, RedisCacheStore

__all__ = [
    "BaseCacheStore",
    "BaseEmbedder",
    "CacheHit",
    "HashingNgramEmbedder",
    "InMemoryLRUCacheStore",
    "OpenAIEmbedder",
    "RedisCacheStore",
    "SemanticCacheIndex",
    "TwoTierCacheManager",
    "build_exact_cache_key",
    "cosine_similarity",
    "is_request_cacheable",
    "replay_response_as_sse",
]
