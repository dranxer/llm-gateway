"""Pluggable cache storage backends (In-Memory LRU+TTL and Redis)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from typing import Any


class BaseCacheStore(ABC):
    @abstractmethod
    async def get(self, key: str) -> str | None:
        """Retrieve serialized JSON payload or None on miss/expiry."""

    @abstractmethod
    async def set(self, key: str, value: str, *, ttl_seconds: float) -> None:
        """Store serialized JSON payload with TTL."""

    @abstractmethod
    async def clear(self) -> None:
        """Remove all entries."""

    async def aclose(self) -> None:
        return None


class InMemoryLRUCacheStore(BaseCacheStore):
    """Bounded LRU cache with monotonic TTL expiration."""

    def __init__(
        self,
        *,
        max_entries: int = 1024,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_entries = max(1, max_entries)
        self._clock = clock
        self._data: OrderedDict[str, tuple[str, float]] = OrderedDict()

    async def get(self, key: str) -> str | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if self._clock() >= expires_at:
            self._data.pop(key, None)
            return None
        self._data.move_to_end(key)
        return value

    async def set(self, key: str, value: str, *, ttl_seconds: float) -> None:
        if ttl_seconds <= 0:
            return
        expires_at = self._clock() + ttl_seconds
        self._data[key] = (value, expires_at)
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)

    async def clear(self) -> None:
        self._data.clear()

    def size(self) -> int:
        return len(self._data)


class RedisCacheStore(BaseCacheStore):
    """Async Redis cache store using SETEX for automatic TTL expiration."""

    def __init__(self, redis_client: Any, *, key_prefix: str = "llmgw:cache") -> None:
        self._redis = redis_client
        self.key_prefix = key_prefix

    def _k(self, key: str) -> str:
        return f"{self.key_prefix}:{key}"

    async def get(self, key: str) -> str | None:
        val = await self._redis.get(self._k(key))
        if val is None:
            return None
        return val.decode("utf-8") if isinstance(val, bytes) else str(val)

    async def set(self, key: str, value: str, *, ttl_seconds: float) -> None:
        ttl = max(1, int(ttl_seconds))
        await self._redis.setex(self._k(key), ttl, value)

    async def clear(self) -> None:
        cursor = 0
        pattern = f"{self.key_prefix}:*"
        while True:
            cursor, keys = await self._redis.scan(cursor=cursor, match=pattern, count=100)
            if keys:
                await self._redis.delete(*keys)
            if cursor == 0:
                break

    async def aclose(self) -> None:
        await self._redis.aclose()
