"""Sliding-window RPM & TPM rate limiters (In-Memory and atomic Redis Lua)."""

from __future__ import annotations

import math
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from llm_gateway.schemas.openai import ChatCompletionRequest


def estimate_prompt_tokens(request: ChatCompletionRequest) -> int:
    """Fast heuristic prompt token count (~4 chars/token) for pre-request TPM checks."""
    total_chars = 0
    for msg in request.messages:
        if isinstance(msg.content, str):
            total_chars += len(msg.content)
        elif isinstance(msg.content, list):
            for part in msg.content:
                if isinstance(part, dict):
                    total_chars += len(str(part.get("text", "")))
    return max(1, math.ceil(total_chars / 4.0) + len(request.messages) * 4)


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    allowed: bool
    reason: str | None
    limit_rpm: int
    remaining_rpm: int
    limit_tpm: int
    remaining_tpm: int
    retry_after_seconds: float = 0.0

    def to_headers(self) -> dict[str, str]:
        headers = {
            "X-RateLimit-Limit-Requests": str(self.limit_rpm),
            "X-RateLimit-Remaining-Requests": str(max(0, self.remaining_rpm)),
            "X-RateLimit-Limit-Tokens": str(self.limit_tpm),
            "X-RateLimit-Remaining-Tokens": str(max(0, self.remaining_tpm)),
        }
        if not self.allowed and self.retry_after_seconds > 0:
            headers["Retry-After"] = str(max(1, math.ceil(self.retry_after_seconds)))
        return headers


class BaseRateLimiter(ABC):
    """Interface for RPM + TPM sliding-window rate limiters."""

    @abstractmethod
    async def check_and_consume(
        self,
        key_id: str,
        *,
        rpm_limit: int,
        tpm_limit: int,
        estimated_tokens: int,
    ) -> RateLimitResult:
        """Atomically check RPM & TPM limits and reserve quota if allowed."""

    @abstractmethod
    async def record_additional_tokens(self, key_id: str, extra_tokens: int) -> None:
        """Reconcile actual completion tokens after the LLM responds."""

    async def aclose(self) -> None:
        return None


class InMemoryRateLimiter(BaseRateLimiter):
    """Zero-infra sliding-window RPM & TPM limiter with injectable clock."""

    def __init__(
        self,
        *,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.window_seconds = window_seconds
        self._clock = clock
        self._req_windows: dict[str, deque[float]] = {}
        self._tok_windows: dict[str, deque[tuple[float, int]]] = {}

    def _prune(self, key_id: str, now: float) -> tuple[deque[float], deque[tuple[float, int]]]:
        cutoff = now - self.window_seconds
        reqs = self._req_windows.setdefault(key_id, deque())
        while reqs and reqs[0] <= cutoff:
            reqs.popleft()

        toks = self._tok_windows.setdefault(key_id, deque())
        while toks and toks[0][0] <= cutoff:
            toks.popleft()

        return reqs, toks

    async def check_and_consume(
        self,
        key_id: str,
        *,
        rpm_limit: int,
        tpm_limit: int,
        estimated_tokens: int,
    ) -> RateLimitResult:
        now = self._clock()
        reqs, toks = self._prune(key_id, now)

        used_rpm = len(reqs)
        used_tpm = sum(amount for _, amount in toks)

        if used_rpm + 1 > rpm_limit:
            retry_after = (reqs[0] + self.window_seconds - now) if reqs else self.window_seconds
            return RateLimitResult(
                allowed=False,
                reason="rpm_limit_exceeded",
                limit_rpm=rpm_limit,
                remaining_rpm=0,
                limit_tpm=tpm_limit,
                remaining_tpm=max(0, tpm_limit - used_tpm),
                retry_after_seconds=max(0.0, retry_after),
            )

        if used_tpm + estimated_tokens > tpm_limit:
            retry_after = (toks[0][0] + self.window_seconds - now) if toks else self.window_seconds
            return RateLimitResult(
                allowed=False,
                reason="tpm_limit_exceeded",
                limit_rpm=rpm_limit,
                remaining_rpm=max(0, rpm_limit - used_rpm),
                limit_tpm=tpm_limit,
                remaining_tpm=max(0, tpm_limit - used_tpm),
                retry_after_seconds=max(0.0, retry_after),
            )

        reqs.append(now)
        toks.append((now, max(1, estimated_tokens)))

        return RateLimitResult(
            allowed=True,
            reason=None,
            limit_rpm=rpm_limit,
            remaining_rpm=max(0, rpm_limit - len(reqs)),
            limit_tpm=tpm_limit,
            remaining_tpm=max(0, tpm_limit - (used_tpm + estimated_tokens)),
        )

    async def record_additional_tokens(self, key_id: str, extra_tokens: int) -> None:
        if extra_tokens <= 0:
            return
        now = self._clock()
        _, toks = self._prune(key_id, now)
        toks.append((now, extra_tokens))


# Atomic sliding-window check + consume in Redis (prevents multi-replica race conditions)
_REDIS_SLIDING_WINDOW_LUA = """
local rpm_key = KEYS[1]
local tpm_key = KEYS[2]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local rpm_limit = tonumber(ARGV[3])
local tpm_limit = tonumber(ARGV[4])
local est_tokens = tonumber(ARGV[5])
local member_id = ARGV[6]

local cutoff = now_ms - window_ms
redis.call('ZREMRANGEBYSCORE', rpm_key, 0, cutoff)
redis.call('ZREMRANGEBYSCORE', tpm_key, 0, cutoff)

local used_rpm = redis.call('ZCARD', rpm_key)
local tok_entries = redis.call('ZRANGE', tpm_key, 0, -1)
local used_tpm = 0
for _, entry in ipairs(tok_entries) do
    local sep = string.find(entry, ':')
    if sep then
        used_tpm = used_tpm + tonumber(string.sub(entry, sep + 1))
    end
end

if used_rpm + 1 > rpm_limit then
    return {0, 'rpm_limit_exceeded', used_rpm, used_tpm}
end
if used_tpm + est_tokens > tpm_limit then
    return {0, 'tpm_limit_exceeded', used_rpm, used_tpm}
end

redis.call('ZADD', rpm_key, now_ms, member_id)
redis.call('ZADD', tpm_key, now_ms, member_id .. ':' .. tostring(est_tokens))
local ttl_sec = math.ceil(window_ms / 1000) + 5
redis.call('EXPIRE', rpm_key, ttl_sec)
redis.call('EXPIRE', tpm_key, ttl_sec)

return {1, 'ok', used_rpm + 1, used_tpm + est_tokens}
"""


class RedisRateLimiter(BaseRateLimiter):
    """Distributed atomic sliding-window RPM/TPM limiter backed by Redis Lua."""

    def __init__(
        self,
        redis_client: Any,
        *,
        window_seconds: float = 60.0,
        key_prefix: str = "llmgw:rl",
    ) -> None:
        self._redis = redis_client
        self.window_seconds = window_seconds
        self.key_prefix = key_prefix
        self._script = self._redis.register_script(_REDIS_SLIDING_WINDOW_LUA)

    async def check_and_consume(
        self,
        key_id: str,
        *,
        rpm_limit: int,
        tpm_limit: int,
        estimated_tokens: int,
    ) -> RateLimitResult:
        now_ms = int(time.time() * 1000)
        window_ms = int(self.window_seconds * 1000)
        member_id = uuid.uuid4().hex[:12]

        res = await self._script(
            keys=[f"{self.key_prefix}:rpm:{key_id}", f"{self.key_prefix}:tpm:{key_id}"],
            args=[now_ms, window_ms, rpm_limit, tpm_limit, max(1, estimated_tokens), member_id],
        )
        allowed = bool(int(res[0]))
        raw_reason = res[1].decode("utf-8") if isinstance(res[1], bytes) else str(res[1])
        used_rpm = int(res[2])
        used_tpm = int(res[3])

        return RateLimitResult(
            allowed=allowed,
            reason=None if allowed else raw_reason,
            limit_rpm=rpm_limit,
            remaining_rpm=max(0, rpm_limit - used_rpm),
            limit_tpm=tpm_limit,
            remaining_tpm=max(0, tpm_limit - used_tpm),
            retry_after_seconds=0.0 if allowed else self.window_seconds,
        )

    async def record_additional_tokens(self, key_id: str, extra_tokens: int) -> None:
        if extra_tokens <= 0:
            return
        now_ms = int(time.time() * 1000)
        tpm_key = f"{self.key_prefix}:tpm:{key_id}"
        member = f"{uuid.uuid4().hex[:12]}:{extra_tokens}"
        await self._redis.zadd(tpm_key, {member: now_ms})
        await self._redis.expire(tpm_key, int(self.window_seconds) + 5)

    async def aclose(self) -> None:
        await self._redis.aclose()
