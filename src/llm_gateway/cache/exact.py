"""Canonical L1 exact-match cache key construction and cacheability policy."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from llm_gateway.schemas.openai import ChatCompletionRequest


def is_request_cacheable(
    request: ChatCompletionRequest,
    headers: Mapping[str, str] | None = None,
    *,
    max_temperature: float = 0.0,
) -> bool:
    """Return True if a request is eligible for response caching."""
    hdrs = {k.lower(): v.lower() for k, v in (headers or {}).items()}
    cache_control = hdrs.get("cache-control", "")
    if "no-cache" in cache_control or "no-store" in cache_control:
        return False
    if hdrs.get("x-cache-bypass") in ("1", "true", "yes"):
        return False

    explicit_allow = hdrs.get("x-cache-allow") in ("1", "true", "yes")
    if request.temperature is not None and request.temperature > max_temperature:
        return explicit_allow

    return True


def build_exact_cache_key(request: ChatCompletionRequest) -> str:
    """Compute a deterministic SHA-256 hash of all response-affecting parameters."""
    canonical: dict[str, Any] = {
        "model": request.model,
        "messages": [
            {
                "role": m.role,
                "content": m.content,
                "name": m.name,
            }
            for m in request.messages
        ],
        "temperature": request.temperature,
        "top_p": request.top_p,
        "max_tokens": request.max_tokens,
        "stop": request.stop,
        "presence_penalty": request.presence_penalty,
        "frequency_penalty": request.frequency_penalty,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
