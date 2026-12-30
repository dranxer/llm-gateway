"""Async SQLite repository for virtual API keys, USD spend, and usage audit logs."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite


@dataclass(slots=True)
class VirtualKeyRow:
    id: str
    name: str
    key_prefix: str
    key_hash: str
    is_active: bool
    allowed_models: list[str]
    rpm_limit: int
    tpm_limit: int
    max_budget_usd: float | None
    spent_usd: float
    created_at: float
    revoked_at: float | None = None


@dataclass(slots=True)
class UsageLogRow:
    request_id: str
    key_id: str | None
    model: str
    provider: str
    upstream_model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    latency_ms: float
    ttft_ms: float | None
    cache_status: str
    fallback_used: bool
    status_code: int
    created_at: float


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS virtual_keys (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    is_active INTEGER NOT NULL DEFAULT 1,
    allowed_models_json TEXT NOT NULL DEFAULT '[]',
    rpm_limit INTEGER NOT NULL DEFAULT 60,
    tpm_limit INTEGER NOT NULL DEFAULT 100000,
    max_budget_usd REAL,
    spent_usd REAL NOT NULL DEFAULT 0.0,
    created_at REAL NOT NULL,
    revoked_at REAL
);

CREATE TABLE IF NOT EXISTS usage_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    key_id TEXT,
    model TEXT NOT NULL,
    provider TEXT NOT NULL,
    upstream_model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    ttft_ms REAL,
    cache_status TEXT NOT NULL DEFAULT 'MISS',
    fallback_used INTEGER NOT NULL DEFAULT 0,
    status_code INTEGER NOT NULL DEFAULT 200,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_usage_logs_created_at ON usage_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_usage_logs_key_id ON usage_logs(key_id);
"""


class GatewayDB:
    """Async SQLite database wrapper with WAL mode and atomic spend updates."""

    def __init__(self, db_path: str = "gateway.db") -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        if self.db_path != ":memory:":
            await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA synchronous=NORMAL;")
        await self._conn.executescript(_SCHEMA_SQL)
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("GatewayDB is not connected")
        return self._conn

    @staticmethod
    def _row_to_key(row: aiosqlite.Row) -> VirtualKeyRow:
        return VirtualKeyRow(
            id=str(row["id"]),
            name=str(row["name"]),
            key_prefix=str(row["key_prefix"]),
            key_hash=str(row["key_hash"]),
            is_active=bool(row["is_active"]),
            allowed_models=list(json.loads(str(row["allowed_models_json"]))),
            rpm_limit=int(row["rpm_limit"]),
            tpm_limit=int(row["tpm_limit"]),
            max_budget_usd=(
                float(row["max_budget_usd"]) if row["max_budget_usd"] is not None else None
            ),
            spent_usd=float(row["spent_usd"]),
            created_at=float(row["created_at"]),
            revoked_at=float(row["revoked_at"]) if row["revoked_at"] is not None else None,
        )

    async def insert_key(self, key: VirtualKeyRow) -> None:
        await self.conn.execute(
            """
            INSERT INTO virtual_keys (
                id, name, key_prefix, key_hash, is_active, allowed_models_json,
                rpm_limit, tpm_limit, max_budget_usd, spent_usd, created_at, revoked_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key.id,
                key.name,
                key.key_prefix,
                key.key_hash,
                1 if key.is_active else 0,
                json.dumps(key.allowed_models),
                key.rpm_limit,
                key.tpm_limit,
                key.max_budget_usd,
                key.spent_usd,
                key.created_at,
                key.revoked_at,
            ),
        )
        await self.conn.commit()

    async def get_key_by_hash(self, key_hash: str) -> VirtualKeyRow | None:
        async with self.conn.execute(
            "SELECT * FROM virtual_keys WHERE key_hash = ?", (key_hash,)
        ) as cursor:
            row = await cursor.fetchone()
            return self._row_to_key(row) if row is not None else None

    async def get_key_by_id(self, key_id: str) -> VirtualKeyRow | None:
        async with self.conn.execute(
            "SELECT * FROM virtual_keys WHERE id = ?", (key_id,)
        ) as cursor:
            row = await cursor.fetchone()
            return self._row_to_key(row) if row is not None else None

    async def list_keys(self) -> list[VirtualKeyRow]:
        async with self.conn.execute(
            "SELECT * FROM virtual_keys ORDER BY created_at DESC"
        ) as cursor:
            rows = await cursor.fetchall()
            return [self._row_to_key(r) for r in rows]

    async def revoke_key(self, key_id: str) -> bool:
        now = time.time()
        cursor = await self.conn.execute(
            "UPDATE virtual_keys SET is_active = 0, revoked_at = ? WHERE id = ?",
            (now, key_id),
        )
        await self.conn.commit()
        return cursor.rowcount > 0

    async def increment_spend(self, key_id: str, delta_usd: float) -> float:
        if delta_usd <= 0:
            key = await self.get_key_by_id(key_id)
            return key.spent_usd if key else 0.0
        await self.conn.execute(
            "UPDATE virtual_keys SET spent_usd = spent_usd + ? WHERE id = ?",
            (delta_usd, key_id),
        )
        await self.conn.commit()
        key = await self.get_key_by_id(key_id)
        return key.spent_usd if key else 0.0

    async def insert_usage_batch(self, rows: list[UsageLogRow]) -> None:
        if not rows:
            return
        await self.conn.executemany(
            """
            INSERT INTO usage_logs (
                request_id, key_id, model, provider, upstream_model,
                prompt_tokens, completion_tokens, total_tokens, cost_usd,
                latency_ms, ttft_ms, cache_status, fallback_used, status_code, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.request_id,
                    r.key_id,
                    r.model,
                    r.provider,
                    r.upstream_model,
                    r.prompt_tokens,
                    r.completion_tokens,
                    r.total_tokens,
                    r.cost_usd,
                    r.latency_ms,
                    r.ttft_ms,
                    r.cache_status,
                    1 if r.fallback_used else 0,
                    r.status_code,
                    r.created_at,
                )
                for r in rows
            ],
        )
        await self.conn.commit()

    async def get_usage_summary(self, *, recent_limit: int = 25) -> dict[str, Any]:
        async with self.conn.execute(
            """
            SELECT
                COUNT(*) AS total_requests,
                COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                SUM(CASE WHEN cache_status LIKE 'HIT%' THEN 1 ELSE 0 END) AS cache_hits,
                SUM(CASE WHEN fallback_used = 1 THEN 1 ELSE 0 END) AS fallback_count
            FROM usage_logs
            """
        ) as cursor:
            agg = await cursor.fetchone()

        by_model: list[dict[str, Any]] = []
        async with self.conn.execute(
            """
            SELECT
                model,
                provider,
                COUNT(*) AS requests,
                COALESCE(SUM(total_tokens), 0) AS tokens,
                COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
            FROM usage_logs
            GROUP BY model, provider
            ORDER BY requests DESC
            """
        ) as cursor:
            for r in await cursor.fetchall():
                by_model.append(
                    {
                        "model": str(r["model"]),
                        "provider": str(r["provider"]),
                        "requests": int(r["requests"]),
                        "tokens": int(r["tokens"]),
                        "cost_usd": round(float(r["cost_usd"]), 6),
                        "avg_latency_ms": round(float(r["avg_latency_ms"]), 2),
                    }
                )

        recent: list[dict[str, Any]] = []
        async with self.conn.execute(
            """
            SELECT
                request_id, key_id, model, provider, upstream_model,
                total_tokens, cost_usd, latency_ms, ttft_ms,
                cache_status, fallback_used, status_code, created_at
            FROM usage_logs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (recent_limit,),
        ) as cursor:
            for r in await cursor.fetchall():
                recent.append(
                    {
                        "request_id": str(r["request_id"]),
                        "key_id": r["key_id"],
                        "model": str(r["model"]),
                        "provider": str(r["provider"]),
                        "upstream_model": str(r["upstream_model"]),
                        "total_tokens": int(r["total_tokens"]),
                        "cost_usd": round(float(r["cost_usd"]), 6),
                        "latency_ms": round(float(r["latency_ms"]), 2),
                        "ttft_ms": round(float(r["ttft_ms"]), 2)
                        if r["ttft_ms"] is not None
                        else None,
                        "cache_status": str(r["cache_status"]),
                        "fallback_used": bool(r["fallback_used"]),
                        "status_code": int(r["status_code"]),
                        "created_at": float(r["created_at"]),
                    }
                )

        total_reqs = int(agg["total_requests"]) if agg else 0
        cache_hits = int(agg["cache_hits"] or 0) if agg else 0
        return {
            "total_requests": total_reqs,
            "total_prompt_tokens": int(agg["total_prompt_tokens"]) if agg else 0,
            "total_completion_tokens": int(agg["total_completion_tokens"]) if agg else 0,
            "total_tokens": int(agg["total_tokens"]) if agg else 0,
            "total_cost_usd": round(float(agg["total_cost_usd"]), 6) if agg else 0.0,
            "avg_latency_ms": round(float(agg["avg_latency_ms"]), 2) if agg else 0.0,
            "cache_hit_rate": round(cache_hits / total_reqs, 4) if total_reqs > 0 else 0.0,
            "fallback_count": int(agg["fallback_count"] or 0) if agg else 0,
            "by_model": by_model,
            "recent_requests": recent,
        }
