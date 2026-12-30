"""Non-blocking background usage audit log writer (decoupled from request hot path)."""

from __future__ import annotations

import asyncio
import contextlib

from llm_gateway.observability.logging import get_logger
from llm_gateway.storage.db import GatewayDB, UsageLogRow

logger = get_logger(__name__)


class AsyncUsageLogger:
    """Buffers UsageLogRow entries in memory and flushes batches to SQLite asynchronously."""

    def __init__(
        self,
        db: GatewayDB,
        *,
        max_queue_size: int = 10_000,
        batch_size: int = 32,
        flush_interval_seconds: float = 0.25,
    ) -> None:
        self.db = db
        self.batch_size = max(1, batch_size)
        self.flush_interval_seconds = flush_interval_seconds
        self._queue: asyncio.Queue[UsageLogRow] = asyncio.Queue(maxsize=max_queue_size)
        self._task: asyncio.Task[None] | None = None
        self._dropped: int = 0

    @property
    def dropped_count(self) -> int:
        return self._dropped

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run_loop(), name="usage-audit-writer")

    def enqueue(self, row: UsageLogRow) -> None:
        """Non-blocking enqueue; drops oldest/newest safely instead of blocking callers."""
        try:
            self._queue.put_nowait(row)
        except asyncio.QueueFull:
            self._dropped += 1
            logger.warning("usage_audit_queue_full", dropped=self._dropped)

    async def flush(self) -> int:
        """Drain and persist all currently queued rows immediately."""
        batch: list[UsageLogRow] = []
        while not self._queue.empty():
            batch.append(self._queue.get_nowait())
            self._queue.task_done()
        if batch:
            await self.db.insert_usage_batch(batch)
        return len(batch)

    async def _run_loop(self) -> None:
        while True:
            try:
                first = await asyncio.wait_for(
                    self._queue.get(), timeout=self.flush_interval_seconds
                )
            except TimeoutError:
                continue
            except asyncio.CancelledError:
                break

            batch = [first]
            self._queue.task_done()
            while len(batch) < self.batch_size and not self._queue.empty():
                batch.append(self._queue.get_nowait())
                self._queue.task_done()

            try:
                await self.db.insert_usage_batch(batch)
            except Exception:
                logger.exception("usage_audit_flush_failed", batch_size=len(batch))

    async def aclose(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        with contextlib.suppress(Exception):
            await self.flush()
