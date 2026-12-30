"""Per-key USD budget enforcement and spend reconciliation."""

from __future__ import annotations

from llm_gateway.auth.keys import KeyManager
from llm_gateway.storage.db import VirtualKeyRow


class BudgetExceededError(Exception):
    def __init__(self, key: VirtualKeyRow) -> None:
        super().__init__(
            f"Budget exceeded for key '{key.name}': "
            f"spent ${key.spent_usd:.6f} >= limit ${key.max_budget_usd:.6f}"
        )
        self.key = key


class BudgetEnforcer:
    """Blocks requests once a virtual key reaches its configured USD cap."""

    def __init__(self, key_manager: KeyManager) -> None:
        self.key_manager = key_manager

    @staticmethod
    def check_budget(key: VirtualKeyRow) -> None:
        if key.max_budget_usd is not None and key.spent_usd >= key.max_budget_usd:
            raise BudgetExceededError(key)

    async def record_cost(self, key: VirtualKeyRow, cost_usd: float) -> float:
        if cost_usd <= 0:
            return key.spent_usd
        return await self.key_manager.record_spend(key.id, cost_usd)
