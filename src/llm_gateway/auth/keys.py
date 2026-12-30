"""Virtual API key issuance, SHA-256 hashing, verification, and model allowlists."""

from __future__ import annotations

import hashlib
import secrets
import time
import uuid

from llm_gateway.storage.db import GatewayDB, VirtualKeyRow


def generate_virtual_key() -> str:
    """Create a cryptographically random virtual key prefixed with vk_live_."""
    return f"vk_live_{secrets.token_hex(16)}"


def hash_api_key(raw_key: str) -> str:
    """Return SHA-256 hex digest of a raw virtual API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class KeyManager:
    """Manages virtual API key lifecycle against GatewayDB."""

    def __init__(self, db: GatewayDB) -> None:
        self.db = db

    async def create_key(
        self,
        *,
        name: str,
        allowed_models: list[str] | None = None,
        rpm_limit: int = 60,
        tpm_limit: int = 100_000,
        max_budget_usd: float | None = None,
    ) -> tuple[str, VirtualKeyRow]:
        raw_key = generate_virtual_key()
        row = VirtualKeyRow(
            id=f"key_{uuid.uuid4().hex[:12]}",
            name=name,
            key_prefix=raw_key[:14] + "...",
            key_hash=hash_api_key(raw_key),
            is_active=True,
            allowed_models=list(allowed_models or []),
            rpm_limit=rpm_limit,
            tpm_limit=tpm_limit,
            max_budget_usd=max_budget_usd,
            spent_usd=0.0,
            created_at=time.time(),
            revoked_at=None,
        )
        await self.db.insert_key(row)
        return raw_key, row

    async def authenticate(self, raw_key: str) -> VirtualKeyRow | None:
        row = await self.db.get_key_by_hash(hash_api_key(raw_key))
        if row is None or not row.is_active:
            return None
        return row

    async def revoke_key(self, key_id: str) -> bool:
        return await self.db.revoke_key(key_id)

    async def list_keys(self) -> list[VirtualKeyRow]:
        return await self.db.list_keys()

    async def record_spend(self, key_id: str, delta_usd: float) -> float:
        return await self.db.increment_spend(key_id, delta_usd)

    @staticmethod
    def is_model_allowed(key: VirtualKeyRow, model_id: str) -> bool:
        # Empty allowlist means all configured models are permitted
        if not key.allowed_models:
            return True
        return model_id in key.allowed_models
