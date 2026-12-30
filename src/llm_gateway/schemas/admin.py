"""Admin API schemas for virtual API keys and usage reporting."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CreateKeyRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    allowed_models: list[str] = Field(default_factory=list)
    rpm_limit: int = Field(default=60, ge=1)
    tpm_limit: int = Field(default=100_000, ge=1)
    max_budget_usd: float | None = Field(default=None, ge=0.0)


class KeySummary(BaseModel):
    id: str
    name: str
    key_prefix: str
    is_active: bool
    allowed_models: list[str]
    rpm_limit: int
    tpm_limit: int
    max_budget_usd: float | None
    spent_usd: float
    created_at: float
    revoked_at: float | None = None


class CreateKeyResponse(BaseModel):
    api_key: str
    key: KeySummary
