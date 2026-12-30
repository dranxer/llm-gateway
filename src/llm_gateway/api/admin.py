"""Admin API for virtual key lifecycle, usage summaries, and provider health."""

from __future__ import annotations

import secrets
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from llm_gateway.auth import KeyManager
from llm_gateway.config import GatewayConfig
from llm_gateway.providers.base import BaseProvider
from llm_gateway.routing import SmartRouter
from llm_gateway.schemas.admin import CreateKeyRequest, CreateKeyResponse, KeySummary
from llm_gateway.storage.db import GatewayDB, VirtualKeyRow

router = APIRouter(prefix="/admin", tags=["admin"])


def _extract_admin_token(request: Request) -> str | None:
    header_key = request.headers.get("X-Admin-Key")
    if header_key:
        return header_key
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


async def require_admin(request: Request) -> None:
    config: GatewayConfig = request.app.state.config
    expected = config.auth.resolve_admin_key()
    provided = _extract_admin_token(request)
    if not provided or not expected or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin credentials.",
        )


def _to_summary(row: VirtualKeyRow) -> KeySummary:
    return KeySummary(
        id=row.id,
        name=row.name,
        key_prefix=row.key_prefix,
        is_active=row.is_active,
        allowed_models=row.allowed_models,
        rpm_limit=row.rpm_limit,
        tpm_limit=row.tpm_limit,
        max_budget_usd=row.max_budget_usd,
        spent_usd=round(row.spent_usd, 6),
        created_at=row.created_at,
        revoked_at=row.revoked_at,
    )


@router.post(
    "/keys",
    response_model=CreateKeyResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_admin)],
)
async def create_virtual_key(
    payload: CreateKeyRequest,
    request: Request,
) -> CreateKeyResponse:
    key_manager: KeyManager = request.app.state.key_manager
    raw_key, row = await key_manager.create_key(
        name=payload.name,
        allowed_models=payload.allowed_models,
        rpm_limit=payload.rpm_limit,
        tpm_limit=payload.tpm_limit,
        max_budget_usd=payload.max_budget_usd,
    )
    return CreateKeyResponse(api_key=raw_key, key=_to_summary(row))


@router.get(
    "/keys",
    response_model=list[KeySummary],
    dependencies=[Depends(require_admin)],
)
async def list_virtual_keys(request: Request) -> list[KeySummary]:
    key_manager: KeyManager = request.app.state.key_manager
    rows = await key_manager.list_keys()
    return [_to_summary(r) for r in rows]


@router.delete(
    "/keys/{key_id}",
    dependencies=[Depends(require_admin)],
)
async def revoke_virtual_key(key_id: str, request: Request) -> dict[str, Any]:
    key_manager: KeyManager = request.app.state.key_manager
    revoked = await key_manager.revoke_key(key_id)
    if not revoked:
        raise HTTPException(status_code=404, detail=f"Key '{key_id}' not found.")
    return {"id": key_id, "revoked": True}


@router.get(
    "/usage",
    dependencies=[Depends(require_admin)],
)
async def get_usage(request: Request, limit: int = 25) -> dict[str, Any]:
    db: GatewayDB = request.app.state.db
    return await db.get_usage_summary(recent_limit=max(1, min(limit, 200)))


@router.get(
    "/providers/health",
    dependencies=[Depends(require_admin)],
)
async def get_providers_health(request: Request) -> dict[str, Any]:
    providers: dict[str, BaseProvider] = request.app.state.providers
    smart_router: SmartRouter = request.app.state.router

    provider_status: dict[str, bool] = {}
    for name, prov in providers.items():
        provider_status[name] = await prov.health_check()

    circuits = {
        key: {**asdict(snap), "state": snap.state.value}
        for key, snap in smart_router.circuit_breakers.snapshots().items()
    }
    return {
        "providers": provider_status,
        "circuits": circuits,
        "latency_ewma_ms": smart_router.latency_tracker.snapshot(),
    }
