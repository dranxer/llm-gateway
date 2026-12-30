"""Lightweight live Admin UI (/ui) and Prometheus /metrics routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request, Response
from fastapi.responses import HTMLResponse

from llm_gateway.observability.metrics import GatewayMetrics
from llm_gateway.routing import SmartRouter

router = APIRouter()

_DASHBOARD_PATH = Path(__file__).resolve().parent.parent / "static" / "dashboard.html"


@router.get("/metrics", include_in_schema=False)
async def prometheus_metrics(request: Request) -> Response:
    metrics: GatewayMetrics = request.app.state.metrics
    smart_router: SmartRouter = request.app.state.router
    metrics.sync_circuits(smart_router.circuit_breakers.snapshots())
    payload, content_type = metrics.render()
    return Response(content=payload, media_type=content_type)


@router.get("/ui", response_class=HTMLResponse, include_in_schema=False)
async def admin_dashboard() -> HTMLResponse:
    return HTMLResponse(content=_DASHBOARD_PATH.read_text(encoding="utf-8"))
