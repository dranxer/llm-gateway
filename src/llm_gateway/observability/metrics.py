"""Prometheus metrics registry with bounded-cardinality LLM telemetry."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from llm_gateway.routing.circuit_breaker import CircuitSnapshot, CircuitState

_CIRCUIT_STATE_CODE: dict[CircuitState, float] = {
    CircuitState.CLOSED: 0.0,
    CircuitState.HALF_OPEN: 1.0,
    CircuitState.OPEN: 2.0,
}


class GatewayMetrics:
    """Isolated Prometheus CollectorRegistry tracking latency, TTFT, TPOT, cost, and resilience."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()

        self.requests_total = Counter(
            "llm_gateway_requests_total",
            "Total chat completion requests handled by the gateway.",
            ["model", "provider", "status_code", "cache_status"],
            registry=self.registry,
        )
        self.request_latency_seconds = Histogram(
            "llm_gateway_request_latency_seconds",
            "End-to-end request latency in seconds.",
            ["model", "provider", "stream"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
            registry=self.registry,
        )
        self.ttft_seconds = Histogram(
            "llm_gateway_ttft_seconds",
            "Time to First Token (TTFT) in seconds for streaming responses.",
            ["model", "provider"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
            registry=self.registry,
        )
        self.tpot_seconds = Histogram(
            "llm_gateway_tpot_seconds",
            "Time Per Output Token (TPOT) in seconds for streaming responses.",
            ["model", "provider"],
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "llm_gateway_tokens_total",
            "Total tokens processed by direction (prompt or completion).",
            ["model", "provider", "direction"],
            registry=self.registry,
        )
        self.cost_usd_total = Counter(
            "llm_gateway_cost_usd_total",
            "Cumulative estimated LLM spend in USD.",
            ["model", "provider"],
            registry=self.registry,
        )
        self.cache_events_total = Counter(
            "llm_gateway_cache_events_total",
            "Cache outcomes (HIT-EXACT, HIT-SEMANTIC, MISS).",
            ["status"],
            registry=self.registry,
        )
        self.fallbacks_total = Counter(
            "llm_gateway_fallbacks_total",
            "Total requests served via fallback provider.",
            ["model", "provider"],
            registry=self.registry,
        )
        self.rate_limit_rejections_total = Counter(
            "llm_gateway_rate_limit_rejections_total",
            "Total requests rejected by rate limits or budgets.",
            ["reason"],
            registry=self.registry,
        )
        self.circuit_breaker_state = Gauge(
            "llm_gateway_circuit_breaker_state",
            "Circuit breaker state per target (0=closed, 1=half_open, 2=open).",
            ["target"],
            registry=self.registry,
        )

    def record_completion(
        self,
        *,
        model: str,
        provider: str,
        status_code: int,
        cache_status: str,
        stream: bool,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        fallback_used: bool,
        ttft_ms: float | None = None,
        tpot_ms: float | None = None,
    ) -> None:
        self.requests_total.labels(
            model=model,
            provider=provider,
            status_code=str(status_code),
            cache_status=cache_status,
        ).inc()
        self.request_latency_seconds.labels(
            model=model,
            provider=provider,
            stream="true" if stream else "false",
        ).observe(max(0.0, latency_ms / 1000.0))

        self.cache_events_total.labels(status=cache_status).inc()

        if prompt_tokens > 0:
            self.tokens_total.labels(
                model=model, provider=provider, direction="prompt"
            ).inc(prompt_tokens)
        if completion_tokens > 0:
            self.tokens_total.labels(
                model=model, provider=provider, direction="completion"
            ).inc(completion_tokens)
        if cost_usd > 0:
            self.cost_usd_total.labels(model=model, provider=provider).inc(cost_usd)
        if fallback_used:
            self.fallbacks_total.labels(model=model, provider=provider).inc()
        if ttft_ms is not None:
            self.ttft_seconds.labels(model=model, provider=provider).observe(
                max(0.0, ttft_ms / 1000.0)
            )
        if tpot_ms is not None:
            self.tpot_seconds.labels(model=model, provider=provider).observe(
                max(0.0, tpot_ms / 1000.0)
            )

    def record_rejection(self, reason: str) -> None:
        self.rate_limit_rejections_total.labels(reason=reason).inc()

    def sync_circuits(self, snapshots: dict[str, CircuitSnapshot]) -> None:
        for target, snap in snapshots.items():
            self.circuit_breaker_state.labels(target=target).set(
                _CIRCUIT_STATE_CODE[snap.state]
            )

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
