"""Model registry, aliasing, and per-token USD pricing catalog."""

from __future__ import annotations

from dataclasses import dataclass

from llm_gateway.config import ModelRouteConfig
from llm_gateway.providers.base import BaseProvider


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Cost in USD per 1,000,000 tokens."""

    input_per_1m: float
    output_per_1m: float

    def calculate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        cost = (
            (max(0, prompt_tokens) * self.input_per_1m)
            + (max(0, completion_tokens) * self.output_per_1m)
        ) / 1_000_000.0
        return round(cost, 8)


# Sensible defaults for common upstream models (overridable per-model in config.yaml)
DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    "gpt-4o-mini": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
    "gpt-4o": ModelPricing(input_per_1m=2.50, output_per_1m=10.00),
    "claude-3-5-haiku-20241022": ModelPricing(input_per_1m=0.80, output_per_1m=4.00),
    "claude-3-5-sonnet-20241022": ModelPricing(input_per_1m=3.00, output_per_1m=15.00),
    "gemini-2.0-flash": ModelPricing(input_per_1m=0.10, output_per_1m=0.40),
    "gemini-1.5-pro": ModelPricing(input_per_1m=1.25, output_per_1m=5.00),
}
ZERO_PRICING = ModelPricing(input_per_1m=0.0, output_per_1m=0.0)


@dataclass(frozen=True, slots=True)
class ResolvedModel:
    model_id: str
    provider_name: str
    provider: BaseProvider
    upstream_model: str
    pricing: ModelPricing


class ModelRegistry:
    """Maps logical model IDs & aliases to providers, upstream model names, and pricing."""

    def __init__(
        self,
        model_routes: dict[str, ModelRouteConfig],
        providers: dict[str, BaseProvider],
    ) -> None:
        self._routes = dict(model_routes)
        self._providers = providers

    def list_model_ids(self) -> list[str]:
        return list(self._routes.keys())

    def get_route(self, model_id: str) -> ModelRouteConfig | None:
        return self._routes.get(model_id)

    def resolve_pricing(self, route: ModelRouteConfig) -> ModelPricing:
        if route.input_cost_per_1m is not None or route.output_cost_per_1m is not None:
            default = DEFAULT_MODEL_PRICING.get(route.upstream_model, ZERO_PRICING)
            return ModelPricing(
                input_per_1m=(
                    route.input_cost_per_1m
                    if route.input_cost_per_1m is not None
                    else default.input_per_1m
                ),
                output_per_1m=(
                    route.output_cost_per_1m
                    if route.output_cost_per_1m is not None
                    else default.output_per_1m
                ),
            )
        return DEFAULT_MODEL_PRICING.get(route.upstream_model, ZERO_PRICING)

    def resolve(self, model_id: str) -> tuple[ResolvedModel | None, str | None]:
        """Return (ResolvedModel, None) or (None, error_code)."""
        route = self._routes.get(model_id)
        if route is None:
            return None, "model_not_found"

        provider = self._providers.get(route.provider)
        if provider is None:
            return None, "provider_unavailable"

        return (
            ResolvedModel(
                model_id=model_id,
                provider_name=route.provider,
                provider=provider,
                upstream_model=route.upstream_model,
                pricing=self.resolve_pricing(route),
            ),
            None,
        )

    def calculate_cost_usd(
        self,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        route = self._routes.get(model_id)
        if route is None:
            return 0.0
        return self.resolve_pricing(route).calculate_cost_usd(
            prompt_tokens, completion_tokens
        )
