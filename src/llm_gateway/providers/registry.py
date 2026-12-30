"""Model registry, multi-target model groups, aliasing, and per-token USD pricing catalog."""

from __future__ import annotations

from dataclasses import dataclass

from llm_gateway.config import ModelRouteConfig, ModelTargetConfig, RoutingStrategy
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
class ResolvedTarget:
    provider_name: str
    provider: BaseProvider
    upstream_model: str
    weight: int
    pricing: ModelPricing


@dataclass(frozen=True, slots=True)
class ResolvedModelGroup:
    model_id: str
    strategy: RoutingStrategy
    targets: list[ResolvedTarget]


# Backward-compatible alias for single-target resolution
@dataclass(frozen=True, slots=True)
class ResolvedModel:
    model_id: str
    provider_name: str
    provider: BaseProvider
    upstream_model: str
    pricing: ModelPricing


class ModelNotFoundError(Exception):
    def __init__(self, model_id: str) -> None:
        super().__init__(f"The model '{model_id}' does not exist in gateway config.")
        self.model_id = model_id


class ModelRegistry:
    """Maps logical model IDs & aliases to provider targets, strategies, and pricing."""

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

    @staticmethod
    def resolve_target_pricing(target: ModelTargetConfig) -> ModelPricing:
        default = DEFAULT_MODEL_PRICING.get(target.upstream_model, ZERO_PRICING)
        if target.input_cost_per_1m is not None or target.output_cost_per_1m is not None:
            return ModelPricing(
                input_per_1m=(
                    target.input_cost_per_1m
                    if target.input_cost_per_1m is not None
                    else default.input_per_1m
                ),
                output_per_1m=(
                    target.output_cost_per_1m
                    if target.output_cost_per_1m is not None
                    else default.output_per_1m
                ),
            )
        return default

    def resolve_pricing(self, route: ModelRouteConfig) -> ModelPricing:
        return self.resolve_target_pricing(route.resolved_targets()[0])

    def resolve_group(self, model_id: str) -> tuple[ResolvedModelGroup | None, str | None]:
        """Resolve all available provider targets for a model ID or model group."""
        route = self._routes.get(model_id)
        if route is None:
            return None, "model_not_found"

        resolved_targets: list[ResolvedTarget] = []
        for target_cfg in route.resolved_targets():
            provider = self._providers.get(target_cfg.provider)
            if provider is None:
                continue
            resolved_targets.append(
                ResolvedTarget(
                    provider_name=target_cfg.provider,
                    provider=provider,
                    upstream_model=target_cfg.upstream_model,
                    weight=target_cfg.weight,
                    pricing=self.resolve_target_pricing(target_cfg),
                )
            )

        if not resolved_targets:
            return None, "provider_unavailable"

        return (
            ResolvedModelGroup(
                model_id=model_id,
                strategy=route.strategy,
                targets=resolved_targets,
            ),
            None,
        )

    def resolve(self, model_id: str) -> tuple[ResolvedModel | None, str | None]:
        """Resolve primary target (backward-compatible helper)."""
        group, err = self.resolve_group(model_id)
        if err is not None or group is None:
            return None, err
        first = group.targets[0]
        return (
            ResolvedModel(
                model_id=model_id,
                provider_name=first.provider_name,
                provider=first.provider,
                upstream_model=first.upstream_model,
                pricing=first.pricing,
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
