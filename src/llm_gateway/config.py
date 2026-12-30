"""Configuration models and YAML + environment loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    request_timeout_seconds: float = Field(default=60.0, gt=0)


class RetryConfig(BaseModel):
    max_retries: int = Field(default=2, ge=0, le=10)
    base_delay_seconds: float = Field(default=0.25, ge=0.0)
    max_delay_seconds: float = Field(default=8.0, ge=0.0)
    jitter: bool = True


class CircuitBreakerConfig(BaseModel):
    failure_threshold: int = Field(default=5, ge=1)
    recovery_timeout_seconds: float = Field(default=30.0, ge=0.0)
    half_open_max_calls: int = Field(default=1, ge=1)
    success_threshold: int = Field(default=2, ge=1)


class ResilienceConfig(BaseModel):
    retry: RetryConfig = Field(default_factory=RetryConfig)
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)


class AuthConfig(BaseModel):
    enabled: bool = False
    admin_key_env: str = "GATEWAY_ADMIN_KEY"
    admin_key: str | None = "admin-dev-key"
    rate_limit_window_seconds: float = Field(default=60.0, gt=0)

    def resolve_admin_key(self) -> str | None:
        env_val = os.getenv(self.admin_key_env)
        if env_val:
            return env_val
        return self.admin_key


class CacheConfig(BaseModel):
    enabled: bool = False
    semantic_enabled: bool = True
    ttl_seconds: float = Field(default=300.0, ge=0.0)
    max_entries: int = Field(default=1024, ge=1)
    semantic_threshold: float = Field(default=0.88, ge=0.0, le=1.0)
    max_temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class StorageConfig(BaseModel):
    db_path: str = ":memory:"
    redis_url: str | None = None


class ProviderConfig(BaseModel):
    type: Literal["mock", "openai", "anthropic", "gemini", "ollama"]
    enabled: bool = True
    base_url: str | None = None
    api_key_env: str | None = None
    api_key: str | None = None
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_connections: int = Field(default=100, gt=0)
    extra: dict[str, Any] = Field(default_factory=dict)

    def resolve_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            val = os.getenv(self.api_key_env)
            return val if val else None
        return None


class ModelTargetConfig(BaseModel):
    provider: str
    upstream_model: str
    weight: int = Field(default=1, ge=1)
    input_cost_per_1m: float | None = Field(default=None, ge=0.0)
    output_cost_per_1m: float | None = Field(default=None, ge=0.0)


RoutingStrategy = Literal["fallback", "weighted", "lowest_latency", "lowest_cost"]


class ModelRouteConfig(BaseModel):
    """Supports either a single target (provider + upstream_model) or a multi-target group."""

    provider: str | None = None
    upstream_model: str | None = None
    input_cost_per_1m: float | None = Field(default=None, ge=0.0)
    output_cost_per_1m: float | None = Field(default=None, ge=0.0)

    strategy: RoutingStrategy = "fallback"
    targets: list[ModelTargetConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_target_definition(self) -> ModelRouteConfig:
        if not self.targets and (not self.provider or not self.upstream_model):
            raise ValueError(
                "ModelRouteConfig requires either 'targets' or both 'provider' and 'upstream_model'"
            )
        return self

    def resolved_targets(self) -> list[ModelTargetConfig]:
        if self.targets:
            return list(self.targets)
        assert self.provider is not None and self.upstream_model is not None
        return [
            ModelTargetConfig(
                provider=self.provider,
                upstream_model=self.upstream_model,
                weight=1,
                input_cost_per_1m=self.input_cost_per_1m,
                output_cost_per_1m=self.output_cost_per_1m,
            )
        ]

    @property
    def primary_provider(self) -> str:
        return self.resolved_targets()[0].provider


class GatewayConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    resilience: ResilienceConfig = Field(default_factory=ResilienceConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    models: dict[str, ModelRouteConfig] = Field(default_factory=dict)


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GATEWAY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str | None = None
    port: int | None = None
    config_path: str = "config.yaml"
    log_level: str = "INFO"
    log_json: bool = False
    auth_enabled: bool | None = None
    admin_key: str | None = None
    db_path: str | None = None
    redis_url: str | None = None


def load_config(config_path: str | Path | None = None) -> tuple[GatewayConfig, EnvSettings]:
    """Load YAML configuration and apply environment variable overrides."""
    env = EnvSettings()
    path = Path(config_path or env.config_path)

    raw_data: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
            if isinstance(loaded, dict):
                raw_data = loaded

    config = GatewayConfig.model_validate(raw_data)

    if env.host is not None:
        config.server.host = env.host
    if env.port is not None:
        config.server.port = env.port
    if env.auth_enabled is not None:
        config.auth.enabled = env.auth_enabled
    if env.admin_key is not None:
        config.auth.admin_key = env.admin_key
    if env.db_path is not None:
        config.storage.db_path = env.db_path
    if env.redis_url is not None:
        config.storage.redis_url = env.redis_url

    return config, env
