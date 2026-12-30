"""Configuration models and YAML + environment loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    request_timeout_seconds: float = Field(default=60.0, gt=0)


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


class ModelRouteConfig(BaseModel):
    provider: str
    upstream_model: str
    input_cost_per_1m: float | None = Field(default=None, ge=0.0)
    output_cost_per_1m: float | None = Field(default=None, ge=0.0)


class GatewayConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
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

    return config, env
