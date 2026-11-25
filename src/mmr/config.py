"""Configuration loader, validation, and environment helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"
DEFAULT_ENV_PATH = REPO_ROOT / ".env"


class ConfigError(ValueError):
    """Raised when configuration loading or validation fails."""


class RoutingConfig(BaseModel):
    """Routing policy thresholds."""

    max_cost_per_query_usd: float = Field(gt=0)
    max_latency_ms: int = Field(gt=0)
    complexity_threshold: float = Field(ge=0.0, le=1.0)
    expected_completion_tokens: int = Field(gt=0)


class PrivacyConfig(BaseModel):
    """Privacy routing policy flags."""

    keep_sensitive_on_private_tier: bool


class FallbackConfig(BaseModel):
    """Fallback and retry behavior."""

    enabled: bool
    timeout_seconds: int = Field(gt=0)
    same_model_retries: int = Field(ge=0)


class QuotaConfig(BaseModel):
    """Daily request quota settings for live mode."""

    daily_limit: int = Field(gt=0)
    reserve: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_reserve_below_limit(self) -> QuotaConfig:
        if self.reserve >= self.daily_limit:
            raise ValueError("quota.reserve must be strictly less than quota.daily_limit")
        return self


class DatabaseConfig(BaseModel):
    """SQLite database configuration."""

    path: str = Field(min_length=1)

    @field_validator("path")
    @classmethod
    def validate_non_blank_path(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("database.path must not be blank")
        return stripped


class ReferencePricePerMTok(BaseModel):
    """Illustrative USD prices per million tokens for simulated cost."""

    input: float = Field(ge=0.0)
    output: float = Field(ge=0.0)


class ModelConfig(BaseModel):
    """Model registry entry."""

    id: str = Field(min_length=1)
    tier: Literal["small", "large"]
    privacy_designated: bool
    expected_latency_ms: int = Field(gt=0)
    reference_price_per_mtok: ReferencePricePerMTok

    @field_validator("id")
    @classmethod
    def validate_non_blank_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("model id must not be blank")
        return stripped


class AppConfig(BaseModel):
    """Validated top-level application configuration."""

    mode: Literal["mock", "live"] = "mock"
    routing: RoutingConfig
    privacy: PrivacyConfig
    fallback: FallbackConfig
    quota: QuotaConfig
    database: DatabaseConfig
    models: list[ModelConfig] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_model_registry(self) -> AppConfig:
        ids = [m.id for m in self.models]
        if len(set(ids)) != len(ids):
            raise ValueError("models must have unique id values")
        tiers = {m.tier for m in self.models}
        if "small" not in tiers:
            raise ValueError("models must include at least one 'small' tier model")
        if "large" not in tiers:
            raise ValueError("models must include at least one 'large' tier model")
        if not any(m.privacy_designated for m in self.models):
            raise ValueError("models must include at least one privacy_designated model")
        return self

    def get_model(self, model_id: str) -> ModelConfig:
        """Return a model config by ID or raise ConfigError."""
        for model in self.models:
            if model.id == model_id:
                return model
        raise ConfigError(f"Unknown model id: {model_id}")

    def models_for_tier(self, tier: Literal["small", "large"]) -> list[ModelConfig]:
        """Return all models matching a tier."""
        return [m for m in self.models if m.tier == tier]

    def privacy_designated_models(self) -> list[ModelConfig]:
        """Return all models marked privacy_designated."""
        return [m for m in self.models if m.privacy_designated]


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load and validate configuration from YAML with environment overrides."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        raw_data = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Failed to read configuration YAML: {exc}") from exc

    if not isinstance(raw_data, dict):
        raise ConfigError("Configuration root must be a YAML mapping")

    data = dict(raw_data)
    env_mode = os.environ.get("MMR_MODE")
    if env_mode is not None and env_mode.strip():
        data["mode"] = env_mode.strip()

    env_db_path = os.environ.get("MMR_DB_PATH")
    if env_db_path is not None and env_db_path.strip():
        db_section = dict(data.get("database") or {})
        db_section["path"] = env_db_path.strip()
        data["database"] = db_section

    try:
        return AppConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration: {exc}") from exc


def read_openrouter_api_key(env_path: Path | str | None = None) -> str | None:
    """Read OPENROUTER_API_KEY from environment, falling back to a .env file."""
    env_val = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_val:
        return env_val

    path = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if not path.exists():
        return None

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() != "OPENROUTER_API_KEY":
            continue
        cleaned = value.strip().strip('"').strip("'").strip()
        return cleaned or None
    return None
