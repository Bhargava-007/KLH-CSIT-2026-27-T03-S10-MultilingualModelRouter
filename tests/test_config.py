"""Tests for configuration loading, validation, env overrides, and .env parsing."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from mmr.config import ConfigError, load_config, read_openrouter_api_key


def _base_config_dict() -> dict:
    return {
        "mode": "mock",
        "routing": {
            "max_cost_per_query_usd": 0.01,
            "max_latency_ms": 5000,
            "complexity_threshold": 0.5,
            "expected_completion_tokens": 300,
        },
        "privacy": {"keep_sensitive_on_private_tier": True},
        "fallback": {"enabled": True, "timeout_seconds": 10, "same_model_retries": 1},
        "quota": {"daily_limit": 50, "reserve": 3},
        "database": {"path": "data/mmr.db"},
        "models": [
            {
                "id": "small-model",
                "tier": "small",
                "privacy_designated": True,
                "expected_latency_ms": 1500,
                "reference_price_per_mtok": {"input": 0.03, "output": 0.13},
            },
            {
                "id": "large-model",
                "tier": "large",
                "privacy_designated": False,
                "expected_latency_ms": 4000,
                "reference_price_per_mtok": {"input": 2.0, "output": 6.0},
            },
        ],
    }


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_load_repo_config_valid() -> None:
    """Repo config.yaml loads and passes all validations."""
    cfg = load_config()
    assert cfg.mode == "mock"
    assert cfg.routing.expected_completion_tokens == 300
    assert cfg.fallback.same_model_retries == 1
    assert cfg.quota.daily_limit == 50
    assert cfg.quota.reserve == 3
    assert cfg.database.path == "data/mmr.db"
    assert len(cfg.models) == 2
    assert len(cfg.models_for_tier("small")) == 1
    assert len(cfg.models_for_tier("large")) == 1
    assert len(cfg.privacy_designated_models()) == 1


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("mode", "invalid"),
        lambda d: d["routing"].__setitem__("complexity_threshold", 1.5),
        lambda d: d["routing"].__setitem__("complexity_threshold", -0.1),
        lambda d: d["routing"].__setitem__("max_cost_per_query_usd", 0),
        lambda d: d["routing"].__setitem__("max_latency_ms", -10),
        lambda d: d["quota"].__setitem__("reserve", 50),
        lambda d: d["database"].__setitem__("path", "   "),
        lambda d: d.__setitem__("models", [d["models"][0]]),
        lambda d: d["models"][0].__setitem__("tier", "large"),
        lambda d: d["models"][1].__setitem__("tier", "small"),
        lambda d: d["models"][0].__setitem__("privacy_designated", False),
    ],
)
def test_validation_failures(tmp_path: Path, mutator) -> None:
    """Invalid config values raise ConfigError."""
    data = copy.deepcopy(_base_config_dict())
    mutator(data)
    cfg_file = _write_yaml(tmp_path / "bad.yaml", data)
    with pytest.raises(ConfigError):
        load_config(cfg_file)


def test_missing_config_file_raises(tmp_path: Path) -> None:
    """Missing config file raises ConfigError."""
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nonexistent.yaml")


def test_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MMR_MODE and MMR_DB_PATH override YAML values."""
    cfg_file = _write_yaml(tmp_path / "cfg.yaml", _base_config_dict())
    monkeypatch.setenv("MMR_MODE", "live")
    monkeypatch.setenv("MMR_DB_PATH", str(tmp_path / "custom.db"))
    cfg = load_config(cfg_file)
    assert cfg.mode == "live"
    assert cfg.database.path == str(tmp_path / "custom.db")


def test_read_openrouter_api_key_from_env_and_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read key from environment first, falling back to .env file."""
    dotenv = tmp_path / ".env"
    dotenv.write_text("# comment\nOTHER=123\nOPENROUTER_API_KEY='test-key-from-file'\n", encoding="utf-8")

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert read_openrouter_api_key(dotenv) == "test-key-from-file"

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-from-env")
    assert read_openrouter_api_key(dotenv) == "test-key-from-env"

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert read_openrouter_api_key(tmp_path / "missing.env") is None
