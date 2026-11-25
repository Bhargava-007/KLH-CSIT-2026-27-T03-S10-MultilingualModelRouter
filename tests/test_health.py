"""Tests for the health endpoint and base configuration file."""

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from mmr.main import app


def test_health_endpoint() -> None:
    """Verify GET /health returns HTTP 200 and status ok."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_config_yaml_top_level_keys() -> None:
    """Verify config.yaml parses cleanly and contains required top-level keys."""
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict)
    for key in ("routing", "privacy", "fallback"):
        assert key in data
