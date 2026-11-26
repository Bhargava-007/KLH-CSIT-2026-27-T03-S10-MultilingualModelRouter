"""Table-driven tests for the routing policy engine."""

from __future__ import annotations

import copy

import pytest

from mmr.analysis.pii import PIIFinding
from mmr.config import AppConfig, load_config
from mmr.policy import decide_route


def _cfg(**overrides) -> AppConfig:
    base = load_config().model_dump()
    base["routing"]["complexity_threshold"] = 0.5
    base["routing"]["max_latency_ms"] = 15000
    for section, vals in overrides.items():
        if isinstance(vals, dict) and isinstance(base.get(section), dict):
            base[section].update(vals)
        else:
            base[section] = vals
    return AppConfig.model_validate(copy.deepcopy(base))


@pytest.mark.parametrize(
    "findings,complexity,cfg_overrides,expected_tier,expected_warning,expected_phrase",
    [
        (
            [PIIFinding("PHONE", 10, 20)],
            0.9,
            {},
            "small",
            True,
            "phone number",
        ),
        (
            [],
            0.5,
            {},
            "large",
            False,
            "at or above",
        ),
        (
            [],
            0.49,
            {},
            "small",
            False,
            "below the",
        ),
        (
            [],
            0.8,
            {"routing": {"max_cost_per_query_usd": 0.0001}},
            "small",
            False,
            "simulated cost limit",
        ),
        (
            [],
            0.8,
            {"routing": {"max_latency_ms": 2000}},
            "small",
            False,
            "latency limit",
        ),
    ],
)
def test_policy_rules_and_boundaries(
    findings: list[PIIFinding],
    complexity: float,
    cfg_overrides: dict,
    expected_tier: str,
    expected_warning: bool,
    expected_phrase: str,
) -> None:
    """Verify all routing rules, threshold boundaries, and explanations."""
    cfg = _cfg(**cfg_overrides)
    decision = decide_route(
        query="How do I configure the API webhook?",
        language="en",
        findings=findings,
        complexity=complexity,
        config=cfg,
    )
    assert decision.tier == expected_tier
    assert decision.privacy_warning is expected_warning
    assert expected_phrase in decision.reason.lower()
    assert decision.projected_cost_usd >= 0.0


def test_sensitive_fallback_never_includes_non_designated_model() -> None:
    """Sensitive queries must only allow privacy-designated models in fallback_order."""
    cfg = _cfg(fallback={"same_model_retries": 2})
    decision = decide_route(
        query="Call me at 98765 43210 about this complex API error",
        language="en",
        findings=[PIIFinding("PHONE", 11, 22)],
        complexity=0.95,
        config=cfg,
    )
    designated_ids = {m.id for m in cfg.privacy_designated_models()}
    assert decision.model_id in designated_ids
    assert set(decision.fallback_order).issubset(designated_ids)
    assert len(decision.fallback_order) == 3


def test_non_sensitive_fallback_includes_other_tier() -> None:
    """Non-sensitive queries fall back from chosen model to the other tier."""
    cfg = _cfg()
    small_decision = decide_route("Hi", "en", [], 0.1, cfg)
    assert small_decision.fallback_order == [
        cfg.models_for_tier("small")[0].id,
        cfg.models_for_tier("large")[0].id,
    ]
    large_decision = decide_route("Explain API error", "en", [], 0.7, cfg)
    assert large_decision.fallback_order == [
        cfg.models_for_tier("large")[0].id,
        cfg.models_for_tier("small")[0].id,
    ]
