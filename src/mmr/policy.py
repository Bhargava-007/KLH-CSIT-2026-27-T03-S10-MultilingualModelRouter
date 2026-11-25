"""Routing policy engine and simulated cost calculation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from mmr.analysis.pii import PIIFinding
from mmr.config import AppConfig, ModelConfig

_FINDING_LABELS: dict[str, str] = {
    "EMAIL": "an e-mail address",
    "PHONE": "a phone number",
    "AADHAAR": "an Aadhaar-style number",
    "PAN": "a PAN identifier",
    "IFSC": "an IFSC code",
    "ACCOUNT": "an account number",
    "CARD": "a payment card number",
}


@dataclass(frozen=True)
class Decision:
    """Routing decision produced by the policy engine."""

    model_id: str
    tier: str
    privacy_warning: bool
    reason: str
    fallback_order: list[str]
    projected_cost_usd: float


def estimate_prompt_tokens(text: str) -> int:
    """Estimate prompt token count from character length."""
    if not text:
        return 1
    return max(1, math.ceil(len(text) / 4))


def compute_simulated_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    model: ModelConfig,
) -> float:
    """Calculate simulated USD cost from token counts and model reference prices."""
    in_cost = (prompt_tokens / 1_000_000.0) * model.reference_price_per_mtok.input
    out_cost = (completion_tokens / 1_000_000.0) * model.reference_price_per_mtok.output
    return round(in_cost + out_cost, 8)


def _describe_findings(findings: list[PIIFinding]) -> str:
    """Format detected PII types into a plain-language phrase."""
    unique_types: list[str] = []
    for f in findings:
        if f.type not in unique_types:
            unique_types.append(f.type)
    labels = [_FINDING_LABELS.get(t, "sensitive personal data") for t in unique_types]
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return ", ".join(labels[:-1]) + f", and {labels[-1]}"


def decide_route(
    query: str,
    language: str,
    findings: list[PIIFinding],
    complexity: float,
    config: AppConfig,
) -> Decision:
    """Select the target model, fallback order, and plain-language explanation."""
    prompt_tokens = estimate_prompt_tokens(query)
    completion_tokens = config.routing.expected_completion_tokens

    small_model = config.models_for_tier("small")[0]
    large_model = config.models_for_tier("large")[0]
    privacy_models = config.privacy_designated_models()

    if findings and config.privacy.keep_sensitive_on_private_tier:
        chosen = privacy_models[0]
        projected = compute_simulated_cost_usd(prompt_tokens, completion_tokens, chosen)
        fallback_order = [chosen.id] * (1 + config.fallback.same_model_retries)
        for extra in privacy_models[1:]:
            if extra.id not in fallback_order:
                fallback_order.append(extra.id)
        finding_phrase = _describe_findings(findings)
        reason = (
            f"Routed to the {chosen.tier} model because the query contains {finding_phrase} "
            "and the policy keeps sensitive queries on the privacy-designated model."
        )
        return Decision(
            model_id=chosen.id,
            tier=chosen.tier,
            privacy_warning=True,
            reason=reason,
            fallback_order=fallback_order,
            projected_cost_usd=projected,
        )

    privacy_warning = bool(findings)

    if complexity >= config.routing.complexity_threshold:
        large_cost = compute_simulated_cost_usd(prompt_tokens, completion_tokens, large_model)
        cost_exceeded = large_cost > config.routing.max_cost_per_query_usd
        latency_exceeded = large_model.expected_latency_ms > config.routing.max_latency_ms

        if cost_exceeded or latency_exceeded:
            chosen = small_model
            projected = compute_simulated_cost_usd(prompt_tokens, completion_tokens, chosen)
            fallback_order = [small_model.id, large_model.id]
            limits: list[str] = []
            if cost_exceeded:
                limits.append("the simulated cost limit")
            if latency_exceeded:
                limits.append("the latency limit")
            limit_phrase = " and ".join(limits)
            reason = (
                f"Routed to the small model because the query complexity ({complexity:.2f}) "
                f"qualified for the large model, but the large model exceeded {limit_phrase}."
            )
            return Decision(
                model_id=chosen.id,
                tier=chosen.tier,
                privacy_warning=privacy_warning,
                reason=reason,
                fallback_order=fallback_order,
                projected_cost_usd=projected,
            )

        chosen = large_model
        fallback_order = [large_model.id, small_model.id]
        lang_note = f" in {language}" if language and language != "unknown" else ""
        reason = (
            f"Routed to the large model because the query{lang_note} has complexity "
            f"{complexity:.2f} at or above the {config.routing.complexity_threshold:.2f} threshold "
            "and fits within cost and latency limits."
        )
        return Decision(
            model_id=chosen.id,
            tier=chosen.tier,
            privacy_warning=privacy_warning,
            reason=reason,
            fallback_order=fallback_order,
            projected_cost_usd=large_cost,
        )

    chosen = small_model
    projected = compute_simulated_cost_usd(prompt_tokens, completion_tokens, chosen)
    fallback_order = [small_model.id, large_model.id]
    reason = (
        f"Routed to the small model because the query complexity ({complexity:.2f}) "
        f"is below the {config.routing.complexity_threshold:.2f} threshold and no sensitive data was detected."
    )
    return Decision(
        model_id=chosen.id,
        tier=chosen.tier,
        privacy_warning=privacy_warning,
        reason=reason,
        fallback_order=fallback_order,
        projected_cost_usd=projected,
    )
