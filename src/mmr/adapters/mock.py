"""Deterministic mock model adapter for offline development and testing."""

from __future__ import annotations

import math
import time
from collections import defaultdict

from mmr.adapters.base import AdapterError, Completion


class MockAdapter:
    """Offline adapter that returns deterministic simulated completions."""

    def __init__(
        self,
        injected_failures: dict[str, list[str]] | None = None,
        tier_by_model: dict[str, str] | None = None,
    ) -> None:
        self._failures: dict[str, list[str]] = defaultdict(list)
        if injected_failures:
            for model_id, kinds in injected_failures.items():
                self._failures[model_id] = list(kinds)
        self._tier_by_model = tier_by_model or {}

    def complete(self, model_id: str, query: str, timeout_seconds: float) -> Completion:
        """Return a deterministic mock completion or raise an injected AdapterError."""
        tier = self._tier_by_model.get(model_id, "large" if "ultra" in model_id or "large" in model_id else "small")
        delay_s = 0.06 if tier == "small" else 0.16
        time.sleep(min(delay_s, max(0.01, timeout_seconds)))

        if self._failures.get(model_id):
            kind = self._failures[model_id].pop(0)
            raise AdapterError(kind, f"Injected mock failure ({kind}) for {model_id}")

        text = (
            f"[Simulated response from {model_id}] "
            f"Helpdesk guidance prepared for your query ({len(query)} characters)."
        )
        prompt_tokens = max(1, math.ceil(len(query) / 4))
        completion_tokens = max(1, math.ceil(len(text) / 4))
        return Completion(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            reasoning_tokens=0,
            reported_cost=None,
            usage_estimated=True,
        )
