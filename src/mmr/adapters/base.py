"""Base adapter types and error definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

ADAPTER_ERROR_KINDS = frozenset(
    {"rate_limit", "timeout", "server", "bad_response", "auth", "network"}
)


@dataclass(frozen=True)
class Completion:
    """Normalized model completion response."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning_tokens: int = 0
    reported_cost: float | None = None
    usage_estimated: bool = False


class AdapterError(Exception):
    """Error raised by a model adapter with a normalized failure kind."""

    def __init__(self, kind: str, message: str) -> None:
        if kind not in ADAPTER_ERROR_KINDS:
            raise ValueError(f"Invalid adapter error kind: {kind}")
        self.kind = kind
        self.message = message
        super().__init__(f"{kind}: {message}")


class ModelAdapter(Protocol):
    """Protocol implemented by mock and live model adapters."""

    def complete(self, model_id: str, query: str, timeout_seconds: float) -> Completion:
        """Execute a completion request for the given model and query."""
        ...
