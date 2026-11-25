"""OpenRouter HTTP adapter using httpx."""

from __future__ import annotations

import math
from typing import Any

import httpx

from mmr.adapters.base import AdapterError, Completion

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterAdapter:
    """Adapter for the OpenRouter chat completions and metadata endpoints."""

    def __init__(
        self,
        api_key: str,
        max_tokens: int = 300,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise AdapterError("auth", "OpenRouter API key is required for live mode")
        self._api_key = api_key.strip()
        self._max_tokens = max_tokens
        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            self._client = httpx.Client(
                base_url=OPENROUTER_BASE_URL,
                transport=transport,
            )
            self._owns_client = True

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _map_status_error(self, response: httpx.Response) -> AdapterError:
        code = response.status_code
        if code == 429:
            return AdapterError("rate_limit", "OpenRouter rate limit exceeded (HTTP 429)")
        if code in (401, 403):
            return AdapterError("auth", f"OpenRouter authentication failed (HTTP {code})")
        if code >= 500:
            return AdapterError("server", f"OpenRouter server error (HTTP {code})")
        return AdapterError("bad_response", f"Unexpected HTTP status {code} from OpenRouter")

    def complete(self, model_id: str, query: str, timeout_seconds: float) -> Completion:
        """Call OpenRouter /chat/completions and return a normalized Completion."""
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": query}],
            "max_tokens": self._max_tokens,
        }
        try:
            response = self._client.post(
                "/chat/completions",
                headers=self._headers(),
                json=payload,
                timeout=timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise AdapterError("timeout", "OpenRouter request timed out") from exc
        except httpx.RequestError as exc:
            raise AdapterError("network", f"OpenRouter network error: {type(exc).__name__}") from exc

        if response.status_code >= 400:
            raise self._map_status_error(response)

        try:
            body = response.json()
        except ValueError as exc:
            raise AdapterError("bad_response", "OpenRouter returned invalid JSON") from exc

        if not isinstance(body, dict):
            raise AdapterError("bad_response", "OpenRouter response body must be a JSON object")

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AdapterError("bad_response", "OpenRouter response missing choices")

        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise AdapterError("bad_response", "OpenRouter response missing message content")

        usage = body.get("usage")
        if isinstance(usage, dict) and "prompt_tokens" in usage and "completion_tokens" in usage:
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
            details = usage.get("completion_tokens_details")
            reasoning_tokens = 0
            if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
                reasoning_tokens = int(details["reasoning_tokens"])
            raw_cost = usage.get("cost")
            reported_cost = float(raw_cost) if isinstance(raw_cost, (int, float)) else None
            usage_estimated = False
        else:
            prompt_tokens = max(1, math.ceil(len(query) / 4))
            completion_tokens = max(1, math.ceil(len(content) / 4))
            total_tokens = prompt_tokens + completion_tokens
            reasoning_tokens = 0
            reported_cost = None
            usage_estimated = True

        return Completion(
            text=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            reasoning_tokens=reasoning_tokens,
            reported_cost=reported_cost,
            usage_estimated=usage_estimated,
        )

    def fetch_key_info(self, timeout_seconds: float = 10.0) -> dict[str, int] | None:
        """Fetch free_model_daily_requests from GET /key if present, else None."""
        try:
            response = self._client.get(
                "/key",
                headers=self._headers(),
                timeout=timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise AdapterError("timeout", "OpenRouter /key request timed out") from exc
        except httpx.RequestError as exc:
            raise AdapterError("network", f"OpenRouter /key network error: {type(exc).__name__}") from exc

        if response.status_code >= 400:
            raise self._map_status_error(response)

        try:
            body = response.json()
        except ValueError as exc:
            raise AdapterError("bad_response", "OpenRouter /key returned invalid JSON") from exc

        if not isinstance(body, dict):
            return None

        container = body.get("data") if isinstance(body.get("data"), dict) else body
        daily = container.get("free_model_daily_requests")
        if not isinstance(daily, dict):
            return None

        limit = daily.get("limit")
        used = daily.get("used")
        remaining = daily.get("remaining")
        if limit is None and used is None and remaining is None:
            return None
        return {
            "limit": int(limit) if limit is not None else 0,
            "used": int(used) if used is not None else 0,
            "remaining": int(remaining) if remaining is not None else 0,
        }

    def list_models(self, timeout_seconds: float = 10.0) -> list[dict[str, Any]]:
        """Fetch available models from GET /models."""
        try:
            response = self._client.get(
                "/models",
                headers=self._headers(),
                timeout=timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise AdapterError("timeout", "OpenRouter /models request timed out") from exc
        except httpx.RequestError as exc:
            raise AdapterError("network", f"OpenRouter /models network error: {type(exc).__name__}") from exc

        if response.status_code >= 400:
            raise self._map_status_error(response)

        try:
            body = response.json()
        except ValueError as exc:
            raise AdapterError("bad_response", "OpenRouter /models returned invalid JSON") from exc

        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            raise AdapterError("bad_response", "OpenRouter /models response missing data list")
        return [item for item in body["data"] if isinstance(item, dict)]
