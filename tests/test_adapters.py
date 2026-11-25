"""Tests for MockAdapter and OpenRouterAdapter using httpx.MockTransport."""

from __future__ import annotations

import time

import httpx
import pytest

from mmr.adapters.base import AdapterError
from mmr.adapters.mock import MockAdapter
from mmr.adapters.openrouter import OpenRouterAdapter


def test_mock_adapter_success_and_injected_failure() -> None:
    """MockAdapter returns deterministic text and supports injected failures."""
    adapter = MockAdapter(injected_failures={"m-small": ["rate_limit"]})
    with pytest.raises(AdapterError) as exc_info:
        adapter.complete("m-small", "hello", timeout_seconds=1.0)
    assert exc_info.value.kind == "rate_limit"

    start = time.perf_counter()
    res = adapter.complete("m-small", "hello world", timeout_seconds=1.0)
    elapsed = time.perf_counter() - start
    assert "m-small" in res.text
    assert res.usage_estimated is True
    assert res.total_tokens == res.prompt_tokens + res.completion_tokens
    assert elapsed >= 0.04


def test_openrouter_success_with_usage() -> None:
    """Parse completion text, usage tokens, reasoning tokens, and reported cost."""
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-secret"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Reset your password in settings."}}],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 8,
                    "total_tokens": 20,
                    "completion_tokens_details": {"reasoning_tokens": 3},
                    "cost": 0.0,
                },
            },
        )

    adapter = OpenRouterAdapter(api_key="test-secret", transport=httpx.MockTransport(handler))
    res = adapter.complete("nvidia/nemotron-3.5-lightning:free", "How to reset?", 5.0)
    assert res.text == "Reset your password in settings."
    assert res.prompt_tokens == 12
    assert res.completion_tokens == 8
    assert res.total_tokens == 20
    assert res.reasoning_tokens == 3
    assert res.reported_cost == 0.0
    assert res.usage_estimated is False


def test_openrouter_success_without_usage_estimates() -> None:
    """Estimate token counts when usage is omitted."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "Short reply"}}]})

    adapter = OpenRouterAdapter(api_key="test-secret", transport=httpx.MockTransport(handler))
    res = adapter.complete("m1", "Hello there!", 5.0)
    assert res.usage_estimated is True
    assert res.prompt_tokens >= 1
    assert res.completion_tokens >= 1
    assert res.reported_cost is None


@pytest.mark.parametrize(
    "status_code,expected_kind",
    [
        (429, "rate_limit"),
        (401, "auth"),
        (403, "auth"),
        (500, "server"),
        (503, "server"),
    ],
)
def test_openrouter_http_error_mapping(status_code: int, expected_kind: str) -> None:
    """Map HTTP status codes to AdapterError kinds."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": "boom"})

    adapter = OpenRouterAdapter(api_key="test-secret", transport=httpx.MockTransport(handler))
    with pytest.raises(AdapterError) as exc_info:
        adapter.complete("m1", "hi", 5.0)
    assert exc_info.value.kind == expected_kind


def test_openrouter_timeout_and_malformed_body() -> None:
    """Map timeouts and malformed JSON/bodies."""
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_adapter = OpenRouterAdapter(
        api_key="test-secret", transport=httpx.MockTransport(timeout_handler)
    )
    with pytest.raises(AdapterError) as exc_info:
        timeout_adapter.complete("m1", "hi", 1.0)
    assert exc_info.value.kind == "timeout"

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    bad_adapter = OpenRouterAdapter(
        api_key="test-secret", transport=httpx.MockTransport(bad_json_handler)
    )
    with pytest.raises(AdapterError) as exc_info2:
        bad_adapter.complete("m1", "hi", 1.0)
    assert exc_info2.value.kind == "bad_response"


def test_openrouter_fetch_key_info_present_and_absent() -> None:
    """Parse free_model_daily_requests under data or top-level, or return None."""
    def present_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": {"free_model_daily_requests": {"limit": 50, "used": 7, "remaining": 43}}},
        )

    adapter1 = OpenRouterAdapter(
        api_key="test-secret", transport=httpx.MockTransport(present_handler)
    )
    assert adapter1.fetch_key_info() == {"limit": 50, "used": 7, "remaining": 43}

    def absent_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": {"label": "my-key"}})

    adapter2 = OpenRouterAdapter(
        api_key="test-secret", transport=httpx.MockTransport(absent_handler)
    )
    assert adapter2.fetch_key_info() is None


def test_openrouter_list_models() -> None:
    """List models returns data list from /models."""
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/models"
        return httpx.Response(200, json={"data": [{"id": "m1"}, {"id": "m2"}]})

    adapter = OpenRouterAdapter(api_key="test-secret", transport=httpx.MockTransport(handler))
    models = adapter.list_models()
    assert [m["id"] for m in models] == ["m1", "m2"]
