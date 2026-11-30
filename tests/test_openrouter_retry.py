import httpx
import pytest

from app.services import openrouter
from app.services.openrouter import ProviderError


def _response(status_code, *, headers=None, json_body=None, text=None):
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response_args = {"headers": headers, "request": request}
    if json_body is not None:
        response_args["json"] = json_body
    elif text is not None:
        response_args["text"] = text
    return httpx.Response(status_code, **response_args)


def _setup_key(monkeypatch):
    monkeypatch.setattr(openrouter, "OPENROUTER_API_KEY", "test-retry-key")


def test_429_respects_retry_after_seconds(monkeypatch):
    _setup_key(monkeypatch)
    responses = iter(
        [
            _response(429, headers={"Retry-After": "2"}, json_body={"error": {"code": 429}}),
            _response(200, json_body={"choices": []}),
        ]
    )
    sleeps = []
    calls = []
    monkeypatch.setattr(openrouter.httpx, "post", lambda *a, **k: calls.append(1) or next(responses))
    monkeypatch.setattr(openrouter.time, "sleep", sleeps.append)

    result = openrouter.post_openrouter(
        "/chat/completions", {}, retry_rate_limits=True
    )

    assert result == {"choices": []}
    assert len(calls) == 2
    assert sleeps == [2.0]


def test_429_without_retry_after_uses_exponential_jitter(monkeypatch):
    _setup_key(monkeypatch)
    responses = iter(
        [
            _response(429, json_body={"error": {"code": 429}}),
            _response(429, json_body={"error": {"code": 429}}),
            _response(200, json_body={"choices": []}),
        ]
    )
    sleeps = []
    jitter_bounds = []
    monkeypatch.setattr(openrouter.httpx, "post", lambda *_a, **_k: next(responses))
    monkeypatch.setattr(openrouter.time, "sleep", sleeps.append)
    monkeypatch.setattr(
        openrouter.random,
        "uniform",
        lambda low, high: jitter_bounds.append((low, high)) or high,
    )

    openrouter.post_openrouter("/chat/completions", {}, retry_rate_limits=True)

    assert jitter_bounds == [(0.0, 0.5), (0.0, 1.0)]
    assert sleeps == [0.5, 1.0]


def test_rate_limit_retry_exhaustion_logs_safe_ids(monkeypatch, caplog):
    _setup_key(monkeypatch)
    calls = []

    def fake_post(*_args, **_kwargs):
        calls.append(1)
        return _response(
            429,
            headers={"x-request-id": "request-safe-123", "x-generation-id": "generation-safe-456"},
            json_body={"error": {"code": 429}},
        )

    sleeps = []
    monkeypatch.setattr(openrouter.httpx, "post", fake_post)
    monkeypatch.setattr(openrouter.time, "sleep", sleeps.append)
    monkeypatch.setattr(openrouter.random, "uniform", lambda _low, high: high)

    with pytest.raises(ProviderError) as error:
        openrouter.post_openrouter("/chat/completions", {}, retry_rate_limits=True)

    assert error.value.category == "rate_limited"
    assert error.value.status_code == 429
    assert len(calls) == openrouter.MAX_RATE_LIMIT_RETRIES + 1
    assert len(sleeps) == openrouter.MAX_RATE_LIMIT_RETRIES
    assert "request-safe-123" in caplog.text
    assert "generation-safe-456" in caplog.text
    assert "test-retry-key" not in caplog.text


def test_retry_after_over_delay_limit_stops_without_retry(monkeypatch):
    _setup_key(monkeypatch)
    calls = []
    sleeps = []
    monkeypatch.setattr(
        openrouter.httpx,
        "post",
        lambda *_a, **_k: calls.append(1)
        or _response(429, headers={"Retry-After": "9"}, json_body={"error": {"code": 429}}),
    )
    monkeypatch.setattr(openrouter.time, "sleep", sleeps.append)

    with pytest.raises(ProviderError) as error:
        openrouter.post_openrouter("/chat/completions", {}, retry_rate_limits=True)

    assert error.value.status_code == 429
    assert len(calls) == 1
    assert sleeps == []


def test_total_retry_duration_budget_is_enforced(monkeypatch):
    _setup_key(monkeypatch)
    calls = []
    sleeps = []
    now = [0.0]

    def fake_post(*_args, **_kwargs):
        calls.append(1)
        return _response(
            429,
            headers={"Retry-After": "8"},
            json_body={"error": {"code": 429}},
        )

    monkeypatch.setattr(openrouter.httpx, "post", fake_post)
    monkeypatch.setattr(openrouter.time, "monotonic", lambda: now[0])

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(openrouter.time, "sleep", fake_sleep)

    with pytest.raises(ProviderError) as error:
        openrouter.post_openrouter("/chat/completions", {}, retry_rate_limits=True)

    assert error.value.status_code == 429
    assert len(calls) == 2
    assert sleeps == [8.0]


def test_default_shared_client_does_not_retry_429(monkeypatch):
    _setup_key(monkeypatch)
    calls = []
    sleeps = []
    monkeypatch.setattr(
        openrouter.httpx,
        "post",
        lambda *_a, **_k: calls.append(1)
        or _response(429, json_body={"error": {"code": 429}}),
    )
    monkeypatch.setattr(openrouter.time, "sleep", sleeps.append)

    with pytest.raises(ProviderError) as error:
        openrouter.post_openrouter("/embeddings", {})

    assert error.value.status_code == 429
    assert len(calls) == 1
    assert sleeps == []


@pytest.mark.parametrize("status_code", [401, 403, 500])
def test_non_rate_limit_errors_are_not_retried(monkeypatch, status_code):
    _setup_key(monkeypatch)
    calls = []
    sleeps = []
    monkeypatch.setattr(
        openrouter.httpx,
        "post",
        lambda *_a, **_k: calls.append(1)
        or _response(status_code, json_body={"error": {"code": status_code}}),
    )
    monkeypatch.setattr(openrouter.time, "sleep", sleeps.append)

    with pytest.raises(ProviderError) as error:
        openrouter.post_openrouter("/chat/completions", {}, retry_rate_limits=True)

    assert error.value.category == "http_error"
    assert error.value.status_code == status_code
    assert len(calls) == 1
    assert sleeps == []


def test_malformed_success_response_is_not_retried(monkeypatch):
    _setup_key(monkeypatch)
    calls = []
    sleeps = []
    monkeypatch.setattr(
        openrouter.httpx,
        "post",
        lambda *_a, **_k: calls.append(1)
        or _response(200, text="not-json"),
    )
    monkeypatch.setattr(openrouter.time, "sleep", sleeps.append)

    with pytest.raises(ProviderError) as error:
        openrouter.post_openrouter("/chat/completions", {}, retry_rate_limits=True)

    assert error.value.category == "malformed_response"
    assert len(calls) == 1
    assert sleeps == []
