"""Make one small, secret-safe OpenRouter generation request per model."""

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx

# Allow direct execution as `python scripts/diagnose_generation_models.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import OPENROUTER_API_KEY


ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
TEST_CASE = {
    "context": "The fictional company allows remote work on Tuesdays.",
    "question": "Which day does the policy allow remote work?",
}
MODELS = [
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3.5-lightning:free",
    "baidu/ernie-5.5-flash-preview:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
]
ROUTING_MODEL = "baidu/ernie-5.5-flash-preview:free"
ROUTING_PREFERENCES = {"order": ["baidu"], "allow_fallbacks": False}
TIMEOUT_SECONDS = 35


def _safe_identifier(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    value = value[:120]
    return value if re.fullmatch(r"[A-Za-z0-9_.:/-]+", value) else None


def _request_body(model: str, *, provider: dict | None = None) -> dict:
    messages = [
        {
            "role": "system",
            "content": "Answer using only the supplied context. Give a short answer.",
        },
        {
            "role": "user",
            "content": (
                f"Context: {TEST_CASE['context']}\n"
                f"Question: {TEST_CASE['question']}"
            ),
        },
    ]
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 80,
    }
    if provider is not None:
        body["provider"] = provider
    return body


def _provider_error_metadata(body: object) -> dict[str, str]:
    if not isinstance(body, dict):
        return {}
    error = body.get("error")
    if not isinstance(error, dict):
        return {}
    metadata = error.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    # These are provider identifiers/codes only; free-form error text is omitted.
    result = {}
    for name in ("provider_name", "provider_code", "code", "type"):
        value = metadata.get(name, error.get(name))
        if isinstance(value, (str, int)) and not isinstance(value, bool):
            safe_value = _safe_identifier(str(value))
            if safe_value is not None:
                result[name] = safe_value[:100]
    return result


def _valid_answer(body: object) -> bool:
    if not isinstance(body, dict):
        return False
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return False
    answer = message.get("content")
    return isinstance(answer, str) and "tuesday" in answer.casefold()


def _result_for_response(
    model: str,
    response: httpx.Response,
    elapsed_ms: int,
    *,
    routing_test: bool,
) -> dict:
    try:
        body = response.json()
    except ValueError:
        body = None

    error_meta = _provider_error_metadata(body)
    status = response.status_code
    if status == 429:
        failure = (
            "upstream_provider_rate_limit"
            if error_meta.get("provider_name")
            else "openrouter_or_unspecified_rate_limit"
        )
    elif status >= 400:
        failure = "http_error"
    elif not isinstance(body, dict):
        failure = "malformed_json_response"
    elif not _valid_answer(body):
        failure = "invalid_or_unexpected_answer"
    else:
        failure = None

    headers = response.headers
    return {
        "model_id": model,
        "http_status": status,
        "succeeded": status < 400 and failure is None,
        "failure_category": failure,
        "response_model": _safe_identifier(body.get("model"))
        if isinstance(body, dict)
        else None,
        "provider": _safe_identifier(body.get("provider"))
        if isinstance(body, dict)
        else None,
        "provider_error_metadata": error_meta,
        "generation_id": _safe_identifier(body.get("id"))
        if isinstance(body, dict)
        else None,
        "request_id": _safe_identifier(headers.get("x-request-id")),
        "latency_ms": elapsed_ms,
        "valid_answer": _valid_answer(body),
        "routing_test": routing_test,
        "routing_preferences": ROUTING_PREFERENCES if routing_test else None,
    }


def test_model(model: str, *, routing_test: bool = False) -> dict:
    if not OPENROUTER_API_KEY:
        return {
            "model_id": model,
            "succeeded": False,
            "failure_category": "missing_openrouter_api_key",
            "routing_test": routing_test,
        }

    started = time.perf_counter()
    try:
        response = httpx.post(
            ENDPOINT,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json=_request_body(
                model,
                provider=ROUTING_PREFERENCES if routing_test else None,
            ),
            timeout=TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException:
        return {
            "model_id": model,
            "succeeded": False,
            "failure_category": "request_timeout",
            "routing_test": routing_test,
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }
    except httpx.RequestError as error:
        # Exception text can contain request details, so report only its class.
        return {
            "model_id": model,
            "succeeded": False,
            "failure_category": "network_error",
            "network_error_type": type(error).__name__,
            "routing_test": routing_test,
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }

    elapsed_ms = round((time.perf_counter() - started) * 1000)
    return _result_for_response(
        model, response, elapsed_ms, routing_test=routing_test
    )


def main() -> None:
    results = [test_model(model) for model in MODELS]
    results.append(test_model(ROUTING_MODEL, routing_test=True))
    print(json.dumps({"results": results}, indent=2))


if __name__ == "__main__":
    main()
