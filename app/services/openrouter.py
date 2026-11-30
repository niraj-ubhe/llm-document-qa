"""Small HTTP boundary shared by OpenRouter embedding and reranking services."""

import json
import logging
import math
import random
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http import HTTPStatus

import httpx

from app.config import OPENROUTER_API_KEY, OPENROUTER_TIMEOUT_SECONDS

BASE_URL = "https://openrouter.ai/api/v1"
logger = logging.getLogger(__name__)
MAX_RATE_LIMIT_RETRIES = 2
MAX_RATE_LIMIT_DELAY_SECONDS = 8.0
MAX_RATE_LIMIT_RETRY_DURATION_SECONDS = 15.0
BASE_RATE_LIMIT_BACKOFF_SECONDS = 0.5
_DIAGNOSTIC_HEADERS = (
    "x-request-id",
    "x-generation-id",
    "retry-after",
    "x-ratelimit-limit",
    "x-ratelimit-remaining",
    "x-ratelimit-reset",
    "x-openrouter-provider",
    "x-openrouter-model-id",
    "server",
    "via",
    "cf-ray",
)
_SAFE_BODY_FIELDS = (
    "code",
    "type",
    "error_type",
    "provider_code",
    "provider_name",
    "param",
)


class ProviderError(Exception):
    """A safe-to-report error from provider configuration or communication."""

    def __init__(
        self,
        message: str,
        *,
        category: str = "provider_error",
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code


def _sanitize_log_message(message: str) -> str:
    """Keep log text short and remove credential-shaped strings."""
    cleaned = re.sub(r"[\r\n\t\x00-\x1f\x7f]+", " ", message).strip()
    if OPENROUTER_API_KEY:
        cleaned = cleaned.replace(OPENROUTER_API_KEY, "[redacted]")
    cleaned = re.sub(r"(?i)bearer\s+\S+", "Bearer [redacted]", cleaned)
    cleaned = re.sub(r"\b(?:sk-or-v1|sk)-[A-Za-z0-9_-]{8,}\b", "[redacted]", cleaned)
    return cleaned[:200] or "No provider message supplied."


def provider_failure(
    category: str,
    message: str,
    *,
    status_code: int | None = None,
) -> ProviderError:
    """Log a static/sanitized diagnostic and return a safe route-level error."""
    safe_message = _sanitize_log_message(message)
    logger.warning(
        "OpenRouter failure category=%s status_code=%s message=%s",
        category,
        status_code if status_code is not None else "n/a",
        safe_message,
    )
    return ProviderError(safe_message, category=category, status_code=status_code)


def log_pipeline_failure(stage: str, model_id: str, error: ProviderError) -> None:
    """Add safe pipeline context without logging request or response content."""
    logger.error(
        "OpenRouter pipeline failure stage=%s model=%s category=%s status_code=%s",
        stage,
        _sanitize_log_message(model_id),
        error.category,
        error.status_code if error.status_code is not None else "n/a",
    )


def _collect_request_text(value: object, field: str = "") -> list[str]:
    """Collect submitted strings so an upstream echo can be excluded from logs."""
    if isinstance(value, dict):
        return [
            text
            for key, item in value.items()
            if key != "model"
            for text in _collect_request_text(item, str(key))
        ]
    if isinstance(value, list):
        return [text for item in value for text in _collect_request_text(item, field)]
    if isinstance(value, str) and field != "model":
        return [value] if value else []
    return []


def _safe_diagnostic_value(value: object, request_text: list[str]) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    safe_value = _sanitize_log_message(str(value))
    lowered = safe_value.casefold()
    if any(
        text.casefold() in lowered or lowered in text.casefold()
        for text in request_text
        if text
    ):
        return None
    if not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,100}", safe_value):
        return None
    return safe_value


def _safe_error_body_summary(response: httpx.Response, payload: dict) -> dict:
    """Extract diagnostic fields only; never log free-form provider text or raw body."""
    try:
        body = response.json()
    except ValueError:
        return {"format": "non_json", "byte_length": len(response.content)}

    if not isinstance(body, dict):
        return {"format": "json_non_object"}

    error = body.get("error")
    error = error if isinstance(error, dict) else {}
    metadata = error.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    summary = {"format": "json_object"}
    request_text = _collect_request_text(payload)

    for field in _SAFE_BODY_FIELDS:
        value = error.get(field)
        if value is None:
            value = metadata.get(field)
        if value is None:
            value = body.get(field)
        safe_value = _safe_diagnostic_value(value, request_text)
        if safe_value is not None:
            summary[field] = safe_value

    message = error.get("message")
    if isinstance(message, str):
        lowered = message.lower()
        if re.search(r"\b(gone|permanently removed)\b", lowered):
            summary["message_category"] = "gone_or_removed"
        elif re.search(r"\b(deprecated|retired)\b", lowered):
            summary["message_category"] = "deprecated"
        elif re.search(r"\b(no provider|provider unavailable|no endpoint)\b", lowered):
            summary["message_category"] = "provider_unavailable"
        elif re.search(r"\b(rate limit|too many requests)\b", lowered):
            summary["message_category"] = "rate_limited"
        else:
            summary["message_category"] = "omitted_free_form_text"
    return summary


def _safe_error_headers(headers: httpx.Headers, payload: dict) -> dict[str, str]:
    """Return an allowlist of bounded diagnostic headers; ignore all others."""
    result = {}
    request_text = _collect_request_text(payload)
    for name in _DIAGNOSTIC_HEADERS:
        value = headers.get(name)
        if value:
            safe_value = _safe_diagnostic_value(value, request_text)
            if safe_value is not None:
                result[name] = safe_value[:120]
    return result


def _retry_after_seconds(value: str | None) -> float | None:
    """Parse Retry-After seconds or an HTTP date; return None if invalid."""
    if not value:
        return None
    try:
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0:
            return None
        return seconds
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())


def _log_rate_limit(
    response: httpx.Response,
    payload: dict,
    *,
    retry_number: int,
    delay_seconds: float | None,
) -> None:
    logger.warning(
        "OpenRouter rate limited status_code=429 retry=%s/%s delay_seconds=%s response_headers=%s",
        retry_number,
        MAX_RATE_LIMIT_RETRIES,
        f"{delay_seconds:.3f}" if delay_seconds is not None else "none",
        json.dumps(_safe_error_headers(response.headers, payload), sort_keys=True),
    )


def post_openrouter(
    path: str,
    payload: dict,
    *,
    timeout_seconds: float | None = None,
    retry_rate_limits: bool = False,
) -> dict:
    if not OPENROUTER_API_KEY:
        raise provider_failure(
            "configuration_error", "OpenRouter API key is not configured."
        )

    retries_made = 0
    retry_window_started: float | None = None
    while True:
        request_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else OPENROUTER_TIMEOUT_SECONDS
        )
        if retry_rate_limits and retries_made and retry_window_started is not None:
            remaining = MAX_RATE_LIMIT_RETRY_DURATION_SECONDS - (
                time.monotonic() - retry_window_started
            )
            if remaining <= 0:
                failure = provider_failure(
                    "rate_limited",
                    "OpenRouter rate-limit retry budget was exhausted.",
                    status_code=429,
                )
                raise failure from None
            request_timeout = min(request_timeout, remaining)

        try:
            response = httpx.post(
                f"{BASE_URL}{path}",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=request_timeout,
            )
            response.raise_for_status()
            body = response.json()
        except httpx.TimeoutException as error:
            failure = provider_failure(
                "timeout", f"OpenRouter request timed out ({type(error).__name__})."
            )
            raise failure from None
        except httpx.ConnectError as error:
            failure = provider_failure(
                "connection_error", f"Could not connect to OpenRouter ({type(error).__name__})."
            )
            raise failure from None
        except httpx.HTTPStatusError as error:
            error_response = error.response
            status_code = error_response.status_code
            if retry_rate_limits and status_code == 429:
                if retry_window_started is None:
                    retry_window_started = time.monotonic()

                retry_after = _retry_after_seconds(
                    error_response.headers.get("Retry-After")
                )
                if retry_after is None:
                    backoff_limit = min(
                        BASE_RATE_LIMIT_BACKOFF_SECONDS * (2**retries_made),
                        MAX_RATE_LIMIT_DELAY_SECONDS,
                    )
                    delay_seconds = random.uniform(0.0, backoff_limit)
                else:
                    delay_seconds = retry_after

                elapsed = time.monotonic() - retry_window_started
                can_retry = (
                    retries_made < MAX_RATE_LIMIT_RETRIES
                    and delay_seconds <= MAX_RATE_LIMIT_DELAY_SECONDS
                    and elapsed + delay_seconds
                    < MAX_RATE_LIMIT_RETRY_DURATION_SECONDS
                )
                next_retry = retries_made + 1
                _log_rate_limit(
                    error_response,
                    payload,
                    retry_number=next_retry if can_retry else retries_made,
                    delay_seconds=delay_seconds if can_retry else None,
                )
                if can_retry:
                    time.sleep(delay_seconds)
                    retries_made += 1
                    continue

                failure = provider_failure(
                    "rate_limited",
                    "OpenRouter rate-limit retry budget was exhausted.",
                    status_code=429,
                )
                raise failure from None

            # Existing embedding/reranking calls keep their single-attempt path.
            try:
                reason = HTTPStatus(status_code).phrase
            except ValueError:
                reason = "Provider returned an HTTP error."
            failure = provider_failure(
                "http_error", reason, status_code=status_code
            )
            logger.warning(
                "OpenRouter HTTP diagnostics status_code=%s body_summary=%s response_headers=%s",
                status_code,
                json.dumps(_safe_error_body_summary(error_response, payload), sort_keys=True),
                json.dumps(_safe_error_headers(error_response.headers, payload), sort_keys=True),
            )
            raise failure from None
        except httpx.RequestError as error:
            failure = provider_failure(
                "network_error", f"OpenRouter request failed ({type(error).__name__})."
            )
            raise failure from None
        except ValueError:
            failure = provider_failure(
                "malformed_response", "OpenRouter returned invalid JSON."
            )
            raise failure from None

        if not isinstance(body, dict):
            raise provider_failure(
                "malformed_response", "OpenRouter response must be a JSON object."
            )
        return body
