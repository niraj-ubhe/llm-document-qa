"""Safely compare the two configured Nemotron embedding endpoints."""

from __future__ import annotations

import json
import math
import re
import sys
from numbers import Real
from pathlib import Path

import httpx

# Allow direct execution as `python scripts/diagnose_embeddings.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    EMBEDDING_DIMENSIONS,
    OPENROUTER_API_KEY,
    OPENROUTER_TIMEOUT_SECONDS,
)


ENDPOINT = "https://openrouter.ai/api/v1/embeddings"
TEST_INPUT = "The company provides 18 days of annual paid leave to full-time employees."
MODELS = (
    "nvidia/nemotron-3-embed-1b:free",
    "nvidia/nemotron-3.5-embed-1b:free",
)
SAFE_ERROR_FIELDS = ("code", "type", "error_type", "provider_code", "provider_name")
SAFE_HEADERS = ("x-request-id", "x-generation-id", "cf-ray")


def safe_label(value: object) -> str | None:
    """Keep only short machine-readable labels; never emit free-form provider text."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    original = str(value)
    if OPENROUTER_API_KEY and OPENROUTER_API_KEY in original:
        return None
    if re.search(r"(?i)bearer\s+\S+|\bsk-or-v1-[A-Za-z0-9_-]{8,}\b", original):
        return None
    label = original[:100]
    if re.fullmatch(r"[A-Za-z0-9_.:/-]{1,100}", label):
        return label
    return None


def error_metadata(response: httpx.Response) -> dict[str, str | int]:
    """Extract a small allowlist from the provider error body, not the raw body."""
    try:
        body = response.json()
    except ValueError:
        return {}
    if not isinstance(body, dict):
        return {}

    error = body.get("error")
    if not isinstance(error, dict):
        error = {}
    metadata = error.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}

    result: dict[str, str | int] = {}
    for field in SAFE_ERROR_FIELDS:
        value = error.get(field, metadata.get(field, body.get(field)))
        label = safe_label(value)
        if label is not None:
            result[field] = int(label) if field == "code" and label.isdigit() else label
    return result


def inspect_success(response: httpx.Response) -> dict[str, object]:
    """Validate returned embedding data without printing the vector itself."""
    try:
        body = response.json()
    except ValueError:
        return {"response_model_id": None, "vector_dimensions": None, "valid_numeric_values": False}
    if not isinstance(body, dict):
        return {"response_model_id": None, "vector_dimensions": None, "valid_numeric_values": False}

    model_id = safe_label(body.get("model"))
    data = body.get("data")
    vector = data[0].get("embedding") if isinstance(data, list) and data and isinstance(data[0], dict) else None
    dimensions = len(vector) if isinstance(vector, list) else None
    valid = (
        isinstance(vector, list)
        and all(
            not isinstance(item, bool)
            and isinstance(item, Real)
            and math.isfinite(float(item))
            for item in vector
        )
    )
    return {
        "response_model_id": model_id,
        "vector_dimensions": dimensions,
        "valid_numeric_values": valid,
    }


def test_model(model_id: str) -> dict[str, object]:
    """Make one request and return only non-secret diagnostic fields."""
    result: dict[str, object] = {
        "model_id": model_id,
        "http_status": None,
        "succeeded": False,
        "embedding_valid": False,
        "response_model_id": None,
        "vector_dimensions": None,
        "valid_numeric_values": False,
        "dimension_matches_config": None,
        "provider_error_metadata": {},
        "request_or_generation_id": {},
        "transport_error": None,
    }
    try:
        response = httpx.post(
            ENDPOINT,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json={"model": model_id, "input": [TEST_INPUT]},
            timeout=OPENROUTER_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as error:
        result["transport_error"] = type(error).__name__
        return result
    except httpx.RequestError as error:
        result["transport_error"] = type(error).__name__
        return result

    result["http_status"] = response.status_code
    result["request_or_generation_id"] = {
        name: value[:120]
        for name in SAFE_HEADERS
        if (value := safe_label(response.headers.get(name))) is not None
    }
    if not response.is_success:
        result["provider_error_metadata"] = error_metadata(response)
        return result

    result.update(inspect_success(response))
    result["succeeded"] = True
    result["embedding_valid"] = (
        result["vector_dimensions"] == EMBEDDING_DIMENSIONS
        and result["valid_numeric_values"] is True
    )
    result["dimension_matches_config"] = result["vector_dimensions"] == EMBEDDING_DIMENSIONS
    return result


def main() -> None:
    if not OPENROUTER_API_KEY:
        print(json.dumps({"error": "OPENROUTER_API_KEY is not configured."}, indent=2))
        raise SystemExit(2)

    # Sequential independent calls: both use the same fixed text and request shape.
    results = [test_model(model_id) for model_id in MODELS]
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
