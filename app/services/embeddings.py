"""Generate and validate text vectors using Cloudflare Workers AI."""

import logging
import math
import re
from numbers import Real
from typing import Literal

import httpx

from app.config import (
    CLOUDFLARE_ACCOUNT_ID,
    CLOUDFLARE_API_TOKEN,
    CLOUDFLARE_EMBEDDING_MODEL,
    EMBEDDING_DIMENSIONS,
    OPENROUTER_TIMEOUT_SECONDS,
)
from app.services.openrouter import ProviderError

logger = logging.getLogger(__name__)
BASE_URL = "https://api.cloudflare.com/client/v4/accounts"
EmbeddingInputType = Literal["document", "query"]


def validate_embedding(value: object) -> list[float]:
    if not isinstance(value, list) or len(value) != EMBEDDING_DIMENSIONS:
        received = len(value) if isinstance(value, list) else "non-list"
        raise ProviderError(
            f"Embedding vector length mismatch: expected {EMBEDDING_DIMENSIONS}, received {received}.",
            category="malformed_embedding",
        )
    if any(isinstance(item, bool) or not isinstance(item, Real) for item in value):
        raise ProviderError("Embedding vector contains non-numeric values.", category="malformed_embedding")
    vector = [float(item) for item in value]
    if not all(math.isfinite(item) for item in vector):
        raise ProviderError("Embedding vector contains non-finite values.", category="malformed_embedding")
    return vector


def _prepare_input(text: str, input_type: EmbeddingInputType) -> str:
    if input_type == "document":
        return f"title: none | text: {text}"
    if input_type == "query":
        return f"task: search result | query: {text}"
    raise ValueError("input_type must be 'document' or 'query'.")


def _cloudflare_error_details(response: httpx.Response, submitted: list[str]) -> tuple[str, str]:
    """Extract only bounded Cloudflare error fields, redacting credentials and inputs."""
    try:
        body = response.json()
    except ValueError:
        return "unavailable", "Non-JSON provider error response."
    if not isinstance(body, dict):
        return "unavailable", "Malformed provider error response."

    error = body.get("error")
    if not isinstance(error, dict):
        errors = body.get("errors")
        error = errors[0] if isinstance(errors, list) and errors and isinstance(errors[0], dict) else {}
    code = error.get("code", "unavailable")
    code = str(code) if isinstance(code, (str, int)) and not isinstance(code, bool) else "unavailable"
    code = code[:64] if re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", code) else "unavailable"

    message = error.get("message")
    if not isinstance(message, str):
        return code, "No provider message supplied."
    safe = re.sub(r"[\r\n\t\x00-\x1f\x7f]+", " ", message).strip()
    for text in sorted(set(submitted), key=len, reverse=True):
        if text:
            safe = safe.replace(text, "[submitted text redacted]")
    if CLOUDFLARE_API_TOKEN:
        safe = safe.replace(CLOUDFLARE_API_TOKEN, "[redacted]")
    safe = re.sub(r"(?i)bearer\s+\S+", "Bearer [redacted]", safe)
    safe = re.sub(r"\b(?:sk-or-v1|sk|api[_-]?key|token)[-_=: ]+[A-Za-z0-9._-]{8,}\b", "[credential redacted]", safe, flags=re.IGNORECASE)
    safe = re.sub(r"(?i)(password|secret|api_key|token)=([^&\s]+)", r"\1=[redacted]", safe)
    return code, (safe[:200] or "No provider message supplied.")


def _reject_embedding_response(body: object, reason: str) -> ProviderError:
    """Log response structure only; never log vector or submitted text values."""
    response_type = type(body).__name__
    known_top_level_fields = ("success", "result", "data", "shape", "errors", "messages")
    present_fields = [field for field in known_top_level_fields if isinstance(body, dict) and field in body]
    result = body.get("result") if isinstance(body, dict) else None
    result_type = type(result).__name__
    result_fields = [field for field in ("data", "shape") if isinstance(result, dict) and field in result]
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list) and isinstance(result, dict):
        data = result.get("data")
    item = data[0] if isinstance(data, list) and data else None
    item_fields = [field for field in ("index", "embedding", "object") if isinstance(item, dict) and field in item]
    vector = item.get("embedding") if isinstance(item, dict) else item
    logger.warning(
        "Cloudflare embedding response rejected reason=%s response_type=%s "
        "known_top_level_fields=%s result_type=%s result_fields=%s "
        "data_type=%s data_count=%s first_item_type=%s first_item_fields=%s "
        "vector_type=%s vector_length=%s",
        reason,
        response_type,
        ",".join(present_fields) or "none",
        result_type,
        ",".join(result_fields) or "none",
        type(data).__name__,
        len(data) if isinstance(data, list) else "n/a",
        type(item).__name__,
        ",".join(item_fields) or "none",
        type(vector).__name__,
        len(vector) if isinstance(vector, list) else "n/a",
    )
    return ProviderError("Cloudflare returned a malformed embedding response.", category="malformed_embedding")


def _parse_embedding_response(body: object, expected_count: int) -> list[list[float]]:
    """Parse documented Workers AI REST and model-specific response shapes."""

    def parse_indexed_items(data: list[object], response_format: str) -> list[list[float]]:
        ordered_vectors: list[list[float] | None] = [None] * expected_count
        for item in data:
            if not isinstance(item, dict):
                raise _reject_embedding_response(body, f"{response_format}_item_type")
            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < expected_count:
                raise _reject_embedding_response(body, f"{response_format}_index_invalid")
            if ordered_vectors[index] is not None:
                raise _reject_embedding_response(body, f"{response_format}_index_duplicate")
            try:
                ordered_vectors[index] = validate_embedding(item.get("embedding"))
            except ProviderError as error:
                raise _reject_embedding_response(
                    body, f"{response_format}_vector_validation:{error}"
                ) from None
        if any(vector is None for vector in ordered_vectors):
            raise _reject_embedding_response(body, f"{response_format}_index_missing")
        return [vector for vector in ordered_vectors if vector is not None]

    result = body.get("result") if isinstance(body, dict) else None
    if isinstance(result, dict):
        # The account REST API reference documents this envelope with
        # result.data as vector rows. Some native responses use indexed
        # embedding objects here, while others return bare vector rows.
        data = result.get("data")
        if not isinstance(data, list) or len(data) != expected_count:
            raise _reject_embedding_response(body, "rest_result_data_count_or_type")
        shape = result.get("shape")
        if shape is not None and shape != [expected_count, EMBEDDING_DIMENSIONS]:
            raise _reject_embedding_response(body, "rest_result_shape_mismatch")
        if any(isinstance(item, dict) for item in data):
            return parse_indexed_items(data, "rest_result")
        try:
            return [validate_embedding(vector) for vector in data]
        except ProviderError as error:
            raise _reject_embedding_response(body, f"rest_result_vector_validation:{error}") from None

    # The EmbeddingGemma model page also documents top-level OpenAI-style
    # data entries containing index and embedding fields.
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list) or len(data) != expected_count:
        raise _reject_embedding_response(body, "indexed_data_count_or_type")
    return parse_indexed_items(data, "indexed_data")


def _embed_batch(texts: list[str], input_type: EmbeddingInputType) -> list[list[float]]:
    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        raise ProviderError("Cloudflare Workers AI credentials are not configured.", category="configuration_error")
    url = f"{BASE_URL}/{CLOUDFLARE_ACCOUNT_ID}/ai/run/{CLOUDFLARE_EMBEDDING_MODEL}"
    prepared_inputs = [_prepare_input(text, input_type) for text in texts]
    try:
        response = httpx.post(
            url,
            headers={"Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}", "Content-Type": "application/json"},
            json={"input": prepared_inputs, "dimensions": EMBEDDING_DIMENSIONS},
            timeout=OPENROUTER_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        body = response.json()
    except httpx.TimeoutException as error:
        raise ProviderError(f"Cloudflare embedding request timed out ({type(error).__name__}).", category="timeout") from None
    except httpx.HTTPStatusError as error:
        error_code, safe_message = _cloudflare_error_details(error.response, [*texts, *prepared_inputs])
        logger.warning("Cloudflare embeddings HTTP error status_code=%s provider_code=%s message=%s", error.response.status_code, error_code, safe_message)
        raise ProviderError(f"Cloudflare embedding request failed with HTTP {error.response.status_code}.", category="http_error", status_code=error.response.status_code) from None
    except httpx.RequestError as error:
        raise ProviderError(f"Cloudflare embedding request failed ({type(error).__name__}).", category="network_error") from None
    except ValueError:
        raise ProviderError("Cloudflare returned invalid embedding JSON.", category="malformed_response") from None

    return _parse_embedding_response(body, len(texts))


def embed_texts(texts: list[str], *, input_type: EmbeddingInputType = "document") -> list[list[float]]:
    """Embed document chunks or search queries in ordered batches."""
    vectors = []
    try:
        for start in range(0, len(texts), 32):
            vectors.extend(_embed_batch(texts[start : start + 32], input_type))
        return vectors
    except ProviderError as error:
        logger.error("Embedding pipeline failed provider=cloudflare model=%s category=%s status_code=%s", CLOUDFLARE_EMBEDDING_MODEL, error.category, error.status_code or "n/a")
        raise


def embed_text(text: str, *, input_type: EmbeddingInputType = "document") -> list[float]:
    return embed_texts([text], input_type=input_type)[0]
