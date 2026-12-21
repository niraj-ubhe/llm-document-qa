"""Generate and validate text vectors using Cloudflare Workers AI."""

import logging
import math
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


def _embed_batch(texts: list[str], input_type: EmbeddingInputType) -> list[list[float]]:
    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        raise ProviderError("Cloudflare Workers AI credentials are not configured.", category="configuration_error")
    url = f"{BASE_URL}/{CLOUDFLARE_ACCOUNT_ID}/ai/v1/embeddings"
    try:
        response = httpx.post(
            url,
            headers={"Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}", "Content-Type": "application/json"},
            json={"model": CLOUDFLARE_EMBEDDING_MODEL, "input": [_prepare_input(text, input_type) for text in texts]},
            timeout=OPENROUTER_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        body = response.json()
    except httpx.TimeoutException as error:
        raise ProviderError(f"Cloudflare embedding request timed out ({type(error).__name__}).", category="timeout") from None
    except httpx.HTTPStatusError as error:
        raise ProviderError(f"Cloudflare embedding request failed with HTTP {error.response.status_code}.", category="http_error", status_code=error.response.status_code) from None
    except httpx.RequestError as error:
        raise ProviderError(f"Cloudflare embedding request failed ({type(error).__name__}).", category="network_error") from None
    except ValueError:
        raise ProviderError("Cloudflare returned invalid embedding JSON.", category="malformed_response") from None

    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list) or len(data) != len(texts):
        raise ProviderError("Embedding response item count did not match the submitted batch.", category="malformed_embedding")
    indexed: list[list[float] | None] = [None] * len(texts)
    for item in data:
        if not isinstance(item, dict):
            raise ProviderError("Embedding response contains a malformed item.", category="malformed_embedding")
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(texts) or indexed[index] is not None:
            raise ProviderError("Embedding response contains an invalid or duplicate item index.", category="malformed_embedding")
        indexed[index] = validate_embedding(item.get("embedding"))
    if any(vector is None for vector in indexed):
        raise ProviderError("Embedding response is missing one or more vectors.", category="malformed_embedding")
    return [vector for vector in indexed if vector is not None]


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
