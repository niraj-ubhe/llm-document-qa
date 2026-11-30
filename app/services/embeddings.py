"""Generate and validate text vectors using OpenRouter's embeddings endpoint."""

import math
from numbers import Real

from app.config import EMBEDDING_DIMENSIONS, OPENROUTER_EMBEDDING_MODEL
from app.services.openrouter import (
    ProviderError,
    log_pipeline_failure,
    post_openrouter,
    provider_failure,
)


def validate_embedding(value: object) -> list[float]:
    if not isinstance(value, list) or len(value) != EMBEDDING_DIMENSIONS:
        received = len(value) if isinstance(value, list) else "non-list"
        raise provider_failure(
            "malformed_embedding",
            f"Embedding vector length mismatch: expected {EMBEDDING_DIMENSIONS}, received {received}.",
        )
    if any(isinstance(item, bool) or not isinstance(item, Real) for item in value):
        raise provider_failure(
            "malformed_embedding", "Embedding vector contains non-numeric values."
        )
    vector = [float(item) for item in value]
    if not all(math.isfinite(item) for item in vector):
        raise provider_failure(
            "malformed_embedding", "Embedding vector contains non-finite values."
        )
    return vector


def _embed_batch(texts: list[str]) -> list[list[float]]:
    body = post_openrouter(
        "/embeddings",
        {"model": OPENROUTER_EMBEDDING_MODEL, "input": texts},
    )
    data = body.get("data")
    if not isinstance(data, list) or len(data) != len(texts):
        raise provider_failure(
            "malformed_embedding",
            "Embedding response item count did not match the submitted batch.",
        )

    indexed: list[list[float] | None] = [None] * len(texts)
    for item in data:
        if not isinstance(item, dict):
            raise provider_failure(
                "malformed_embedding", "Embedding response contains a malformed item."
            )
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(texts):
            raise provider_failure(
                "malformed_embedding", "Embedding response contains an invalid item index."
            )
        if indexed[index] is not None:
            raise provider_failure(
                "malformed_embedding", "Embedding response contains a duplicate item index."
            )
        indexed[index] = validate_embedding(item.get("embedding"))
    if any(vector is None for vector in indexed):
        raise provider_failure(
            "malformed_embedding", "Embedding response is missing one or more vectors."
        )
    return [vector for vector in indexed if vector is not None]


def _embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed inputs in modest batches while preserving their original order."""
    batch_size = 32
    vectors = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(_embed_batch(texts[start : start + batch_size]))
    return vectors


def embed_texts(texts: list[str]) -> list[list[float]]:
    try:
        return _embed_texts(texts)
    except ProviderError as error:
        log_pipeline_failure("embedding", OPENROUTER_EMBEDDING_MODEL, error)
        raise


def embed_text(text: str) -> list[float]:
    return embed_texts([text])[0]
