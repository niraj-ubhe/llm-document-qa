"""NVIDIA Nemotron reranking through OpenRouter's rerank endpoint."""

from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING

from app.config import MAX_RERANK_DOCUMENT_CHARS, OPENROUTER_RERANK_MODEL
from app.services.openrouter import ProviderError, log_pipeline_failure, post_openrouter

if TYPE_CHECKING:
    from app.models import DocumentChunk


def _rerank_candidates(
    query: str, candidates: list[tuple[DocumentChunk, float]], top_n: int
) -> list[tuple[DocumentChunk, float, float]]:
    if not candidates:
        return []
    limited = candidates[:20]
    payload = {
        "model": OPENROUTER_RERANK_MODEL,
        "query": query,
        "documents": [
            {"text": chunk.text[:MAX_RERANK_DOCUMENT_CHARS]}
            for chunk, _similarity in limited
        ],
        "top_n": min(top_n, len(limited)),
    }
    body = post_openrouter("/rerank", payload)
    results = body.get("results")
    if not isinstance(results, list):
        raise ProviderError("Reranking response is malformed.")

    reranked = []
    seen_indices = set()
    for item in results:
        if not isinstance(item, dict):
            raise ProviderError("Reranking response contains a malformed result.")
        index = item.get("index")
        score = item.get("relevance_score")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < len(limited)
            or index in seen_indices
            or isinstance(score, bool)
            or not isinstance(score, Real)
            or not math.isfinite(float(score))
        ):
            raise ProviderError("Reranking response contains an invalid result.")
        seen_indices.add(index)
        chunk, similarity = limited[index]
        reranked.append((chunk, similarity, float(score)))
    if not reranked:
        raise ProviderError("Reranking response did not include any results.")
    return reranked[:top_n]


def rerank_candidates(
    query: str, candidates: list[tuple[DocumentChunk, float]], top_n: int
) -> list[tuple[DocumentChunk, float, float]]:
    try:
        return _rerank_candidates(query, candidates, top_n)
    except ProviderError as error:
        log_pipeline_failure("reranking", OPENROUTER_RERANK_MODEL, error)
        raise
