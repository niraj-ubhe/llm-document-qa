"""Prototype cosine search over the small set of vectors loaded from SQL."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.models import DocumentChunk


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        raise ValueError("Vectors must have the same non-zero dimension.")
    if any(not math.isfinite(value) for value in left + right):
        raise ValueError("Vectors must contain finite values.")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        raise ValueError("Cosine similarity is undefined for a zero vector.")
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def rank_candidates(
    chunks: list[DocumentChunk], query_embedding: list[float], limit: int
) -> list[tuple[DocumentChunk, float]]:
    ranked = []
    for chunk in chunks:
        if chunk.embedding is None:
            continue
        try:
            score = cosine_similarity(query_embedding, chunk.embedding)
        except (TypeError, ValueError):
            # Bad legacy rows are not searchable; they can be repaired by backfill.
            continue
        ranked.append((chunk, score))
    ranked.sort(key=lambda result: result[1], reverse=True)
    return ranked[:limit]
