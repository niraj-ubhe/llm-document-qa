"""Select source chunks using conservative answer-to-passage token anchors."""

import re
from collections.abc import Sequence

from app.models import DocumentChunk


_TOKEN = re.compile(r"\b[a-z0-9]+(?::[a-z0-9]+)?\b", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?;])\s+")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could",
    "do", "does", "for", "from", "how", "i", "in", "is", "it", "may",
    "of", "on", "or", "the", "this", "to", "what", "when", "which",
    "who", "with",
}
_WEEKDAYS = {
    "mondays": "monday",
    "tuesdays": "tuesday",
    "wednesdays": "wednesday",
    "thursdays": "thursday",
    "fridays": "friday",
    "saturdays": "saturday",
    "sundays": "sunday",
}
_ABSTENTION_PHRASES = (
    "could not find",
    "not specified",
    "not found",
    "not mentioned",
    "does not specify",
    "doesn't specify",
)


def _terms(text: str) -> set[str]:
    return {
        _WEEKDAYS.get(token, token)
        for token in (match.group(0).casefold() for match in _TOKEN.finditer(text))
    }


def select_supporting_chunks(
    answer: str, retrieved_chunks: Sequence[DocumentChunk]
) -> list[DocumentChunk]:
    """Return unique retrieved chunks with the strongest lexical support per claim.

    Numeric and weekday terms act as exact anchors. Other terms are matched after
    removing common function words. This is a source-selection heuristic, not a
    proof of semantic entailment or claim-level citation.
    """
    normalized_answer = answer.casefold()
    if any(phrase in normalized_answer for phrase in _ABSTENTION_PHRASES):
        return []

    unique_chunks = []
    seen_ids = set()
    for chunk in retrieved_chunks:
        if chunk.id not in seen_ids:
            seen_ids.add(chunk.id)
            unique_chunks.append(chunk)
    if not unique_chunks:
        return []

    selected_ids = set()
    answer_sentences = [
        sentence.strip()
        for sentence in _SENTENCE.split(answer)
        if sentence.strip()
    ]
    for sentence in answer_sentences:
        sentence_terms = _terms(sentence)
        content_terms = sentence_terms - _STOP_WORDS
        anchors = {
            term
            for term in sentence_terms
            if re.fullmatch(r"\d+(?::\d+)?", term)
            or term in _WEEKDAYS.values()
        }
        if not content_terms:
            continue

        matches = []
        for chunk in unique_chunks:
            chunk_terms = _terms(chunk.text)
            if anchors and not anchors.issubset(chunk_terms):
                continue
            overlap = len(content_terms & chunk_terms)
            if overlap:
                matches.append((chunk, overlap))
        if not matches:
            return []

        strongest_overlap = max(overlap for _chunk, overlap in matches)
        selected_ids.update(
            chunk.id for chunk, overlap in matches if overlap == strongest_overlap
        )

    return [chunk for chunk in unique_chunks if chunk.id in selected_ids]
