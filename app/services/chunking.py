"""Split extracted text while preferring paragraph and sentence boundaries."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import re
from collections.abc import Sequence

from app.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.services.page_text import parse_stored_page_text, sanitize_page_content

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n+")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])[\"'”’)}\]]*\s+")
_TOKEN = re.compile(r"\S+")


@dataclass(frozen=True)
class PageChunk:
    text: str
    page_number: int | None


def chunk_pages(
    pages: Sequence[tuple[int | None, str]],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[PageChunk]:
    """Chunk each page independently so every new chunk has one exact page."""
    return [
        PageChunk(text=chunk, page_number=page_number)
        for page_number, text in pages
        for chunk in chunk_text(
            sanitize_page_content(text),
            chunk_size=chunk_size,
            overlap=overlap,
        )
    ]


def chunk_stored_text_pages(
    text: str,
    encoding_version: int | None = None,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[PageChunk]:
    """Reprocess page-delimited text; legacy plain text keeps page_number=None."""
    pages = parse_stored_page_text(text, encoding_version=encoding_version)
    return chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)


def _last_boundary_before(
    boundaries: list[int], start: int, limit: int
) -> int | None:
    index = bisect_right(boundaries, limit) - 1
    if index >= 0 and boundaries[index] > start:
        return boundaries[index]
    return None


def _next_boundary_at_or_after(
    boundaries: list[int], target: int, end: int
) -> int | None:
    index = bisect_left(boundaries, target)
    if index < len(boundaries) and boundaries[index] < end:
        return boundaries[index]
    return None


def _normalized_paragraphs(text: str) -> list[str]:
    """Treat blank lines as paragraph breaks and wrapped lines as one paragraph."""
    return [
        " ".join(paragraph.split())
        for paragraph in _PARAGRAPH_BREAK.split(text.strip())
        if paragraph.strip()
    ]


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Return ordered, paragraph-aware chunks with bounded contextual overlap.

    Paragraphs that fit are kept together. Long paragraphs may break at sentence
    boundaries; whitespace and hard character boundaries are fallbacks for long
    sentences and unbroken strings.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")
    if not text or not text.strip():
        return []

    paragraphs = _normalized_paragraphs(text)
    if not paragraphs:
        return []

    pieces: list[str] = []
    paragraph_starts: list[int] = []
    sentence_starts: list[int] = []
    word_starts: list[int] = []
    word_ends: list[int] = []
    length = 0

    for index, paragraph in enumerate(paragraphs):
        if index:
            pieces.append("\n\n")
            length += 2
            paragraph_starts.append(length)

        paragraph_start = length
        pieces.append(paragraph)
        sentence_starts.extend(
            paragraph_start + match.end()
            for match in _SENTENCE_BREAK.finditer(paragraph)
        )
        word_starts.extend(
            paragraph_start + match.start() for match in _TOKEN.finditer(paragraph)
        )
        word_ends.extend(
            paragraph_start + match.end() for match in _TOKEN.finditer(paragraph)
        )
        length += len(paragraph)

    normalized_text = "".join(pieces)
    preferred_starts = sorted(set(paragraph_starts + sentence_starts))
    token_spans = [(match.start(), match.end()) for match in _TOKEN.finditer(normalized_text)]
    chunks: list[str] = []
    start = 0

    while start < len(normalized_text):
        limit = min(start + chunk_size, len(normalized_text))
        if limit == len(normalized_text):
            end = limit
        else:
            # Prefer ending a paragraph. If that cannot fit, keep a long
            # paragraph coherent by ending at a sentence, then a word boundary.
            safe_end = (
                _last_boundary_before(paragraph_starts, start, limit)
                or _last_boundary_before(sentence_starts, start, limit)
                or _last_boundary_before(word_ends, start, limit)
                or _last_boundary_before(word_starts, start, limit)
            )
            if safe_end is not None:
                end = safe_end
            else:
                # A hard character cut is valid only inside an unbroken token
                # whose original length is greater than the configured limit.
                long_token = next(
                    (
                        (token_start, token_end)
                        for token_start, token_end in token_spans
                        if token_start <= start < token_end
                        and token_end - token_start > chunk_size
                    ),
                    None,
                )
                if long_token is None:
                    raise RuntimeError(
                        "Could not find a safe chunk boundary for a normal token."
                    )
                end = limit

        chunk = normalized_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized_text):
            break

        # Keep configured overlap when it is reasonable for this short chunk;
        # cap it at half the just-emitted text to prevent repeated tiny chunks.
        actual_overlap = min(overlap, (end - start) // 2)
        target = end - actual_overlap
        next_start = _next_boundary_at_or_after(preferred_starts, target, end)
        if next_start is None:
            next_start = _next_boundary_at_or_after(word_starts, target, end)
        if next_start is None:
            # Retain character overlap only while cutting a token that itself
            # exceeds the configured chunk size. For normal words, skip overlap
            # if it would require starting in the middle of a word.
            is_long_token_split = any(
                token_start < end < token_end
                and token_end - token_start > chunk_size
                for token_start, token_end in token_spans
            )
            next_start = target if is_long_token_split else end
        start = max(start + 1, next_start)

    return chunks
