"""Reversible storage encoding for page-delimited extracted PDF text."""

from collections.abc import Sequence


PAGE_BREAK_SEPARATOR = "\n\uE000PDF_PAGE_BREAK\uE001\n"
PAGE_ESCAPE_CHARACTER = "\uE000"
PAGE_TEXT_ENCODING_PREFIX = "\uE000PDF_PAGE_TEXT_V1\uE001\n"
PAGE_TEXT_ENCODING_VERSION = 1


def _escape_page_text(text: str) -> str:
    escaped = []
    index = 0
    while index < len(text):
        if text.startswith(PAGE_BREAK_SEPARATOR, index):
            escaped.append(PAGE_ESCAPE_CHARACTER + "S")
            index += len(PAGE_BREAK_SEPARATOR)
        elif text[index] == PAGE_ESCAPE_CHARACTER:
            escaped.append(PAGE_ESCAPE_CHARACTER + "E")
            index += 1
        else:
            escaped.append(text[index])
            index += 1
    return "".join(escaped)


def _unescape_page_text(text: str) -> str:
    decoded = []
    index = 0
    while index < len(text):
        if text[index] != PAGE_ESCAPE_CHARACTER:
            decoded.append(text[index])
            index += 1
            continue
        if index + 1 >= len(text):
            raise ValueError("Stored page text has an incomplete escape sequence.")
        escape_code = text[index + 1]
        if escape_code == "E":
            decoded.append(PAGE_ESCAPE_CHARACTER)
        elif escape_code == "S":
            decoded.append(PAGE_BREAK_SEPARATOR)
        else:
            raise ValueError("Stored page text has an invalid escape sequence.")
        index += 2
    return "".join(decoded)


def serialize_page_texts(page_texts: Sequence[str]) -> str:
    """Encode pages while reserving raw separators for structural boundaries."""
    escaped_pages = [_escape_page_text(page_text) for page_text in page_texts]
    return PAGE_TEXT_ENCODING_PREFIX + PAGE_BREAK_SEPARATOR.join(escaped_pages)


def parse_stored_page_text(
    text: str, encoding_version: int | None = None
) -> list[tuple[int | None, str]]:
    """Decode explicitly versioned text; preserve legacy text regardless of its prefix."""
    if encoding_version is None:
        return [(None, text)]
    if encoding_version != PAGE_TEXT_ENCODING_VERSION:
        raise ValueError("Stored page text uses an unsupported encoding version.")
    if not text.startswith(PAGE_TEXT_ENCODING_PREFIX):
        raise ValueError("Stored page text is missing its encoding prefix.")

    encoded_pages = text[len(PAGE_TEXT_ENCODING_PREFIX) :].split(
        PAGE_BREAK_SEPARATOR
    )
    return [
        (page_number, _unescape_page_text(page_text))
        for page_number, page_text in enumerate(encoded_pages, start=1)
    ]


def sanitize_page_content(text: str) -> str:
    """Keep serialization control tokens out of chunks and model context."""
    sanitized = text.replace(PAGE_BREAK_SEPARATOR, " ")
    sanitized = sanitized.replace(PAGE_TEXT_ENCODING_PREFIX, " ")
    sanitized = sanitized.replace(PAGE_ESCAPE_CHARACTER + "E", " ")
    sanitized = sanitized.replace(PAGE_ESCAPE_CHARACTER + "S", " ")
    return sanitized.replace(PAGE_ESCAPE_CHARACTER, " ")
