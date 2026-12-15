import pytest

from app.services.chunking import chunk_pages, chunk_stored_text_pages
from app.services.generation import _build_messages
from app.services.page_text import (
    PAGE_BREAK_SEPARATOR,
    PAGE_ESCAPE_CHARACTER,
    PAGE_TEXT_ENCODING_PREFIX,
    PAGE_TEXT_ENCODING_VERSION,
    parse_stored_page_text,
    serialize_page_texts,
)


@pytest.mark.parametrize(
    "page_text",
    [
        f"before{PAGE_BREAK_SEPARATOR}after",
        f"before{PAGE_ESCAPE_CHARACTER}after",
        f"before{PAGE_ESCAPE_CHARACTER}{PAGE_BREAK_SEPARATOR}after",
    ],
)
def test_page_encoding_round_trips_separator_and_escape_content(page_text):
    serialized = serialize_page_texts([page_text])

    assert serialized.startswith(PAGE_TEXT_ENCODING_PREFIX)
    assert PAGE_BREAK_SEPARATOR not in serialized[len(PAGE_TEXT_ENCODING_PREFIX) :]
    assert parse_stored_page_text(
        serialized, encoding_version=PAGE_TEXT_ENCODING_VERSION
    ) == [(1, page_text)]

    chunks = chunk_pages(
        parse_stored_page_text(
            serialized, encoding_version=PAGE_TEXT_ENCODING_VERSION
        ),
        chunk_size=500,
    )
    assert len(chunks) == 1
    assert PAGE_BREAK_SEPARATOR not in chunks[0].text
    assert PAGE_ESCAPE_CHARACTER not in chunks[0].text


def test_multiple_pages_with_marker_like_content_keep_correct_page_numbers():
    source_pages = [
        f"first {PAGE_BREAK_SEPARATOR} literal",
        f"second {PAGE_ESCAPE_CHARACTER} literal",
        f"third {PAGE_TEXT_ENCODING_PREFIX} literal",
    ]
    serialized = serialize_page_texts(source_pages)

    assert parse_stored_page_text(
        serialized, encoding_version=PAGE_TEXT_ENCODING_VERSION
    ) == [
        (1, source_pages[0]),
        (2, source_pages[1]),
        (3, source_pages[2]),
    ]
    chunks = chunk_stored_text_pages(
        serialized, encoding_version=PAGE_TEXT_ENCODING_VERSION, chunk_size=500
    )
    assert [chunk.page_number for chunk in chunks] == [1, 2, 3]
    assert all(PAGE_BREAK_SEPARATOR not in chunk.text for chunk in chunks)
    assert all(PAGE_ESCAPE_CHARACTER not in chunk.text for chunk in chunks)
    user_prompt = _build_messages("question", [chunk.text for chunk in chunks])[1][
        "content"
    ]
    assert PAGE_BREAK_SEPARATOR not in user_prompt
    assert PAGE_ESCAPE_CHARACTER not in user_prompt
    assert PAGE_TEXT_ENCODING_PREFIX not in user_prompt


def test_repeated_serialization_and_reprocessing_are_stable():
    pages = [f"p1 {PAGE_BREAK_SEPARATOR}", f"{PAGE_ESCAPE_CHARACTER} p2"]
    serialized = serialize_page_texts(pages)

    for _ in range(3):
        parsed = parse_stored_page_text(
            serialized, encoding_version=PAGE_TEXT_ENCODING_VERSION
        )
        assert [text for _page_number, text in parsed] == pages
        assert serialize_page_texts([text for _page_number, text in parsed]) == serialized
        chunks = chunk_stored_text_pages(
            serialized, encoding_version=PAGE_TEXT_ENCODING_VERSION, chunk_size=500
        )
        assert [chunk.page_number for chunk in chunks] == [1, 2]


def test_blank_pages_keep_physical_page_number_positions():
    serialized = serialize_page_texts(["", "page two", "", "page four", ""])

    assert parse_stored_page_text(
        serialized, encoding_version=PAGE_TEXT_ENCODING_VERSION
    ) == [
        (1, ""),
        (2, "page two"),
        (3, ""),
        (4, "page four"),
        (5, ""),
    ]
    chunks = chunk_stored_text_pages(
        serialized, encoding_version=PAGE_TEXT_ENCODING_VERSION, chunk_size=500
    )
    assert [(chunk.text, chunk.page_number) for chunk in chunks] == [
        ("page two", 2),
        ("page four", 4),
    ]


def test_legacy_text_without_encoding_remains_page_less():
    legacy_text = "Legacy text without page encoding."

    assert parse_stored_page_text(legacy_text) == [(None, legacy_text)]
    assert [(chunk.text, chunk.page_number) for chunk in chunk_stored_text_pages(legacy_text)] == [
        (legacy_text, None)
    ]


def test_legacy_text_starting_with_current_prefix_remains_unchanged():
    legacy_text = f"{PAGE_TEXT_ENCODING_PREFIX}ordinary legacy content"

    assert parse_stored_page_text(legacy_text) == [(None, legacy_text)]
    assert chunk_stored_text_pages(legacy_text)[0].page_number is None


def test_malformed_versioned_escape_is_rejected():
    malformed = PAGE_TEXT_ENCODING_PREFIX + "broken" + PAGE_ESCAPE_CHARACTER

    with pytest.raises(ValueError, match="incomplete escape"):
        parse_stored_page_text(
            malformed, encoding_version=PAGE_TEXT_ENCODING_VERSION
        )
    with pytest.raises(ValueError, match="missing its encoding prefix"):
        parse_stored_page_text("plain", encoding_version=PAGE_TEXT_ENCODING_VERSION)
    with pytest.raises(ValueError, match="unsupported encoding version"):
        parse_stored_page_text(PAGE_TEXT_ENCODING_PREFIX, encoding_version=2)
