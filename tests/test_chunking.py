import pytest

from app.services.chunking import (
    chunk_pages,
    chunk_stored_text_pages,
    chunk_text,
)
from app.services.page_text import (
    serialize_page_texts,
)


def test_short_text_produces_one_chunk():
    assert chunk_text("hello", chunk_size=10, overlap=2) == ["hello"]


def test_long_text_is_split_in_order_with_overlap():
    text = "0123456789ABCDEFGHIJ"

    chunks = chunk_text(text, chunk_size=10, overlap=3)

    assert chunks == ["0123456789", "789ABCDEFG", "EFGHIJ"]
    assert chunks[0][-3:] == chunks[1][:3]
    assert chunks[1][-3:] == chunks[2][:3]
    assert chunks[0] + chunks[1][3:] + chunks[2][3:] == text


def test_paragraphs_that_fit_remain_together_and_keep_their_boundary():
    text = "Alpha paragraph has two thoughts. It continues.\n\nBeta paragraph follows."

    assert chunk_text(text, chunk_size=100, overlap=0) == [
        "Alpha paragraph has two thoughts. It continues.\n\nBeta paragraph follows."
    ]


def test_long_paragraph_splits_at_sentence_boundaries():
    text = (
        "First sentence has five words. "
        "Second sentence also has five words. "
        "Third sentence has five words."
    )

    chunks = chunk_text(text, chunk_size=55, overlap=0)

    assert chunks == [
        "First sentence has five words.",
        "Second sentence also has five words.",
        "Third sentence has five words.",
    ]


def test_sentence_aware_overlap_repeats_a_complete_sentence():
    chunks = chunk_text("A. B. C. D. E.", chunk_size=9, overlap=4)

    assert chunks == ["A. B. C.", "C. D. E."]


def test_document_3_boundary_keeps_engineering_and_submitted_words_intact():
    text = "The engineering team submitted at least five working days in advance."

    chunks = chunk_text(text, chunk_size=30, overlap=10)

    assert chunks == [
        "The engineering team submitted",
        "submitted at least five",
        "least five working days in",
        "days in advance.",
    ]
    assert all(len(chunk) <= 30 for chunk in chunks)
    assert all(not chunk.endswith("engineerin") for chunk in chunks)
    assert all(not chunk.startswith("bmitted") for chunk in chunks)


def test_unusually_long_sentence_uses_word_boundaries_and_respects_size():
    text = (
        "This sentence is deliberately long enough that the chunker must split "
        "it at word boundaries even though it has no punctuation until the end."
    )

    chunks = chunk_text(text, chunk_size=32, overlap=0)

    assert len(chunks) > 1
    assert all(len(chunk) <= 32 for chunk in chunks)
    assert all(not chunk.startswith(" ") and not chunk.endswith(" ") for chunk in chunks)


def test_very_long_unbroken_text_respects_size():
    chunks = chunk_text("x" * 101, chunk_size=20, overlap=3)

    assert len(chunks) > 1
    assert all(len(chunk) <= 20 for chunk in chunks)


@pytest.mark.parametrize("text", ["", "  \n\t"])
def test_empty_or_whitespace_text_has_no_chunks(text):
    assert chunk_text(text, chunk_size=10, overlap=2) == []


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)],
)
def test_invalid_chunk_settings_are_rejected(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=chunk_size, overlap=overlap)


def test_page_chunking_keeps_chunks_within_their_source_page():
    chunks = chunk_pages(
        [(1, "First page sentence."), (2, "Second page sentence.")],
        chunk_size=100,
        overlap=0,
    )

    assert [(chunk.text, chunk.page_number) for chunk in chunks] == [
        ("First page sentence.", 1),
        ("Second page sentence.", 2),
    ]


def test_reprocessing_recovers_page_markers_and_leaves_legacy_text_unpaged():
    page_delimited = chunk_stored_text_pages(
        serialize_page_texts(["First page text.", "Second page text."]),
        encoding_version=1,
        chunk_size=100,
        overlap=0,
    )
    legacy = chunk_stored_text_pages(
        "Legacy extracted text.", chunk_size=100, overlap=0
    )

    assert [(chunk.text, chunk.page_number) for chunk in page_delimited] == [
        ("First page text.", 1),
        ("Second page text.", 2),
    ]
    assert [(chunk.text, chunk.page_number) for chunk in legacy] == [
        ("Legacy extracted text.", None)
    ]
