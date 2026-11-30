from sqlalchemy import event, func, select
from sqlalchemy.exc import SQLAlchemyError

import app.main as main_module
from app.models import Document, DocumentChunk
from app.services.chunking import chunk_text
from app.services.openrouter import ProviderError


def make_text_pdf(text: str) -> bytes:
    content = f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for object_number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_number} 0 obj\n".encode() + body + b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode()
    )
    return bytes(pdf)


def test_existing_endpoints_and_metadata_api(api_client):
    client, _, _ = api_client

    assert client.get("/").json() == {"message": "LLM Document Q&A API"}
    assert client.get("/health").json() == {"status": "ok"}

    created = client.post(
        "/documents",
        json={"filename": "notes.pdf", "content_type": "application/pdf"},
    )
    assert created.status_code == 201
    assert client.get("/documents").json()[0]["filename"] == "notes.pdf"


def test_upload_saves_document_and_ordered_chunks(api_client, monkeypatch):
    client, sessions, _ = api_client
    monkeypatch.setattr(main_module, "CHUNK_SIZE", 6)
    monkeypatch.setattr(main_module, "CHUNK_OVERLAP", 2)
    monkeypatch.setattr(
        main_module,
        "embed_texts",
        lambda texts: [[1.0] + [0.0] * 2047 for _ in texts],
    )

    response = client.post(
        "/documents/upload",
        files={"file": ("notes.pdf", make_text_pdf("abcdefghij"), "application/pdf")},
    )

    assert response.status_code == 201
    uploaded = response.json()
    assert uploaded["chunk_count"] == 2

    with sessions() as session:
        document = session.get(Document, uploaded["id"])
        chunks = session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == uploaded["id"])
            .order_by(DocumentChunk.chunk_index)
        ).all()
        assert document.extracted_text == "abcdefghij"
        assert [chunk.text for chunk in chunks] == ["abcdef", "efghij"]
        assert [chunk.chunk_index for chunk in chunks] == [0, 1]
        assert all(chunk.document_id == document.id for chunk in chunks)
        assert all(chunk.embedding is not None for chunk in chunks)

    ordered = client.get(f"/documents/{uploaded['id']}/chunks")
    assert [chunk["chunk_index"] for chunk in ordered.json()] == [0, 1]

    listed = client.get(f"/documents/{uploaded['id']}/chunks?limit=1")
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["chunk_index"] == 0

    second_chunk_id = chunks[1].id
    single = client.get(f"/chunks/{second_chunk_id}")
    assert single.status_code == 200
    assert single.json()["text"] == "efghij"


def test_missing_document_and_chunk_return_404(api_client):
    client, _, _ = api_client

    assert client.get("/documents/999/chunks").status_code == 404
    assert client.get("/chunks/999").status_code == 404


def test_database_failure_rolls_back_document_and_chunks(api_client, monkeypatch):
    client, sessions, test_engine = api_client
    monkeypatch.setattr(main_module, "CHUNK_SIZE", 6)
    monkeypatch.setattr(main_module, "CHUNK_OVERLAP", 2)
    monkeypatch.setattr(
        main_module,
        "embed_texts",
        lambda texts: [[1.0] + [0.0] * 2047 for _ in texts],
    )

    def fail_when_inserting_a_chunk(
        connection, cursor, statement, parameters, context, executemany
    ):
        if statement.lstrip().upper().startswith("INSERT INTO DOCUMENT_CHUNKS"):
            raise SQLAlchemyError("Injected test database failure")

    event.listen(test_engine, "before_cursor_execute", fail_when_inserting_a_chunk)
    try:
        response = client.post(
            "/documents/upload",
            files={"file": ("notes.pdf", make_text_pdf("abcdefghij"), "application/pdf")},
        )
    finally:
        event.remove(test_engine, "before_cursor_execute", fail_when_inserting_a_chunk)

    assert response.status_code == 503
    with sessions() as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 0
        assert session.scalar(select(func.count()).select_from(DocumentChunk)) == 0


def test_reprocess_replaces_chunks_and_preserves_document(api_client, monkeypatch):
    client, sessions, _ = api_client
    text = "First paragraph has sentence one. It has sentence two.\n\nSecond paragraph follows."
    with sessions() as session:
        document = Document(
            filename="keep-me.pdf",
            content_type="application/pdf",
            status="partial",
            extracted_text=text,
        )
        session.add(document)
        session.flush()
        session.add(
            DocumentChunk(
                document_id=document.id,
                chunk_index=0,
                text="old chunking result",
                embedding=[0.25] * 2048,
            )
        )
        document_id = document.id
        session.commit()

    monkeypatch.setattr(main_module, "CHUNK_SIZE", 40)
    monkeypatch.setattr(main_module, "CHUNK_OVERLAP", 0)
    monkeypatch.setattr(
        main_module,
        "embed_texts",
        lambda chunks: [[float(index + 1)] * 2048 for index, _ in enumerate(chunks)],
    )

    response = client.post(f"/documents/{document_id}/reprocess")

    expected_chunks = chunk_text(text, chunk_size=40, overlap=0)
    assert response.status_code == 200
    assert response.json() == {
        "document_id": document_id,
        "chunk_count": len(expected_chunks),
        "status": "partial",
    }
    with sessions() as session:
        document = session.get(Document, document_id)
        chunks = session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
        assert document.filename == "keep-me.pdf"
        assert document.extracted_text == text
        assert document.status == "partial"
        assert [chunk.text for chunk in chunks] == expected_chunks
        assert [chunk.chunk_index for chunk in chunks] == list(range(len(expected_chunks)))
        assert all(chunk.embedding is not None for chunk in chunks)


def test_reprocess_database_failure_restores_old_chunks(api_client, monkeypatch):
    client, sessions, test_engine = api_client
    with sessions() as session:
        document = Document(
            filename="stable.pdf",
            content_type="application/pdf",
            status="extracted",
            extracted_text="New text has multiple sentences. It will be split again.",
        )
        session.add(document)
        session.flush()
        old_chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            text="old safe chunk",
            embedding=[0.5] * 2048,
        )
        session.add(old_chunk)
        session.flush()
        document_id = document.id
        old_chunk_id = old_chunk.id
        session.commit()

    monkeypatch.setattr(main_module, "CHUNK_SIZE", 16)
    monkeypatch.setattr(main_module, "CHUNK_OVERLAP", 0)
    monkeypatch.setattr(
        main_module,
        "embed_texts",
        lambda chunks: [[0.75] * 2048 for _ in chunks],
    )

    def fail_when_inserting_replacement(
        connection, cursor, statement, parameters, context, executemany
    ):
        if statement.lstrip().upper().startswith("INSERT INTO DOCUMENT_CHUNKS"):
            raise SQLAlchemyError("Injected replacement failure")

    event.listen(test_engine, "before_cursor_execute", fail_when_inserting_replacement)
    try:
        response = client.post(f"/documents/{document_id}/reprocess")
    finally:
        event.remove(test_engine, "before_cursor_execute", fail_when_inserting_replacement)

    assert response.status_code == 503
    with sessions() as session:
        document = session.get(Document, document_id)
        chunks = session.scalars(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        ).all()
        assert document is not None
        assert [(chunk.id, chunk.text, chunk.embedding) for chunk in chunks] == [
            (old_chunk_id, "old safe chunk", [0.5] * 2048)
        ]


def test_reprocess_embedding_failure_keeps_old_chunks(api_client, monkeypatch):
    client, sessions, _ = api_client
    with sessions() as session:
        document = Document(
            filename="stable.pdf",
            content_type="application/pdf",
            status="extracted",
            extracted_text="Stored text to be rechunked.",
        )
        session.add(document)
        session.flush()
        old_chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            text="old chunk",
            embedding=[0.25] * 2048,
        )
        session.add(old_chunk)
        document_id = document.id
        session.commit()

    monkeypatch.setattr(
        main_module,
        "embed_texts",
        lambda _chunks: (_ for _ in ()).throw(ProviderError("provider unavailable")),
    )
    response = client.post(f"/documents/{document_id}/reprocess")
    assert response.status_code == 503
    with sessions() as session:
        chunks = session.scalars(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        ).all()
        assert [(chunk.text, chunk.embedding) for chunk in chunks] == [
            ("old chunk", [0.25] * 2048)
        ]
