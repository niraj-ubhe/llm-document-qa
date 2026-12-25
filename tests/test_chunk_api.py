from types import SimpleNamespace

from sqlalchemy import event, func, select
from sqlalchemy.exc import ProgrammingError, SQLAlchemyError

import app.main as main_module
from app.models import Document, DocumentChunk
from app.services.page_text import serialize_page_texts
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


def make_multi_page_text_pdf(texts: list[str]) -> bytes:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        (
            f"<< /Type /Pages /Kids [{ ' '.join(f'{3 + index * 3} 0 R' for index in range(len(texts))) }] "
            f"/Count {len(texts)} >>"
        ).encode("ascii"),
    ]
    for index, text in enumerate(texts):
        page_id = 3 + index * 3
        content_id = page_id + 2
        content = f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET".encode("ascii")
        objects.extend(
            [
                (
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
                    f"/Resources << /Font << /F1 {page_id + 1} 0 R >> >> "
                    f"/Contents {content_id} 0 R >>"
                ).encode("ascii"),
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
                b"<< /Length "
                + str(len(content)).encode()
                + b" >>\nstream\n"
                + content
                + b"\nendstream",
            ]
        )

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


def test_list_documents_includes_upload_date_and_chunk_counts(api_client):
    client, sessions, _engine = api_client
    with sessions() as session:
        first = Document(
            filename="first.pdf", content_type="application/pdf", status="extracted"
        )
        second = Document(
            filename="second.pdf", content_type="application/pdf", status="extracted"
        )
        session.add_all([first, second])
        session.flush()
        session.add_all(
            [
                DocumentChunk(document_id=first.id, chunk_index=0, text="one"),
                DocumentChunk(document_id=first.id, chunk_index=1, text="two"),
            ]
        )
        session.commit()

    response = client.get("/documents")

    assert response.status_code == 200
    documents = {item["filename"]: item for item in response.json()}
    assert documents["first.pdf"]["chunk_count"] == 2
    assert documents["second.pdf"]["chunk_count"] == 0
    assert documents["first.pdf"]["created_at"]


def test_delete_document_requires_admin_key_and_removes_only_its_chunks(
    api_client, monkeypatch
):
    client, sessions, _engine = api_client
    monkeypatch.setattr(main_module, "DOCUMENT_ADMIN_API_KEY", "admin-secret")
    with sessions() as session:
        target = Document(
            filename="delete-me.pdf", content_type="application/pdf", status="extracted"
        )
        other = Document(
            filename="keep-me.pdf", content_type="application/pdf", status="extracted"
        )
        session.add_all([target, other])
        session.flush()
        target_id = target.id
        other_id = other.id
        session.add_all(
            [
                DocumentChunk(document_id=target_id, chunk_index=0, text="target chunk"),
                DocumentChunk(document_id=other_id, chunk_index=0, text="other chunk"),
            ]
        )
        session.commit()

    unauthorized = client.delete(
        f"/documents/{target_id}", headers={"X-Document-Admin-Key": "wrong"}
    )
    assert unauthorized.status_code == 403

    response = client.delete(
        f"/documents/{target_id}",
        headers={"X-Document-Admin-Key": "admin-secret"},
    )

    assert response.status_code == 200
    assert response.json() == {"id": target_id, "deleted": True}
    with sessions() as session:
        assert session.get(Document, target_id) is None
        assert session.scalar(
            select(func.count()).select_from(DocumentChunk).where(
                DocumentChunk.document_id == target_id
            )
        ) == 0
        assert session.get(Document, other_id).filename == "keep-me.pdf"
        assert session.scalar(
            select(func.count()).select_from(DocumentChunk).where(
                DocumentChunk.document_id == other_id
            )
        ) == 1


def test_delete_nonexistent_document_returns_404(api_client, monkeypatch):
    client, _sessions, _engine = api_client
    monkeypatch.setattr(main_module, "DOCUMENT_ADMIN_API_KEY", "admin-secret")

    response = client.delete(
        "/documents/9999", headers={"X-Document-Admin-Key": "admin-secret"}
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found."}


def test_delete_is_disabled_when_admin_key_is_not_configured(api_client, monkeypatch):
    client, _sessions, _engine = api_client
    monkeypatch.setattr(main_module, "DOCUMENT_ADMIN_API_KEY", None)

    response = client.delete(
        "/documents/1", headers={"X-Document-Admin-Key": "any-value"}
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Document deletion is not configured."}


def test_document_delete_rolls_back_when_database_delete_fails(api_client, monkeypatch):
    client, sessions, test_engine = api_client
    monkeypatch.setattr(main_module, "DOCUMENT_ADMIN_API_KEY", "admin-secret")
    with sessions() as session:
        document = Document(
            filename="keep-after-failure.pdf",
            content_type="application/pdf",
            status="extracted",
        )
        session.add(document)
        session.flush()
        document_id = document.id
        session.add(
            DocumentChunk(document_id=document_id, chunk_index=0, text="saved chunk")
        )
        session.commit()

    def fail_document_delete(_conn, _cursor, statement, _parameters, _context, _many):
        if statement.lstrip().upper().startswith("DELETE FROM DOCUMENTS"):
            raise SQLAlchemyError("synthetic delete failure")

    event.listen(test_engine, "before_cursor_execute", fail_document_delete)
    try:
        response = client.delete(
            f"/documents/{document_id}",
            headers={"X-Document-Admin-Key": "admin-secret"},
        )
    finally:
        event.remove(test_engine, "before_cursor_execute", fail_document_delete)

    assert response.status_code == 503
    assert response.json() == {"detail": "Could not delete the document."}
    with sessions() as session:
        assert session.get(Document, document_id) is not None
        assert session.scalar(
            select(func.count()).select_from(DocumentChunk).where(
                DocumentChunk.document_id == document_id
            )
        ) == 1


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
        assert document.extracted_text == serialize_page_texts(["abcdefghij"])
        assert document.extracted_text_version == 1
        assert [chunk.text for chunk in chunks] == ["abcdef", "efghij"]
        assert [chunk.chunk_index for chunk in chunks] == [0, 1]
        assert all(chunk.document_id == document.id for chunk in chunks)
        assert all(chunk.embedding is not None for chunk in chunks)

    ordered = client.get(f"/documents/{uploaded['id']}/chunks")
    assert [chunk["chunk_index"] for chunk in ordered.json()] == [0, 1]
    assert [chunk["page_number"] for chunk in ordered.json()] == [1, 1]

    listed = client.get(f"/documents/{uploaded['id']}/chunks?limit=1")
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["chunk_index"] == 0

    second_chunk_id = chunks[1].id
    single = client.get(f"/chunks/{second_chunk_id}")
    assert single.status_code == 200
    assert single.json()["text"] == "efghij"


def test_upload_preserves_page_numbers_and_boundaries(api_client, monkeypatch):
    client, sessions, _ = api_client
    monkeypatch.setattr(main_module, "CHUNK_SIZE", 100)
    monkeypatch.setattr(main_module, "CHUNK_OVERLAP", 0)
    monkeypatch.setattr(
        main_module,
        "embed_texts",
        lambda texts: [[1.0] + [0.0] * 2047 for _ in texts],
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "two-pages.pdf",
                make_multi_page_text_pdf(["First page text.", "Second page policy."]),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201
    with sessions() as session:
        document = session.get(Document, response.json()["id"])
        chunks = session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
        assert [chunk.page_number for chunk in chunks] == [1, 2]
        assert [chunk.text for chunk in chunks] == [
            "First page text.",
            "Second page policy.",
        ]
        assert document.extracted_text == (
            serialize_page_texts(["First page text.", "Second page policy."])
        )
        assert document.extracted_text_version == 1

    listed_chunks = client.get(f"/documents/{response.json()['id']}/chunks")
    assert [chunk["page_number"] for chunk in listed_chunks.json()] == [1, 2]

def test_missing_document_and_chunk_return_404(api_client):
    client, _, _ = api_client

    assert client.get("/documents/999/chunks").status_code == 404
    assert client.get("/chunks/999").status_code == 404


def test_document_flush_failure_logs_sanitized_postgres_details_and_recovers(
    api_client, monkeypatch, caplog
):
    client, sessions, test_engine = api_client
    monkeypatch.setattr(main_module, "CHUNK_SIZE", 6)
    monkeypatch.setattr(main_module, "CHUNK_OVERLAP", 2)
    monkeypatch.setattr(
        main_module,
        "embed_texts",
        lambda texts: [[1.0] + [0.0] * 2047 for _ in texts],
    )

    failure_detail = "PRIVATE_DB_ERROR_DETAIL"
    private_document_text = "PRIVATE_DOCUMENT_CONTENT"
    private_password = "PRIVATE_PASSWORD_SENTINEL"
    private_api_key = "PRIVATE_API_KEY_SENTINEL"

    class FakePsycopgError(Exception):
        pass

    driver_error = FakePsycopgError(failure_detail)
    driver_error.sqlstate = "42703"
    driver_error.diag = SimpleNamespace(
        message_primary=(
            'column "extracted_text_version" of relation "documents" '
            'does not exist; password=PRIVATE_PASSWORD_SENTINEL'
        ),
        schema_name="public",
        table_name="documents",
        column_name="extracted_text_version",
        constraint_name=None,
    )
    persistence_error = ProgrammingError(
        "INSERT INTO documents (...) VALUES (...) RETURNING id",
        {
            "extracted_text": private_document_text,
            "password": private_password,
            "api_key": private_api_key,
        },
        driver_error,
    )

    def fail_when_inserting_a_chunk(
        connection, cursor, statement, parameters, context, executemany
    ):
        if statement.lstrip().upper().startswith("INSERT INTO DOCUMENTS"):
            raise persistence_error

    event.listen(test_engine, "before_cursor_execute", fail_when_inserting_a_chunk)
    try:
        response = client.post(
            "/documents/upload",
            files={
                "file": (
                    "notes.pdf",
                    make_text_pdf(private_document_text),
                    "application/pdf",
                )
            },
        )
    finally:
        event.remove(test_engine, "before_cursor_execute", fail_when_inserting_a_chunk)

    assert response.status_code == 503
    assert "operation_stage=document_flush" in caplog.text
    assert "exception_type=ProgrammingError" in caplog.text
    assert "driver_exception_type=FakePsycopgError" in caplog.text
    assert "sqlstate=42703" in caplog.text
    assert "postgres_primary=column [redacted] of relation [redacted]" in caplog.text
    assert "password=[redacted]" in caplog.text
    assert "schema_name=public" in caplog.text
    assert "table_name=documents" in caplog.text
    assert "column_name=extracted_text_version" in caplog.text
    assert "constraint_name=none" in caplog.text
    assert "traceback=" in caplog.text
    assert failure_detail not in caplog.text
    assert private_document_text not in caplog.text
    assert private_password not in caplog.text
    assert private_api_key not in caplog.text
    with sessions() as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 0
        assert session.scalar(select(func.count()).select_from(DocumentChunk)) == 0

    recovered = client.post(
        "/documents/upload",
        files={
            "file": (
                "notes.pdf",
                make_text_pdf(private_document_text),
                "application/pdf",
            )
        },
    )
    assert recovered.status_code == 201
    with sessions() as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 1
        assert session.scalar(select(func.count()).select_from(DocumentChunk)) > 0


def test_postgres_diagnostics_redact_constraint_messages_and_values():
    class FakePsycopgError(Exception):
        pass

    driver_error = FakePsycopgError("PRIVATE_DRIVER_MESSAGE")
    driver_error.sqlstate = "23505"
    driver_error.diag = SimpleNamespace(
        message_primary=(
            'duplicate key violates constraint "uq_documents_unique"; '
            "Key (id)=(12345)"
        ),
        schema_name="public",
        table_name="documents",
        column_name=None,
        constraint_name="uq_documents_unique",
    )
    error = ProgrammingError(
        "INSERT INTO documents (...) VALUES (...) RETURNING id",
        {"value": "PRIVATE_DOCUMENT_VALUE"},
        driver_error,
    )

    diagnostics = main_module._postgres_diagnostics(error)

    assert diagnostics["sqlstate"] == "23505"
    assert diagnostics["table_name"] == "documents"
    assert diagnostics["constraint_name"] == "uq_documents_unique"
    assert diagnostics["postgres_primary"] == "omitted_for_privacy"
    assert "PRIVATE" not in repr(diagnostics)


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
        assert all(chunk.page_number is None for chunk in chunks)
        assert [chunk.chunk_index for chunk in chunks] == list(range(len(expected_chunks)))
        assert all(chunk.embedding is not None for chunk in chunks)


def test_reprocess_preserves_page_numbers_for_new_page_delimited_text(
    api_client, monkeypatch
):
    client, sessions, _ = api_client
    extracted_text = serialize_page_texts(["First page.", "Second page."])
    with sessions() as session:
        document = Document(
            filename="pages.pdf",
            content_type="application/pdf",
            status="extracted",
            extracted_text=extracted_text,
            extracted_text_version=1,
        )
        session.add(document)
        session.flush()
        document_id = document.id
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_index=0,
                text="old chunk",
                page_number=1,
                embedding=[0.25] * 2048,
            )
        )
        session.commit()

    monkeypatch.setattr(main_module, "CHUNK_SIZE", 100)
    monkeypatch.setattr(main_module, "CHUNK_OVERLAP", 0)
    monkeypatch.setattr(
        main_module,
        "embed_texts",
        lambda chunks: [[0.5] * 2048 for _ in chunks],
    )

    for _ in range(2):
        response = client.post(f"/documents/{document_id}/reprocess")
        assert response.status_code == 200
    with sessions() as session:
        document = session.get(Document, document_id)
        chunks = session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
        assert document.extracted_text == extracted_text
        assert document.extracted_text_version == 1
        assert [(chunk.text, chunk.page_number) for chunk in chunks] == [
            ("First page.", 1),
            ("Second page.", 2),
        ]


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
