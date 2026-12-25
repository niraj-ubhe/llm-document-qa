import logging
from types import SimpleNamespace

from sqlalchemy import create_engine, text
from sqlalchemy.exc import ProgrammingError, SQLAlchemyError
from sqlalchemy.pool import StaticPool

import app.main as main_module


def test_production_authentication_and_openapi(api_client, monkeypatch):
    client, _, _ = api_client
    monkeypatch.setattr(main_module, "APP_ENV", "production")
    monkeypatch.setattr(main_module, "API_KEY", "test-secret")
    monkeypatch.setattr(main_module, "DOCUMENT_ADMIN_API_KEY", "admin-secret")

    assert client.get("/health").status_code == 200
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "test-secret"}).status_code == 200
    assert client.delete("/documents/1").status_code == 401
    assert client.delete(
        "/documents/1", headers={"X-API-Key": "test-secret"}
    ).status_code == 403
    assert client.delete(
        "/documents/1",
        headers={
            "X-API-Key": "test-secret",
            "X-Document-Admin-Key": "admin-secret",
        },
    ).status_code == 404
    schema = client.get("/openapi.json").json()
    assert schema["components"]["securitySchemes"]["ApiKeyAuth"]["name"] == "X-API-Key"
    assert schema["paths"]["/documents"]["get"]["security"] == [{"ApiKeyAuth": []}]


def test_database_readiness_success_and_failure(api_client, monkeypatch, caplog):
    client, _, _ = api_client
    assert client.get("/ready").status_code == 200

    class FakeDriverError(Exception):
        pass

    driver_error = FakeDriverError("PRIVATE_DATABASE_DETAIL")
    driver_error.sqlstate = "42703"
    driver_error.diag = SimpleNamespace(
        message_primary='column "page_number" does not exist',
        schema_name="public",
        table_name="document_chunks",
        column_name="page_number",
        constraint_name=None,
    )

    class FailedEngine:
        def connect(self):
            raise ProgrammingError("SELECT 1", {}, driver_error)

    monkeypatch.setattr(main_module, "engine", FailedEngine())
    with caplog.at_level(logging.ERROR, logger="app.main"):
        response = client.get("/ready")
    assert response.status_code == 503
    assert response.json() == {"detail": "Database is unavailable."}
    assert "operation_stage=readiness_check" in caplog.text
    assert "exception_type=ProgrammingError" in caplog.text
    assert "sqlstate=42703" in caplog.text
    assert "table_name=document_chunks" in caplog.text
    assert "column_name=page_number" in caplog.text
    assert "PRIVATE" not in caplog.text


def test_database_readiness_fails_when_application_column_is_missing(
    api_client, monkeypatch, caplog
):
    client, _, _ = api_client
    incomplete_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    main_module.Base.metadata.create_all(bind=incomplete_engine)
    with incomplete_engine.begin() as connection:
        connection.execute(
            text("ALTER TABLE documents DROP COLUMN extracted_text_version")
        )
    monkeypatch.setattr(main_module, "engine", incomplete_engine)

    with caplog.at_level(logging.ERROR, logger="app.main"):
        response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database schema is not up to date."}
    assert "operation_stage=schema_readiness" in caplog.text
    assert "missing_schema_items=documents.extracted_text_version" in caplog.text
    incomplete_engine.dispose()


def test_search_rate_limit_is_per_process_and_returns_safe_429(api_client):
    client, _, _ = api_client
    main_module._rate_windows.clear()
    for _ in range(10):
        assert client.post("/search", json={"query": "test", "top_k": 1}).status_code == 200
    response = client.post("/search", json={"query": "test", "top_k": 1})
    assert response.status_code == 429
    assert response.json() == {"detail": "Request rate limit exceeded. Please try again later."}
    main_module._rate_windows.clear()


def test_upload_rejects_invalid_and_oversized_pdf(api_client):
    client, _, _ = api_client
    invalid = client.post(
        "/documents/upload",
        files={"file": ("fake.pdf", b"not a pdf", "application/pdf")},
    )
    assert invalid.status_code == 415

    oversized = client.post(
        "/documents/upload",
        files={"file": ("large.pdf", b"%PDF-1.4\n" + b"x" * (10 * 1024 * 1024), "application/pdf")},
    )
    assert oversized.status_code == 413
