from sqlalchemy.exc import SQLAlchemyError

import app.main as main_module


def test_production_authentication_and_openapi(api_client, monkeypatch):
    client, _, _ = api_client
    monkeypatch.setattr(main_module, "APP_ENV", "production")
    monkeypatch.setattr(main_module, "API_KEY", "test-secret")

    assert client.get("/health").status_code == 200
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "test-secret"}).status_code == 200
    schema = client.get("/openapi.json").json()
    assert schema["components"]["securitySchemes"]["ApiKeyAuth"]["name"] == "X-API-Key"
    assert schema["paths"]["/documents"]["get"]["security"] == [{"ApiKeyAuth": []}]


def test_database_readiness_success_and_failure(api_client, monkeypatch):
    client, _, _ = api_client
    assert client.get("/ready").status_code == 200

    class FailedEngine:
        def connect(self):
            raise SQLAlchemyError("private connection detail")

    monkeypatch.setattr(main_module, "engine", FailedEngine())
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json() == {"detail": "Database is unavailable."}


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
