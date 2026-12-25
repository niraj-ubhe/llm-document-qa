import requests
import pytest

from streamlit_app.api_client import APIError, DocumentQAClient


class FakeResponse:
    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self.ok = 200 <= status_code < 400
        self.body = {} if body is None else body

    def json(self):
        return self.body


class FakeSession:
    def __init__(self, response=None):
        self.response = response or FakeResponse()
        self.calls = []

    def request(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.response


def test_protected_request_sends_server_side_api_key():
    session = FakeSession(FakeResponse(body={"answer": "A", "sources": []}))
    result = DocumentQAClient("https://api.example", "private-key", session=session).ask("Question?", 3)
    args, kwargs = session.calls[0]
    assert result["answer"] == "A"
    assert args[:2] == ("POST", "https://api.example/ask")
    assert kwargs["headers"] == {"X-API-Key": "private-key"}
    assert kwargs["json"] == {"query": "Question?", "top_k": 3}
    assert "private-key" not in repr(result)


def test_search_uses_the_backend_search_contract():
    session = FakeSession(FakeResponse(body={"results": [], "reranked": False}))
    result = DocumentQAClient("https://api.example", "key", session=session).search("leave policy", 4)
    args, kwargs = session.calls[0]
    assert result == {"results": [], "reranked": False}
    assert args[:2] == ("POST", "https://api.example/search")
    assert kwargs["json"] == {"query": "leave policy", "top_k": 4}


def test_list_documents_uses_protected_documents_endpoint():
    documents = [{"id": 7, "filename": "guide.pdf", "chunk_count": 4}]
    session = FakeSession(FakeResponse(body=documents))
    result = DocumentQAClient("https://api.example", "key", session=session).list_documents()

    args, kwargs = session.calls[0]
    assert result == documents
    assert args[:2] == ("GET", "https://api.example/documents")
    assert kwargs["headers"] == {"X-API-Key": "key"}


def test_delete_document_uses_protected_endpoint_and_maps_missing_id():
    session = FakeSession(FakeResponse(body={"id": 7, "deleted": True}))
    client = DocumentQAClient("https://api.example", "key", session=session)
    assert client.delete_document(7, "admin-secret") == {"id": 7, "deleted": True}
    assert session.calls[0][0][:2] == ("DELETE", "https://api.example/documents/7")
    assert session.calls[0][1]["headers"] == {
        "X-API-Key": "key",
        "X-Document-Admin-Key": "admin-secret",
    }

    missing = FakeSession(FakeResponse(status_code=404, body={"detail": "not found"}))
    with pytest.raises(APIError, match="document was not found"):
        DocumentQAClient("https://api.example", "key", session=missing).delete_document(
            99, "admin-secret"
        )


def test_delete_document_requires_admin_key_before_request():
    session = FakeSession()
    client = DocumentQAClient("https://api.example", "key", session=session)
    with pytest.raises(APIError, match="administrator key"):
        client.delete_document(7, " ")
    assert session.calls == []


def test_health_is_public_but_protected_requests_require_key():
    session = FakeSession(FakeResponse(body={"status": "ok"}))
    client = DocumentQAClient("https://api.example", session=session)
    assert client.health() == {"status": "ok"}
    assert session.calls[0][1]["headers"] == {}
    with pytest.raises(APIError, match="not configured"):
        client.search("query")
    assert len(session.calls) == 1


def test_readiness_is_public_and_reports_backend_failure_status():
    session = FakeSession(FakeResponse(body={"status": "ready"}))
    client = DocumentQAClient("https://api.example", session=session)
    assert client.readiness() == {"status": "ready"}
    assert session.calls[0][1]["headers"] == {}

    unavailable = FakeSession(FakeResponse(status_code=503))
    failing_client = DocumentQAClient("https://api.example", session=unavailable)
    with pytest.raises(APIError) as error:
        failing_client.readiness()
    assert error.value.status_code == 503
    assert unavailable.calls[0][1]["headers"] == {}


def test_upload_uses_real_multipart_contract_and_checks_pdf():
    session = FakeSession(FakeResponse(body={"id": 12, "filename": "guide.pdf", "chunk_count": 2}))
    client = DocumentQAClient("https://api.example", "key", session=session)
    content = b"%PDF-1.4\nexample"
    result = client.upload_pdf("guide.pdf", content)
    args, kwargs = session.calls[0]
    assert result["id"] == 12
    assert args[1] == "https://api.example/documents/upload"
    assert kwargs["files"]["file"] == ("guide.pdf", content, "application/pdf")
    with pytest.raises(APIError, match="signature"):
        client.upload_pdf("bad.pdf", b"not a pdf")


def test_upload_success_logs_safe_validation_and_request_timing(caplog):
    api_key = "PRIVATE_API_KEY_SENTINEL"
    pdf_content = b"%PDF-1.4\nPRIVATE_DOCUMENT_CONTENT_SENTINEL"
    session = FakeSession(
        FakeResponse(status_code=201, body={"id": 12, "chunk_count": 1})
    )
    client = DocumentQAClient(
        "https://api.example", api_key, session=session
    )

    with caplog.at_level("INFO", logger="streamlit_app.upload"):
        result = client.upload_pdf("private-name.pdf", pdf_content)

    assert result == {"id": 12, "chunk_count": 1}
    assert "event=pdf_upload_validation" in caplog.text
    assert "size_bytes=" in caplog.text
    assert "signature_valid=True" in caplog.text
    assert "event=pdf_upload_request_started" in caplog.text
    assert "backend_url_present=True" in caplog.text
    assert "event=pdf_upload_response_received status_code=201" in caplog.text
    assert "elapsed_ms=" in caplog.text
    assert api_key not in caplog.text
    assert pdf_content.decode() not in caplog.text
    assert "private-name.pdf" not in caplog.text


@pytest.mark.parametrize(
    ("detail", "expected_category"),
    [
        (
            "Could not generate document embeddings. Check OpenRouter configuration and retry.",
            "provider_failure",
        ),
        ("Could not save the uploaded document.", "database_persistence_failure"),
    ],
)
def test_upload_503_logs_sanitized_backend_error_category(
    detail, expected_category, caplog
):
    session = FakeSession(FakeResponse(status_code=503, body={"detail": detail}))
    client = DocumentQAClient("https://api.example", "private-key", session=session)

    with caplog.at_level("INFO", logger="streamlit_app.upload"):
        with pytest.raises(APIError) as error:
            client.upload_pdf("guide.pdf", b"%PDF-1.4\nbody")

    assert error.value.status_code == 503
    assert "event=pdf_upload_response_received status_code=503" in caplog.text
    assert f"error_category={expected_category}" in caplog.text
    assert detail not in caplog.text
    assert "private-key" not in caplog.text


@pytest.mark.parametrize(
    ("exception", "expected_category", "exception_type"),
    [
        (
            requests.ConnectionError("PRIVATE_CONNECTION_DETAIL"),
            "connection_failure",
            "ConnectionError",
        ),
        (
            requests.Timeout("PRIVATE_TIMEOUT_DETAIL"),
            "timeout",
            "Timeout",
        ),
    ],
)
def test_upload_transport_failures_log_category_and_keep_cause(
    exception, expected_category, exception_type, caplog
):
    class FailingSession:
        def request(self, *_args, **_kwargs):
            raise exception

    client = DocumentQAClient(
        "https://api.example", "private-key", session=FailingSession()
    )

    with caplog.at_level("INFO", logger="streamlit_app.upload"):
        with pytest.raises(APIError) as error:
            client.upload_pdf("guide.pdf", b"%PDF-1.4\nbody")

    assert error.value.__cause__ is exception
    assert f"error_category={expected_category}" in caplog.text
    assert f"exception_type={exception_type}" in caplog.text
    assert "elapsed_ms=" in caplog.text
    assert "PRIVATE_CONNECTION_DETAIL" not in caplog.text
    assert "PRIVATE_TIMEOUT_DETAIL" not in caplog.text
    assert "private-key" not in caplog.text


@pytest.mark.parametrize("status", [401, 413, 415, 422, 429, 503, 500])
def test_backend_errors_are_mapped_to_safe_messages(status):
    session = FakeSession(FakeResponse(status_code=status, body={"detail": "secret connection string"}))
    client = DocumentQAClient("https://api.example", "key", session=session)
    with pytest.raises(APIError) as error:
        client.ask("Question?")
    assert "secret connection string" not in str(error.value)
    assert "key" not in str(error.value)


def test_timeout_and_transport_errors_are_safe():
    class TimeoutSession:
        def request(self, *_args, **_kwargs):
            raise requests.Timeout("secret token details")

    client = DocumentQAClient("https://api.example", "private-key", session=TimeoutSession())
    with pytest.raises(APIError) as error:
        client.ask("Question?")
    assert "secret token details" not in str(error.value)
    assert "private-key" not in str(error.value)


def test_unexpected_non_json_response_is_safe():
    class InvalidJSONResponse(FakeResponse):
        def json(self):
            raise ValueError("sensitive backend body")

    session = FakeSession(InvalidJSONResponse())
    client = DocumentQAClient("https://api.example", "private-key", session=session)
    with pytest.raises(APIError) as error:
        client.ask("Question?")
    assert isinstance(error.value.__cause__, ValueError)
    assert "sensitive backend body" not in str(error.value)
    assert "private-key" not in str(error.value)
