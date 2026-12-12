import requests
import pytest

from streamlit_app.api_client import APIError, DocumentQAClient


class FakeResponse:
    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self.ok = 200 <= status_code < 400
        self.body = body or {}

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
    assert "sensitive backend body" not in str(error.value)
    assert "private-key" not in str(error.value)
