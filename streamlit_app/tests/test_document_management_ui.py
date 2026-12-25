from pathlib import Path
from urllib.parse import urlparse

import requests
import pytest
from streamlit.testing.v1 import AppTest


class FakeResponse:
    def __init__(self, body):
        self.status_code = 200
        self.ok = True
        self.body = body

    def json(self):
        return self.body


@pytest.fixture
def fake_backend(monkeypatch):
    state = {
        "documents": [
            {
                "id": 1,
                "filename": "guide.pdf",
                "created_at": "2026-12-25T12:00:00Z",
                "chunk_count": 2,
            }
        ],
        "list_requests": 0,
        "deletions": [],
    }

    def request(_session, method, url, **_kwargs):
        path = urlparse(url).path
        if path == "/health":
            return FakeResponse({"status": "ok"})
        if path == "/ready":
            return FakeResponse({"status": "ready"})
        if method == "GET" and path == "/documents":
            state["list_requests"] += 1
            return FakeResponse(list(state["documents"]))
        if method == "DELETE" and path.startswith("/documents/"):
            document_id = int(path.rsplit("/", 1)[-1])
            state["deletions"].append(document_id)
            state["documents"] = [
                document
                for document in state["documents"]
                if document["id"] != document_id
            ]
            return FakeResponse({"id": document_id, "deleted": True})
        raise AssertionError(f"Unexpected fake backend request: {method} {path}")

    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setenv("BACKEND_API_URL", "https://backend.example")
    monkeypatch.setenv("BACKEND_API_KEY", "test-backend-key")
    return state


def _app_test() -> AppTest:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    return AppTest.from_file(str(app_path)).run()


def _button(app: AppTest, key: str):
    return next(button for button in app.button if button.key == key)


def test_document_delete_cancel_does_not_delete(fake_backend):
    app = _app_test()
    assert not app.exception
    assert "**guide.pdf**" in [item.value for item in app.markdown]

    _button(app, "delete_document_1").click().run()
    assert any(item.value == "Are you sure you want to delete this document?" for item in app.warning)

    _button(app, "cancel_delete_1").click().run()

    assert fake_backend["deletions"] == []
    assert fake_backend["documents"]
    assert fake_backend["list_requests"] >= 3
    assert not app.exception


def test_document_delete_confirmation_refreshes_list_and_reports_success(fake_backend):
    app = _app_test()

    _button(app, "delete_document_1").click().run()
    _button(app, "confirm_delete_1").click().run()

    assert fake_backend["deletions"] == [1]
    assert fake_backend["documents"] == []
    assert fake_backend["list_requests"] >= 3
    assert any(item.value == "guide.pdf was deleted." for item in app.success)
    assert any(item.value == "No documents have been uploaded yet." for item in app.info)
    assert not app.exception
