"""Server-side HTTP client for the existing LLM Document Q&A API."""

from __future__ import annotations

from typing import Any

import requests


DEFAULT_BACKEND_URL = "https://llm-document-qa.onrender.com"
MAX_PDF_BYTES = 10 * 1024 * 1024


class APIError(Exception):
    """Safe visitor-facing error; never contains raw provider response data."""

    def __init__(
        self,
        message: str,
        *,
        category: str = "request",
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.category = category
        self.status_code = status_code


def _safe_error(status_code: int) -> str:
    if status_code == 401:
        return "The demo service could not authenticate. Please try again later."
    if status_code == 413:
        return "This PDF is larger than the 10 MiB upload limit."
    if status_code == 415:
        return "The backend did not accept this file as a PDF."
    if status_code == 422:
        return "The PDF is empty, encrypted, unreadable, or has no extractable text."
    if status_code == 429:
        return "The demo is busy. Please wait a minute and try again."
    if status_code == 503:
        return "The document service or its model provider is temporarily unavailable. Please try again later."
    if status_code == 400:
        return "The request or PDF could not be accepted. Check the input and try again."
    if status_code == 404:
        return "The requested service endpoint was not found."
    return "The document service could not complete this request. Please try again later."


class DocumentQAClient:
    def __init__(
        self,
        backend_url: str = DEFAULT_BACKEND_URL,
        api_key: str | None = None,
        *,
        session: requests.Session | None = None,
        timeout: tuple[float, float] = (5.0, 120.0),
    ) -> None:
        self.backend_url = backend_url.strip().rstrip("/")
        self.api_key = api_key.strip() if api_key else ""
        self.session = session or requests.Session()
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.backend_url and self.api_key)

    def _url(self, path: str) -> str:
        return f"{self.backend_url}/{path.lstrip('/')}"

    def _headers(self, *, protected: bool) -> dict[str, str]:
        if protected and not self.api_key:
            raise APIError(
                "The site owner has not configured the backend API key.",
                category="configuration",
            )
        return {"X-API-Key": self.api_key} if protected else {}

    def _request(self, method: str, path: str, *, protected: bool = True, **kwargs: Any) -> Any:
        try:
            response = self.session.request(
                method,
                self._url(path),
                headers=self._headers(protected=protected),
                timeout=self.timeout,
                **kwargs,
            )
        except requests.Timeout:
            raise APIError(
                "The document service took too long to respond. Please try again.",
                category="timeout",
            ) from None
        except requests.RequestException:
            raise APIError(
                "The document service could not be reached. Please try again later.",
                category="unreachable",
            ) from None

        if not response.ok:
            raise APIError(
                _safe_error(response.status_code),
                category="http",
                status_code=response.status_code,
            )
        try:
            body = response.json()
        except (ValueError, requests.JSONDecodeError):
            raise APIError("The document service returned an unexpected response.") from None
        if not isinstance(body, dict):
            raise APIError("The document service returned an unexpected response.")
        return body

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", protected=False)

    def readiness(self) -> dict[str, Any]:
        return self._request("GET", "/ready", protected=False)

    def upload_pdf(self, filename: str, content: bytes, content_type: str = "application/pdf") -> dict[str, Any]:
        if not filename.lower().endswith(".pdf") or content_type not in {"application/pdf", "application/octet-stream"}:
            raise APIError("Choose a PDF file.")
        if not content:
            raise APIError("This file is empty.")
        if len(content) > MAX_PDF_BYTES:
            raise APIError("This PDF is larger than the 10 MiB upload limit.")
        if b"%PDF-" not in content[:1024]:
            raise APIError("The selected file does not have a valid PDF signature.")
        return self._request(
            "POST",
            "/documents/upload",
            files={"file": (filename, content, content_type)},
        )

    def search(self, query: str, top_k: int = 5) -> dict[str, Any]:
        return self._request("POST", "/search", json={"query": query, "top_k": top_k})

    def ask(self, query: str, top_k: int = 5) -> dict[str, Any]:
        return self._request("POST", "/ask", json={"query": query, "top_k": top_k})
