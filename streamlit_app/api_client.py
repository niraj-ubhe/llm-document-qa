"""Server-side HTTP client for the existing LLM Document Q&A API."""

from __future__ import annotations

import logging
from time import perf_counter
from typing import Any

import requests


DEFAULT_BACKEND_URL = "https://llm-document-qa.onrender.com"
MAX_PDF_BYTES = 10 * 1024 * 1024
logger = logging.getLogger("streamlit_app.upload")
logger.setLevel(logging.INFO)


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
        return "That document was not found. Refresh the document list and try again."
    if status_code == 403:
        return "Administrator authorization is required to delete documents."
    return "The document service could not complete this request. Please try again later."


def _backend_error_category(status_code: int, response: requests.Response) -> str:
    """Classify known backend responses without logging their raw response body."""
    if status_code == 503:
        try:
            body = response.json()
        except (ValueError, requests.JSONDecodeError):
            body = None
        detail = body.get("detail") if isinstance(body, dict) else None
        if detail == "Could not generate document embeddings. Check OpenRouter configuration and retry.":
            return "provider_failure"
        if detail == "Could not save the uploaded document.":
            return "database_persistence_failure"
        return "service_unavailable"
    if status_code in {400, 413, 415, 422}:
        return "pdf_validation_failure"
    if status_code == 401:
        return "authentication_failure"
    if status_code == 429:
        return "rate_limited"
    if status_code >= 500:
        return "backend_failure"
    return "http_failure"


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

    def _request(
        self,
        method: str,
        path: str,
        *,
        protected: bool = True,
        allow_list: bool = False,
        admin_key: str | None = None,
        **kwargs: Any,
    ) -> Any:
        is_upload = method.upper() == "POST" and path.rstrip("/") == "/documents/upload"
        started = perf_counter()
        if is_upload:
            logger.info(
                "event=pdf_upload_request_started method=POST endpoint=documents/upload backend_url_present=%s",
                bool(self.backend_url),
            )
        try:
            headers = self._headers(protected=protected)
            if admin_key is not None:
                headers["X-Document-Admin-Key"] = admin_key
            response = self.session.request(
                method,
                self._url(path),
                headers=headers,
                timeout=self.timeout,
                **kwargs,
            )
        except requests.Timeout as error:
            if is_upload:
                logger.warning(
                    "event=pdf_upload_request_failed error_category=timeout elapsed_ms=%d exception_type=%s",
                    round((perf_counter() - started) * 1000),
                    type(error).__name__,
                )
            raise APIError(
                "The document service took too long to respond. Please try again.",
                category="timeout",
            ) from error
        except requests.RequestException as error:
            if is_upload:
                logger.warning(
                    "event=pdf_upload_request_failed error_category=connection_failure elapsed_ms=%d exception_type=%s",
                    round((perf_counter() - started) * 1000),
                    type(error).__name__,
                )
            raise APIError(
                "The document service could not be reached. Please try again later.",
                category="unreachable",
            ) from error

        if not response.ok:
            if is_upload:
                error_category = _backend_error_category(response.status_code, response)
                logger.warning(
                    "event=pdf_upload_response_received status_code=%s elapsed_ms=%d error_category=%s",
                    response.status_code,
                    round((perf_counter() - started) * 1000),
                    error_category,
                )
            raise APIError(
                _safe_error(response.status_code),
                category="http",
                status_code=response.status_code,
            )
        try:
            body = response.json()
        except (ValueError, requests.JSONDecodeError) as error:
            if is_upload:
                logger.warning(
                    "event=pdf_upload_response_received status_code=%s elapsed_ms=%d error_category=invalid_response",
                    response.status_code,
                    round((perf_counter() - started) * 1000),
                )
            raise APIError("The document service returned an unexpected response.") from error
        if not isinstance(body, dict) and not (allow_list and isinstance(body, list)):
            if is_upload:
                logger.warning(
                    "event=pdf_upload_response_received status_code=%s elapsed_ms=%d error_category=invalid_response",
                    response.status_code,
                    round((perf_counter() - started) * 1000),
                )
            raise APIError("The document service returned an unexpected response.")
        if is_upload:
            logger.info(
                "event=pdf_upload_response_received status_code=%s elapsed_ms=%d error_category=none",
                response.status_code,
                round((perf_counter() - started) * 1000),
            )
        return body

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", protected=False)

    def readiness(self) -> dict[str, Any]:
        return self._request("GET", "/ready", protected=False)

    def list_documents(self) -> list[dict[str, Any]]:
        body = self._request("GET", "/documents", allow_list=True)
        if not isinstance(body, list) or any(not isinstance(item, dict) for item in body):
            raise APIError("The document service returned an unexpected document list.")
        return body

    def delete_document(self, document_id: int, admin_key: str) -> dict[str, Any]:
        if not admin_key or not admin_key.strip():
            raise APIError(
                "Enter the administrator key to delete a document.",
                category="configuration",
            )
        return self._request(
            "DELETE",
            f"/documents/{document_id}",
            admin_key=admin_key.strip(),
        )

    def upload_pdf(self, filename: str, content: bytes, content_type: str = "application/pdf") -> dict[str, Any]:
        filename_is_pdf = filename.lower().endswith(".pdf")
        content_type_allowed = content_type in {"application/pdf", "application/octet-stream"}
        signature_valid = b"%PDF-" in content[:1024]
        logger.info(
            "event=pdf_upload_validation size_bytes=%d limit_bytes=%d filename_is_pdf=%s content_type_allowed=%s content_nonempty=%s signature_valid=%s",
            len(content),
            MAX_PDF_BYTES,
            filename_is_pdf,
            content_type_allowed,
            bool(content),
            signature_valid,
        )
        if not filename_is_pdf or not content_type_allowed:
            raise APIError("Choose a PDF file.")
        if not content:
            raise APIError("This file is empty.")
        if len(content) > MAX_PDF_BYTES:
            raise APIError("This PDF is larger than the 10 MiB upload limit.")
        if not signature_valid:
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
