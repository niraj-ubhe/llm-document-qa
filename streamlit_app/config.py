"""Load Streamlit server configuration without exposing secret values."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlparse

try:  # Package imports in tests; sibling imports when Streamlit runs the script.
    from .api_client import DEFAULT_BACKEND_URL
except ImportError:
    from api_client import DEFAULT_BACKEND_URL


@dataclass(frozen=True)
class FrontendConfig:
    backend_api_url: str
    backend_api_key: str
    backend_url_valid: bool

    @property
    def has_api_key(self) -> bool:
        return bool(self.backend_api_key)

    @property
    def protected_actions_ready(self) -> bool:
        return self.backend_url_valid and self.has_api_key


def _configured_value(
    name: str,
    secrets: Mapping[str, object] | None,
    environ: Mapping[str, str],
) -> str:
    """Use non-empty Streamlit secrets first, then environment variables."""
    for source in (secrets, environ):
        if source is None:
            continue
        try:
            value = source.get(name, "")
        except Exception:
            value = ""
        normalized = str(value).strip() if value is not None else ""
        if normalized:
            return normalized
    return ""


def _valid_backend_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc) and not any(ch.isspace() for ch in url)


def load_config(
    secrets: Mapping[str, object] | None = None,
    environ: Mapping[str, str] | None = None,
) -> FrontendConfig:
    environ = os.environ if environ is None else environ
    configured_url = _configured_value("BACKEND_API_URL", secrets, environ)
    backend_url = (configured_url or DEFAULT_BACKEND_URL).rstrip("/")
    api_key = _configured_value("BACKEND_API_KEY", secrets, environ)
    return FrontendConfig(
        backend_api_url=backend_url,
        backend_api_key=api_key,
        backend_url_valid=_valid_backend_url(backend_url),
    )
