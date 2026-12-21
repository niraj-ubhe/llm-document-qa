import os

APP_ENV = os.getenv("APP_ENV", "production").strip().lower()
API_KEY = os.getenv("API_KEY")
if APP_ENV not in {"development", "test", "production"}:
    raise RuntimeError("APP_ENV must be development, test, or production.")


def _read_integer_setting(name: str, default: int) -> int:
    value = os.getenv(name, str(default))
    try:
        return int(value)
    except ValueError as error:
        raise RuntimeError(f"{name} must be an integer.") from error


def _read_optional_list_setting(name: str) -> tuple[str, ...] | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    if not items:
        return None
    return items


def _read_optional_boolean_setting(name: str) -> bool | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise RuntimeError(f"{name} must be a boolean (true or false).")


CHUNK_SIZE = _read_integer_setting("CHUNK_SIZE", 1000)
CHUNK_OVERLAP = _read_integer_setting("CHUNK_OVERLAP", 200)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")
CLOUDFLARE_EMBEDDING_MODEL = "@cf/google/embeddinggemma-2"
OPENROUTER_RERANK_MODEL = os.getenv(
    "OPENROUTER_RERANK_MODEL", "nvidia/nemotron-3.5-rerank-8b:free"
)
GENERATION_MODEL = os.getenv(
    "GENERATION_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"
)
GENERATION_PROVIDER_ORDER = _read_optional_list_setting("GENERATION_PROVIDER_ORDER")
GENERATION_PROVIDER_ONLY = _read_optional_list_setting("GENERATION_PROVIDER_ONLY")
GENERATION_ALLOW_FALLBACKS = _read_optional_boolean_setting(
    "GENERATION_ALLOW_FALLBACKS"
)
OPENROUTER_TIMEOUT_SECONDS = float(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "30"))
GENERATION_TIMEOUT_SECONDS = float(os.getenv("GENERATION_TIMEOUT_SECONDS", "90"))
# EmbeddingGemma 2 defaults to 768 dimensions. Keep this fixed so stored
# document vectors and query vectors cannot diverge through environment drift.
EMBEDDING_DIMENSIONS = 768
SEARCH_CANDIDATE_LIMIT = _read_integer_setting("SEARCH_CANDIDATE_LIMIT", 20)
MAX_RERANK_DOCUMENT_CHARS = _read_integer_setting("MAX_RERANK_DOCUMENT_CHARS", 6000)
GENERATION_CONTEXT_CHUNK_LIMIT = _read_integer_setting(
    "GENERATION_CONTEXT_CHUNK_LIMIT", 5
)

if CHUNK_SIZE <= 0:
    raise RuntimeError("CHUNK_SIZE must be greater than zero.")
if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise RuntimeError(
        "CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE."
    )
if OPENROUTER_TIMEOUT_SECONDS <= 0:
    raise RuntimeError("OPENROUTER_TIMEOUT_SECONDS must be greater than zero.")
if GENERATION_TIMEOUT_SECONDS <= 0:
    raise RuntimeError("GENERATION_TIMEOUT_SECONDS must be greater than zero.")
if EMBEDDING_DIMENSIONS <= 0:
    raise RuntimeError("EMBEDDING_DIMENSIONS must be greater than zero.")
if not 1 <= SEARCH_CANDIDATE_LIMIT <= 50:
    raise RuntimeError("SEARCH_CANDIDATE_LIMIT must be between 1 and 50.")
if MAX_RERANK_DOCUMENT_CHARS <= 0:
    raise RuntimeError("MAX_RERANK_DOCUMENT_CHARS must be greater than zero.")
if not 1 <= GENERATION_CONTEXT_CHUNK_LIMIT <= 20:
    raise RuntimeError("GENERATION_CONTEXT_CHUNK_LIMIT must be between 1 and 20.")
