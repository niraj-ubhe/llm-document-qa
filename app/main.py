from contextlib import asynccontextmanager
from collections import defaultdict, deque
import logging
import re
from secrets import compare_digest
from threading import Lock
from time import monotonic
import traceback
from fastapi import Depends, FastAPI, File, Header, HTTPException, Path, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy import inspect as sqlalchemy_inspect
from sqlalchemy import text
from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import Base, SessionLocal, engine
from app.config import (
    API_KEY,
    APP_ENV,
    DOCUMENT_ADMIN_API_KEY,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    GENERATION_CONTEXT_CHUNK_LIMIT,
    GENERATION_MODEL,
    MAX_RERANK_DOCUMENT_CHARS,
    SEARCH_CANDIDATE_LIMIT,
)
from app.models import Document, DocumentChunk
from app.schemas import (
    DocumentChunkResponse,
    DocumentCreate,
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentReprocessResponse,
    DocumentResponse,
    DocumentUploadResponse,
    AskResponse,
    AskSource,
    EmbeddingBackfillResponse,
    SearchRequest,
    SearchResponse,
)
from app.services.chunking import chunk_pages, chunk_stored_text_pages
from app.services.embeddings import embed_texts
from app.services.generation import NOT_FOUND_ANSWER, generate_answer
from app.services.openrouter import ProviderError
from app.services.pdf_extraction import (
    MAX_UPLOAD_SIZE,
    PDFProcessingError,
    extract_pdf_text,
)
from app.services.reranking import rerank_candidates
from app.services.retrieval import rank_candidates
from app.services.source_attribution import select_supporting_chunks

logger = logging.getLogger(__name__)
_PG_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_$]{0,62}\Z")
_PG_QUOTED_VALUE = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")
_SAFE_SCHEMA_SQLSTATES = {
    "3F000",  # invalid_schema_name
    "42703",  # undefined_column
    "42704",  # undefined_object
    "42710",  # duplicate_object
    "42P01",  # undefined_table
    "42P07",  # duplicate_table
    "42804",  # datatype_mismatch
}


def _safe_pg_identifier(value: object) -> str:
    if value is None:
        return "none"
    if isinstance(value, str) and _PG_IDENTIFIER.fullmatch(value):
        return value
    return "redacted"


def _safe_pg_primary_message(message: object, sqlstate: str) -> str:
    """Log redacted schema errors; omit primary text that could contain row values."""
    if not isinstance(message, str) or not message:
        return "unavailable"
    if sqlstate not in _SAFE_SCHEMA_SQLSTATES:
        # Other error classes can include row or input values in primary text.
        return "omitted_for_privacy"

    safe_message = _PG_QUOTED_VALUE.sub("[redacted]", message)
    safe_message = re.sub(
        r"(?i)\b(?:postgres(?:ql)?(?:\+\w+)?|postgresql)://[^\s]+",
        "[redacted-db-url]",
        safe_message,
    )
    safe_message = re.sub(
        r"(?i)\b([A-Za-z0-9_.-]*(?:password|passwd|token|api[_-]?key|database[_-]?url|authorization)[A-Za-z0-9_.-]*)\s*[=:]\s*[^\s,;]+",
        r"\1=[redacted]",
        safe_message,
    )
    safe_message = re.sub(
        r"(?i)\bbearer\s+\S+", "Bearer [redacted]", safe_message
    )
    safe_message = re.sub(
        r"\b(?:sk-or-v1|sk)-[A-Za-z0-9_-]{8,}\b",
        "[redacted-key]",
        safe_message,
    )
    safe_message = re.sub(
        r"(?i)(\bkey\s+\([^)]*\)\s*=\s*)\([^)]*\)",
        r"\1[redacted]",
        safe_message,
    )
    safe_message = re.sub(r"[\r\n\t\x00-\x1f\x7f]+", " ", safe_message)
    return safe_message.strip()[:240] or "unavailable"


def _postgres_diagnostics(error: SQLAlchemyError) -> dict[str, str]:
    """Extract bounded PostgreSQL diagnostics without SQL or bound parameters."""
    original = getattr(error, "orig", None)
    sqlstate_value = getattr(original, "sqlstate", None) or getattr(
        original, "pgcode", None
    )
    sqlstate = (
        sqlstate_value
        if isinstance(sqlstate_value, str)
        and re.fullmatch(r"[0-9A-Z]{5}", sqlstate_value)
        else "unavailable"
    )
    diagnostic = getattr(original, "diag", None)

    return {
        "driver_exception_type": _safe_pg_identifier(
            type(original).__name__ if original is not None else None
        ),
        "sqlstate": sqlstate,
        "postgres_primary": _safe_pg_primary_message(
            getattr(diagnostic, "message_primary", None), sqlstate
        ),
        "schema_name": _safe_pg_identifier(
            getattr(diagnostic, "schema_name", None)
        ),
        "table_name": _safe_pg_identifier(getattr(diagnostic, "table_name", None)),
        "column_name": _safe_pg_identifier(
            getattr(diagnostic, "column_name", None)
        ),
        "constraint_name": _safe_pg_identifier(
            getattr(diagnostic, "constraint_name", None)
        ),
    }

@asynccontextmanager
async def lifespan(app: FastAPI):
    if APP_ENV == "production" and not API_KEY:
        raise RuntimeError("API_KEY is required when APP_ENV=production.")
    if APP_ENV == "production" and engine.dialect.name == "sqlite":
        raise RuntimeError("Production requires PostgreSQL; SQLite is not supported.")
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(lifespan=lifespan)

_rate_windows: dict[tuple[str, str], deque[float]] = defaultdict(deque)
_rate_lock = Lock()
_RATE_RULES = {"/documents/upload": (5, 60), "/search": (10, 60), "/ask": (10, 60)}
_PUBLIC_PATHS = {"/", "/health", "/ready", "/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}


@app.middleware("http")
async def deployment_guards(request: Request, call_next):
    path = request.url.path
    # Development and automated tests are explicit non-production modes.
    if APP_ENV not in {"development", "test"} and path not in _PUBLIC_PATHS:
        supplied = request.headers.get("X-API-Key", "")
        if not API_KEY or not supplied or not compare_digest(supplied, API_KEY):
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key."}, headers={"WWW-Authenticate": "ApiKey"})

    if path == "/documents/upload" and request.method == "POST":
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_UPLOAD_SIZE + 1024 * 1024:
                    return JSONResponse(status_code=413, content={"detail": "PDF must be 10 MB or smaller."})
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})

    rule = _RATE_RULES.get(path)
    if rule and request.method == "POST":
        limit, period = rule
        client_ip = request.client.host if request.client else "unknown"
        now = monotonic()
        with _rate_lock:
            bucket = _rate_windows[(path, client_ip)]
            while bucket and now - bucket[0] >= period:
                bucket.popleft()
            if len(bucket) >= limit:
                return JSONResponse(status_code=429, content={"detail": "Request rate limit exceeded. Please try again later."})
            bucket.append(now)
    return await call_next(request)


def _openapi_with_api_key():
    if app.openapi_schema:
        return app.openapi_schema
    from fastapi.openapi.utils import get_openapi
    schema = get_openapi(title=app.title, version=app.version, routes=app.routes)
    schema.setdefault("components", {}).setdefault("securitySchemes", {})["ApiKeyAuth"] = {
        "type": "apiKey", "in": "header", "name": "X-API-Key"
    }
    for path, operations in schema.get("paths", {}).items():
        if path not in _PUBLIC_PATHS:
            for operation in operations.values():
                if isinstance(operation, dict):
                    operation["security"] = [{"ApiKeyAuth": []}]
    app.openapi_schema = schema
    return schema


app.openapi = _openapi_with_api_key


def get_db():
    with SessionLocal() as session:
        yield session


@app.get("/")
def read_root():
    return {"message": "LLM Document Q&A API"}


@app.get("/health")
def read_health():
    return {"status": "ok"}


@app.get("/ready")
def read_ready():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
            inspector = sqlalchemy_inspect(connection)
            existing_tables = set(inspector.get_table_names())
            missing_schema_items = []
            for table in Base.metadata.sorted_tables:
                if table.name not in existing_tables:
                    missing_schema_items.append(f"{table.name}.<table>")
                    continue
                existing_columns = {
                    column["name"]
                    for column in inspector.get_columns(table.name)
                }
                missing_schema_items.extend(
                    f"{table.name}.{column.name}"
                    for column in table.columns
                    if column.name not in existing_columns
                )
    except SQLAlchemyError as error:
        diagnostics = _postgres_diagnostics(error)
        stack_trace = "".join(traceback.format_tb(error.__traceback__)).rstrip()
        logger.error(
            "Database readiness check failed operation_stage=readiness_check "
            "exception_type=%s driver_exception_type=%s sqlstate=%s "
            "postgres_primary=%s schema_name=%s table_name=%s column_name=%s "
            "constraint_name=%s traceback=%s",
            type(error).__name__,
            diagnostics["driver_exception_type"],
            diagnostics["sqlstate"],
            diagnostics["postgres_primary"],
            diagnostics["schema_name"],
            diagnostics["table_name"],
            diagnostics["column_name"],
            diagnostics["constraint_name"],
            stack_trace,
        )
        raise HTTPException(status_code=503, detail="Database is unavailable.") from None
    if missing_schema_items:
        logger.error(
            "Database readiness check failed operation_stage=schema_readiness "
            "missing_schema_items=%s",
            ",".join(missing_schema_items),
        )
        raise HTTPException(
            status_code=503,
            detail="Database schema is not up to date.",
        )
    return {"status": "ready"}


@app.post("/documents", response_model=DocumentResponse, status_code=201)
def create_document(
    document_data: DocumentCreate, db: Session = Depends(get_db)
):
    document = Document(**document_data.model_dump())
    db.add(document)

    try:
        db.commit()
        db.refresh(document)
    except SQLAlchemyError as error:
        db.rollback()
        raise HTTPException(
            status_code=503, detail="Could not save document metadata."
        ) from error

    return document


@app.get("/documents", response_model=list[DocumentListResponse])
def list_documents(db: Session = Depends(get_db)):
    try:
        documents = db.scalars(
            select(Document).order_by(Document.created_at.desc(), Document.id.desc())
        ).all()
        chunk_counts = dict(
            db.execute(
                select(DocumentChunk.document_id, func.count(DocumentChunk.id))
                .group_by(DocumentChunk.document_id)
            ).all()
        )
        return [
            DocumentListResponse(
                id=document.id,
                filename=document.filename,
                content_type=document.content_type,
                status=document.status,
                created_at=document.created_at,
                chunk_count=chunk_counts.get(document.id, 0),
            )
            for document in documents
        ]
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503, detail="Could not retrieve document metadata."
        ) from error


@app.delete("/documents/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(
    document_id: int = Path(ge=1),
    admin_key: str | None = Header(default=None, alias="X-Document-Admin-Key"),
    db: Session = Depends(get_db),
):
    if not DOCUMENT_ADMIN_API_KEY:
        raise HTTPException(
            status_code=503, detail="Document deletion is not configured."
        )
    if not admin_key or not compare_digest(admin_key, DOCUMENT_ADMIN_API_KEY):
        raise HTTPException(
            status_code=403, detail="Administrator authorization is required."
        )

    try:
        document = db.get(Document, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        db.delete(document)
        db.commit()
    except HTTPException:
        raise
    except SQLAlchemyError as error:
        db.rollback()
        raise HTTPException(
            status_code=503, detail="Could not delete the document."
        ) from error

    return DocumentDeleteResponse(id=document_id, deleted=True)


@app.post("/documents/upload", response_model=DocumentUploadResponse, status_code=201)
def upload_document(
    file: UploadFile = File(...), db: Session = Depends(get_db)
):
    try:
        extraction = extract_pdf_text(
            file.file,
            filename=file.filename,
            content_type=file.content_type,
            max_size=MAX_UPLOAD_SIZE,
        )
    except PDFProcessingError as error:
        raise HTTPException(
            status_code=error.status_code, detail=error.detail
        ) from error

    page_chunks = chunk_pages(
        [(page.page_number, page.text) for page in extraction.pages],
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
    )
    document_chunks = [chunk.text for chunk in page_chunks]
    if not document_chunks:
        raise HTTPException(status_code=422, detail="The PDF contains no chunkable text.")

    # Call the external provider before writing anything, so a provider failure
    # cannot leave a document row without all of its chunks and embeddings.
    try:
        embeddings = embed_texts(document_chunks)
    except ProviderError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not generate document embeddings. Check Cloudflare Workers AI configuration and retry.",
        ) from error

    document = Document(
        filename=extraction.filename,
        content_type="application/pdf",
        status=extraction.status,
        extracted_text=extraction.stored_text,
        extracted_text_version=extraction.stored_text_version,
    )
    db.add(document)

    persistence_stage = "document_flush"
    try:
        db.flush()
        persistence_stage = "chunk_enqueue"
        db.add_all(
            DocumentChunk(
                document_id=document.id,
                chunk_index=chunk_index,
                text=chunk,
                embedding=embeddings[chunk_index],
                page_number=page_chunks[chunk_index].page_number,
            )
            for chunk_index, chunk in enumerate(document_chunks)
        )
        persistence_stage = "chunk_commit"
        db.commit()
        persistence_stage = "document_refresh"
        db.refresh(document)
    except SQLAlchemyError as error:
        # SQLAlchemy exceptions can include SQL parameters. Log only sanitized
        # driver diagnostics and stack frames, never the exception value/SQL.
        stack_trace = "".join(traceback.format_tb(error.__traceback__)).rstrip()
        diagnostics = _postgres_diagnostics(error)
        logger.error(
            "PDF upload persistence failed operation_stage=%s exception_type=%s "
            "driver_exception_type=%s sqlstate=%s postgres_primary=%s "
            "schema_name=%s table_name=%s column_name=%s constraint_name=%s traceback=%s",
            persistence_stage,
            type(error).__name__,
            diagnostics["driver_exception_type"],
            diagnostics["sqlstate"],
            diagnostics["postgres_primary"],
            diagnostics["schema_name"],
            diagnostics["table_name"],
            diagnostics["column_name"],
            diagnostics["constraint_name"],
            stack_trace,
        )
        db.rollback()
        raise HTTPException(
            status_code=503, detail="Could not save the uploaded document."
        ) from error

    return DocumentUploadResponse(
        id=document.id,
        filename=document.filename,
        page_count=extraction.page_count,
        character_count=len(extraction.text),
        chunk_count=len(document_chunks),
        status=document.status,
    )


@app.post(
    "/documents/{document_id}/reprocess",
    response_model=DocumentReprocessResponse,
)
def reprocess_document(
    document_id: int = Path(ge=1), db: Session = Depends(get_db)
):
    """Rechunk one document and replace its vectors only after generation succeeds."""
    try:
        document = db.get(Document, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        extracted_text = document.extracted_text
        extracted_text_version = document.extracted_text_version
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503, detail="Could not retrieve document text."
        ) from error

    if not extracted_text or not extracted_text.strip():
        raise HTTPException(
            status_code=422,
            detail="This document has no stored extracted text to reprocess.",
        )

    page_chunks = chunk_stored_text_pages(
        extracted_text,
        encoding_version=extracted_text_version,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
    )
    document_chunks = [chunk.text for chunk in page_chunks]
    if not document_chunks:
        raise HTTPException(status_code=422, detail="The document contains no chunkable text.")

    # End the read-only lookup transaction before waiting on the embedding API.
    # Existing chunk rows remain untouched until the vectors are ready.
    db.rollback()
    try:
        embeddings = embed_texts(document_chunks)
    except ProviderError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not generate replacement embeddings. Existing chunks were kept.",
        ) from error

    try:
        with db.begin():
            current_document = db.get(Document, document_id)
            if current_document is None:
                raise HTTPException(status_code=404, detail="Document not found.")
            if current_document.extracted_text != extracted_text:
                raise HTTPException(
                    status_code=409,
                    detail="Stored document text changed during reprocessing; retry.",
                )
            if current_document.extracted_text_version != extracted_text_version:
                raise HTTPException(
                    status_code=409,
                    detail="Stored document text format changed during reprocessing; retry.",
                )

            db.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == document_id
                )
            )
            db.add_all(
                DocumentChunk(
                    document_id=document_id,
                    chunk_index=chunk_index,
                    text=chunk,
                    embedding=embeddings[chunk_index],
                    page_number=page_chunks[chunk_index].page_number,
                )
                for chunk_index, chunk in enumerate(document_chunks)
            )
            status = current_document.status
    except HTTPException:
        raise
    except SQLAlchemyError as error:
        db.rollback()
        raise HTTPException(
            status_code=503,
            detail="Could not replace document chunks. Existing chunks were kept.",
        ) from error

    return DocumentReprocessResponse(
        document_id=document_id,
        chunk_count=len(document_chunks),
        status=status,
    )


@app.post(
    "/documents/{document_id}/embeddings",
    response_model=EmbeddingBackfillResponse,
)
def embed_missing_document_chunks(
    document_id: int = Path(ge=1), db: Session = Depends(get_db)
):
    try:
        document = db.get(Document, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        chunks = db.scalars(
            select(DocumentChunk)
            .where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.embedding.is_(None),
            )
            .order_by(DocumentChunk.chunk_index)
        ).all()
        already_embedded_count = db.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.embedding.is_not(None),
            )
        )
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503, detail="Could not retrieve document chunks."
        ) from error

    if not chunks:
        return EmbeddingBackfillResponse(
            document_id=document_id,
            embedded_count=0,
            already_embedded_count=already_embedded_count or 0,
        )
    try:
        embeddings = embed_texts([chunk.text for chunk in chunks])
    except ProviderError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not generate missing embeddings. Check Cloudflare Workers AI configuration and retry.",
        ) from error

    try:
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding
        db.commit()
    except SQLAlchemyError as error:
        db.rollback()
        raise HTTPException(
            status_code=503, detail="Could not save chunk embeddings."
        ) from error

    return EmbeddingBackfillResponse(
        document_id=document_id,
        embedded_count=len(chunks),
        already_embedded_count=already_embedded_count or 0,
    )


def _retrieve_results(
    query: str, top_k: int, db: Session
) -> tuple[list[tuple[DocumentChunk, float, float]], bool]:
    """Run the shared embedding, cosine-search, and reranking pipeline."""
    try:
        chunks = db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.embedding.is_not(None))
            .order_by(DocumentChunk.id)
        ).all()
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503, detail="Could not retrieve searchable chunks."
        ) from error

    if not chunks:
        return [], False

    try:
        query_embedding = embed_texts([query], input_type="query")[0]
    except ProviderError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not generate a search embedding. Check Cloudflare Workers AI configuration and retry.",
        ) from error

    candidates = rank_candidates(chunks, query_embedding, SEARCH_CANDIDATE_LIMIT)
    if not candidates:
        return [], False

    try:
        reranked = rerank_candidates(query, candidates, top_k)
        return reranked, bool(reranked)
    except ProviderError as error:
        logger.warning(
            "Reranking unavailable; using vector retrieval results category=%s status_code=%s",
            error.category,
            error.status_code if error.status_code is not None else "n/a",
        )
        return [
            (chunk, similarity, similarity)
            for chunk, similarity in candidates[:top_k]
        ], False


@app.post("/search", response_model=SearchResponse)
def search_documents(request: SearchRequest, db: Session = Depends(get_db)):
    results, was_reranked = _retrieve_results(request.query, request.top_k, db)
    return SearchResponse(
        results=[
            {
                "document_id": chunk.document_id,
                "chunk_id": chunk.id,
                "chunk_index": chunk.chunk_index,
                "filename": chunk.document.filename,
                "page_number": chunk.page_number,
                "similarity_score": similarity,
                "relevance_score": relevance,
                "text": chunk.text,
            }
            for chunk, similarity, relevance in results
        ],
        reranked=was_reranked,
    )


@app.post("/ask", response_model=AskResponse)
def ask_documents(request: SearchRequest, db: Session = Depends(get_db)):
    """Retrieve and rerank document passages, then generate a grounded answer."""
    retrieved, _was_reranked = _retrieve_results(request.query, request.top_k, db)
    selected = []
    seen_chunk_ids = set()
    context_limit = min(request.top_k, GENERATION_CONTEXT_CHUNK_LIMIT)
    for item in retrieved:
        chunk = item[0]
        if not chunk.text or not chunk.text.strip() or chunk.id in seen_chunk_ids:
            continue
        selected.append(item)
        seen_chunk_ids.add(chunk.id)
        if len(selected) >= context_limit:
            break

    if not selected:
        return AskResponse(
            query=request.query,
            answer=NOT_FOUND_ANSWER,
            sources=[],
            model=GENERATION_MODEL,
        )

    try:
        answer = generate_answer(
            request.query,
            [chunk.text[:MAX_RERANK_DOCUMENT_CHARS] for chunk, _, _ in selected],
        )
    except ProviderError as error:
        if error.status_code == 429:
            raise HTTPException(
                status_code=429,
                detail="Gemini API rate limit reached. Please try again later.",
            ) from error
        raise HTTPException(
            status_code=503,
            detail="Could not generate an answer. Check Gemini API configuration and retry.",
        ) from error

    source_chunks = select_supporting_chunks(
        answer,
        [chunk for chunk, _similarity, _relevance in selected],
        question=request.query,
    )
    if not source_chunks and answer != NOT_FOUND_ANSWER:
        # Without a matching source, do not return a generated claim unsupported
        # by the context that this request selected.
        answer = NOT_FOUND_ANSWER

    return AskResponse(
        query=request.query,
        answer=answer,
        sources=[
            AskSource(
                document_id=chunk.document_id,
                chunk_id=chunk.id,
                chunk_index=chunk.chunk_index,
                filename=chunk.document.filename,
                page_number=chunk.page_number,
                text=chunk.text,
            )
            for chunk in source_chunks
        ],
        model=GENERATION_MODEL,
    )


@app.get(
    "/documents/{document_id}/chunks",
    response_model=list[DocumentChunkResponse],
)
def list_document_chunks(
    document_id: int = Path(ge=1),
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=100),
    db: Session = Depends(get_db),
):
    try:
        document = db.get(Document, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        return db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
            .offset(offset)
            .limit(limit)
        ).all()
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503, detail="Could not retrieve document chunks."
        ) from error


@app.get("/chunks/{chunk_id}", response_model=DocumentChunkResponse)
def get_document_chunk(
    chunk_id: int = Path(ge=1), db: Session = Depends(get_db)
):
    try:
        chunk = db.get(DocumentChunk, chunk_id)
        if chunk is None:
            raise HTTPException(status_code=404, detail="Document chunk not found.")
        return chunk
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503, detail="Could not retrieve document chunk."
        ) from error
