from contextlib import asynccontextmanager
from collections import defaultdict, deque
from secrets import compare_digest
from threading import Lock
from time import monotonic
from tempfile import SpooledTemporaryFile

from fastapi import Depends, FastAPI, File, HTTPException, Path, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy import text
from pypdf import PdfReader
from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import Base, SessionLocal, engine
from app.config import (
    API_KEY,
    APP_ENV,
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
    DocumentReprocessResponse,
    DocumentResponse,
    DocumentUploadResponse,
    AskResponse,
    AskSource,
    EmbeddingBackfillResponse,
    SearchRequest,
    SearchResponse,
)
from app.services.chunking import chunk_text
from app.services.embeddings import embed_texts
from app.services.generation import NOT_FOUND_ANSWER, generate_answer
from app.services.openrouter import ProviderError
from app.services.reranking import rerank_candidates
from app.services.retrieval import rank_candidates
from app.services.source_attribution import select_supporting_chunks

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
UPLOAD_CHUNK_SIZE = 64 * 1024
MEMORY_SPOOL_SIZE = 1024 * 1024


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
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Database is unavailable.") from None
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


@app.get("/documents", response_model=list[DocumentResponse])
def list_documents(db: Session = Depends(get_db)):
    try:
        return db.scalars(select(Document).order_by(Document.id)).all()
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503, detail="Could not retrieve document metadata."
        ) from error


@app.post("/documents/upload", response_model=DocumentUploadResponse, status_code=201)
def upload_document(
    file: UploadFile = File(...), db: Session = Depends(get_db)
):
    filename = file.filename
    if (
        not filename
        or filename != filename.strip()
        or "/" in filename
        or "\\" in filename
        or len(filename) > 255
    ):
        raise HTTPException(status_code=400, detail="Provide a valid PDF filename.")

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are accepted.")

    content_type = file.content_type.lower() if file.content_type else None
    if content_type and content_type not in {
        "application/pdf",
        "application/octet-stream",
    }:
        raise HTTPException(status_code=415, detail="Only PDF files are accepted.")

    with SpooledTemporaryFile(max_size=MEMORY_SPOOL_SIZE) as pdf_file:
        file_size = 0
        header = bytearray()

        while chunk := file.file.read(UPLOAD_CHUNK_SIZE):
            file_size += len(chunk)
            if file_size > MAX_UPLOAD_SIZE:
                raise HTTPException(
                    status_code=413, detail="PDF must be 10 MB or smaller."
                )

            if len(header) < 1024:
                header.extend(chunk[: 1024 - len(header)])
            pdf_file.write(chunk)

        if file_size == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")

        if b"%PDF-" not in header:
            raise HTTPException(status_code=415, detail="The uploaded file is not a PDF.")

        pdf_file.seek(0)
        try:
            reader = PdfReader(pdf_file)
            if reader.is_encrypted:
                raise HTTPException(
                    status_code=422,
                    detail="Encrypted PDFs are not supported.",
                )
            page_count = len(reader.pages)
        except HTTPException:
            raise
        except Exception as error:
            raise HTTPException(
                status_code=400, detail="The PDF is invalid or cannot be read."
            ) from error

        page_texts = []
        page_extraction_failed = False
        for page_number in range(page_count):
            try:
                page_text = reader.pages[page_number].extract_text()
            except Exception:
                page_extraction_failed = True
                continue

            if page_text:
                page_texts.append(page_text)

        extracted_text = "\n\n".join(page_texts).strip()
        if not extracted_text:
            raise HTTPException(
                status_code=422,
                detail="The PDF contains no extractable text.",
            )

    extraction_status = "partial" if page_extraction_failed else "extracted"
    document_chunks = chunk_text(
        extracted_text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP
    )
    if not document_chunks:
        raise HTTPException(status_code=422, detail="The PDF contains no chunkable text.")

    # Call the external provider before writing anything, so a provider failure
    # cannot leave a document row without all of its chunks and embeddings.
    try:
        embeddings = embed_texts(document_chunks)
    except ProviderError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not generate document embeddings. Check OpenRouter configuration and retry.",
        ) from error

    document = Document(
        filename=filename,
        content_type="application/pdf",
        status=extraction_status,
        extracted_text=extracted_text,
    )
    db.add(document)

    try:
        db.flush()
        db.add_all(
            DocumentChunk(
                document_id=document.id,
                chunk_index=chunk_index,
                text=chunk,
                embedding=embeddings[chunk_index],
            )
            for chunk_index, chunk in enumerate(document_chunks)
        )
        db.commit()
        db.refresh(document)
    except SQLAlchemyError as error:
        db.rollback()
        raise HTTPException(
            status_code=503, detail="Could not save the uploaded document."
        ) from error

    return DocumentUploadResponse(
        id=document.id,
        filename=document.filename,
        page_count=page_count,
        character_count=len(extracted_text),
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
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503, detail="Could not retrieve document text."
        ) from error

    if not extracted_text or not extracted_text.strip():
        raise HTTPException(
            status_code=422,
            detail="This document has no stored extracted text to reprocess.",
        )

    document_chunks = chunk_text(
        extracted_text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP
    )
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
            detail="Could not generate missing embeddings. Check OpenRouter configuration and retry.",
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
) -> list[tuple[DocumentChunk, float, float]]:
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
        return []

    try:
        query_embedding = embed_texts([query])[0]
    except ProviderError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not generate a search embedding. Check OpenRouter configuration and retry.",
        ) from error

    candidates = rank_candidates(chunks, query_embedding, SEARCH_CANDIDATE_LIMIT)
    if not candidates:
        return []

    try:
        return rerank_candidates(query, candidates, top_k)
    except ProviderError as error:
        raise HTTPException(
            status_code=503,
            detail="Candidate retrieval succeeded, but reranking failed. Retry the search.",
        ) from error


@app.post("/search", response_model=SearchResponse)
def search_documents(request: SearchRequest, db: Session = Depends(get_db)):
    reranked = _retrieve_results(request.query, request.top_k, db)
    return SearchResponse(
        results=[
            {
                "document_id": chunk.document_id,
                "chunk_id": chunk.id,
                "chunk_index": chunk.chunk_index,
                "filename": chunk.document.filename,
                "similarity_score": similarity,
                "relevance_score": relevance,
                "text": chunk.text,
            }
            for chunk, similarity, relevance in reranked
        ],
        reranked=bool(reranked),
    )


@app.post("/ask", response_model=AskResponse)
def ask_documents(request: SearchRequest, db: Session = Depends(get_db)):
    """Retrieve and rerank document passages, then generate a grounded answer."""
    retrieved = _retrieve_results(request.query, request.top_k, db)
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
                detail="OpenRouter rate limit reached after retries. Please try again later.",
            ) from error
        raise HTTPException(
            status_code=503,
            detail="Could not generate an answer. Check OpenRouter configuration and retry.",
        ) from error

    source_chunks = select_supporting_chunks(
        answer, [chunk for chunk, _similarity, _relevance in selected]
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
