# LLM Document Q&A

**Live Demo:** [Streamlit app](https://llm-document-app.streamlit.app/) ·
[FastAPI backend](https://llm-document-qa.onrender.com) ·
[API docs](https://llm-document-qa.onrender.com/docs)

## Overview

A FastAPI and Streamlit application for asking questions about text-based PDFs. It stores extracted document chunks and embeddings in PostgreSQL, retrieves and reranks relevant passages, then returns an LLM-generated answer with source references.

## Features

- PDF validation, text extraction, page-aware chunking, and embedding generation.
- Semantic search using cosine similarity, followed by NVIDIA reranking.
- Context-based answers generated through OpenRouter with source passages.
- Reprocessing and embedding backfill endpoints.
- Optional API-key protection in production; public `/health` and `/ready` checks.
- Sample retrieval and answer evaluation scripts.

## Architecture

```text
PDF → Extract text by physical page → Chunk → Embed → PostgreSQL
Question → Embed → Cosine similarity search → NVIDIA rerank → OpenRouter answer + sources
                                      FastAPI API ↕ Streamlit frontend
```

PDF chunks and JSON-serialized embedding vectors are stored in PostgreSQL. Similarity ranking is computed in Python; the selected passages are sent to OpenRouter for reranking and answer generation.

## Technology

Python 3.11 · FastAPI · Pydantic · SQLAlchemy · PostgreSQL · Alembic · psycopg · pypdf · Streamlit · Pytest · OpenRouter

- Embeddings: `nvidia/nemotron-3.5-embed-1b:free`
- Reranking: `nvidia/nemotron-3.5-rerank-8b:free`
- Generation: `nvidia/nemotron-3-ultra-550b-a55b:free`

## Project Layout

```text
app/                 API, ORM models, configuration, and RAG services
migrations/          Alembic environment and additive schema revisions
streamlit_app/       UI, API client, and frontend tests
tests/               Backend tests, including disposable migration tests
scripts/              Evaluation and pipeline utilities
docs/ evaluation/     Sample PDF and curated evaluation data
```

## Local Setup

Use Python 3.11 and Docker. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -r streamlit_app/requirements.txt
```

Start a local PostgreSQL container (the named volume preserves its data):

```powershell
docker run --name llm-documents-db -e POSTGRES_USER=llmuser -e POSTGRES_PASSWORD=change-this-password -e POSTGRES_DB=llm_documents -p 5433:5432 -v llm-documents-data:/var/lib/postgresql/data -d postgres:16
```

Copy `.env.example` to `.env`; set `DATABASE_URL` to the local database, and configure an OpenRouter key. For a fresh database, start the backend once so the current application creates its tables, stop it, run `alembic upgrade head`, then restart it. For an existing database, apply `alembic upgrade head` before starting the updated application. Startup uses SQLAlchemy `create_all()` to create missing tables; it does not automatically alter existing tables or run Alembic.

## Production Database Migrations

Render's Start Command must be `python -m app.startup`. The entrypoint runs `python -m alembic upgrade head` through Alembic's API and starts Uvicorn only if the upgrade succeeds. PostgreSQL advisory locking serializes concurrent startup migrations across service instances. Other database engines skip that lock. Migrations are safe to rerun after success. `/ready` checks database connectivity and that all application tables and columns exist; it returns 503 and logs missing schema identifiers if the database is reachable but behind the code.

The verified production output shows Alembic at `20261215_02`, while both nullable metadata columns are absent. That is schema drift; the revision number alone does not describe the physical schema. Revision `20261216_03` repairs this specific state by adding whichever of `document_chunks.page_number` and `documents.extracted_text_version` are missing. It requires both existing tables, preserves rows, and is safe to rerun. Its downgrade intentionally leaves these columns in place because it cannot know whether a column predated the repair revision. Earlier downgrades can remove their respective columns and should not be used for routine rollback.

Before changing the Render Start Command, verify the target database identity, expected tables, current revision, physical columns, and a provider-supported backup. Revisions `20261215_01` and `20261215_02` originally added the two nullable columns; neither deletes rows. Do not use this command with a new or otherwise unverified database. Application startup still calls `create_all()` for initial table creation, but it does not replace Alembic or alter existing table definitions.

If the provider permits an external PostgreSQL connection, use this read-only PowerShell preflight. Enter the connection URL through the secure prompt; the commands never display it:

```powershell
$secureUrl = Read-Host "Production DATABASE_URL" -AsSecureString
$urlPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureUrl)
try {
    $env:DATABASE_URL = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($urlPointer)
    # Only read the current revision and local heads at this stage.
    .\.venv\Scripts\python.exe -m alembic current
    if ($LASTEXITCODE -ne 0) { throw "Could not read the current migration revision." }
    .\.venv\Scripts\python.exe -m alembic heads
    if ($LASTEXITCODE -ne 0) { throw "Could not read the local migration heads." }
    .\.venv\Scripts\python.exe -c 'import os; from sqlalchemy import create_engine, inspect; e=create_engine(os.environ["DATABASE_URL"]); i=inspect(e); t=set(i.get_table_names()); print("document_chunks.page_number:", "missing_table" if "document_chunks" not in t else ("present" if any(c["name"] == "page_number" for c in i.get_columns("document_chunks")) else "missing_column")); print("documents.extracted_text_version:", "missing_table" if "documents" not in t else ("present" if any(c["name"] == "extracted_text_version" for c in i.get_columns("documents")) else "missing_column")); e.dispose()'
    if ($LASTEXITCODE -ne 0) { throw "Could not inspect the production schema." }
}
finally {
    Remove-Item Env:DATABASE_URL -ErrorAction SilentlyContinue
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($urlPointer)
    $secureUrl.Dispose()
}
```

Use the repository virtual environment and do not put the production URL in `.env`, source files, or command arguments. Once you confirm this is the intended database and the backup is complete, update Render's Start Command to `python -m app.startup` and deploy. A failed migration exits before Uvicorn starts, so Render will not route requests to the new instance. Confirm `/ready` returns 200 and review the deployment logs before testing uploads. Roll back the application deployment if needed; do not run Alembic downgrade as a routine rollback. If external access is disabled, Render's paid-plan pre-deploy command can run `python -m alembic upgrade head` before the Start Command; configure the same one-time preflight and backup first.

Run the backend (the explicit env-file option loads `.env`):

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000 --env-file .env
```

Run the Streamlit UI in a second terminal:

```powershell
python -m streamlit run streamlit_app/app.py
```

Run tests from the repository root:

```powershell
python -m pytest
```

## Configuration

Set these in the backend `.env` file:

- `DATABASE_URL` — SQLAlchemy PostgreSQL URL; `.env.example` uses localhost port `5433`.
- `OPENROUTER_API_KEY` — used for embedding, reranking, and generation requests.
- `APP_ENV` — use `development` locally; production requires `API_KEY`.
- Optional model, provider, timeout, chunk, and retrieval settings are listed in `.env.example` and defaulted in `app/config.py`.

The Streamlit app reads `BACKEND_API_URL` and `BACKEND_API_KEY` from Streamlit secrets first, then environment variables. The URL defaults to the deployed backend; no API key is provided by default. For Streamlit Community Cloud, enter both values under **Settings → Secrets**. Do not commit `.env` or `.streamlit/secrets.toml`.

## API

`/health`, `/ready`, `/docs`, and `/openapi.json` are public. In production, other routes require `X-API-Key`; development and test modes bypass API-key checks.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/documents/upload` | Validate and upload a PDF; extract, chunk, embed, and store it |
| `GET` | `/documents` | List document metadata |
| `POST` | `/documents` | Create document metadata |
| `POST` | `/documents/{id}/reprocess` | Rebuild chunks from stored extracted text |
| `POST` | `/documents/{id}/embeddings` | Backfill missing embeddings |
| `POST` | `/search` | Retrieve and rerank passages |
| `POST` | `/ask` | Generate an answer and source references |
| `GET` | `/documents/{id}/chunks`, `/chunks/{id}` | Read stored chunks |
| `GET` | `/health`, `/ready` | Check API liveness and database readiness |

Search and ask accept JSON such as `{"query":"What is the leave policy?","top_k":5}`. Protected deployments also require the `X-API-Key` request header. Uploads are sent as multipart form data with the `file` field.

`/ask` sources include the retrieved document and chunk IDs, filename, source text, and physical PDF page when known. Page numbers are 1-based; legacy records retain `null`. Attribution selects passages using lexical evidence and does not prove that a passage entails every part of the answer.

## Evaluation

`evaluation/retrieval_dataset.json` contains nine curated questions for the supplied sample handbook; relevance labels and answer facts were reviewed against that PDF. The recorded live OpenRouter retrieval run evaluated eight questions with relevant chunks:

- Before reranking: Recall@1 `0.8125`, Recall@3 `1.0`, Recall@5 `1.0`.
- After reranking: Recall@1 `0.9375`, Recall@3 `1.0`, Recall@5 `1.0`.
- Answer evaluation: 13/13 curated answer fact slots matched; mean lexical token F1 was `0.5299`. Two captured unanswerable responses passed the corrected local abstention check (2/2).

These are sample-specific results, not a general accuracy guarantee. Relevance and answer diagnostics use curated labels and lexical/anchor heuristics; generated answers were not independently rated by multiple human reviewers. Live scripts require `--live` and make real provider requests; ordinary tests use no live provider calls.

## Limitations and Security

- No OCR: scanned PDFs without extractable text are rejected. Uploads are limited to 10 MiB.
- Documents are in a shared library with no per-user ownership or access isolation; do not upload confidential material.
- Rate limiting is in process and is not shared across workers or instances.
- Embeddings, reranking, and generation depend on OpenRouter; selected document passages and questions leave the application for processing.
- Retrieval computes cosine similarity in Python and is intended for a small collection.

**License:** MIT — see [LICENSE](LICENSE).
