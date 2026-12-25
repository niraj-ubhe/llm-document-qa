# LLM Document Q&A

**Live demo:** [Streamlit app](https://llm-document-app.streamlit.app/) · [FastAPI backend](https://llm-document-qa.onrender.com) · [API docs](https://llm-document-qa.onrender.com/docs)

## Overview

A PDF question-answering app built with FastAPI and Streamlit. It extracts text from PDFs, retrieves relevant passages, and generates answers with source references.

## Features and technology

- Validates text-based PDFs, extracts page text, and creates page-aware chunks.
- Generates 768-dimensional vectors with Cloudflare Workers AI `@cf/google/embeddinggemma-2`.
- Stores documents, chunks, page numbers, and JSON embeddings in PostgreSQL.
- Ranks passages by cosine similarity, then reranks with OpenRouter. If reranking fails, the API uses the vector ranking.
- Generates grounded answers with Google's Gemini API and returns supporting source passages.
- Stack: Python 3.11, FastAPI, Pydantic, SQLAlchemy, Alembic, PostgreSQL, Streamlit, `pypdf`, `httpx`, and `requests`.
- OpenRouter handles reranking; Gemini handles answer generation. Configure `OPENROUTER_RERANK_MODEL` and `GENERATION_MODEL` to override their defaults.

## RAG workflow

```mermaid
flowchart TB
  subgraph ingest[PDF ingestion]
    PDF[PDF upload] --> Extract[Text extraction by page]
    Extract --> Chunk[Page-aware chunking]
    Chunk --> Embed[Cloudflare embeddings]
    Embed --> Store[(PostgreSQL)]
  end

  subgraph answer[Question answering]
    Q[User question] --> QEmbed[Cloudflare query embedding]
    Store --> Search[Vector similarity search]
    QEmbed --> Search
    Search --> Rank[OpenRouter reranking]
    Rank -->|success| LLM[Gemini answer generation]
    Rank -->|failure: vector results| LLM
    LLM --> Sources[Answer and source references]
  end
```

On upload, `pypdf` extracts text and physical page numbers; the API chunks each page, embeds the chunks, and stores them. For a question, the API embeds the query, searches stored vectors, reranks the candidates when possible, then generates an answer from the selected passages.

## Database

- `documents`: ID, filename, content type, status, extracted text, text-encoding version, and creation time.
- `document_chunks`: ID, document ID, chunk index, text, nullable page number, JSON embedding, and creation time. Chunk indexes are unique per document; deleting a document cascades to its chunks.

## Setup and configuration

Use Python 3.11 and PostgreSQL 16. The local `DATABASE_URL` in `.env.example` uses port `5433`. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -r streamlit_app/requirements.txt
Copy-Item .env.example .env
```

Set backend values in `.env` using these names: `DATABASE_URL`, `APP_ENV`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `OPENROUTER_API_KEY`, and `GEMINI_API_KEY`. `API_KEY` is required in production. Configure a different, long random `DOCUMENT_ADMIN_API_KEY` on Render for document deletion; do not place it in source control or Streamlit secrets. The Streamlit delete confirmation prompts an administrator for this key. Optional settings: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `OPENROUTER_RERANK_MODEL`, `GENERATION_MODEL`, `OPENROUTER_TIMEOUT_SECONDS`, `GENERATION_TIMEOUT_SECONDS`, `SEARCH_CANDIDATE_LIMIT`, `MAX_RERANK_DOCUMENT_CHARS`, and `GENERATION_CONTEXT_CHUNK_LIMIT`.

Do not commit `.env` or `.streamlit/secrets.toml`. Streamlit reads `BACKEND_API_URL` and `BACKEND_API_KEY` from secrets or environment variables. On Streamlit Community Cloud, set them under **Settings → Secrets**.

## Run locally and test the API

For a new local database, start the backend once to create the initial tables, stop it with Ctrl+C, run the migrations, then start it again. Confirm the target before migrating an existing database.

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000 --env-file .env
```

After stopping the first run, apply migrations:

```powershell
python -m alembic upgrade head
```

In another terminal, run the UI:

```powershell
python -m streamlit run streamlit_app/app.py
```

Use `http://127.0.0.1:8000/docs` to explore `POST /documents/upload`, `GET /documents`, `DELETE /documents/{document_id}`, `POST /search`, and `POST /ask`. The document list includes upload dates and chunk counts; deletion removes one document and its chunks in a database transaction. In production, deletion additionally requires `X-Document-Admin-Key` matching `DOCUMENT_ADMIN_API_KEY`. `/health` and `/ready` report liveness and database readiness. Protected production endpoints require `X-API-Key`. Run tests with `python -m pytest`.

## Evaluation

The retrieval dataset contains manually reviewed questions and relevant chunk labels for the sample PDF. The live retrieval script compares vector ranking with reranking using Recall@1, @3, and @5. The live answer script checks curated answer facts, lexical relevance, unsupported-fact anchors, and abstention. Both scripts require `--live` and make provider requests. The offline evaluator uses fixed vectors and hand-authored examples. No verified live evaluation report is committed, so this README makes no performance claims; `evaluation/example_predictions.json` is not live model output.

## Deployment and limitations

The backend runs on Render with Start Command `python -m app.startup`, which runs Alembic upgrades before Uvicorn. The migration chain expects the existing `documents` and `document_chunks` tables; verify the target schema before deployment. Configure backend environment variables in Render. The Streamlit frontend runs on Streamlit Community Cloud; configure `BACKEND_API_URL` and `BACKEND_API_KEY` in app secrets.

Production endpoints except `/health`, `/ready`, and API documentation require `X-API-Key`. The demo document library is shared and has no per-user ownership; do not upload confidential files. PDF text and questions are sent to Cloudflare and OpenRouter for provider processing. Scanned PDFs without extractable text are unsupported, uploads are limited to 10 MiB, and rate limits are process-local.
