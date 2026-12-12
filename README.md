# LLM Document Q&A

This is a PDF question-answering API I built with Python and FastAPI. It lets you upload a text-based PDF and ask questions about its contents. Answers include references to retrieved document chunks.

## Features
a
- Upload PDFs, extract their text, and split it into readable chunks.
- Store documents, chunks, and embeddings in PostgreSQL.
- Search document chunks by meaning, then rerank the best matches.
- Ask questions and receive an answer with source references.
- Reprocess a document and backfill missing embeddings.
- Run automated tests and a deterministic offline evaluation.

## Tech stack

- Python 3.11, FastAPI, and Uvicorn
- PostgreSQL with SQLAlchemy
- pypdf for PDF text extraction
- OpenRouter for model requests
- NVIDIA Nemotron models:
  - Embeddings: `nvidia/nemotron-3.5-embed-1b:free`
  - Reranking: `nvidia/nemotron-3.5-rerank-8b:free`
  - Answer generation: `nvidia/nemotron-3-ultra-550b-a55b:free`

## How it works

When a PDF is uploaded, the API extracts its text, chunks it around paragraph and sentence boundaries, creates an embedding for each chunk, and saves the data in PostgreSQL.

For a question, the API creates a question embedding and compares it with stored chunk embeddings using cosine similarity in Python. It reranks the strongest matches, sends selected passages to the generation model, and returns an answer with references to retrieved chunks.

## Example

**Question:** How many annual leave days do full-time employees receive?

**Expected answer from the sample handbook:** 18 days per calendar year.

**Question:** Does the handbook mention health insurance?

**Expected behavior:** Abstain because the sample handbook does not specify this.

Source references identify chunks selected by a heuristic. They are useful pointers, but do not guarantee that every answer claim is semantically supported.

## Running locally

You need Python 3.11, PostgreSQL, and the dependencies in `requirements-dev.txt`. Copy `.env.example` to `.env`, configure your database URL and `OPENROUTER_API_KEY`, then start the API:

```powershell
python -m uvicorn app.main:app --reload
```

OpenAPI docs are available at `http://127.0.0.1:8000/docs`. OpenRouter is required for live model-backed operations. Automated tests and offline evaluation do not require an API key.

## Deployment and API access

Set `APP_ENV=production` and provide a strong `API_KEY` in the hosting environment. Production startup fails when `API_KEY` is missing. Local development can use `APP_ENV=development`; automated tests use `APP_ENV=test`. Send the key on protected requests as `X-API-Key: <your key>`. Swagger's **Authorize** button is configured for this header. `/health` is a public liveness check; `/ready` is a public readiness check that runs `SELECT 1` against PostgreSQL.

The in-memory per-process IP limits are 5 uploads per minute, 10 `/search` requests per minute, and 10 `/ask` requests per minute. Counters are local to the running process, are not shared between instances, and reset when a process restarts. Render's request body handling may receive an upload before application code reads it; the application additionally rejects oversized declared bodies early and enforces the 10 MiB file limit while streaming to a spooled temporary file.

### Render and Neon

Create a Neon PostgreSQL database and set Render's `DATABASE_URL` to its connection string in SQLAlchemy psycopg form (`postgresql+psycopg://...`). Keep Neon SSL parameters supplied by its connection string. The app creates its existing tables on startup; it does not use SQLite in production. Configure these Render commands:

```text
Build: pip install -r requirements.txt
Start: uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

Set `APP_ENV=production`, `API_KEY`, `DATABASE_URL`, and `OPENROUTER_API_KEY` in Render's environment settings. The model settings `OPENROUTER_EMBEDDING_MODEL`, `OPENROUTER_RERANK_MODEL`, and `GENERATION_MODEL` retain their existing defaults; timeout settings are `OPENROUTER_TIMEOUT_SECONDS` and `GENERATION_TIMEOUT_SECONDS`. The API sends document passages, search questions, and selected question context to OpenRouter for embedding, reranking, and answer generation. Do not upload sensitive documents unless that processing is appropriate for their data.

## Limitations

- Scanned PDFs are not supported; OCR is not implemented.
- Cosine similarity runs in Python and may not scale to large collections.
- Source attribution is heuristic, not proof that an answer is correct.
- Offline evaluation uses fixed synthetic vectors and examples. It checks evaluation logic, not live model performance.

## License

MIT. See [LICENSE](LICENSE).
