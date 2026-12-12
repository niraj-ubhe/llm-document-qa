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

## Streamlit demo frontend

The separate `streamlit_app/` frontend lets visitors upload PDFs, search passages, and ask questions through the deployed FastAPI API. It sends protected requests from the Streamlit server, so visitors do not enter or receive the backend API key. The demo uses the backend's shared document library; do not upload private or confidential files.

### Run locally

From the repository root, install the frontend dependencies and start Streamlit:

```powershell
python -m pip install -r streamlit_app/requirements.txt
python -m streamlit run streamlit_app/app.py
```

The deployed Render backend URL (`https://llm-document-qa.onrender.com`) is the default when `BACKEND_API_URL` is not set. For local secrets, copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml` and set the private key there; `.gitignore` excludes the real secrets file. Configuration is read in this order: Streamlit secrets first, then environment variables. There is no default API key. If it is missing, the page shows a specific configuration notice and protected actions stay disabled, while the public health and readiness checks still run.

### Deploy on Streamlit Community Cloud

1. Push this repository to GitHub and create a Streamlit Community Cloud app from it.
2. Select `streamlit_app/app.py` as the app's main file. The dependency file `streamlit_app/requirements.txt` is beside the entrypoint.
3. In the deployed app's **Settings → Secrets**, add these TOML values, replacing the placeholder with the private key configured for the FastAPI backend on Render:

   ```toml
   BACKEND_API_URL = "https://llm-document-qa.onrender.com"
   BACKEND_API_KEY = "YOUR_PRIVATE_API_KEY"
   ```

   Use the plain URL shown above, without Markdown link syntax. Never commit the real `.streamlit/secrets.toml` file; enter the values in the deployed app's Secrets settings.
4. Save the secrets and deploy or reboot the Streamlit app. The frontend calls the existing Render service; it does not deploy or change the backend.

The Streamlit host must be able to make outbound HTTPS requests to the Render backend, and Render must have its `API_KEY` configured. Because backend calls are server-to-server, browser CORS configuration is not required. `/health` and `/ready` are checked without authentication; uploads, search, and ask use the private key on server-side HTTP requests.

## License

MIT. See [LICENSE](LICENSE).
