# LLM Document Q&A

- **Live Demo:** [Streamlit App](https://llm-document-app.streamlit.app/)
- **API Backend:** [FastAPI](https://llm-document-qa.onrender.com)
- **API Documentation:** [Swagger UI](https://llm-document-qa.onrender.com/docs)

## Project Overview

LLM Document Q&A is a FastAPI and Streamlit application for searching and asking questions about text-based PDFs. It retrieves relevant document passages and uses them to generate answers with source references.

## Live Demo

- [Try the Streamlit app](https://llm-document-app.streamlit.app/)
- [Open the FastAPI backend](https://llm-document-qa.onrender.com)
- [Explore the API documentation](https://llm-document-qa.onrender.com/docs)

## Features

- Upload text PDFs up to 10 MiB and extract their contents.
- Split text into overlapping chunks and generate embeddings.
- Search relevant passages with similarity scores and reranking.
- Ask questions and receive answers with document and chunk references.
- Manage documents, reprocess chunks, and backfill embeddings through the API.
- Protect production endpoints with an API key; expose public health and readiness checks.

## RAG Workflow

```text
PDF Upload → Text Extraction → Chunking → Embeddings → Similarity Search → Reranking → LLM Answer Generation
```

## Tech Stack

- Python 3.11, FastAPI, Uvicorn, Pydantic, Streamlit, and Requests
- PostgreSQL with SQLAlchemy and psycopg; pypdf for PDF text extraction
- OpenRouter with NVIDIA Nemotron models:
  - Embeddings: `nvidia/nemotron-3.5-embed-1b:free`
  - Reranking: `nvidia/nemotron-3.5-rerank-8b:free`
  - Generation: `nvidia/nemotron-3-ultra-550b-a55b:free`

## Architecture

```text
app/                 FastAPI routes, database models, configuration, and RAG services
streamlit_app/       Streamlit UI, API client, and frontend tests
tests/               Backend tests
scripts/             Pipeline tools and offline evaluation
docs/, evaluation/   Sample documents and evaluation data
```

PDF chunks and JSON-stored embeddings are saved in PostgreSQL. Search embeds a query, ranks stored vectors by cosine similarity in Python, and reranks candidates. The `/ask` route sends selected passages to the generation model and returns heuristic source references.

## Local Setup

From the repository root, create a Python 3.11 environment and install dependencies:

```shell
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements-dev.txt
python -m pip install -r streamlit_app/requirements.txt
```

Copy `.env.example` to `.env`, configure the database and OpenRouter values, then run the backend:

```shell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal, run the frontend:

```shell
python -m streamlit run streamlit_app/app.py
```

## Environment Variables

- Backend: `DATABASE_URL` and `OPENROUTER_API_KEY`. Set `APP_ENV=production` and `API_KEY` in production; send the key in the `X-API-Key` header. Development and test modes bypass API-key checks.
- Streamlit: `BACKEND_API_KEY` is required to enable protected actions. `BACKEND_API_URL` defaults to the deployed Render backend. Values are read from Streamlit secrets first, then environment variables.
- Model and tuning overrides include `OPENROUTER_EMBEDDING_MODEL`, `OPENROUTER_RERANK_MODEL`, `GENERATION_MODEL`, `CHUNK_SIZE`, and `CHUNK_OVERLAP`. Defaults are defined in `app/config.py`.
- For local Streamlit secrets, copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml`. In Community Cloud, enter `BACKEND_API_URL` and `BACKEND_API_KEY` under the app's **Settings → Secrets**. Never commit actual secrets.

## Limitations

- The demo uses a shared document library without per-user isolation; do not upload confidential documents.
- PDF uploads are limited to 10 MiB. Scanned PDFs are unsupported; OCR is not implemented.
- Questions and selected passages are sent to OpenRouter for model processing.
- Cosine search runs in Python and is intended for a small collection. Source attribution is heuristic, not proof of answer correctness.

**License:** MIT — see [LICENSE](LICENSE).
