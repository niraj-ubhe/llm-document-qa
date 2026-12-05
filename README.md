# LLM Document Q&A API

FastAPI PDF RAG (retrieval-augmented generation) API for uploading documents and asking questions grounded in their contents. Upload a text-based PDF, retrieve relevant passages, and ask questions through `POST /ask`. The API returns an answer with source references; a separate offline evaluator checks retrieval and answer-related diagnostics without calling a model.

## Key features

- PDF validation and text extraction with `pypdf`
- Paragraph- and sentence-aware chunking with configurable overlap
- PostgreSQL storage for document metadata, extracted text, chunks, and JSON embeddings
- Cosine-similarity candidate ranking followed by NVIDIA reranking
- Grounded answer generation, source selection, and abstention
- Document reprocessing and embedding backfill with database safety checks
- Offline evaluation with fixed synthetic vectors and curated fact slots
- Independent scripts for embedding, reranking, generation, and retrieval checks

## Technology stack and models

| Area | Technology / configured model |
|---|---|
| API | Python 3.11, FastAPI, Uvicorn |
| Database | PostgreSQL 17, SQLAlchemy 2.x, psycopg 3 |
| PDF extraction | pypdf |
| Embeddings | `nvidia/nemotron-3.5-embed-1b:free` (2,048 dimensions) |
| Reranking | `nvidia/nemotron-3.5-rerank-8b:free` |
| Generation | `nvidia/nemotron-3-ultra-550b-a55b:free` |
| Model gateway | OpenRouter |
| Tests | pytest, FastAPI TestClient, temporary SQLite database |

Python 3.11.5 is the version verified in the project workspace. Model IDs are application defaults and are also listed in `.env.example`; private environment settings can override them.

## Architecture and data flow

~~~mermaid
flowchart LR
    PDF[PDF upload] --> VALIDATE[Validate and extract text]
    VALIDATE --> CHUNK[Paragraph-aware chunking]
    CHUNK --> DOCEMBED[OpenRouter embedding model]
    DOCEMBED --> STORE[(PostgreSQL documents and chunks)]

    Q[Question] --> QEMBED[OpenRouter embedding model]
    STORE --> VECTORS[Read stored chunk vectors]
    QEMBED --> COSINE[Cosine similarity ranking]
    VECTORS --> COSINE
    COSINE --> RERANK[OpenRouter reranker]
    RERANK --> SELECT[Select bounded context]
    SELECT --> GENERATE[OpenRouter generation model]
    GENERATE --> ATTR[Local source-attribution heuristic]
    SELECT --> ATTR
    ATTR --> ANSWER[Answer and source references]

    FIXTURE[Evaluation JSON and fixed vectors] --> OFFLINE[Offline ranking and metrics]
    OFFLINE --> REPORT[Evaluation report]
    OFFLINE["Offline ranking and metrics<br/>(no PostgreSQL or OpenRouter)"] --> REPORT
~~~

### Ingestion workflow

1. `POST /documents/upload` validates the PDF and extracts its text.
2. The chunker groups related paragraphs and prefers sentence and word boundaries.
3. The embedding service sends chunk text to OpenRouter in batches of up to 32.
4. After embeddings are ready, the API saves the parent document and chunks in one transaction.

The API stores extracted text and chunk content in PostgreSQL. The upload endpoint does not OCR image-only PDFs.

### Question-answering workflow

1. `/ask` validates the question and `top_k`.
2. The embedding model embeds the question.
3. The app loads stored chunk vectors and ranks them with cosine similarity in Python.
4. The reranker orders up to 20 candidates.
5. The API selects a bounded set of non-empty context chunks and sends them to the generation model.
6. A local heuristic selects source references from those context chunks; the model does not create source IDs.

Similarity and reranker scores are ranking signals, not probabilities. Source matching is a conservative lexical heuristic, not proof of semantic entailment.

### Offline evaluation workflow

`evaluation/northstar_handbook.json` and fixed synthetic vectors feed the existing cosine-ranking function and deterministic metrics. `python scripts/evaluate_rag.py` needs neither PostgreSQL nor OpenRouter. Its scores demonstrate the evaluation code and fixture labels; they do not measure live model performance.

## Fresh setup on Windows PowerShell

### Prerequisites

- Windows with PowerShell
- Python 3.11 (the workspace used Python 3.11.5)
- Docker Desktop with its Linux container engine running
- An OpenRouter API key for live upload, search, ask, or stage tests

An OpenRouter API key is required for live model-backed features. Automated tests and offline evaluation do not require one.

From the project directory, create and activate the virtual environment, then install runtime and development requirements:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
~~~

### Start PostgreSQL

This repository has no Compose file. The verified local configuration uses image `postgres:17`, user `llmuser`, database `llm_documents`, and host port `5433` mapped to container port `5432`.

If the existing `llm-postgres` container is present but stopped, start it and keep its existing data volume:

~~~powershell
docker ps -a --filter "name=^/llm-postgres$" --format "{{.Names}} {{.Status}} {{.Ports}}"
docker start llm-postgres
~~~

If you are setting up a new local database instead, create a separate named volume and container. The PostgreSQL image initializes the user and database from these environment variables when the volume is first initialized:

~~~powershell
$env:POSTGRES_PASSWORD = Read-Host "Choose a local PostgreSQL password"
docker volume create northstar-rag-postgres-data
docker run --name llm-postgres -e "POSTGRES_USER=llmuser" -e "POSTGRES_PASSWORD=$env:POSTGRES_PASSWORD" -e "POSTGRES_DB=llm_documents" -p 5433:5432 -v northstar-rag-postgres-data:/var/lib/postgresql/data -d postgres:17
~~~

Use the password you chose in `.env` below. Do not remove the container or its volume to troubleshoot an existing database; the volume contains database files. Changing the initialization variables does not reinitialize an already-initialized volume.

### Configure the environment

Copy the example only if `.env` does not already exist. This avoids overwriting a local key or database URL:

~~~powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
~~~

Set `DATABASE_URL` to the local PostgreSQL URL and replace its password placeholder. Set `OPENROUTER_API_KEY` to your own key. Keep `.env` private; `.gitignore` excludes it. If your password contains URL-reserved characters, percent-encode them in the URL.

The example URL uses `postgresql+psycopg://llmuser:YOUR_PASSWORD@localhost:5433/llm_documents`. The configured model IDs and generation provider routing can be left at their example defaults.

### Initialize and run the API

For a new empty database, application startup runs SQLAlchemy `Base.metadata.create_all()` to create missing tables. It is not a migration system and does not add columns to tables that already exist.

Start FastAPI:

~~~powershell
python -m uvicorn app.main:app --reload
~~~

The API root is `http://127.0.0.1:8000`. Open Swagger UI at `http://127.0.0.1:8000/docs`. `GET /health` confirms that the application process responds; it does not check PostgreSQL readiness.

To stop the server, press `Ctrl+C`. To restart a stopped database container later, use `docker start llm-postgres`.

## API reference

All endpoints are unauthenticated in this local-development project. Routes that call OpenRouter can consume account quota. The table describes normal calls; generation can retry rate-limited requests. Invalid inputs return validation errors; missing documents or chunks return HTTP 404, stale text during reprocessing can return HTTP 409, and provider or database failures generally return HTTP 503. Generation returns HTTP 429 when its bounded rate-limit retries are exhausted.

| Method and route | Purpose | Database effect | OpenRouter calls | Important behavior |
|---|---|---|---|---|
| `GET /` | Service label | None | None | Basic root response |
| `GET /health` | Liveness check | None | None | Does not check database readiness |
| `POST /documents` | Create metadata-only record | Inserts document | None | JSON request; no chunks or extracted text |
| `GET /documents` | List document metadata | Reads documents | None | Ordered by document ID |
| `POST /documents/upload` | Upload and index PDF | Inserts document and chunks | Embedding model | PDF up to 10 MiB; extraction and embeddings happen before commit |
| `POST /documents/{id}/reprocess` | Rechunk one stored document | Replaces its chunks transactionally | Embedding model | Parent document and metadata stay; old chunks remain if replacement fails |
| `POST /documents/{id}/embeddings` | Backfill missing vectors | Updates only chunks with `NULL` embeddings | Embedding model if missing chunks exist | Existing non-null vectors are left unchanged |
| `POST /search` | Retrieve and rerank passages | Reads chunks | Embedding and reranker when candidates exist | Returns similarity and relevance scores plus text |
| `POST /ask` | Return grounded answer and sources | Reads chunks | Embedding, reranker, and generation when context exists | No chunks means fixed abstention without model calls; exhausted generation 429 retries return HTTP 429 |
| `GET /documents/{id}/chunks` | List a document's chunks | Reads chunks | None | Ordered by index; `offset` default 0, `limit` 1–100 |
| `GET /chunks/{id}` | Read one chunk | Reads one chunk | None | Returns HTTP 404 when missing |

### Create metadata

~~~powershell
$body = @{ filename = "notes.pdf"; content_type = "application/pdf"; status = "pending" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/documents -ContentType "application/json" -Body $body
~~~

A successful response includes `id`, `filename`, `content_type`, `status`, and `created_at`.

### Upload the included sample PDF

This upload sends the sample's chunk text to the embedding provider and saves the document and vectors. The one-page PDF was generated from the accompanying fictional Markdown source and checked locally with pypdf for parsing and text extraction. It has not been uploaded through the live API in this preparation:

~~~powershell
$upload = curl.exe -sS -X POST "http://127.0.0.1:8000/documents/upload" -F "file=@docs/sample_northstar_handbook.pdf;type=application/pdf" | ConvertFrom-Json
$upload
$documentId = $upload.id
~~~

The response fields are `id`, `filename`, `page_count`, `character_count`, `chunk_count`, and `status`.

### Search

~~~powershell
$body = @{ query = "Which days can employees work from home?"; top_k = 3 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/search -ContentType "application/json" -Body $body
~~~

Each result contains `document_id`, `chunk_id`, `chunk_index`, `filename`, `similarity_score`, `relevance_score`, and `text`. Scores are not probabilities.

### Ask

~~~powershell
$body = @{ query = "How many annual leave days do full-time employees receive?"; top_k = 3 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" -Body $body
~~~

Response shape:

~~~json
{
  "query": "How many annual leave days do full-time employees receive?",
  "answer": "Full-time employees receive 18 days of paid annual leave per calendar year.",
  "sources": [
    {
      "document_id": 1,
      "chunk_id": 1,
      "chunk_index": 0,
      "filename": "sample_northstar_handbook.pdf"
    }
  ],
  "model": "nvidia/nemotron-3-ultra-550b-a55b:free"
}
~~~

IDs are illustrative; the API returns IDs from your database. Questions whose answer is absent should receive the not-found response. A lexical source check can replace unsupported generated answers with the fixed abstention answer.

### Inspect chunks, reprocess, and backfill

List chunks:

~~~powershell
Invoke-RestMethod "http://127.0.0.1:8000/documents/$documentId/chunks?offset=0&limit=100"
~~~

Reprocess one document from its stored extracted text. New embeddings are generated before the API transactionally replaces that document's chunks:

~~~powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/documents/$documentId/reprocess"
~~~

The response includes `document_id`, `chunk_count`, and `status`.

Backfill only chunks that have no embedding:

~~~powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/documents/$documentId/embeddings"
~~~

The response includes `document_id`, `embedded_count`, and `already_embedded_count`. If no vectors are missing, the route makes no embedding request.

## Additional API response examples

The following shapes are illustrative; identifiers, counts, scores, and timestamps depend on the local database.

PDF upload response:

~~~json
{
  "id": 1,
  "filename": "sample_northstar_handbook.pdf",
  "page_count": 1,
  "character_count": 959,
  "chunk_count": 1,
  "status": "extracted"
}
~~~

Search response:

~~~json
{
  "results": [
    {
      "document_id": 1,
      "chunk_id": 1,
      "chunk_index": 0,
      "filename": "sample_northstar_handbook.pdf",
      "similarity_score": 0.78,
      "relevance_score": 0.91,
      "text": "Eligible employees may work from home on Tuesdays and Fridays."
    }
  ],
  "reranked": true
}
~~~

Document-chunks response:

~~~json
[
  {
    "id": 1,
    "document_id": 1,
    "chunk_index": 0,
    "text": "Eligible employees may work from home on Tuesdays and Fridays.",
    "created_at": "2026-03-01T00:00:00Z"
  }
]
~~~

Reprocess response:

~~~json
{
  "document_id": 1,
  "chunk_count": 1,
  "status": "extracted"
}
~~~

Embedding-backfill response:

~~~json
{
  "document_id": 1,
  "embedded_count": 2,
  "already_embedded_count": 3
}
~~~
## Demonstration workflow and API usage

A first end-to-end demo normally involves:

1. Upload the one-page sample PDF (one embedding request for its single small batch).
2. Ask one question with `/ask` (query embedding, reranking, and generation: normally three more requests).
3. Show the answer and source references, then compare them with the handbook text.

The generation service can make up to two retries after HTTP 429, so rate-limited generation can make up to three attempts. Uploading a second time creates a second document; retain the returned ID and avoid repeat uploads when conserving quota.

Run offline evaluation before or after a live demo with zero OpenRouter requests:

~~~powershell
python scripts/evaluate_rag.py
~~~

## Offline evaluation

The Northstar dataset is fictional and separate from production records. It contains six questions, answerability labels, expected fact slots, relevant and supporting chunk IDs, and fixed synthetic vectors. The prediction example is hand-authored. The sample handbook covers remote work, leave, office hours, engineering planning, and equipment support. Health insurance is intentionally not discussed, making that a missing-information example.

Metrics include:

- **Hit Rate@K:** share of answerable questions with a relevant chunk in the first K.
- **Recall@K:** fraction of labeled relevant chunks found in the first K, averaged over answerable questions.
- **MRR:** mean reciprocal rank of the first relevant result.
- **Precision@K:** relevant results among the first K divided by K.
- **Fact-slot accuracy:** matched required facts divided by all required fact slots; partial answers receive partial credit.
- **Faithfulness anchor diagnostic:** checks explicit numbers, times, and weekdays against retrieved text. It does not prove semantic support.
- **Source precision and recall:** compare returned source IDs with curated support labels; additional diagnostics report missing, duplicate, irrelevant, and invalid references.
- **Abstention measures:** count correct abstentions, false answers to unanswerable questions, and unnecessary abstentions.

Run evaluation tests and the full suite:

~~~powershell
python -m pytest tests/test_evaluation.py -q
python -m pytest -q
~~~

Fixture metrics test evaluator behavior; they are not claims about live embedding, reranking, or generation quality.

## Independent stage-testing scripts

Each live command below targets only the named model stage and consumes OpenRouter quota.

~~~powershell
python scripts/run_embedding_stage.py --text "Employees may work from home on Tuesdays."
~~~

~~~powershell
python scripts/run_reranking_stage.py --question "Which days can employees work from home?" --candidate "Employees may work from home on Tuesdays and Fridays." --candidate "Office hours are 9:30 AM to 5:30 PM."
~~~

~~~powershell
python scripts/run_generation_stage.py --question "Which days can employees work from home?" --context "Employees may work from home on Tuesdays." --context "Employees may work from home on Fridays."
~~~

Generation with omitted or blank contexts returns the local fixed abstention answer without a provider request:

~~~powershell
python scripts/run_generation_stage.py --question "Does the handbook mention health insurance?"
~~~

Retrieval modes are explicit. Offline mode uses fixture vectors and needs no database or provider key:

~~~powershell
python scripts/run_retrieval_stage.py --mode offline --case-id annual-leave
~~~

Live mode requires PostgreSQL, stored embedded chunks, and an OpenRouter key. It reads stored vectors, makes one embedding request and usually one reranking request, and does not call generation or modify records:

~~~powershell
python scripts/run_retrieval_stage.py --mode live --question "Which days can employees work from home?" --top-k 5
~~~

The older diagnostic scripts compare multiple models and make live requests when run. Review their model lists before use; they are not part of pytest:

~~~powershell
python scripts/diagnose_embeddings.py
python scripts/diagnose_generation_models.py
~~~

The offline evaluator and normal test suite make no OpenRouter calls.

## Design decisions and trade-offs

- **Paragraph- and sentence-aware chunking:** keeps related content together where possible; overlap is configurable and avoids partial words at normal boundaries.
- **JSON embeddings and Python cosine search:** easy to inspect for a small learning project, but all vectors are loaded and compared in Python. This will use more time and memory as the collection grows; pgvector or another vector index is a future scaling option.
- **Reranker scores are ordering signals:** they are not treated as probabilities and no uncalibrated absolute cutoff is applied.
- **Bounded generation context:** only selected retrieved passages are sent to generation.
- **Conservative source attribution:** the local lexical heuristic chooses source chunks but cannot guarantee semantic entailment or exact claim-to-source mapping.
- **Development schema initialization:** `create_all()` creates missing tables but is not a migration system and does not alter existing tables.

## Security and operational limitations

- This project is for local learning. It has no authentication, authorization, or request rate limiting. Do not expose it publicly as configured.
- PDF text and questions are sent to OpenRouter for hosted inference. Use only documents you are allowed to share with that provider.
- `.env` is ignored by Git. Never commit it or put real credentials in `.env.example`.
- OpenRouter free-model availability and quotas can change; HTTP 429 responses are possible.
- PDFs must contain extractable text; scanned image-only PDFs are not OCR'd.
- `/health` is a liveness check only; it does not check PostgreSQL readiness.
- Search loads stored embeddings and computes cosine similarity in Python.
- Evaluation is deterministic and useful for regression checks, but synthetic vectors and hand-authored predictions are not live model benchmarks.
- Source attribution and abstention checks have heuristic limitations.

## Tests

Install dev requirements and run the suite without Docker or OpenRouter. API tests use a temporary SQLite database and mock provider calls:

~~~powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
~~~

No test uploads a document to OpenRouter. Python compilation and offline evaluation can be checked with:

~~~powershell
python -m compileall -q app scripts tests
python scripts/evaluate_rag.py
~~~

## Project structure

~~~text
app/
  main.py                 FastAPI routes and orchestration
  config.py               Environment-backed settings
  database.py             SQLAlchemy engine and session factory
  models.py               Document and chunk tables
  schemas.py              Pydantic request and response schemas
  services/
    chunking.py           Paragraph-, sentence-, and word-aware chunking
    embeddings.py         OpenRouter embeddings and vector validation
    retrieval.py          Cosine similarity ranking
    reranking.py          OpenRouter reranking
    generation.py         Grounded prompt and answer validation
    openrouter.py         Shared HTTP, retries, errors, safe diagnostics
    source_attribution.py Local source-selection heuristic
    evaluation.py         Offline evaluation metrics
scripts/
  evaluate_rag.py
  run_*_stage.py
  diagnose_embeddings.py
  diagnose_generation_models.py
evaluation/
  northstar_handbook.json
  example_predictions.json
docs/
  sample_northstar_handbook.md
  sample_northstar_handbook.pdf
tests/
  ...
.env.example
.gitignore
requirements.txt
requirements-dev.txt
README.md
~~~

## Development history

The project began with a minimal FastAPI service, then added PostgreSQL metadata, PDF extraction, safe chunking and reprocessing, embeddings and reranking, grounded generation, source selection, and offline evaluation. Later work added independent stage scripts, provider diagnostics, and portfolio-oriented setup documentation. This history is summarized here; the README focuses on the current system.
