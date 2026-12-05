# LLM Document Q&A

This is a PDF question-answering API I built with Python and FastAPI. It lets you upload a text-based PDF and ask questions about its contents. Answers include references to retrieved document chunks.

## Features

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

## Limitations

- The API has no authentication and is intended for local development.
- Scanned PDFs are not supported; OCR is not implemented.
- Cosine similarity runs in Python and may not scale to large collections.
- Source attribution is heuristic, not proof that an answer is correct.
- Offline evaluation uses fixed synthetic vectors and examples. It checks evaluation logic, not live model performance.

## License

MIT. See [LICENSE](LICENSE).
