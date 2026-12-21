"""Test retrieval in explicit offline-fixture or live database/API mode."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "evaluation" / "northstar_handbook.json"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    CLOUDFLARE_EMBEDDING_MODEL,
    OPENROUTER_RERANK_MODEL,
    SEARCH_CANDIDATE_LIMIT,
)
from app.services.embeddings import embed_texts
from app.services.reranking import rerank_candidates
from app.services.retrieval import rank_candidates


def validate_live_inputs(question: str, top_k: int) -> str:
    """Match SearchRequest validation before opening a DB or calling a model."""
    normalized_question = question.strip()
    if not normalized_question:
        raise ValueError("--question must contain non-whitespace text.")
    if not 1 <= top_k <= 20:
        raise ValueError("--top-k must be between 1 and 20.")
    return normalized_question


def run_offline(case_id: str) -> dict:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    case = next((item for item in dataset["cases"] if item["id"] == case_id), None)
    if case is None:
        raise ValueError(f"Unknown fixture case: {case_id}")
    chunks = [
        SimpleNamespace(
            id=item["id"], text=item["text"], embedding=item["fixed_vector"]
        )
        for item in dataset["chunks"]
    ]
    ranked = rank_candidates(
        chunks, case["fixed_query_vector"], dataset["evaluation_k"]
    )
    return {
        "mode": "offline",
        "provenance": "fixed synthetic fixture vectors; not live model performance",
        "database_required": False,
        "openrouter_requests": 0,
        "question": case["question"],
        "results": [
            {"rank": rank, "chunk_id": chunk.id, "cosine_similarity": score, "text": chunk.text}
            for rank, (chunk, score) in enumerate(ranked, start=1)
        ],
    }


def run_live(question: str, top_k: int = 5) -> dict:
    question = validate_live_inputs(question, top_k)
    # Import database-backed modules only in live mode. Offline mode needs neither
    # DATABASE_URL nor a running PostgreSQL server.
    from sqlalchemy import select

    from app.database import SessionLocal
    from app.models import DocumentChunk

    with SessionLocal() as session:
        chunks = session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.embedding.is_not(None))
            .order_by(DocumentChunk.id)
        ).all()
        if not chunks:
            return {
                "mode": "live",
                "database_required": True,
                "openrouter_requests": 0,
                "message": "No stored document chunks with embeddings were found.",
                "results": [],
            }
        query_embedding = embed_texts([question], input_type="query")[0]
        candidates = rank_candidates(chunks, query_embedding, SEARCH_CANDIDATE_LIMIT)
        ranked = rerank_candidates(question, candidates, top_k) if candidates else []
        results = [
            {
                "rank": rank,
                "document_id": chunk.document_id,
                "chunk_id": chunk.id,
                "chunk_index": chunk.chunk_index,
                "filename": chunk.document.filename,
                "cosine_similarity": similarity,
                "relevance_score": relevance,
                "text": chunk.text,
            }
            for rank, (chunk, similarity, relevance) in enumerate(ranked, start=1)
        ]

    return {
        "mode": "live",
        "database_required": True,
        "provider_requests": {"cloudflare_embedding": 1, "openrouter_reranking": int(bool(candidates))},
        "embedding_model": CLOUDFLARE_EMBEDDING_MODEL,
        "reranker_model": OPENROUTER_RERANK_MODEL,
        "generation_called": False,
        "question": question,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("offline", "live"))
    parser.add_argument("--case-id", default="remote-work-days", help="Offline fixture case ID.")
    parser.add_argument("--question", help="Required in live mode.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if not 1 <= args.top_k <= 20:
        parser.error("--top-k must be between 1 and 20")
    if args.mode == "offline":
        result = run_offline(args.case_id)
    else:
        if not args.question:
            parser.error("--question is required with --mode live")
        try:
            result = run_live(args.question, args.top_k)
        except ValueError as error:
            parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
