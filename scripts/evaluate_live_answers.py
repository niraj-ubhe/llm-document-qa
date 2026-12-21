"""Evaluate live generated answers on the curated Northstar sample corpus."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    GENERATION_CONTEXT_CHUNK_LIMIT,
    GENERATION_MODEL,
    MAX_RERANK_DOCUMENT_CHARS,
    CLOUDFLARE_ACCOUNT_ID,
    CLOUDFLARE_EMBEDDING_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_RERANK_MODEL,
    SEARCH_CANDIDATE_LIMIT,
)
from app.services.embeddings import embed_texts
from app.services.evaluation import (
    abstention_metrics,
    answer_correctness_metrics,
    answer_relevance_metrics,
    faithfulness_anchor_metrics,
)
from app.services.generation import generate_answer
from app.services.reranking import rerank_candidates
from app.services.retrieval import rank_candidates
from scripts.evaluate_live_retrieval import build_corpus, load_dataset


def evaluate_live_answers(dataset: dict) -> dict:
    if not CLOUDFLARE_ACCOUNT_ID:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID is not configured.")
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not configured.")

    for case in dataset["cases"]:
        if (
            not isinstance(case.get("answerable"), bool)
            or not case.get("expected_answer")
        ):
            raise ValueError(f"Case {case.get('id')} requires answerability and an expected answer.")
        if case["answerable"] and not case.get("answer_facts"):
            raise ValueError(f"Answerable case {case['id']} requires answer fact slots.")

    chunks = build_corpus(dataset)
    cases = dataset["cases"]
    document_vectors = embed_texts([chunk.text for chunk in chunks])
    query_vectors = embed_texts([case["question"] for case in cases], input_type="query")
    if len(document_vectors) != len(chunks) or len(query_vectors) != len(cases):
        raise RuntimeError("Embedding count did not match corpus or query inputs.")
    for chunk, vector in zip(chunks, document_vectors):
        chunk.embedding = vector

    retrieved_by_id: dict[str, list[str]] = {}
    predictions_by_id: dict[str, dict] = {}
    case_outputs = []
    reranking_requests = 0
    generation_requests = 0
    stages_started = perf_counter()
    for case, query_vector in zip(cases, query_vectors):
        candidates = rank_candidates(chunks, query_vector, SEARCH_CANDIDATE_LIMIT)
        if candidates:
            reranked = rerank_candidates(
                case["question"], candidates, top_n=min(5, len(candidates))
            )
            reranking_requests += 1
        else:
            reranked = []

        selected = []
        seen_chunk_ids = set()
        context_limit = min(5, GENERATION_CONTEXT_CHUNK_LIMIT)
        for chunk, _similarity, relevance in reranked:
            if not chunk.text.strip() or chunk.id in seen_chunk_ids:
                continue
            selected.append((chunk, relevance))
            seen_chunk_ids.add(chunk.id)
            if len(selected) >= context_limit:
                break
        if not selected:
            raise RuntimeError(f"Case {case['id']} produced no context for generation.")

        answer = generate_answer(
            case["question"],
            [chunk.text[:MAX_RERANK_DOCUMENT_CHARS] for chunk, _score in selected],
        )
        generation_requests += 1
        retrieved_by_id[case["id"]] = [chunk.id for chunk, _score in selected]
        predictions_by_id[case["id"]] = {"answer": answer}
        case_outputs.append(
            {
                "case_id": case["id"],
                "answerable": case["answerable"],
                "expected_answer": case["expected_answer"],
                "generated_answer": answer,
                "retrieved_chunk_ids": retrieved_by_id[case["id"]],
                "retrieved_passages": [
                    {
                        "chunk_id": chunk.id,
                        "reranker_score": score,
                        "text": chunk.text,
                    }
                    for chunk, score in selected
                ],
            }
        )

    chunks_by_id = {chunk.id: {"text": chunk.text} for chunk in chunks}
    return {
        "dataset": dataset["name"],
        "dataset_version": dataset["version"],
        "evaluation_mode": "live OpenRouter embeddings, reranking, and generation; no database, mocks, or cached responses",
        "models": {
            "embedding": CLOUDFLARE_EMBEDDING_MODEL,
            "reranker": OPENROUTER_RERANK_MODEL,
            "generation": GENERATION_MODEL,
        },
        "provider_calls": {
            "embedding_batches": (len(embedding_inputs) + 31) // 32,
            "reranking_requests": reranking_requests,
            "generation_requests": generation_requests,
        },
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reranking_and_generation_elapsed_seconds": round(
            perf_counter() - stages_started, 3
        ),
        "answer_correctness": answer_correctness_metrics(cases, predictions_by_id),
        "lexical_answer_relevance": answer_relevance_metrics(cases, predictions_by_id),
        "unsupported_fact_anchor_diagnostics": faithfulness_anchor_metrics(
            cases, predictions_by_id, retrieved_by_id, chunks_by_id
        ),
        "abstention": abstention_metrics(cases, predictions_by_id),
        "cases": case_outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Make live OpenRouter embedding, reranking, and generation requests.",
    )
    parser.add_argument("--dataset", type=Path, default=None)
    args = parser.parse_args()
    if not args.live:
        parser.error("This evaluation makes provider calls; pass --live to run it.")
    try:
        dataset = load_dataset(args.dataset) if args.dataset else load_dataset()
        result = evaluate_live_answers(dataset)
    except Exception as error:
        parser.exit(1, f"Live answer evaluation failed: {type(error).__name__}: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
