"""Evaluate live OpenRouter retrieval before and after reranking."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_EMBEDDING_MODEL, OPENROUTER_API_KEY, OPENROUTER_RERANK_MODEL
from app.services.chunking import chunk_text
from app.services.embeddings import embed_texts
from app.services.evaluation import retrieval_metrics
from app.services.pdf_extraction import extract_pdf_text
from app.services.reranking import rerank_candidates
from app.services.retrieval import rank_candidates


DATASET_PATH = PROJECT_ROOT / "evaluation" / "retrieval_dataset.json"
RECALL_KS = (1, 3, 5)


def load_dataset(path: Path = DATASET_PATH) -> dict:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    cases = dataset.get("cases")
    source = dataset.get("source")
    if not isinstance(cases, list) or not cases or not isinstance(source, dict):
        raise ValueError("Evaluation dataset must define a source and at least one case.")
    case_ids = [case.get("id") for case in cases]
    if any(not case_id for case_id in case_ids) or len(set(case_ids)) != len(case_ids):
        raise ValueError("Evaluation case IDs must be present and unique.")
    document_id = source.get("document_id")
    if not document_id:
        raise ValueError("Evaluation source must define a stable document ID.")
    for case in cases:
        relevant_documents = case.get("relevant_document_ids")
        relevant_chunks = case.get("relevant_chunk_ids")
        if not isinstance(relevant_documents, list) or not isinstance(relevant_chunks, list):
            raise ValueError(f"Case {case['id']} must define document and chunk relevance labels.")
        if bool(relevant_chunks) != bool(relevant_documents):
            raise ValueError(f"Case {case['id']} has inconsistent relevance labels.")
        if relevant_chunks and document_id not in relevant_documents:
            raise ValueError(f"Case {case['id']} labels chunks without the source document.")
    return dataset


def build_corpus(dataset: dict) -> list[SimpleNamespace]:
    source = dataset["source"]
    pdf_path = PROJECT_ROOT / source["path"]
    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    if digest != source["sha256"]:
        raise ValueError("Evaluation PDF SHA-256 does not match the dataset manifest.")

    with pdf_path.open("rb") as pdf_file:
        extraction = extract_pdf_text(
            pdf_file,
            filename=pdf_path.name,
            content_type="application/pdf",
        )
    texts = chunk_text(
        extraction.text,
        chunk_size=source["chunk_size"],
        overlap=source["chunk_overlap"],
    )
    if len(texts) != source["expected_chunk_count"]:
        raise ValueError(
            "Evaluation chunk count changed; review labels before updating the manifest."
        )

    document_id = source["document_id"]
    chunks = [
        SimpleNamespace(
            id=f"{document_id}:chunk-{index}",
            document_id=document_id,
            chunk_index=index,
            text=text,
            embedding=None,
            document=SimpleNamespace(filename=pdf_path.name),
        )
        for index, text in enumerate(texts)
    ]
    known_chunk_ids = {chunk.id for chunk in chunks}
    for case in dataset["cases"]:
        unknown = set(case["relevant_chunk_ids"]) - known_chunk_ids
        if unknown:
            raise ValueError(f"Case {case['id']} references unknown chunks: {sorted(unknown)}")
    return chunks


def recall_summary(cases: list[dict], rankings: dict[str, list[str]]) -> dict:
    """Compute chunk Recall@K only for cases with labeled relevant passages."""
    evaluated_cases = [case for case in cases if case["relevant_chunk_ids"]]
    relevant = [case["relevant_chunk_ids"] for case in evaluated_cases]
    retrieved = [rankings[case["id"]] for case in evaluated_cases]
    return {
        f"recall_at_{k}": retrieval_metrics(relevant, retrieved, k)[f"recall_at_{k}"]
        for k in RECALL_KS
    } | {"evaluated_queries": len(evaluated_cases)}


def evaluate_live(dataset: dict) -> dict:
    if not CLOUDFLARE_ACCOUNT_ID:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID is not configured.")
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is required for reranking.")

    chunks = build_corpus(dataset)
    cases = dataset["cases"]
    document_vectors = embed_texts([chunk.text for chunk in chunks])
    query_vectors = embed_texts([case["question"] for case in cases], input_type="query")
    if len(document_vectors) != len(chunks) or len(query_vectors) != len(cases):
        raise RuntimeError("Embedding count did not match corpus or query inputs.")
    for chunk, vector in zip(chunks, document_vectors):
        chunk.embedding = vector

    before: dict[str, list[str]] = {}
    after: dict[str, list[str]] = {}
    case_results = []
    started = perf_counter()
    for case, query_vector in zip(cases, query_vectors):
        candidates = rank_candidates(chunks, query_vector, limit=len(chunks))
        before_ids = [chunk.id for chunk, _score in candidates]
        reranked = rerank_candidates(
            case["question"], candidates, top_n=min(5, len(candidates))
        )
        after_ids = [chunk.id for chunk, _similarity, _score in reranked]
        before[case["id"]] = before_ids
        after[case["id"]] = after_ids
        case_results.append(
            {
                "case_id": case["id"],
                "relevant_document_ids": case["relevant_document_ids"],
                "relevant_chunk_ids": case["relevant_chunk_ids"],
                "before_reranking_top_5": before_ids[:5],
                "after_reranking_top_5": after_ids,
            }
        )

    return {
        "dataset": dataset["name"],
        "dataset_version": dataset["version"],
        "source_pdf_sha256": dataset["source"]["sha256"],
        "evaluation_mode": "live OpenRouter embeddings and reranking; no database, mocks, or cached vectors",
        "chunking": {
            "chunk_size": dataset["source"]["chunk_size"],
            "chunk_overlap": dataset["source"]["chunk_overlap"],
            "chunk_count": len(chunks),
        },
        "models": {
            "embedding": CLOUDFLARE_EMBEDDING_MODEL,
            "reranker": OPENROUTER_RERANK_MODEL,
        },
        "provider_calls": {
            "embedding_batches": (len(inputs) + 31) // 32,
            "reranking_requests": len(cases),
            "generation_requests": 0,
        },
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reranking_elapsed_seconds": round(perf_counter() - started, 3),
        "recall_before_reranking": recall_summary(cases, before),
        "recall_after_reranking": recall_summary(cases, after),
        "cases": case_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Make live OpenRouter embedding and reranking requests.",
    )
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    args = parser.parse_args()
    if not args.live:
        parser.error("This evaluation makes provider calls; pass --live to run it.")
    try:
        result = evaluate_live(load_dataset(args.dataset))
    except Exception as error:
        parser.exit(1, f"Live retrieval evaluation failed: {type(error).__name__}: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
