"""Test reranking only with a question and manually supplied passages."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import OPENROUTER_RERANK_MODEL
from app.services.reranking import rerank_candidates


def run_reranking(question: str, passages: list[str]) -> dict:
    chunks = [SimpleNamespace(id=index, text=text) for index, text in enumerate(passages)]
    ranked = rerank_candidates(question, [(chunk, 0.0) for chunk in chunks], len(chunks))
    return {
        "stage": "reranking",
        "model": OPENROUTER_RERANK_MODEL,
        "results": [
            {"rank": rank, "candidate_index": chunk.id, "relevance_score": score, "text": chunk.text}
            for rank, (chunk, _similarity, score) in enumerate(ranked, start=1)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True)
    parser.add_argument(
        "--candidate", action="append", required=True,
        help="Candidate passage; repeat this option to supply multiple passages.",
    )
    args = parser.parse_args()
    print(json.dumps(run_reranking(args.question, args.candidate), indent=2))


if __name__ == "__main__":
    main()
