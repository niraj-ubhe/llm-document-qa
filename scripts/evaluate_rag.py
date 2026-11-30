"""Run deterministic local retrieval evaluation without provider or DB calls."""

import json
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

# Allow direct execution as `python scripts/evaluate_rag.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.evaluation import evaluate_prediction_metrics
from app.services.retrieval import rank_candidates


DATASET_PATH = PROJECT_ROOT / "evaluation" / "northstar_handbook.json"
EXAMPLE_PREDICTIONS_PATH = PROJECT_ROOT / "evaluation" / "example_predictions.json"


def evaluate_dataset(dataset: dict, predictions: dict) -> tuple[dict, list[dict]]:
    chunks = [
        SimpleNamespace(
            id=index + 1,
            document_id=1,
            chunk_index=index,
            text=item["text"],
            embedding=item["fixed_vector"],
        )
        for index, item in enumerate(dataset["chunks"])
    ]
    id_by_chunk = {
        chunk.id: item["id"]
        for chunk, item in zip(chunks, dataset["chunks"])
    }

    case_results = []
    retrieved_by_id = {}
    for case in dataset["cases"]:
        ranked = rank_candidates(
            chunks, case["fixed_query_vector"], limit=dataset["evaluation_k"]
        )
        retrieved_ids = [id_by_chunk[chunk.id] for chunk, _score in ranked]
        retrieved_by_id[case["id"]] = retrieved_ids
        case_results.append(
            {
                "case_id": case["id"],
                "retrieved_chunk_ids": retrieved_ids,
                "relevant_chunk_ids": case["relevant_chunk_ids"],
                "top_result_relevant": bool(
                    case["relevant_chunk_ids"]
                    and retrieved_ids
                    and retrieved_ids[0] in case["relevant_chunk_ids"]
                ),
            }
        )

    metrics = evaluate_prediction_metrics(dataset, predictions, retrieved_by_id)
    return metrics, case_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=EXAMPLE_PREDICTIONS_PATH,
        help="JSON answer/source predictions; default is a hand-authored demonstration fixture.",
    )
    args = parser.parse_args()
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    metrics, cases = evaluate_dataset(dataset, predictions)
    print(
        json.dumps(
            {
                "dataset": dataset["name"],
                "evaluation_mode": "fixed synthetic vectors; no OpenRouter or database calls",
                "prediction_provenance": predictions["provenance"],
                "metrics": metrics,
                "cases": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
