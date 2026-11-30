"""Test generation only with a question and manually supplied context."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import GENERATION_MODEL
from app.services.generation import NOT_FOUND_ANSWER, generate_answer


def run_generation(question: str, contexts: list[str]) -> dict:
    usable_contexts = [context for context in contexts if context.strip()]
    if not usable_contexts:
        return {
            "stage": "generation",
            "model": GENERATION_MODEL,
            "api_request_made": False,
            "answer": NOT_FOUND_ANSWER,
        }
    return {
        "stage": "generation",
        "model": GENERATION_MODEL,
        "api_request_made": True,
        "answer": generate_answer(question, usable_contexts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True)
    parser.add_argument(
        "--context", action="append", default=[],
        help="Context passage; repeat this option to supply multiple passages. Omit it to test abstention.",
    )
    args = parser.parse_args()
    print(json.dumps(run_generation(args.question, args.context), indent=2))


if __name__ == "__main__":
    main()
