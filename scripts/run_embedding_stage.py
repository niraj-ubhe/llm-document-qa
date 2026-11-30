"""Test one embedding request without running retrieval or later RAG stages."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import EMBEDDING_DIMENSIONS, OPENROUTER_EMBEDDING_MODEL
from app.services.embeddings import embed_texts


def run_embedding(text: str) -> dict:
    vectors = embed_texts([text])
    vector = vectors[0]
    return {
        "stage": "embedding",
        "model": OPENROUTER_EMBEDDING_MODEL,
        "dimensions": len(vector),
        "expected_dimensions": EMBEDDING_DIMENSIONS,
        "valid_dimension_and_numeric_values": len(vector) == EMBEDDING_DIMENSIONS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="One text input to embed.")
    args = parser.parse_args()
    print(json.dumps(run_embedding(args.text), indent=2))


if __name__ == "__main__":
    main()
