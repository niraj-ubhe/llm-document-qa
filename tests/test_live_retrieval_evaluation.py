import json
from pathlib import Path

import pytest

from scripts.evaluate_live_retrieval import (
    build_corpus,
    load_dataset,
    recall_summary,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "evaluation" / "retrieval_dataset.json"


def test_live_retrieval_dataset_has_stable_labels_and_sample_source():
    dataset = load_dataset(DATASET_PATH)
    corpus = build_corpus(dataset)

    assert len(corpus) == 7
    assert corpus[4].id == "northstar-handbook-sample:chunk-4"
    assert "18 days of paid annual leave" in corpus[4].text
    assert all(case["expected_answer"] for case in dataset["cases"])
    assert any(case["answerable"] for case in dataset["cases"])
    assert any(not case["answerable"] for case in dataset["cases"])


def test_recall_summary_reports_recall_at_one_three_and_five():
    cases = [
        {"id": "multi", "relevant_chunk_ids": ["a", "b"]},
        {"id": "single", "relevant_chunk_ids": ["c"]},
        {"id": "unanswerable", "relevant_chunk_ids": []},
    ]
    before = {
        "multi": ["x", "a"],
        "single": ["x", "y", "c"],
        "unanswerable": ["x"],
    }
    after = {
        "multi": ["a", "x"],
        "single": ["c", "x", "y"],
        "unanswerable": [],
    }

    assert recall_summary(cases, before) == {
        "recall_at_1": 0.0,
        "recall_at_3": 0.75,
        "recall_at_5": 0.75,
        "evaluated_queries": 2,
    }
    assert recall_summary(cases, after) == {
        "recall_at_1": 0.75,
        "recall_at_3": 0.75,
        "recall_at_5": 0.75,
        "evaluated_queries": 2,
    }


def test_live_dataset_rejects_unknown_chunk_labels(tmp_path):
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    dataset["cases"][0]["relevant_chunk_ids"] = ["missing:chunk-99"]
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")
    loaded = load_dataset(path)

    with pytest.raises(ValueError, match="unknown chunks"):
        build_corpus(loaded)


def test_answer_dataset_has_fact_slots_and_unanswerable_cases():
    dataset = load_dataset(DATASET_PATH)

    answerable = [case for case in dataset["cases"] if case["answerable"]]
    unanswerable = [case for case in dataset["cases"] if not case["answerable"]]
    assert len(answerable) == 7
    assert all(case["answer_facts"] for case in answerable)
    assert len(unanswerable) == 2
    assert all(case["answer_facts"] == [] for case in unanswerable)


def test_live_answer_evaluation_requires_explicit_fact_slots(monkeypatch):
    from scripts import evaluate_live_answers

    monkeypatch.setattr(evaluate_live_answers, "CLOUDFLARE_ACCOUNT_ID", "configured")
    monkeypatch.setattr(evaluate_live_answers, "OPENROUTER_API_KEY", "configured")
    with pytest.raises(ValueError, match="requires answer fact slots"):
        evaluate_live_answers.evaluate_live_answers(
            {"cases": [{"id": "bad", "answerable": True, "expected_answer": "x"}]}
        )
