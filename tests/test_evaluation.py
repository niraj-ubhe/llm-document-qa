import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.models import Document, DocumentChunk
import app.main as main_module
from app.services import generation
from app.services.evaluation import (
    abstention_metrics,
    answer_correctness_metrics,
    answer_relevance_metrics,
    evaluate_prediction_metrics,
    faithfulness_anchor_metrics,
    retrieval_metrics,
    source_attribution_metrics,
)
from app.services.retrieval import rank_candidates


DATASET_PATH = Path(__file__).resolve().parents[1] / "evaluation" / "northstar_handbook.json"


@pytest.fixture
def dataset():
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def test_evaluation_dataset_is_standalone_and_has_all_questions(dataset):
    assert len(dataset["cases"]) == 6
    assert [case["expected_answer"] for case in dataset["cases"]] == [
        "Tuesdays and Fridays.",
        "18 days per calendar year.",
        "9:30 AM to 5:30 PM, Monday through Friday.",
        "Monday at 10:00 AM.",
        "The IT support team.",
        "Not specified in the document.",
    ]
    assert dataset["cases"][-1]["relevant_chunk_ids"] == []
    assert dataset["cases"][-1]["answerable"] is False
    assert all(chunk["id"].startswith("handbook-") for chunk in dataset["chunks"])


def _rank_dataset_case(dataset, case):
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
    ranked = rank_candidates(chunks, case["fixed_query_vector"], len(chunks))
    id_by_db_id = {
        index + 1: item["id"] for index, item in enumerate(dataset["chunks"])
    }
    return [id_by_db_id[chunk.id] for chunk, _score in ranked]


@pytest.mark.parametrize(
    "case_id",
    [
        "remote-work-days",
        "annual-leave",
        "office-hours",
        "engineering-planning",
        "equipment-support",
    ],
)
def test_retrieval_ranks_correct_handbook_chunk_first(dataset, case_id):
    case = next(item for item in dataset["cases"] if item["id"] == case_id)
    ranked = _rank_dataset_case(dataset, case)

    assert ranked[0] in case["relevant_chunk_ids"]
    assert "handbook-2" not in ranked[: dataset["evaluation_k"]]


def test_metrics_for_fixed_handbook_vectors(dataset):
    answerable = [case for case in dataset["cases"] if case["relevant_chunk_ids"]]
    retrieved = [_rank_dataset_case(dataset, case) for case in answerable]

    metrics = retrieval_metrics(
        [case["relevant_chunk_ids"] for case in answerable],
        retrieved,
        dataset["evaluation_k"],
    )

    assert metrics == {
        "hit_rate_at_2": 1.0,
        "recall_at_2": 1.0,
        "mrr": 1.0,
        "precision_at_2": 0.5,
        "evaluated_queries": 5,
    }


def test_metrics_handle_misses_and_multiple_relevant_chunks():
    metrics = retrieval_metrics(
        [{"a"}, {"b", "c"}],
        [["a", "x"], ["x", "b"]],
        k=2,
    )

    assert metrics["hit_rate_at_2"] == pytest.approx(1.0)
    assert metrics["recall_at_2"] == pytest.approx(0.75)
    assert metrics["mrr"] == pytest.approx(0.75)
    assert metrics["precision_at_2"] == pytest.approx(0.5)


def test_metrics_exclude_unanswerable_cases_and_define_empty_input():
    metrics = retrieval_metrics([set()], [["handbook-2"]], k=2)

    assert metrics == {
        "hit_rate_at_2": 0.0,
        "recall_at_2": 0.0,
        "mrr": 0.0,
        "precision_at_2": 0.0,
        "evaluated_queries": 0,
    }


@pytest.mark.parametrize("k", [0, -1])
def test_metrics_require_positive_k(k):
    with pytest.raises(ValueError, match="k must be greater than zero"):
        retrieval_metrics([], [], k)


def test_answer_correctness_gives_partial_credit_for_fact_slots(dataset):
    prediction_rows = [
        {"id": case["id"], "answer": "Tuesdays only."}
        if case["id"] == "remote-work-days"
        else {"id": case["id"], "answer": case["expected_answer"]}
        for case in dataset["cases"]
    ]
    predictions = {row["id"]: row for row in prediction_rows}

    result = answer_correctness_metrics(dataset["cases"], predictions)
    remote = next(row for row in result["per_case"] if row["case_id"] == "remote-work-days")

    assert remote["correct_slots"] == 1
    assert remote["total_slots"] == 2
    assert remote["fact_slot_accuracy"] == 0.5
    assert result["fact_slot_accuracy"] < 1.0


def test_source_precision_and_recall_are_separate_and_empty_sources_miss_gold():
    cases = [
        {"id": "supported", "answerable": True, "supporting_chunk_ids": ["gold"]},
        {"id": "missing", "answerable": True, "supporting_chunk_ids": ["also-gold"]},
        {"id": "unanswerable", "answerable": False, "supporting_chunk_ids": []},
    ]
    predictions = {
        "supported": {"source_chunk_ids": ["gold", "gold", "noise"]},
        "missing": {"source_chunk_ids": []},
        "unanswerable": {"source_chunk_ids": ["noise"]},
    }
    retrieved = {
        "supported": ["gold", "noise"],
        "missing": ["also-gold"],
        "unanswerable": ["noise"],
    }

    result = source_attribution_metrics(cases, predictions, retrieved)

    assert result["source_precision"] == pytest.approx(1 / 3)
    assert result["source_recall"] == pytest.approx(1 / 2)
    assert result["duplicate_source_references"] == 1
    assert result["irrelevant_source_references"] == 2
    assert result["invalid_source_references"] == 0
    assert result["missing_supporting_source_references"] == 1
    assert result["cases_with_support_but_no_sources"] == 1
    assert result["sources_returned_for_unanswerable_cases"] == 1


def test_source_metrics_flag_references_not_in_retrieved_results():
    cases = [{"id": "q", "answerable": True, "supporting_chunk_ids": ["gold"]}]
    predictions = {"q": {"source_chunk_ids": ["invented"]}}

    result = source_attribution_metrics(cases, predictions, {"q": ["gold"]})

    assert result["source_precision"] == 0.0
    assert result["source_recall"] == 0.0
    assert result["invalid_source_references"] == 1
    assert result["irrelevant_source_references"] == 1
    assert result["missing_supporting_source_references"] == 1


def test_source_recall_is_zero_when_support_exists_but_no_source_is_returned():
    cases = [{"id": "q", "answerable": True, "supporting_chunk_ids": ["gold"]}]
    predictions = {"q": {"source_chunk_ids": []}}

    result = source_attribution_metrics(cases, predictions, {"q": ["gold"]})

    assert result["source_precision"] == 0.0
    assert result["source_recall"] == 0.0
    assert result["cases_with_support_but_no_sources"] == 1
    assert result["missing_supporting_source_references"] == 1


def test_faithfulness_diagnostic_checks_only_explicit_fact_anchors():
    cases = [{"id": "q", "answerable": True}]
    predictions = {"q": {"answer": "The meeting is Wednesday at 10:00 AM."}}
    retrieved = {"q": ["c1"]}
    chunks = {"c1": {"text": "The meeting is Monday at 10:00 AM."}}

    result = faithfulness_anchor_metrics(cases, predictions, retrieved, chunks)

    assert result["supported_answer_anchor_rate"] == pytest.approx(1 / 2)
    assert result["unsupported_answer_anchors"] == [
        {"case_id": "q", "anchor": "weekday:wednesday"},
    ]
    assert "not semantic faithfulness proof" in result["interpretation"]


def test_abstention_metrics_separate_false_answers_and_unnecessary_abstentions():
    cases = [
        {"id": "answerable", "answerable": True},
        {"id": "missing", "answerable": False},
    ]
    predictions = {
        "answerable": {"answer": "I could not find that information."},
        "missing": {"answer": "The company provides insurance."},
    }

    result = abstention_metrics(cases, predictions)

    assert result["true_abstentions"] == 0
    assert result["false_answers_to_unanswerable_cases"] == 1
    assert result["false_answer_rate"] == 1.0
    assert result["unnecessary_abstentions"] == 1
    assert result["unnecessary_abstention_rate"] == 1.0


def test_abstention_metrics_recognize_common_missing_evidence_phrases():
    cases = [
        {"id": "missing", "answerable": False},
        {"id": "ambiguous", "answerable": False},
        {"id": "unavailable", "answerable": False},
    ]
    predictions = {
        "missing": {"answer": "The handbook does not state a plan."},
        "ambiguous": {"answer": "This detail is not provided."},
        "unavailable": {
            "answer": "There is no information provided about this policy."
        },
    }

    result = abstention_metrics(cases, predictions)

    assert result["true_abstentions"] == 3
    assert result["false_answer_rate"] == 0.0


def test_answer_relevance_reports_lexical_overlap_not_semantic_score():
    cases = [
        {"id": "answerable", "expected_answer": "18 days per calendar year."},
        {"id": "missing", "expected_answer": "The handbook does not specify insurance."},
    ]
    predictions = {
        "answerable": {"answer": "18 days each calendar year."},
        "missing": {"answer": "I could not find that information."},
    }

    result = answer_relevance_metrics(cases, predictions)

    assert result["evaluated_cases"] == 2
    assert result["per_case"][0]["token_f1"] > 0.5
    assert "not a semantic" in result["interpretation"]


def test_example_prediction_fixture_exercises_all_metric_groups(dataset):
    predictions = json.loads(
        (DATASET_PATH.parent / "example_predictions.json").read_text(encoding="utf-8")
    )
    retrieved = {
        case["id"]: _rank_dataset_case(dataset, case)[: dataset["evaluation_k"]]
        for case in dataset["cases"]
    }

    result = evaluate_prediction_metrics(dataset, predictions, retrieved)

    assert set(result) == {
        "retrieval",
        "answer_correctness",
        "faithfulness_diagnostics",
        "source_attribution",
        "abstention",
    }
    assert predictions["provenance"].startswith("hand-authored")
    assert result["answer_correctness"]["fact_slot_accuracy"] == 0.9
    assert result["source_attribution"]["source_precision"] == pytest.approx(0.6)
    assert result["source_attribution"]["source_recall"] == pytest.approx(0.6)
    assert result["source_attribution"]["cases_with_support_but_no_sources"] == 2
    assert result["abstention"]["false_answer_rate"] == 1.0
    assert result["abstention"]["unnecessary_abstention_rate"] == 0.2


def test_prediction_evaluation_requires_a_prediction_for_each_case(dataset):
    with pytest.raises(ValueError, match="exactly one row"):
        evaluate_prediction_metrics(
            dataset,
            {"provenance": "test", "cases": []},
            {case["id"]: [] for case in dataset["cases"]},
        )


def test_handbook_search_and_ask_attribute_the_retrieved_chunk(
    api_client, monkeypatch, dataset
):
    client, sessions, _engine = api_client
    case = next(item for item in dataset["cases"] if item["id"] == "engineering-planning")
    chunk_map = {}
    with sessions() as session:
        document = Document(
            filename="northstar-handbook-evaluation-fixture.json",
            content_type="application/json",
            status="evaluation-fixture",
        )
        session.add(document)
        session.flush()
        fixture_chunks = []
        for index, item in enumerate(dataset["chunks"]):
            chunk = DocumentChunk(
                document_id=document.id,
                chunk_index=index,
                text=item["text"],
                embedding=item["fixed_vector"],
            )
            session.add(chunk)
            fixture_chunks.append((item["id"], chunk))
        session.flush()
        chunk_map = {fixture_id: chunk.id for fixture_id, chunk in fixture_chunks}
        document_id = document.id
        session.commit()

    monkeypatch.setattr(main_module, "embed_texts", lambda _texts, **_kwargs: [case["fixed_query_vector"]])
    monkeypatch.setattr(
        main_module,
        "rerank_candidates",
        lambda _query, candidates, top_k: [
            (chunk, similarity, 0.9) for chunk, similarity in candidates[:top_k]
        ],
    )
    monkeypatch.setattr(
        generation,
        "_post_gemini",
        lambda *_args, **_kwargs: {
            "candidates": [{"content": {"parts": [{"text": case["expected_answer"]}]}}]
        },
    )

    search_response = client.post(
        "/search", json={"query": case["question"], "top_k": 2}
    )
    assert search_response.status_code == 200
    search_result = search_response.json()["results"][0]
    relevant_fixture_id = case["relevant_chunk_ids"][0]
    assert search_result["chunk_id"] == chunk_map[relevant_fixture_id]
    assert search_result["document_id"] == document_id
    assert relevant_fixture_id == "handbook-1"

    ask_response = client.post("/ask", json={"query": case["question"], "top_k": 2})
    assert ask_response.status_code == 200
    ask_result = ask_response.json()
    assert ask_result["answer"] == case["expected_answer"]
    assert ask_result["sources"][0]["document_id"] == document_id
    assert ask_result["sources"][0]["chunk_id"] == chunk_map[relevant_fixture_id]


def test_missing_information_fixture_uses_abstention_instruction(
    api_client, monkeypatch, dataset
):
    client, sessions, _engine = api_client
    case = next(
        item for item in dataset["cases"] if item["id"] == "health-insurance-absent"
    )
    captured = {}
    with sessions() as session:
        document = Document(
            filename="northstar-handbook-evaluation-fixture.json",
            content_type="application/json",
            status="evaluation-fixture",
        )
        session.add(document)
        session.flush()
        session.add(
            DocumentChunk(
                document_id=document.id,
                chunk_index=0,
                text=dataset["chunks"][2]["text"],
                embedding=dataset["chunks"][2]["fixed_vector"],
            )
        )
        session.commit()

    monkeypatch.setattr(main_module, "embed_texts", lambda _texts, **_kwargs: [case["fixed_query_vector"]])
    monkeypatch.setattr(
        main_module,
        "rerank_candidates",
        lambda _query, candidates, top_k: [
            (chunk, similarity, 0.1) for chunk, similarity in candidates[:top_k]
        ],
    )

    def fake_generation(payload):
        captured["payload"] = payload
        return {
            "candidates": [
                {"content": {"parts": [{"text": generation.NOT_FOUND_ANSWER}]}}
            ]
        }

    monkeypatch.setattr(generation, "_post_gemini", fake_generation)
    response = client.post("/ask", json={"query": case["question"], "top_k": 1})

    assert response.status_code == 200
    assert response.json()["answer"] == generation.NOT_FOUND_ANSWER
    system_prompt = captured["payload"]["systemInstruction"]["parts"][0]["text"]
    assert "If the answer" in system_prompt
    assert "not found in the uploaded documents" in system_prompt
