from types import SimpleNamespace

from app.services import embeddings, generation, reranking
from scripts import (
    run_embedding_stage,
    run_generation_stage,
    run_reranking_stage,
    run_retrieval_stage,
)


def test_embedding_stage_calls_only_embedding_service(monkeypatch):
    calls = []
    monkeypatch.setattr(
        run_embedding_stage,
        "embed_texts",
        lambda values, **_kwargs: calls.append(values) or [[0.25] * 768],
    )

    result = run_embedding_stage.run_embedding("hello")

    assert calls == [["hello"]]
    assert result["stage"] == "embedding"
    assert result["dimensions"] == 768
    assert result["valid_dimension_and_numeric_values"] is True


def test_reranking_stage_uses_supplied_candidates_only(monkeypatch):
    captured = {}

    def fake_rerank(question, candidates, top_n):
        captured["question"] = question
        captured["texts"] = [chunk.text for chunk, _score in candidates]
        captured["top_n"] = top_n
        return [(candidates[1][0], 0.0, 0.91), (candidates[0][0], 0.0, 0.43)]

    monkeypatch.setattr(run_reranking_stage, "rerank_candidates", fake_rerank)

    result = run_reranking_stage.run_reranking("which policy?", ["first", "second"])

    assert captured == {"question": "which policy?", "texts": ["first", "second"], "top_n": 2}
    assert result["model"] == run_reranking_stage.OPENROUTER_RERANK_MODEL
    assert [item["candidate_index"] for item in result["results"]] == [1, 0]
    assert [item["relevance_score"] for item in result["results"]] == [0.91, 0.43]


def test_generation_stage_passes_multiple_contexts_to_generation(monkeypatch):
    calls = []
    monkeypatch.setattr(
        run_generation_stage,
        "generate_answer",
        lambda question, contexts: calls.append((question, contexts)) or "Tuesday and Friday.",
    )

    result = run_generation_stage.run_generation(
        "Which days?", ["Remote work Tuesday.", "Remote work Friday."]
    )

    assert calls == [("Which days?", ["Remote work Tuesday.", "Remote work Friday."])]
    assert result["api_request_made"] is True
    assert result["answer"] == "Tuesday and Friday."


def test_generation_empty_context_abstains_without_provider_call(monkeypatch):
    monkeypatch.setattr(
        run_generation_stage,
        "generate_answer",
        lambda *_args: (_ for _ in ()).throw(AssertionError("must not call generation")),
    )

    result = run_generation_stage.run_generation("Question?", ["", "   "])

    assert result["answer"] == generation.NOT_FOUND_ANSWER
    assert result["api_request_made"] is False


def test_offline_retrieval_uses_fixture_without_database_or_provider_calls(monkeypatch):
    monkeypatch.setattr(
        run_retrieval_stage,
        "embed_texts",
        lambda *_args: (_ for _ in ()).throw(AssertionError("offline mode must not embed")),
    )
    monkeypatch.setattr(
        run_retrieval_stage,
        "rerank_candidates",
        lambda *_args: (_ for _ in ()).throw(AssertionError("offline mode must not rerank")),
    )

    result = run_retrieval_stage.run_offline("remote-work-days")

    assert result["mode"] == "offline"
    assert result["database_required"] is False
    assert result["openrouter_requests"] == 0
    assert result["results"][0]["chunk_id"] == "handbook-0"
    assert "synthetic" in result["provenance"]


def test_live_retrieval_uses_embedding_and_reranking_without_generation(monkeypatch):
    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def scalars(self, _statement):
            chunk = SimpleNamespace(
                id=7,
                document_id=3,
                chunk_index=0,
                filename="policy.pdf",
                text="Remote work is allowed Tuesday.",
                embedding=[1.0, 0.0],
                document=SimpleNamespace(filename="policy.pdf"),
            )
            return SimpleNamespace(all=lambda: [chunk])

    import app.database

    monkeypatch.setattr(app.database, "SessionLocal", FakeSession)
    embedding_calls = []
    rerank_calls = []
    monkeypatch.setattr(
        run_retrieval_stage,
        "embed_texts",
        lambda texts, **_kwargs: embedding_calls.append(texts) or [[1.0, 0.0]],
    )
    monkeypatch.setattr(
        run_retrieval_stage,
        "rerank_candidates",
        lambda question, candidates, top_k: rerank_calls.append((question, len(candidates), top_k))
        or [(candidates[0][0], candidates[0][1], 0.8)],
    )
    monkeypatch.setattr(
        run_generation_stage,
        "generate_answer",
        lambda *_args: (_ for _ in ()).throw(AssertionError("retrieval must not generate")),
    )

    result = run_retrieval_stage.run_live("remote work?", top_k=2)

    assert embedding_calls == [["remote work?"]]
    assert rerank_calls == [("remote work?", 1, 2)]
    assert result["mode"] == "live"
    assert result["provider_requests"] == {"cloudflare_embedding": 1, "openrouter_reranking": 1}
    assert result["generation_called"] is False
    assert result["results"][0]["chunk_id"] == 7


def test_live_retrieval_rejects_whitespace_query_before_database_or_api():
    import pytest

    with pytest.raises(ValueError, match="non-whitespace text"):
        run_retrieval_stage.run_live(" \t ", top_k=5)


def test_live_retrieval_rejects_top_k_outside_api_range_before_database_or_api():
    import pytest

    for top_k in (0, 21):
        with pytest.raises(ValueError, match="between 1 and 20"):
            run_retrieval_stage.run_live("Which days?", top_k=top_k)
