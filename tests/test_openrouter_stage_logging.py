import logging
from types import SimpleNamespace

import pytest

from app.config import GENERATION_MODEL, OPENROUTER_EMBEDDING_MODEL, OPENROUTER_RERANK_MODEL
from app.services import embeddings, generation, reranking
from app.services.openrouter import ProviderError


@pytest.mark.parametrize(
    ("service", "call", "stage", "model"),
    [
        (
            embeddings,
            lambda: embeddings.embed_texts(["sensitive document text"]),
            "embedding",
            OPENROUTER_EMBEDDING_MODEL,
        ),
        (
            reranking,
            lambda: reranking.rerank_candidates(
                "sensitive question", [(SimpleNamespace(text="sensitive passage"), 0.8)], 1
            ),
            "reranking",
            OPENROUTER_RERANK_MODEL,
        ),
        (
            generation,
            lambda: generation.generate_answer(
                "sensitive question", ["sensitive passage"]
            ),
            "generation",
            GENERATION_MODEL,
        ),
    ],
)
def test_provider_failure_logs_pipeline_stage_and_model_without_content(
    monkeypatch, caplog, service, call, stage, model
):
    def fail_request(*_args, **_kwargs):
        raise ProviderError(
            "sensitive document text", category="rate_limited", status_code=429
        )

    monkeypatch.setattr(service, "post_openrouter", fail_request)
    caplog.set_level(logging.ERROR, logger="app.services.openrouter")

    with pytest.raises(ProviderError):
        call()

    diagnostic = "\n".join(record.getMessage() for record in caplog.records)
    assert f"stage={stage}" in diagnostic
    assert f"model={model}" in diagnostic
    assert "category=rate_limited" in diagnostic
    assert "status_code=429" in diagnostic
    assert "sensitive" not in diagnostic
    assert "Authorization" not in diagnostic
