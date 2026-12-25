import logging
from types import SimpleNamespace

import pytest

from app.config import CLOUDFLARE_EMBEDDING_MODEL, GENERATION_MODEL, OPENROUTER_RERANK_MODEL
from app.services import embeddings, generation, reranking
from app.services.openrouter import ProviderError


@pytest.mark.parametrize(
    ("service", "call", "stage", "model"),
    [
        (
            embeddings,
            lambda: embeddings.embed_texts(["sensitive document text"]),
            "embedding",
            CLOUDFLARE_EMBEDDING_MODEL,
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

    if service is embeddings:
        monkeypatch.setattr(service, "_embed_batch", fail_request)
        logger_name = "app.services.embeddings"
    elif service is generation:
        monkeypatch.setattr(service, "_post_gemini", fail_request)
        logger_name = "app.services.generation"
    else:
        monkeypatch.setattr(service, "post_openrouter", fail_request)
        logger_name = "app.services.openrouter"
    caplog.set_level(logging.ERROR, logger=logger_name)

    with pytest.raises(ProviderError):
        call()

    diagnostic = "\n".join(record.getMessage() for record in caplog.records)
    if stage == "embedding":
        assert "provider=cloudflare" in diagnostic
    else:
        assert f"stage={stage}" in diagnostic
    assert f"model={model}" in diagnostic
    assert "category=rate_limited" in diagnostic
    assert "status_code=429" in diagnostic
    assert "sensitive" not in diagnostic
    assert "Authorization" not in diagnostic
