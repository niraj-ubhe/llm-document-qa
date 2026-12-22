import math
from http import HTTPStatus

import pytest
import httpx
from sqlalchemy import select

import app.main as main_module
import app.config as config
from app.models import Document, DocumentChunk
from app.services import embeddings, openrouter, reranking
from app.services.openrouter import ProviderError
from app.services.retrieval import cosine_similarity, rank_candidates


def vector(first: float, dimension: int = 768) -> list[float]:
    return [first] + [0.0] * (dimension - 1)


def test_embedding_model_configuration_and_dimensions():
    assert config.CLOUDFLARE_EMBEDDING_MODEL == "@cf/google/embeddinggemma-2"
    assert config.EMBEDDING_DIMENSIONS == 768
    assert config.OPENROUTER_RERANK_MODEL == "nvidia/nemotron-3.5-rerank-8b:free"


def test_embedding_native_batch_request_preserves_response_order(monkeypatch):
    captured = {}

    def fake_post(url, *, headers, json, timeout):
        captured.update(url=url, headers=headers, payload=json, timeout=timeout)
        request = httpx.Request("POST", url)
        return httpx.Response(200, json={"success": True, "data": [
            {"object": "embedding", "index": 1, "embedding": vector(0.0)},
            {"object": "embedding", "index": 0, "embedding": vector(1.0)},
        ]}, request=request)

    monkeypatch.setattr(embeddings, "CLOUDFLARE_ACCOUNT_ID", "account")
    monkeypatch.setattr(embeddings, "CLOUDFLARE_API_TOKEN", "test-token")
    monkeypatch.setattr(embeddings.httpx, "post", fake_post)

    result = embeddings.embed_texts(["first", "second"])

    assert captured["url"] == "https://api.cloudflare.com/client/v4/accounts/account/ai/run/@cf/google/embeddinggemma-2"
    assert captured["payload"] == {
        "input": ["title: none | text: first", "title: none | text: second"],
        "dimensions": 768,
    }
    assert captured["headers"]["Authorization"] == "Bearer test-token"
    assert result[0][0] == 1.0
    assert result[1][0] == 0.0


def test_embedding_native_rest_result_envelope_preserves_multiple_inputs(monkeypatch):
    def fake_post(url, **_kwargs):
        request = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {"shape": [2, 768], "data": [vector(0.25), vector(0.75)]},
                "errors": [],
                "messages": [],
            },
            request=request,
        )

    monkeypatch.setattr(embeddings, "CLOUDFLARE_ACCOUNT_ID", "account")
    monkeypatch.setattr(embeddings, "CLOUDFLARE_API_TOKEN", "test-token")
    monkeypatch.setattr(embeddings.httpx, "post", fake_post)

    result = embeddings.embed_texts(["first", "second"])

    assert [item[0] for item in result] == [0.25, 0.75]
    assert all(len(item) == 768 for item in result)


def test_embedding_native_rest_result_indexed_objects_with_eleven_inputs(monkeypatch):
    items = [
        {"object": "embedding", "index": index, "embedding": vector(float(index))}
        for index in reversed(range(11))
    ]

    def fake_post(url, **_kwargs):
        request = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={"success": True, "result": {"shape": [11, 768], "data": items}},
            request=request,
        )

    monkeypatch.setattr(embeddings, "CLOUDFLARE_ACCOUNT_ID", "account")
    monkeypatch.setattr(embeddings, "CLOUDFLARE_API_TOKEN", "test-token")
    monkeypatch.setattr(embeddings.httpx, "post", fake_post)

    result = embeddings.embed_texts([f"text {index}" for index in range(11)])

    assert len(result) == 11
    assert [item[0] for item in result] == [float(index) for index in range(11)]
    assert all(len(item) == 768 for item in result)


def test_embedding_query_uses_query_prefix_and_cloudflare_contract(monkeypatch):
    captured = {}

    def fake_post(url, *, headers, json, timeout):
        captured.update(url=url, headers=headers, json=json, timeout=timeout)
        request = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={"success": True, "data": [
                {"object": "embedding", "index": 0, "embedding": vector(1.0)},
            ]},
            request=request,
        )

    monkeypatch.setattr(embeddings, "CLOUDFLARE_ACCOUNT_ID", "account")
    monkeypatch.setattr(embeddings, "CLOUDFLARE_API_TOKEN", "test-api-key")
    monkeypatch.setattr(embeddings.httpx, "post", fake_post)

    embeddings.embed_texts(["sample question"], input_type="query")

    assert captured["url"] == "https://api.cloudflare.com/client/v4/accounts/account/ai/run/@cf/google/embeddinggemma-2"
    assert captured["headers"] == {
        "Authorization": "Bearer test-api-key",
        "Content-Type": "application/json",
    }
    assert captured["json"] == {
        "input": ["task: search result | query: sample question"],
        "dimensions": 768,
    }
    assert captured["timeout"] == 30


@pytest.mark.parametrize(
    "data",
    [
        None,
        [],
        [{"index": 0, "embedding": vector(1.0)}],
        [{"index": 0, "embedding": vector(1.0)}, {"index": 0, "embedding": vector(0.0)}],
        [{"index": 0, "embedding": vector(1.0)}, {"index": 2, "embedding": vector(0.0)}],
        [{"index": 0, "embedding": vector(1.0)}, {"index": 1, "embedding": ["bad"] * 768}],
        [{"index": 0, "embedding": vector(1.0)}, {"index": 1, "embedding": vector(0.0)}, "bad"],
    ],
)
def test_embedding_native_response_rejects_malformed_data(monkeypatch, data):
    def fake_post(url, **_kwargs):
        request = httpx.Request("POST", url)
        return httpx.Response(200, json={"success": True, "data": data}, request=request)

    monkeypatch.setattr(embeddings, "CLOUDFLARE_ACCOUNT_ID", "account")
    monkeypatch.setattr(embeddings, "CLOUDFLARE_API_TOKEN", "test-token")
    monkeypatch.setattr(embeddings.httpx, "post", fake_post)

    with pytest.raises(ProviderError) as error:
        embeddings.embed_texts(["first", "second"])

    assert error.value.category == "malformed_embedding"


def test_embedding_native_rest_envelope_rejects_invalid_shape(monkeypatch, caplog):
    def fake_post(url, **_kwargs):
        request = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={"success": True, "result": {"shape": [2, 2048], "data": [vector(1.0), vector(0.0)]}},
            request=request,
        )

    monkeypatch.setattr(embeddings, "CLOUDFLARE_ACCOUNT_ID", "account")
    monkeypatch.setattr(embeddings, "CLOUDFLARE_API_TOKEN", "test-token")
    monkeypatch.setattr(embeddings.httpx, "post", fake_post)

    with pytest.raises(ProviderError) as error:
        embeddings.embed_texts(["first", "second"])

    assert error.value.category == "malformed_embedding"
    assert "reason=rest_result_shape_mismatch" in caplog.text
    assert "2048" not in caplog.text


def test_cloudflare_http_error_logs_only_sanitized_provider_fields(monkeypatch, caplog):
    submitted = "PRIVATE DOCUMENT TEXT"
    token = "test-cloudflare-private-token-123456"

    def fake_post(url, **_kwargs):
        request = httpx.Request("POST", url)
        return httpx.Response(
            400,
            json={"error": {"code": 3003, "message": f"Invalid input {submitted}; Bearer {token}; token={token} " + "x" * 300}},
            request=request,
        )

    monkeypatch.setattr(embeddings, "CLOUDFLARE_ACCOUNT_ID", "account")
    monkeypatch.setattr(embeddings, "CLOUDFLARE_API_TOKEN", token)
    monkeypatch.setattr(embeddings.httpx, "post", fake_post)
    with pytest.raises(ProviderError) as error:
        embeddings.embed_texts([submitted])

    assert error.value.status_code == 400
    assert "provider_code=3003" in caplog.text
    assert "Invalid input" in caplog.text
    assert submitted not in caplog.text
    assert token not in caplog.text
    assert "Bearer [redacted]" in caplog.text
    logged_message = next(record.message.split("message=", 1)[1] for record in caplog.records if "Cloudflare embeddings HTTP error" in record.message)
    assert len(logged_message) <= 200


@pytest.mark.parametrize(
    "bad_vector",
    [[], [math.nan] * 768, [math.inf] * 768, ["bad"] * 768],
)
def test_embedding_vector_validation_rejects_invalid_values(bad_vector):
    with pytest.raises(ProviderError):
        embeddings.validate_embedding(bad_vector)


def test_embedding_vector_validation_requires_expected_dimension():
    with pytest.raises(ProviderError):
        embeddings.validate_embedding([1.0, 2.0])


def test_openrouter_missing_api_key_is_safe(monkeypatch, caplog):
    monkeypatch.setattr(openrouter, "OPENROUTER_API_KEY", None)
    with pytest.raises(ProviderError, match="API key is not configured"):
        openrouter.post_openrouter("/embeddings", {})
    assert "category=configuration_error" in caplog.text


def test_diagnostic_message_is_redacted_and_truncated(monkeypatch):
    monkeypatch.setattr(openrouter, "OPENROUTER_API_KEY", "example-secret-value")
    message = openrouter._sanitize_log_message(
        "Bearer example-secret-value " + ("x" * 300)
    )
    assert "example-secret-value" not in message
    assert "Bearer [redacted]" in message
    assert len(message) <= 200


@pytest.mark.parametrize("status_code", [401, 429, 503])
def test_openrouter_http_errors_are_safe(monkeypatch, status_code, caplog):
    secret = "sk-or-v1-secret-test-key"
    document_text = "PRIVATE DOCUMENT TEXT"

    def fake_post(*_args, **_kwargs):
        request = httpx.Request("POST", "https://openrouter.ai/api/v1/embeddings")
        response = httpx.Response(
            status_code,
            text=f"{secret} {document_text}",
            request=request,
        )
        raise httpx.HTTPStatusError("private provider detail", request=request, response=response)

    monkeypatch.setattr(openrouter, "OPENROUTER_API_KEY", secret)
    monkeypatch.setattr(openrouter.httpx, "post", fake_post)
    with pytest.raises(ProviderError) as error:
        openrouter.post_openrouter(
            "/embeddings", {"input": [document_text], "model": "model-name"}
        )
    assert error.value.category == "http_error"
    assert error.value.status_code == status_code
    assert f"status_code={status_code}" in caplog.text
    assert HTTPStatus(status_code).phrase in caplog.text
    assert secret not in caplog.text
    assert document_text not in caplog.text
    assert "private provider detail" not in caplog.text


def test_http_410_logs_safe_body_fields_and_allowlisted_headers(monkeypatch, caplog):
    secret = "sk-or-v1-private-test-key"
    document_text = "PRIVATE DOCUMENT CONTENT"

    def fake_post(url, *, headers, json, timeout):
        request = httpx.Request("POST", url)
        return httpx.Response(
            410,
            json={
                "error": {
                    "code": 410,
                    "message": f"Gone: {document_text}; token={secret}",
                    "metadata": {
                        "provider_code": "410",
                        "provider_name": "ExampleInference",
                    },
                }
            },
            headers={
                "x-request-id": "req-diagnostic-123",
                "x-generation-id": "gen-diagnostic-456",
                "server": "openrouter-edge",
                "set-cookie": f"session={secret}",
                "x-unlisted-debug": document_text,
            },
            request=request,
        )

    monkeypatch.setattr(openrouter, "OPENROUTER_API_KEY", secret)
    monkeypatch.setattr(openrouter.httpx, "post", fake_post)
    with pytest.raises(ProviderError) as error:
        openrouter.post_openrouter(
            "/embeddings",
            {"model": "nvidia/nemotron-3.5-embed-1b:free", "input": [document_text]},
        )

    assert error.value.category == "http_error"
    assert error.value.status_code == 410
    assert "status_code=410" in caplog.text
    assert "gone_or_removed" in caplog.text
    assert "provider_code" in caplog.text
    assert "ExampleInference" in caplog.text
    assert "req-diagnostic-123" in caplog.text
    assert "gen-diagnostic-456" in caplog.text
    assert "openrouter-edge" in caplog.text
    assert secret not in caplog.text
    assert document_text not in caplog.text
    assert "set-cookie" not in caplog.text
    assert "x-unlisted-debug" not in caplog.text


def test_openrouter_timeout_is_safe(monkeypatch, caplog):
    def fake_post(*_args, **_kwargs):
        request = httpx.Request("POST", "https://openrouter.ai/api/v1/embeddings")
        raise httpx.ReadTimeout("private timeout details", request=request)

    monkeypatch.setattr(openrouter, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(openrouter.httpx, "post", fake_post)
    with pytest.raises(ProviderError, match="timed out") as error:
        openrouter.post_openrouter("/embeddings", {})
    assert "private" not in str(error.value)
    assert error.value.category == "timeout"
    assert "category=timeout" in caplog.text


def test_openrouter_connection_error_is_distinguishable(monkeypatch, caplog):
    def fake_post(*_args, **_kwargs):
        request = httpx.Request("POST", "https://openrouter.ai/api/v1/embeddings")
        raise httpx.ConnectError("private connection details", request=request)

    monkeypatch.setattr(openrouter, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(openrouter.httpx, "post", fake_post)
    with pytest.raises(ProviderError) as error:
        openrouter.post_openrouter("/embeddings", {})
    assert error.value.category == "connection_error"
    assert "category=connection_error" in caplog.text
    assert "private connection details" not in caplog.text


def test_openrouter_malformed_json_is_logged(monkeypatch, caplog):
    def fake_post(*_args, **_kwargs):
        request = httpx.Request("POST", "https://openrouter.ai/api/v1/embeddings")
        return httpx.Response(200, text="not-json", request=request)

    monkeypatch.setattr(openrouter, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(openrouter.httpx, "post", fake_post)
    with pytest.raises(ProviderError) as error:
        openrouter.post_openrouter("/embeddings", {})
    assert error.value.category == "malformed_response"
    assert "category=malformed_response" in caplog.text


def test_malformed_embedding_dimension_is_logged(caplog):
    with pytest.raises(ProviderError) as error:
        embeddings.validate_embedding([1.0, 2.0])
    assert error.value.category == "malformed_embedding"
    assert "expected 768, received 2" in str(error.value)


def test_cosine_similarity_and_candidate_order():
    first = DocumentChunk(id=1, document_id=1, chunk_index=0, text="same", embedding=vector(1.0))
    second = DocumentChunk(id=2, document_id=1, chunk_index=1, text="opposite", embedding=vector(-1.0))
    assert cosine_similarity(vector(1.0), vector(1.0)) == pytest.approx(1.0)
    assert cosine_similarity(vector(1.0), vector(-1.0)) == pytest.approx(-1.0)
    assert [item.id for item, _ in rank_candidates([second, first], vector(1.0), 2)] == [1, 2]


@pytest.mark.parametrize(
    ("left", "right"),
    [([1.0], [1.0, 2.0]), ([0.0], [1.0]), ([1.0], [0.0])],
)
def test_cosine_rejects_dimension_mismatch_and_zero_vectors(left, right):
    with pytest.raises(ValueError):
        cosine_similarity(left, right)


def test_rerank_request_and_index_mapping(monkeypatch):
    chunk_a = DocumentChunk(id=10, document_id=3, chunk_index=0, text="A", embedding=vector(1))
    chunk_b = DocumentChunk(id=11, document_id=3, chunk_index=1, text="B", embedding=vector(1))
    captured = {}

    def fake_post(path, payload):
        captured.update(path=path, payload=payload)
        return {
            "results": [
                {"index": 1, "relevance_score": 0.95},
                {"index": 0, "relevance_score": 0.25},
            ]
        }

    monkeypatch.setattr(reranking, "post_openrouter", fake_post)
    ranked = reranking.rerank_candidates("query", [(chunk_a, 0.7), (chunk_b, 0.8)], 2)

    assert captured["path"] == "/rerank"
    assert captured["payload"]["documents"] == [{"text": "A"}, {"text": "B"}]
    assert ranked[0] == (chunk_b, 0.8, 0.95)
    assert ranked[1] == (chunk_a, 0.7, 0.25)


def test_rerank_empty_list_does_not_call_provider(monkeypatch):
    monkeypatch.setattr(
        reranking, "post_openrouter", lambda *_args: pytest.fail("unexpected call")
    )
    assert reranking.rerank_candidates("query", [], 5) == []


def test_rerank_rejects_bad_indices_and_scores(monkeypatch):
    chunk = DocumentChunk(id=10, document_id=3, chunk_index=0, text="A", embedding=vector(1))
    monkeypatch.setattr(
        reranking,
        "post_openrouter",
        lambda *_args: {"results": [{"index": 3, "relevance_score": math.nan}]},
    )
    with pytest.raises(ProviderError):
        reranking.rerank_candidates("query", [(chunk, 0.4)], 1)


def test_search_validation_and_empty_index(api_client):
    client, _, _ = api_client
    assert client.post("/search", json={"query": "  "}).status_code == 422
    assert client.post("/search", json={"query": "hello", "top_k": 21}).status_code == 422
    response = client.post("/search", json={"query": "hello"})
    assert response.status_code == 200
    assert response.json() == {"results": [], "reranked": False}


def test_upload_provider_failure_does_not_write_rows(api_client, monkeypatch):
    client, sessions, _ = api_client
    monkeypatch.setattr(main_module, "embed_texts", lambda _texts: (_ for _ in ()).throw(ProviderError("private detail")))
    from tests.test_chunk_api import make_text_pdf

    response = client.post(
        "/documents/upload",
        files={"file": ("notes.pdf", make_text_pdf("some text"), "application/pdf")},
    )
    assert response.status_code == 503
    assert "private detail" not in response.text
    with sessions() as session:
        assert session.scalar(select(Document).where(Document.filename == "notes.pdf")) is None


def test_backfill_only_embeds_missing_chunks(api_client, monkeypatch):
    client, sessions, _ = api_client
    with sessions() as session:
        document = Document(filename="old.pdf", content_type="application/pdf", status="extracted")
        session.add(document)
        session.flush()
        session.add_all([
            DocumentChunk(document_id=document.id, chunk_index=0, text="old", embedding=None),
            DocumentChunk(document_id=document.id, chunk_index=1, text="already", embedding=vector(1)),
        ])
        document_id = document.id
        session.commit()

    calls = []
    monkeypatch.setattr(main_module, "embed_texts", lambda texts: calls.append(texts) or [vector(0.5)])
    response = client.post(f"/documents/{document_id}/embeddings")

    assert response.status_code == 200
    assert response.json() == {"document_id": document_id, "embedded_count": 1, "already_embedded_count": 1}
    assert calls == [["old"]]
    with sessions() as session:
        chunks = session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == document_id)).all()
        assert all(chunk.embedding is not None for chunk in chunks)


def test_search_returns_separate_similarity_and_rerank_scores(api_client, monkeypatch):
    client, sessions, _ = api_client
    with sessions() as session:
        document = Document(filename="guide.pdf", content_type="application/pdf", status="extracted")
        session.add(document)
        session.flush()
        chunk = DocumentChunk(document_id=document.id, chunk_index=0, text="Remote work is allowed.", embedding=vector(1))
        session.add(chunk)
        session.commit()
        chunk_id = chunk.id

    monkeypatch.setattr(main_module, "embed_texts", lambda _texts, **_kwargs: [vector(1)])
    monkeypatch.setattr(
        main_module,
        "rerank_candidates",
        lambda _query, candidates, _top_k: [(candidates[0][0], candidates[0][1], 0.87)],
    )
    response = client.post("/search", json={"query": "remote policy", "top_k": 1})
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["chunk_id"] == chunk_id
    assert result["filename"] == "guide.pdf"
    assert result["similarity_score"] == pytest.approx(1.0)
    assert result["relevance_score"] == pytest.approx(0.87)


def test_search_falls_back_to_vector_results_when_reranking_fails(api_client, monkeypatch):
    client, sessions, _ = api_client
    with sessions() as session:
        document = Document(filename="guide.pdf", content_type="application/pdf", status="extracted")
        session.add(document)
        session.flush()
        session.add(DocumentChunk(document_id=document.id, chunk_index=0, text="Remote work policy.", embedding=vector(1)))
        session.commit()

    monkeypatch.setattr(main_module, "embed_texts", lambda _texts, **_kwargs: [vector(1)])
    monkeypatch.setattr(
        main_module,
        "rerank_candidates",
        lambda *_args: (_ for _ in ()).throw(
            ProviderError("provider detail", category="http_error", status_code=400)
        ),
    )

    response = client.post("/search", json={"query": "remote work policy", "top_k": 1})

    assert response.status_code == 200
    result = response.json()
    assert result["reranked"] is False
    assert len(result["results"]) == 1
    assert result["results"][0]["similarity_score"] == result["results"][0]["relevance_score"]
