from app.models import Document, DocumentChunk
import app.main as main_module
from app.services import generation
from app.services.source_attribution import select_supporting_chunks


def gemini_body(answer: str) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": answer}]}}]}


def chunk(chunk_id: int, text: str) -> DocumentChunk:
    return DocumentChunk(
        id=chunk_id,
        document_id=1,
        chunk_index=chunk_id - 1,
        text=text,
        embedding=[1.0],
    )


def test_source_selection_keeps_relevant_chunks_and_drops_irrelevant_ones():
    relevant = chunk(1, "Employees may work from home on Tuesdays and Fridays.")
    irrelevant = chunk(2, "The IT helpdesk operates every weekday.")

    sources = select_supporting_chunks(
        "Employees can work remotely on Tuesdays and Fridays.",
        [relevant, irrelevant],
    )

    assert sources == [relevant]


def test_source_selection_supports_multiple_claim_sentences_and_deduplicates():
    remote = chunk(1, "Remote work is allowed on Tuesdays and Fridays.")
    leave = chunk(2, "Full-time employees receive 18 days of paid leave per calendar year.")
    irrelevant = chunk(3, "The engineering meeting is every Monday at 10:00 AM.")

    sources = select_supporting_chunks(
        "Remote work is allowed Tuesdays and Fridays. Full-time staff receive 18 days per calendar year.",
        [remote, remote, leave, irrelevant],
    )

    assert sources == [remote, leave]
    assert len({source.id for source in sources}) == 2


def test_wrong_numeric_or_weekday_claim_has_no_supporting_source():
    passage = chunk(1, "Full-time employees receive 18 days per calendar year.")

    assert select_supporting_chunks("They receive 20 days per year.", [passage]) == []
    assert select_supporting_chunks("They receive leave on Wednesday.", [passage]) == []


def test_source_selection_preserves_time_anchor_matching():
    passage = chunk(1, "The engineering planning meeting is Monday at 10:00 AM.")

    assert select_supporting_chunks(
        "The meeting is Monday at 10:00 AM.", [passage]
    ) == [passage]


def test_ask_cites_procurement_threshold_when_answer_repeats_question_amount(
    api_client, monkeypatch
):
    client, sessions, _engine = api_client
    with sessions() as session:
        document = Document(
            filename="procurement-policy.pdf",
            content_type="application/pdf",
            status="extracted",
        )
        session.add(document)
        session.flush()
        source_chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            text=(
                "Below ₹25,000: department manager approval. "
                "₹25,000 through ₹1,00,000: department manager + Finance. "
                "Above ₹1,00,000: department manager + Finance + COO."
            ),
            embedding=[1.0],
            page_number=3,
            document=document,
        )
        session.add(source_chunk)
        session.commit()
        chunk_id = source_chunk.id

    monkeypatch.setattr(
        main_module,
        "_retrieve_results",
        lambda *_args: ([(source_chunk, 0.9, 0.8)], True),
    )
    monkeypatch.setattr(
        generation,
        "_post_gemini",
        lambda *_args, **_kwargs: gemini_body(
            "For a ₹75,000 purchase, department manager and Finance approval are required."
        ),
    )

    response = client.post(
        "/ask",
        json={"query": "What approvals are required for a ₹75,000 purchase?", "top_k": 1},
    )

    assert response.status_code == 200
    assert "department manager and Finance" in response.json()["answer"]
    assert [source["chunk_id"] for source in response.json()["sources"]] == [chunk_id]
    assert response.json()["sources"][0]["page_number"] == 3


def test_ask_cites_procurement_threshold_for_60000_purchase(api_client, monkeypatch):
    client, sessions, _engine = api_client
    with sessions() as session:
        document = Document(
            filename="procurement-policy.pdf",
            content_type="application/pdf",
            status="extracted",
        )
        session.add(document)
        session.flush()
        source_chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            text=(
                "₹25,000–₹75,000 (inclusive): Department manager + Finance."
            ),
            embedding=[1.0],
            page_number=3,
            document=document,
        )
        session.add(source_chunk)
        session.commit()
        chunk_id = source_chunk.id

    monkeypatch.setattr(
        main_module,
        "_retrieve_results",
        lambda *_args: ([(source_chunk, 0.9, 0.8)], True),
    )
    monkeypatch.setattr(
        generation,
        "_post_gemini",
        lambda *_args, **_kwargs: gemini_body(
            "A ₹60,000 purchase falls in the ₹25,000–₹75,000 range, so "
            "department manager and Finance approval are required."
        ),
    )

    response = client.post(
        "/ask",
        json={
            "query": "Who must approve a purchase worth ₹60,000?",
            "top_k": 1,
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] != generation.NOT_FOUND_ANSWER
    assert "department manager and Finance" in response.json()["answer"]
    assert [source["chunk_id"] for source in response.json()["sources"]] == [chunk_id]
    assert response.json()["sources"][0]["page_number"] == 3


def test_source_selection_accepts_inclusive_75000_range_boundary():
    passage = chunk(
        1,
        "₹25,000–₹75,000 (inclusive): Department Manager + Finance Controller.",
    )

    sources = select_supporting_chunks(
        "Department Manager and Finance Controller approval is required.",
        [passage],
        question="Who approves a purchase worth ₹75,000?",
    )

    assert sources == [passage]


def test_source_selection_rejects_75000_at_strict_above_threshold():
    passage = chunk(
        1,
        "Above ₹75,000 requires approval from the Department Manager and Finance Controller.",
    )

    assert select_supporting_chunks(
        "The Department Manager and Finance Controller must approve.",
        [passage],
        question="Who approves a purchase worth ₹75,000?",
    ) == []


def test_ask_cites_all_approvers_for_90000_purchase(api_client, monkeypatch):
    client, sessions, _engine = api_client
    with sessions() as session:
        document = Document(
            filename="procurement-policy.pdf",
            content_type="application/pdf",
            status="extracted",
        )
        session.add(document)
        session.flush()
        source_chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            text=(
                "Above ₹75,000 requires approval from the Department Manager, "
                "Finance Controller, and Head of Operations."
            ),
            embedding=[1.0],
            page_number=3,
            document=document,
        )
        session.add(source_chunk)
        session.commit()
        chunk_id = source_chunk.id

    monkeypatch.setattr(
        main_module,
        "_retrieve_results",
        lambda *_args: ([(source_chunk, 0.9, 0.8)], True),
    )
    monkeypatch.setattr(
        generation,
        "_post_gemini",
        lambda *_args, **_kwargs: gemini_body(
            "For this purchase, approval is required from the Department Manager, "
            "Finance Controller, and Head of Operations."
        ),
    )

    response = client.post(
        "/ask",
        json={"query": "Who must approve a purchase worth ₹90,000?", "top_k": 1},
    )

    assert response.status_code == 200
    answer = response.json()["answer"]
    assert answer != generation.NOT_FOUND_ANSWER
    assert "Department Manager" in answer
    assert "Finance Controller" in answer
    assert "Head of Operations" in answer
    assert [source["chunk_id"] for source in response.json()["sources"]] == [chunk_id]


def test_source_selection_handles_empty_and_missing_information_answers():
    passage = chunk(1, "The engineering planning meeting is Monday at 10:00 AM.")

    assert select_supporting_chunks("Monday at 10:00 AM.", []) == []
    assert select_supporting_chunks(
        "The document does not specify health insurance.", [passage]
    ) == []


def test_low_scoring_relevant_chunk_is_still_sent_and_cited(api_client, monkeypatch):
    client, sessions, _engine = api_client
    with sessions() as session:
        document = Document(
            filename="northstar-handbook.pdf",
            content_type="application/pdf",
            status="extracted",
        )
        session.add(document)
        session.flush()
        source_chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            text="Employees may work from home on Tuesdays and Fridays.",
            embedding=[1.0],
            page_number=2,
            document=document,
        )
        session.add(source_chunk)
        session.commit()
        chunk_id = source_chunk.id
        document_id = document.id

    monkeypatch.setattr(
        main_module,
        "_retrieve_results",
        lambda *_args: ([(source_chunk, 0.1, 0.001)], True),
    )
    sent_context = {}

    def fake_chat(payload):
        sent_context["payload"] = payload
        return gemini_body("Tuesdays and Fridays.")

    monkeypatch.setattr(generation, "_post_gemini", fake_chat)
    response = client.post("/ask", json={"query": "Which days are remote?", "top_k": 3})

    assert response.status_code == 200
    result = response.json()
    assert result["answer"] == "Tuesdays and Fridays."
    assert [source["chunk_id"] for source in result["sources"]] == [chunk_id]
    assert result["sources"][0]["document_id"] == document_id
    assert result["sources"][0]["filename"] == "northstar-handbook.pdf"
    assert result["sources"][0]["page_number"] == 2
    assert result["sources"][0]["text"] == source_chunk.text
    user_prompt = sent_context["payload"]["contents"][0]["parts"][0]["text"]
    assert source_chunk.text in user_prompt


def test_ask_deduplicates_context_and_source_references(api_client, monkeypatch):
    client, sessions, _engine = api_client
    with sessions() as session:
        document = Document(
            filename="northstar-handbook.pdf",
            content_type="application/pdf",
            status="extracted",
        )
        session.add(document)
        session.flush()
        source_chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            text="Employees may work from home on Tuesdays and Fridays.",
            embedding=[1.0],
            document=document,
        )
        session.add(source_chunk)
        session.commit()
        chunk_id = source_chunk.id

    monkeypatch.setattr(
        main_module,
        "_retrieve_results",
        lambda *_args: (
            [
                (source_chunk, 0.8, 0.9),
                (source_chunk, 0.7, 0.8),
            ],
            True,
        ),
    )
    captured = {}

    def fake_chat(payload):
        captured["payload"] = payload
        return gemini_body("Tuesdays and Fridays.")

    monkeypatch.setattr(generation, "_post_gemini", fake_chat)
    response = client.post("/ask", json={"query": "Which days are remote?", "top_k": 3})

    assert response.status_code == 200
    assert len(response.json()["sources"]) == 1
    assert response.json()["sources"][0]["chunk_id"] == chunk_id
    assert response.json()["sources"][0]["page_number"] is None
    assert response.json()["sources"][0]["text"] == source_chunk.text
    user_prompt = captured["payload"]["contents"][0]["parts"][0]["text"]
    assert user_prompt.count(source_chunk.text) == 1


def test_ask_returns_mixed_known_and_missing_page_citations(api_client, monkeypatch):
    client, sessions, _engine = api_client
    passage_texts = [
        ("legacy.pdf", "Remote work is allowed Tuesday and Friday.", None),
        (
            "handbook.pdf",
            "Full-time employees receive 18 days of annual leave.",
            4,
        ),
    ]
    with sessions() as session:
        documents = [
            Document(
                filename=filename,
                content_type="application/pdf",
                status="extracted",
            )
            for filename, _text, _page in passage_texts
        ]
        session.add_all(documents)
        session.flush()
        chunks = [
            DocumentChunk(
                document_id=document.id,
                chunk_index=0,
                text=text,
                embedding=[1.0],
                page_number=page_number,
                document=document,
            )
            for document, (_filename, text, page_number) in zip(
                documents, passage_texts
            )
        ]
        session.add_all(chunks)
        session.commit()

    monkeypatch.setattr(
        main_module,
        "_retrieve_results",
        lambda *_args: ([(chunks[0], 0.9, 0.9), (chunks[1], 0.8, 0.8)], True),
    )
    monkeypatch.setattr(
        generation,
        "_post_gemini",
        lambda *_args, **_kwargs: gemini_body(
            "Remote work is allowed Tuesday and Friday. "
            "Full-time employees receive 18 days of annual leave."
        ),
    )

    response = client.post("/ask", json={"query": "Summarize the policies."})

    assert response.status_code == 200
    sources = response.json()["sources"]
    assert [source["filename"] for source in sources] == [
        "legacy.pdf",
        "handbook.pdf",
    ]
    assert [source["page_number"] for source in sources] == [None, 4]
    assert [source["chunk_id"] for source in sources] == [
        chunks[0].id,
        chunks[1].id,
    ]
    assert [source["text"] for source in sources] == [
        chunks[0].text,
        chunks[1].text,
    ]


def test_ask_respects_configured_generation_context_limit(api_client, monkeypatch):
    client, sessions, _engine = api_client
    with sessions() as session:
        document = Document(
            filename="northstar-handbook.pdf",
            content_type="application/pdf",
            status="extracted",
        )
        session.add(document)
        session.flush()
        chunks = [
            DocumentChunk(
                document_id=document.id,
                chunk_index=index,
                text=text,
                embedding=[1.0],
                document=document,
            )
            for index, text in enumerate(
                [
                    "Employees may work from home on Tuesdays and Fridays.",
                    "The engineering planning meeting is Monday at 10:00 AM.",
                    "IT support handles equipment requests.",
                ]
            )
        ]
        session.add_all(chunks)
        session.commit()

    monkeypatch.setattr(main_module, "GENERATION_CONTEXT_CHUNK_LIMIT", 1)
    monkeypatch.setattr(
        main_module,
        "_retrieve_results",
        lambda *_args: (
            [(item, 0.9 - index * 0.1, 0.01) for index, item in enumerate(chunks)],
            True,
        ),
    )
    captured = {}

    def fake_chat(payload):
        captured["payload"] = payload
        return gemini_body("Tuesdays and Fridays.")

    monkeypatch.setattr(generation, "_post_gemini", fake_chat)
    response = client.post("/ask", json={"query": "Which days are remote?", "top_k": 3})

    assert response.status_code == 200
    user_prompt = captured["payload"]["contents"][0]["parts"][0]["text"]
    assert user_prompt.count("<passage number=") == 1
    assert chunks[0].text in user_prompt
    assert chunks[1].text not in user_prompt
    assert len(response.json()["sources"]) == 1


def test_unmatched_generated_claim_is_replaced_with_not_found_answer(
    api_client, monkeypatch
):
    client, sessions, _engine = api_client
    with sessions() as session:
        document = Document(
            filename="northstar-handbook.pdf",
            content_type="application/pdf",
            status="extracted",
        )
        session.add(document)
        session.flush()
        source_chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            text="Full-time employees receive 18 days of annual leave.",
            embedding=[1.0],
            document=document,
        )
        session.add(source_chunk)
        session.commit()

    monkeypatch.setattr(
        main_module,
        "_retrieve_results",
        lambda *_args: ([(source_chunk, 0.9, 0.8)], True),
    )
    monkeypatch.setattr(
        generation,
        "_post_gemini",
        lambda *_args, **_kwargs: gemini_body(
            "Employees receive 25 days of leave."
        ),
    )

    response = client.post("/ask", json={"query": "How many days?", "top_k": 1})

    assert response.status_code == 200
    assert response.json()["answer"] == generation.NOT_FOUND_ANSWER
    assert response.json()["sources"] == []
