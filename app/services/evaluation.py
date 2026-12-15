"""Small pure-Python retrieval metrics for local RAG evaluation."""

from collections.abc import Collection, Sequence
import re


def retrieval_metrics(
    relevant_ids_by_query: Sequence[Collection[str]],
    retrieved_ids_by_query: Sequence[Sequence[str]],
    k: int,
) -> dict[str, float | int]:
    """Calculate ranking metrics, excluding queries with no relevant evidence.

    Precision@K uses K as its denominator. Queries without any labeled relevant
    chunks are excluded because retrieval cannot find evidence the document lacks.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if len(relevant_ids_by_query) != len(retrieved_ids_by_query):
        raise ValueError("Relevant and retrieved result lists must have equal length.")

    answerable = [
        (set(relevant), list(retrieved)[:k])
        for relevant, retrieved in zip(relevant_ids_by_query, retrieved_ids_by_query)
        if relevant
    ]
    if not answerable:
        return {
            f"hit_rate_at_{k}": 0.0,
            f"recall_at_{k}": 0.0,
            "mrr": 0.0,
            f"precision_at_{k}": 0.0,
            "evaluated_queries": 0,
        }

    hit_count = 0
    recall_total = 0.0
    reciprocal_rank_total = 0.0
    precision_total = 0.0
    for relevant, retrieved in answerable:
        relevant_found = [chunk_id for chunk_id in retrieved if chunk_id in relevant]
        if relevant_found:
            hit_count += 1
            recall_total += len(set(relevant_found)) / len(relevant)
        for rank, chunk_id in enumerate(retrieved, start=1):
            if chunk_id in relevant:
                reciprocal_rank_total += 1 / rank
                break
        precision_total += len(set(relevant_found)) / k

    count = len(answerable)
    return {
        f"hit_rate_at_{k}": hit_count / count,
        f"recall_at_{k}": recall_total / count,
        "mrr": reciprocal_rank_total / count,
        f"precision_at_{k}": precision_total / count,
        "evaluated_queries": count,
    }


_WORD = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_TIME = re.compile(
    r"(?<!\d)(\d{1,2})(?::(\d{2}))\s*(a\.?m\.?|p\.?m\.?)?\b|"
    r"(?<!\d)(\d{1,2})\s*(a\.?m\.?|p\.?m\.?)\b",
    re.IGNORECASE,
)
_WEEKDAY_ALIASES = {
    "mon": "monday", "monday": "monday", "mondays": "monday",
    "tue": "tuesday", "tues": "tuesday", "tuesday": "tuesday", "tuesdays": "tuesday",
    "wed": "wednesday", "weds": "wednesday", "wednesday": "wednesday", "wednesdays": "wednesday",
    "thu": "thursday", "thur": "thursday", "thurs": "thursday", "thursday": "thursday", "thursdays": "thursday",
    "fri": "friday", "friday": "friday", "fridays": "friday",
    "sat": "saturday", "saturday": "saturday", "saturdays": "saturday",
    "sun": "sunday", "sunday": "sunday", "sundays": "sunday",
}
_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
}
_ABSTENTION_PHRASES = (
    "could not find", "cannot find", "not specified", "not found",
    "not mentioned", "not stated", "does not specify", "doesn't specify",
    "does not state", "doesn't state", "not provided", "no information provided",
    "there is no information provided", "no mention of",
    "no information in the document", "information is unavailable",
)
_ANSWER_RELEVANCE_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could",
    "did", "do", "does", "for", "from", "how", "in", "is", "it", "of",
    "on", "or", "the", "this", "to", "what", "when", "which", "who",
    "with",
}


def _normalize_phrase(value: str) -> str:
    return " ".join(_WORD.findall(value.casefold()))


def _contains_form(text: str, forms: Sequence[str]) -> bool:
    normalized_text = f" {_normalize_phrase(text)} "
    return any(
        form and f" {_normalize_phrase(form)} " in normalized_text
        for form in forms
    )


def _time_anchor(hour_text: str, minute_text: str, meridiem_text: str) -> str:
    hour = int(hour_text)
    minute = int(minute_text or "0")
    meridiem = re.sub(r"\W", "", (meridiem_text or "").casefold())
    if meridiem:
        is_pm = meridiem.startswith("p")
        hour %= 12
        if is_pm:
            hour += 12
    return f"time:{hour * 60 + minute}"


def _fact_anchors(text: str) -> set[str]:
    """Extract only explicit number, time, and weekday anchors."""
    anchors = set()
    for match in _TIME.finditer(text):
        if match.group(1):
            hour, minute, meridiem = match.group(1), match.group(2), match.group(3)
        else:
            hour, minute, meridiem = match.group(4), "0", match.group(5)
        anchors.add(_time_anchor(hour, minute, meridiem))

    without_times = _TIME.sub(" ", text.casefold())
    for word in _WORD.findall(without_times):
        weekday = _WEEKDAY_ALIASES.get(word)
        if weekday:
            anchors.add(f"weekday:{weekday}")
        number = _NUMBER_WORDS.get(word, word if word.isdigit() else None)
        if number is not None:
            anchors.add(f"number:{number}")
    return anchors


def answer_correctness_metrics(
    dataset_cases: Sequence[dict], predictions_by_id: dict[str, dict]
) -> dict:
    """Score curated required fact slots; a case can earn partial credit."""
    matched_slots = 0
    total_slots = 0
    fully_correct_cases = 0
    evaluated_cases = 0
    per_case = []

    for case in dataset_cases:
        if not case["answerable"]:
            continue
        prediction = predictions_by_id[case["id"]]
        answer = prediction["answer"]
        facts = case["answer_facts"]
        matched_ids = [
            fact["id"]
            for fact in facts
            if _contains_form(answer, fact["accepted_forms"])
        ]
        case_total = len(facts)
        case_matched = len(matched_ids)
        score = case_matched / case_total if case_total else None
        matched_slots += case_matched
        total_slots += case_total
        evaluated_cases += 1
        if score == 1.0:
            fully_correct_cases += 1
        per_case.append(
            {
                "case_id": case["id"],
                "matched_fact_slots": matched_ids,
                "correct_slots": case_matched,
                "total_slots": case_total,
                "fact_slot_accuracy": score,
            }
        )

    return {
        "fact_slot_accuracy": matched_slots / total_slots if total_slots else 0.0,
        "correct_fact_slots": matched_slots,
        "total_fact_slots": total_slots,
        "fully_correct_answerable_cases": fully_correct_cases,
        "evaluated_answerable_cases": evaluated_cases,
        "full_case_accuracy": fully_correct_cases / evaluated_cases
        if evaluated_cases
        else 0.0,
        "per_case": per_case,
    }


def answer_relevance_metrics(
    dataset_cases: Sequence[dict], predictions_by_id: dict[str, dict]
) -> dict:
    """Measure answer/reference lexical overlap, not semantic relevance."""
    case_scores = []
    precision_total = 0.0
    recall_total = 0.0
    f1_total = 0.0

    for case in dataset_cases:
        expected_terms = {
            term
            for term in _normalize_phrase(case["expected_answer"]).split()
            if term not in _ANSWER_RELEVANCE_STOP_WORDS
        }
        answer_terms = {
            term
            for term in _normalize_phrase(predictions_by_id[case["id"]]["answer"]).split()
            if term not in _ANSWER_RELEVANCE_STOP_WORDS
        }
        overlap = expected_terms & answer_terms
        precision = len(overlap) / len(answer_terms) if answer_terms else 0.0
        recall = len(overlap) / len(expected_terms) if expected_terms else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precision_total += precision
        recall_total += recall
        f1_total += f1
        case_scores.append(
            {
                "case_id": case["id"],
                "token_precision": precision,
                "token_recall": recall,
                "token_f1": f1,
            }
        )

    count = len(case_scores)
    return {
        "mean_token_precision": precision_total / count if count else 0.0,
        "mean_token_recall": recall_total / count if count else 0.0,
        "mean_token_f1": f1_total / count if count else 0.0,
        "evaluated_cases": count,
        "interpretation": "Lexical overlap with curated expected answers; not a semantic or human relevance judgment.",
        "per_case": case_scores,
    }


def faithfulness_anchor_metrics(
    dataset_cases: Sequence[dict],
    predictions_by_id: dict[str, dict],
    retrieved_by_id: dict[str, Sequence[str]],
    chunks_by_id: dict[str, dict],
) -> dict:
    """Report support for explicit factual anchors, not semantic faithfulness."""
    total_anchors = 0
    supported_anchors = 0
    unsupported = []
    for case in dataset_cases:
        prediction = predictions_by_id[case["id"]]
        answer_anchors = _fact_anchors(prediction["answer"])
        retrieved_text = "\n".join(
            chunks_by_id[chunk_id]["text"]
            for chunk_id in retrieved_by_id[case["id"]]
            if chunk_id in chunks_by_id
        )
        context_anchors = _fact_anchors(retrieved_text)
        total_anchors += len(answer_anchors)
        supported = answer_anchors & context_anchors
        supported_anchors += len(supported)
        unsupported.extend(
            {"case_id": case["id"], "anchor": anchor}
            for anchor in sorted(answer_anchors - context_anchors)
        )
    return {
        "supported_answer_anchor_rate": supported_anchors / total_anchors
        if total_anchors
        else None,
        "supported_answer_anchors": supported_anchors,
        "total_answer_anchors": total_anchors,
        "unsupported_answer_anchors": unsupported,
        "interpretation": "Deterministic number/time/weekday consistency diagnostic; not semantic faithfulness proof.",
    }


def source_attribution_metrics(
    dataset_cases: Sequence[dict],
    predictions_by_id: dict[str, dict],
    retrieved_by_id: dict[str, Sequence[str]],
) -> dict:
    """Compare returned source IDs with retrieved IDs and curated support labels."""
    returned_unique = 0
    supporting_returned = 0
    expected_support = 0
    duplicate_count = 0
    invalid_count = 0
    irrelevant_count = 0
    missing_support_count = 0
    missing_support_cases = 0
    unanswerable_source_count = 0

    for case in dataset_cases:
        case_id = case["id"]
        returned = predictions_by_id[case_id]["source_chunk_ids"]
        returned_set = set(returned)
        retrieved_set = set(retrieved_by_id[case_id])
        support_set = set(case["supporting_chunk_ids"])
        unique_sources = returned_set

        duplicate_count += len(returned) - len(returned_set)
        returned_unique += len(unique_sources)
        invalid_count += sum(source_id not in retrieved_set for source_id in returned)
        relevant_returned = unique_sources & support_set & retrieved_set
        supporting_returned += len(relevant_returned)
        irrelevant_count += len(unique_sources - support_set)

        if case["answerable"]:
            expected_support += len(support_set)
            missing = support_set - unique_sources
            missing_support_count += len(missing)
            if support_set and not unique_sources:
                missing_support_cases += 1
        else:
            unanswerable_source_count += len(unique_sources)

    return {
        "source_precision": supporting_returned / returned_unique
        if returned_unique
        else 0.0,
        "source_recall": supporting_returned / expected_support
        if expected_support
        else 0.0,
        "supporting_sources_returned": supporting_returned,
        "unique_sources_returned": returned_unique,
        "expected_supporting_sources": expected_support,
        "invalid_source_references": invalid_count,
        "irrelevant_source_references": irrelevant_count,
        "duplicate_source_references": duplicate_count,
        "missing_supporting_source_references": missing_support_count,
        "cases_with_support_but_no_sources": missing_support_cases,
        "sources_returned_for_unanswerable_cases": unanswerable_source_count,
    }


def _is_abstention(answer: str) -> bool:
    normalized = _normalize_phrase(answer)
    return any(_normalize_phrase(phrase) in normalized for phrase in _ABSTENTION_PHRASES)


def abstention_metrics(
    dataset_cases: Sequence[dict], predictions_by_id: dict[str, dict]
) -> dict:
    """Measure answer/abstain decisions using a small explicit phrase list."""
    unanswerable_cases = [case for case in dataset_cases if not case["answerable"]]
    answerable_cases = [case for case in dataset_cases if case["answerable"]]
    true_abstentions = sum(
        _is_abstention(predictions_by_id[case["id"]]["answer"])
        for case in unanswerable_cases
    )
    false_answers = len(unanswerable_cases) - true_abstentions
    unnecessary_abstentions = sum(
        _is_abstention(predictions_by_id[case["id"]]["answer"])
        for case in answerable_cases
    )
    predicted_abstentions = sum(
        _is_abstention(prediction["answer"])
        for prediction in predictions_by_id.values()
    )
    return {
        "unanswerable_cases": len(unanswerable_cases),
        "true_abstentions": true_abstentions,
        "false_answers_to_unanswerable_cases": false_answers,
        "unanswerable_abstention_recall": true_abstentions / len(unanswerable_cases)
        if unanswerable_cases
        else 0.0,
        "false_answer_rate": false_answers / len(unanswerable_cases)
        if unanswerable_cases
        else 0.0,
        "answerable_cases": len(answerable_cases),
        "unnecessary_abstentions": unnecessary_abstentions,
        "unnecessary_abstention_rate": unnecessary_abstentions / len(answerable_cases)
        if answerable_cases
        else 0.0,
        "abstention_precision": true_abstentions / predicted_abstentions
        if predicted_abstentions
        else 0.0,
    }


def evaluate_prediction_metrics(
    dataset: dict,
    predictions: dict,
    retrieved_by_id: dict[str, Sequence[str]],
) -> dict:
    """Score explicit predictions against one evaluation fixture."""
    cases = dataset["cases"]
    prediction_rows = predictions["cases"]
    predictions_by_id = {row["id"]: row for row in prediction_rows}
    case_ids = {case["id"] for case in cases}
    if len(predictions_by_id) != len(prediction_rows) or set(predictions_by_id) != case_ids:
        raise ValueError("Predictions must contain exactly one row for each dataset case.")
    if set(retrieved_by_id) != case_ids:
        raise ValueError("Retrieved results must contain exactly one row for each dataset case.")

    relevant_ids = [case["relevant_chunk_ids"] for case in cases]
    retrieved_ids = [retrieved_by_id[case["id"]] for case in cases]
    retrieval = retrieval_metrics(relevant_ids, retrieved_ids, dataset["evaluation_k"])
    chunks_by_id = {chunk["id"]: chunk for chunk in dataset["chunks"]}
    return {
        "retrieval": retrieval,
        "answer_correctness": answer_correctness_metrics(cases, predictions_by_id),
        "faithfulness_diagnostics": faithfulness_anchor_metrics(
            cases, predictions_by_id, retrieved_by_id, chunks_by_id
        ),
        "source_attribution": source_attribution_metrics(
            cases, predictions_by_id, retrieved_by_id
        ),
        "abstention": abstention_metrics(cases, predictions_by_id),
    }
