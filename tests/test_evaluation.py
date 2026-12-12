"""Offline tests for evaluation loading, metrics, and answer checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.answer import Answer, Source  # noqa: E402
from app.chunking import Chunk  # noqa: E402
from app.evaluation import (  # noqa: E402
    EvaluationError,
    Question,
    evaluate_answers,
    evaluate_retrieval,
    load_questions,
    write_report,
)
from app.store import RetrievedChunk  # noqa: E402


def _question(
    question_id: str,
    *,
    language: str = "en",
    answerable: bool = True,
    expected: str = "Standard delivery costs 25 NIS. It is free for orders above 349 NIS.",
    source: str | None = "en_02_shipping_policy.md",
    question: str = "How much is delivery?",
) -> Question:
    return Question(
        id=question_id,
        language=language,
        question=question,
        question_in_english=question,
        answerable=answerable,
        expected_answer=expected,
        source_document=source,
    )


def _hit(document: str, text: str = "Standard delivery costs 25 NIS.", chunk_id: str = "c1") -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            id=chunk_id,
            document=document,
            language="en",
            heading="Shipping",
            text=text,
        ),
        distance=0.1,
    )


def test_load_official_questions_unchanged() -> None:
    questions = load_questions()

    assert len(questions) == 6
    assert questions[0].question == (
        "How much does standard delivery cost, and from what order value is it free?"
    )
    assert questions[1].source_document == "en_03_returns_and_refunds.md"
    assert questions[2].language == "he"
    assert questions[2].question.startswith("מה שעות הפתיחה")
    assert questions[3].source_document == "he_04_gear_rental.md"
    assert questions[4].source_document == "he_03_repair_lab.md"
    assert questions[5].answerable is False
    assert questions[5].source_document is None


def test_load_questions_rejects_duplicate_ids(tmp_path: Path) -> None:
    payload = [
        {
            "id": "dup",
            "language": "en",
            "question": "q",
            "question_in_english": "q",
            "answerable": True,
            "expected_answer": "a",
            "source_document": "doc.md",
        },
        {
            "id": "dup",
            "language": "en",
            "question": "q2",
            "question_in_english": "q2",
            "answerable": True,
            "expected_answer": "a2",
            "source_document": "doc.md",
        },
    ]
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvaluationError, match="duplicate question id"):
        load_questions(path)


def test_retrieval_metrics_and_unanswerable_exclusion() -> None:
    questions = [
        _question("q1", source="doc_a.md"),
        _question("q2", source="doc_b.md"),
        _question("q3", answerable=False, source=None),
    ]
    hits_by_question = {
        "How much is delivery?": [_hit("wrong.md"), _hit("doc_a.md")],
    }
    calls = {"count": 0}

    def fake_retrieve(question: str):
        calls["count"] += 1
        if calls["count"] == 2:
            return [_hit("doc_b.md")]
        if calls["count"] == 3:
            return [_hit("anything.md")]
        return hits_by_question[question]

    report = evaluate_retrieval(questions, fake_retrieve, k=5)
    metrics = report["metrics"]

    assert report["k"] == 5
    assert metrics["answerable_questions"] == 2
    assert metrics["unanswerable_questions"] == 1
    assert metrics["recall_at_1"] == 0.5
    assert metrics["recall_at_3"] == 1.0
    assert metrics["recall_at_5"] == 1.0
    assert metrics["mrr"] == 0.75
    assert metrics["errors"] == 0
    assert report["unanswerable_skipped"] == ["q3"]
    assert report["questions"][2]["excluded_from_retrieval_metrics"] is True
    assert report["questions"][2]["rank"] is None
    assert "recall_at_1" not in report["questions"][2]


def test_retrieval_error_is_recorded() -> None:
    questions = [_question("q1")]

    def broken_retrieve(question: str):
        raise RuntimeError("quota")

    report = evaluate_retrieval(questions, broken_retrieve, k=5)

    assert report["metrics"]["errors"] == 1
    assert report["metrics"]["recall_at_5"] == 0.0
    assert report["questions"][0]["rank"] is None
    assert "RuntimeError: quota" in report["questions"][0]["error"]


def _run_answer(
    question: Question,
    answer: Answer,
    *,
    hits: list[RetrievedChunk] | None = None,
) -> dict[str, object]:
    hits = hits or [_hit(question.source_document or "doc.md")]
    report = evaluate_answers(
        [question],
        lambda _question: hits,
        lambda _question, _hits: answer,
    )
    return report["questions"][0]


def test_paraphrased_answer_passes() -> None:
    question = _question("q1")
    record = _run_answer(
        question,
        Answer(
            answer="Delivery is 25 NIS, and it is free above 349 NIS.",
            answerable=True,
            sources=[Source("en_02_shipping_policy.md", "Standard delivery costs 25 NIS.")],
        ),
        hits=[_hit("en_02_shipping_policy.md", "Delivery costs 25 NIS, free over 349 NIS.")],
    )

    assert record["answerable_match"] is True
    assert record["source_match"] is True
    assert record["language_match"] is True
    assert record["fact_match"] is True
    assert record["grounding_match"] is True
    assert record["overall_pass"] is True


def test_missing_number_fails_factual_check() -> None:
    question = _question("q1")
    record = _run_answer(
        question,
        Answer(
            answer="Delivery costs 25 NIS.",
            answerable=True,
            sources=[Source("en_02_shipping_policy.md", "Delivery costs 25 NIS.")],
        ),
        hits=[_hit("en_02_shipping_policy.md", "Delivery costs 25 NIS.")],
    )

    assert record["fact_match"] is False
    assert record["expected_number_recall"] == 0.5
    assert record["overall_pass"] is False


def test_wrong_source_fails_attribution() -> None:
    question = _question("q1")
    record = _run_answer(
        question,
        Answer(
            answer="Delivery costs 25 NIS and is free over 349 NIS.",
            answerable=True,
            sources=[Source("en_01_company_overview.md", "...")],
        ),
    )

    assert record["fact_match"] is True
    assert record["source_match"] is False
    assert record["overall_pass"] is False


def test_hebrew_question_answered_in_english_fails_language_check() -> None:
    question = _question(
        "q4",
        language="he",
        expected="60 NIS per day. The minimum rental period is 2 days.",
        source="he_04_gear_rental.md",
        question="כמה עולה להשכיר אוהל?",
    )
    record = _run_answer(
        question,
        Answer(
            answer="60 NIS per day, minimum 2 days.",
            answerable=True,
            sources=[Source("he_04_gear_rental.md", "...")],
        ),
        hits=[_hit("he_04_gear_rental.md", "60 NIS per day. Minimum 2 days.")],
    )

    assert record["language_match"] is False
    assert record["overall_pass"] is False


def test_hebrew_number_word_is_accepted() -> None:
    question = _question(
        "q4",
        language="he",
        expected="60 NIS per day. The minimum rental period is 2 days.",
        source="he_04_gear_rental.md",
        question="כמה עולה להשכיר אוהל?",
    )
    record = _run_answer(
        question,
        Answer(
            answer="השכרת אוהל זוגי עולה 60 שקלים ליום, והמינימום הוא יומיים.",
            answerable=True,
            sources=[Source("he_04_gear_rental.md", "...")],
        ),
        hits=[_hit("he_04_gear_rental.md", "60 שקלים ליום. מינימום 2 ימים.")],
    )

    assert record["fact_match"] is True
    assert record["overall_pass"] is True


def test_ungrounded_number_fails_grounding() -> None:
    question = _question("q1")
    record = _run_answer(
        question,
        Answer(
            answer="Delivery costs 25 NIS and is free over 999 NIS.",
            answerable=True,
            sources=[Source("en_02_shipping_policy.md", "...")],
        ),
        hits=[_hit("en_02_shipping_policy.md", "Delivery costs 25 NIS.")],
    )

    assert record["fact_match"] is False
    assert record["grounding_match"] is False


def test_unanswerable_question_passes_only_with_no_sources() -> None:
    question = _question("q6", answerable=False, source=None, expected="The documents do not say.")
    passing = _run_answer(
        question,
        Answer(answer="I could not find that in the documents.", answerable=False, sources=[]),
    )
    failing = _run_answer(
        question,
        Answer(
            answer="It costs 500 NIS.",
            answerable=True,
            sources=[Source("en_02_shipping_policy.md", "...")],
        ),
    )

    assert passing["answerable_match"] is True
    assert passing["source_match"] is True
    assert passing["overall_pass"] is True
    assert passing["fact_match"] is None
    assert failing["overall_pass"] is False


def test_answer_error_is_recorded() -> None:
    question = _question("q1")

    def broken_answer(question_text, hits):
        raise RuntimeError("llm down")

    report = evaluate_answers([question], lambda _q: [], broken_answer)

    assert report["metrics"]["errors"] == 1
    assert report["questions"][0]["overall_pass"] is False
    assert "RuntimeError: llm down" in report["questions"][0]["error"]
    assert report["failures"][0]["error"].startswith("answer:")


def test_report_is_json_serializable_and_written(tmp_path: Path) -> None:
    report = evaluate_retrieval([_question("q1")], lambda _q: [_hit("en_02_shipping_policy.md")])
    output = write_report(report, tmp_path / "nested" / "report.json")

    assert output.exists()
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["metrics"]["recall_at_1"] == 1.0
    assert loaded["questions"][0]["id"] == "q1"
