"""Evaluation helpers for retrieval quality and end-to-end answers.

The scripts are thin wrappers around this module. All comparisons are
normalised heuristics, not exact string matches, so valid paraphrases pass.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Callable, Sequence

from app.answer import Answer, detect_language
from app.store import RetrievedChunk

QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "questions.json"
DEFAULT_ANSWER_TOP_K = 6

LANGUAGES = frozenset({"en", "he"})
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
PARENTHETICAL_RE = re.compile(r"\([^)]*\)")

STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "from",
        "is", "are", "was", "were", "be", "it", "its", "this", "that", "these",
        "those", "with", "as", "at", "by", "not", "no", "do", "does", "did",
        "how", "what", "when", "where", "which", "who", "why", "i", "you",
        "we", "they", "my", "our", "have", "has", "had", "can", "could",
        "would", "should", "will", "per", "if", "than", "then", "there",
        "של", "את", "על", "עם", "זה", "זו", "הוא", "היא", "הם", "הן",
        "מה", "כמה", "או", "גם", "כי", "אם", "לא", "כן", "לי", "לך",
        "אני", "אנחנו", "יש", "אין", "עד", "מן", "כל", "אל", "בין",
    }
)

# ponytail: small Hebrew numeral map; add more languages only if evaluation needs them.
HEBREW_NUMBERS = {
    "אחד": 1, "אחת": 1, "שניים": 2, "שתיים": 2, "שני": 2, "שתי": 2,
    "שלושה": 3, "שלוש": 3, "ארבעה": 4, "ארבע": 4, "חמישה": 5, "חמש": 5,
    "שישה": 6, "שש": 6, "שבעה": 7, "שבע": 7, "שמונה": 8, "תשעה": 9,
    "תשע": 9, "עשרה": 10, "עשר": 10, "יומיים": 2,
}


class EvaluationError(RuntimeError):
    """The evaluation dataset is malformed."""


@dataclass(frozen=True)
class Question:
    id: str
    language: str
    question: str
    question_in_english: str
    answerable: bool
    expected_answer: str
    source_document: str | None


def load_questions(path: str | Path = QUESTIONS_PATH) -> list[Question]:
    """Load and validate the official JSON dataset without altering it."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvaluationError(f"questions file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"questions file is not valid JSON: {path}") from exc

    if not isinstance(raw, list) or not raw:
        raise EvaluationError("questions file must contain a non-empty JSON array")

    questions: list[Question] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise EvaluationError(f"question {index} must be an object")
        missing = {
            key
            for key in (
                "id", "language", "question", "question_in_english",
                "answerable", "expected_answer", "source_document",
            )
            if key not in entry
        }
        if missing:
            raise EvaluationError(f"question {index} is missing: {', '.join(sorted(missing))}")

        question_id = entry["id"]
        if not isinstance(question_id, str) or not question_id.strip():
            raise EvaluationError(f"question {index} has an invalid id")
        if question_id in seen:
            raise EvaluationError(f"duplicate question id: {question_id}")
        seen.add(question_id)

        language = entry["language"]
        if language not in LANGUAGES:
            raise EvaluationError(f"question {question_id} has unsupported language {language!r}")
        if not isinstance(entry["answerable"], bool):
            raise EvaluationError(f"question {question_id} answerable must be a boolean")
        if not isinstance(entry["question"], str) or not entry["question"].strip():
            raise EvaluationError(f"question {question_id} is empty")

        source = entry["source_document"]
        if entry["answerable"]:
            if not isinstance(source, str) or not source.strip():
                raise EvaluationError(f"answerable question {question_id} needs source_document")
        elif source is not None and not isinstance(source, str):
            raise EvaluationError(f"question {question_id} source_document must be string or null")

        questions.append(
            Question(
                id=question_id,
                language=str(language),
                question=entry["question"],
                question_in_english=str(entry["question_in_english"]),
                answerable=entry["answerable"],
                expected_answer=str(entry["expected_answer"]),
                source_document=source,
            )
        )
    return questions


def _normalise(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def _numbers(text: str) -> set[float]:
    normalised = _normalise(text)
    numbers: set[float] = set()
    for raw in NUMBER_RE.findall(normalised):
        try:
            numbers.add(float(raw.replace(",", "")))
        except ValueError:
            pass
    for word in WORD_RE.findall(normalised):
        if word in HEBREW_NUMBERS:
            numbers.add(float(HEBREW_NUMBERS[word]))
    return numbers


def _content_tokens(text: str) -> set[str]:
    return {
        word
        for word in WORD_RE.findall(_normalise(text))
        if word not in STOPWORDS and not word.isdigit()
    }


def _rank(hits: Sequence[RetrievedChunk], expected_document: str | None) -> int | None:
    if not expected_document:
        return None
    for index, hit in enumerate(hits, start=1):
        if hit.chunk.document == expected_document:
            return index
    return None


def _hit_record(hit: RetrievedChunk) -> dict[str, object]:
    return {
        "document": hit.chunk.document,
        "chunk_id": hit.chunk.id,
        "heading": hit.chunk.heading,
        "distance": round(hit.distance, 6),
    }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _round(value: float, digits: int = 4) -> float:
    return round(value, digits)


def _report_header(config: dict[str, object] | None) -> dict[str, object]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": dict(config or {}),
    }


def evaluate_retrieval(
    questions: Sequence[Question],
    retrieve_fn: Callable[[str], Sequence[RetrievedChunk]],
    *,
    k: int = 5,
    config: dict[str, object] | None = None,
) -> dict[str, object]:
    """Compute Recall@1/3/5 and MRR for answerable questions."""
    if k < 5:
        raise ValueError("k must be at least 5 to compute Recall@5")

    records: list[dict[str, object]] = []
    recalls = {1: [], 3: [], 5: []}
    reciprocal_ranks: list[float] = []
    latencies: list[float] = []

    for question in questions:
        started = perf_counter()
        error: str | None = None
        try:
            hits = list(retrieve_fn(question.question))
        except Exception as exc:  # noqa: BLE001 - recorded per question, then reported
            hits = []
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = (perf_counter() - started) * 1000

        rank = _rank(hits, question.source_document) if question.answerable else None
        record: dict[str, object] = {
            "id": question.id,
            "language": question.language,
            "question": question.question,
            "question_in_english": question.question_in_english,
            "answerable": question.answerable,
            "expected_document": question.source_document,
            "retrieved_documents": [hit.chunk.document for hit in hits],
            "retrieved_chunks": [_hit_record(hit) for hit in hits],
            "rank": rank,
            "latency_ms": round(latency_ms, 1),
            "error": error,
            "excluded_from_retrieval_metrics": not question.answerable,
        }

        if question.answerable:
            latencies.append(latency_ms)
            for cutoff in recalls:
                recalls[cutoff].append(1.0 if rank is not None and rank <= cutoff else 0.0)
            reciprocal_ranks.append(1.0 / rank if rank else 0.0)
            record["recall_at_1"] = rank == 1
            record["recall_at_3"] = rank is not None and rank <= 3
            record["recall_at_5"] = rank is not None and rank <= 5
            record["reciprocal_rank"] = _round(1.0 / rank if rank else 0.0)

        records.append(record)

    answerable_count = sum(1 for question in questions if question.answerable)
    metrics: dict[str, object] = {
        "answerable_questions": answerable_count,
        "unanswerable_questions": len(questions) - answerable_count,
        "recall_at_1": _round(_mean(recalls[1])),
        "recall_at_3": _round(_mean(recalls[3])),
        "recall_at_5": _round(_mean(recalls[5])),
        "mrr": _round(_mean(reciprocal_ranks)),
        "mean_latency_ms": round(_mean(latencies), 1),
        "errors": sum(1 for record in records if record.get("error")),
    }

    report = _report_header(config)
    report.update(
        {
            "k": k,
            "metrics": metrics,
            "questions": records,
            "unanswerable_skipped": [
                question.id for question in questions if not question.answerable
            ],
        }
    )
    return report


def _answer_checks(question: Question, answer: Answer, hits: Sequence[RetrievedChunk]) -> dict[str, object]:
    answer_language = detect_language(answer.answer)
    language_match = answer_language == question.language

    if question.answerable:
        source_match = any(
            source.document == question.source_document for source in answer.sources
        )
    else:
        source_match = not answer.sources

    checks: dict[str, object] = {
        "answerable_match": answer.answerable == question.answerable,
        "source_match": source_match,
        "language_match": language_match,
    }

    if not question.answerable:
        checks.update(
            {
                "fact_match": None,
                "grounding_match": not answer.sources,
                "expected_number_recall": None,
                "overall_pass": bool(
                    checks["answerable_match"] and source_match and language_match
                ),
            }
        )
        return checks

    primary_expected = PARENTHETICAL_RE.sub(" ", question.expected_answer)
    expected_numbers = _numbers(primary_expected)
    answer_numbers = _numbers(answer.answer)

    if expected_numbers:
        number_recall = len(expected_numbers & answer_numbers) / len(expected_numbers)
        fact_match = number_recall == 1.0
    else:
        expected_tokens = _content_tokens(primary_expected)
        generated_tokens = _content_tokens(answer.answer)
        token_recall = (
            len(expected_tokens & generated_tokens) / len(expected_tokens)
            if expected_tokens
            else 1.0
        )
        number_recall = None
        fact_match = token_recall >= 0.5

    context_numbers: set[float] = set()
    for hit in hits:
        context_numbers |= _numbers(hit.chunk.text)
    grounded = bool(answer.sources) and (
        not answer_numbers or answer_numbers <= context_numbers
    )

    checks.update(
        {
            "fact_match": fact_match,
            "grounding_match": grounded,
            "expected_number_recall": _round(number_recall) if number_recall is not None else None,
            "overall_pass": bool(
                checks["answerable_match"]
                and source_match
                and language_match
                and fact_match
                and grounded
            ),
        }
    )
    return checks


def evaluate_answers(
    questions: Sequence[Question],
    retrieve_fn: Callable[[str], Sequence[RetrievedChunk]],
    answer_fn: Callable[[str, Sequence[RetrievedChunk]], Answer],
    *,
    k: int = DEFAULT_ANSWER_TOP_K,
    config: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run the full retrieve-then-answer pipeline and score every question."""
    records: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    answerable_matches: list[float] = []
    source_matches: list[float] = []
    language_matches: list[float] = []
    fact_matches: list[float] = []
    grounding_matches: list[float] = []
    overall: list[float] = []
    retrieval_times: list[float] = []
    answer_times: list[float] = []
    total_times: list[float] = []

    for question in questions:
        total_started = perf_counter()
        error: str | None = None
        hits: list[RetrievedChunk] = []
        answer: Answer | None = None

        retrieval_started = perf_counter()
        try:
            hits = list(retrieve_fn(question.question))
        except Exception as exc:  # noqa: BLE001 - recorded per question, then reported
            error = f"retrieval: {type(exc).__name__}: {exc}"
        retrieval_ms = (perf_counter() - retrieval_started) * 1000
        retrieval_times.append(retrieval_ms)

        answer_ms = 0.0
        if error is None:
            answer_started = perf_counter()
            try:
                answer = answer_fn(question.question, hits)
            except Exception as exc:  # noqa: BLE001 - recorded per question, then reported
                error = f"answer: {type(exc).__name__}: {exc}"
            answer_ms = (perf_counter() - answer_started) * 1000
            answer_times.append(answer_ms)

        total_ms = (perf_counter() - total_started) * 1000
        total_times.append(total_ms)

        if answer is None:
            checks: dict[str, object] = {
                "answerable_match": False,
                "source_match": False,
                "language_match": False,
                "fact_match": False if question.answerable else None,
                "grounding_match": False if question.answerable else None,
                "expected_number_recall": None,
                "overall_pass": False,
            }
        else:
            checks = _answer_checks(question, answer, hits)

        answerable_matches.append(float(bool(checks["answerable_match"])))
        source_matches.append(float(bool(checks["source_match"])))
        language_matches.append(float(bool(checks["language_match"])))
        overall.append(float(bool(checks["overall_pass"])))
        if question.answerable:
            fact_matches.append(float(bool(checks["fact_match"])))
            grounding_matches.append(float(bool(checks["grounding_match"])))

        record: dict[str, object] = {
            "id": question.id,
            "language": question.language,
            "question": question.question,
            "question_in_english": question.question_in_english,
            "answerable_expected": question.answerable,
            "expected_answer": question.expected_answer,
            "expected_document": question.source_document,
            "retrieved_documents": [hit.chunk.document for hit in hits],
            "retrieved_chunks": [_hit_record(hit) for hit in hits],
            "answer": (
                {
                    "answerable": answer.answerable,
                    "answer": answer.answer,
                    "sources": [
                        {"document": source.document, "passage": source.passage}
                        for source in answer.sources
                    ],
                }
                if answer is not None
                else None
            ),
            **checks,
            "retrieval_ms": round(retrieval_ms, 1),
            "answer_ms": round(answer_ms, 1),
            "total_ms": round(total_ms, 1),
            "error": error,
        }
        records.append(record)

        if not checks["overall_pass"]:
            failed = [
                key
                for key in ("answerable_match", "source_match", "language_match", "fact_match", "grounding_match")
                if checks.get(key) is False
            ]
            failures.append(
                {
                    "id": question.id,
                    "failed_checks": failed,
                    "error": error,
                }
            )

    metrics: dict[str, object] = {
        "questions": len(questions),
        "answerable_questions": sum(1 for question in questions if question.answerable),
        "unanswerable_questions": sum(1 for question in questions if not question.answerable),
        "passed": sum(1 for value in overall if value),
        "failed": sum(1 for value in overall if not value),
        "overall_pass_rate": _round(_mean(overall)),
        "answerable_accuracy": _round(_mean(answerable_matches)),
        "source_accuracy": _round(_mean(source_matches)),
        "language_accuracy": _round(_mean(language_matches)),
        "factual_accuracy": _round(_mean(fact_matches)),
        "grounding_accuracy": _round(_mean(grounding_matches)),
        "mean_retrieval_ms": round(_mean(retrieval_times), 1),
        "mean_answer_ms": round(_mean(answer_times), 1),
        "mean_total_ms": round(_mean(total_times), 1),
        "errors": sum(1 for record in records if record.get("error")),
    }

    report = _report_header(config)
    report.update(
        {
            "k": k,
            "metrics": metrics,
            "failures": failures,
            "questions": records,
        }
    )
    return report


def write_report(report: dict[str, object], path: str | Path) -> Path:
    """Write a UTF-8 JSON report, creating its parent directory if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


__all__ = [
    "DEFAULT_ANSWER_TOP_K",
    "EvaluationError",
    "QUESTIONS_PATH",
    "Question",
    "evaluate_answers",
    "evaluate_retrieval",
    "load_questions",
    "write_report",
]
