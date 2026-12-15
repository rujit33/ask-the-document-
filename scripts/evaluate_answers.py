"""Evaluate the complete retrieve-then-answer pipeline against root questions.json.

Usage:
    python scripts/evaluate_answers.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv  # noqa: E402

from app import embeddings  # noqa: E402
from app.answer import answer_question, llm_model  # noqa: E402
from app.evaluation import (  # noqa: E402
    DEFAULT_ANSWER_TOP_K,
    QUESTIONS_PATH,
    evaluate_answers,
    load_questions,
    write_report,
)
from app.ingestion import ingest_documents  # noqa: E402
from app.retrieval import retrieve  # noqa: E402
from app.store import DATA_DIR, VectorStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate end-to-end RAG answers")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "answer_eval.json")
    parser.add_argument("--k", type=int, default=DEFAULT_ANSWER_TOP_K)
    args = parser.parse_args()

    if not 1 <= args.k <= 8:
        parser.error("--k must be between 1 and 8")

    load_dotenv()

    try:
        questions = load_questions(args.questions)
        store = VectorStore(persist_dir=args.data_dir)
        ingest_documents(
            store=store,
            progress=lambda message: print(message, flush=True),
        )
    except Exception as exc:  # noqa: BLE001 - CLI reports the failure
        print(f"evaluation setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    report = evaluate_answers(
        questions,
        lambda question: retrieve(question, store, k=args.k),
        lambda question, hits: answer_question(question, hits),
        k=args.k,
        config={
            "embedding_model": embeddings.embedding_model(),
            "llm_model": llm_model(),
            "index_chunks": store.count(),
            "data_dir": str(args.data_dir.resolve()),
        },
    )
    output = write_report(report, args.output)

    metrics = report["metrics"]
    print()
    print("Answer evaluation")
    print(
        f"  passed={metrics['passed']}/{metrics['questions']}  "
        f"overall={metrics['overall_pass_rate']:.3f}  errors={metrics['errors']}"
    )
    print(
        f"  answerable={metrics['answerable_accuracy']:.3f}  "
        f"source={metrics['source_accuracy']:.3f}  "
        f"language={metrics['language_accuracy']:.3f}"
    )
    print(
        f"  factual={metrics['factual_accuracy']:.3f}  "
        f"grounding={metrics['grounding_accuracy']:.3f}"
    )
    print(
        f"  mean_retrieval={metrics['mean_retrieval_ms']:.1f}ms  "
        f"mean_answer={metrics['mean_answer_ms']:.1f}ms  "
        f"mean_total={metrics['mean_total_ms']:.1f}ms"
    )
    print("  results:")
    for record in report["questions"]:
        status = "PASS" if record["overall_pass"] else "FAIL"
        answer = record["answer"]["answer"] if record["answer"] else "(no answer)"
        print(f"    {record['id']} {status}  {answer}")
    if report["failures"]:
        print("  failures:")
        for failure in report["failures"]:
            checks = ", ".join(failure["failed_checks"]) or "unknown"
            detail = f" ({failure['error']})" if failure["error"] else ""
            print(f"    {failure['id']}: {checks}{detail}")
    print(f"  report: {output.resolve()}")
    return 1 if metrics["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
