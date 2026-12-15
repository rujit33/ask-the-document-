"""Evaluate retrieval quality against questions.json in the repo root.

Usage:
    python scripts/evaluate_retrieval.py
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
from app.evaluation import (  # noqa: E402
    QUESTIONS_PATH,
    evaluate_retrieval,
    load_questions,
    write_report,
)
from app.ingestion import ingest_documents  # noqa: E402
from app.retrieval import retrieve  # noqa: E402
from app.store import DATA_DIR, VectorStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate source-document retrieval")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "retrieval_eval.json")
    parser.add_argument("--k", type=int, default=5, help="top-k (must be >= 5)")
    args = parser.parse_args()

    if args.k < 5:
        parser.error("--k must be at least 5 to compute Recall@5")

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

    report = evaluate_retrieval(
        questions,
        lambda question: retrieve(question, store, k=args.k),
        k=args.k,
        config={
            "embedding_model": embeddings.embedding_model(),
            "index_chunks": store.count(),
            "data_dir": str(args.data_dir.resolve()),
        },
    )
    output = write_report(report, args.output)

    metrics = report["metrics"]
    print()
    print("Retrieval evaluation")
    print(
        f"  answerable={metrics['answerable_questions']}  "
        f"unanswerable_skipped={metrics['unanswerable_questions']}  "
        f"errors={metrics['errors']}"
    )
    print(
        f"  Recall@1={metrics['recall_at_1']:.3f}  "
        f"Recall@3={metrics['recall_at_3']:.3f}  "
        f"Recall@5={metrics['recall_at_5']:.3f}"
    )
    print(f"  MRR={metrics['mrr']:.3f}  mean_latency={metrics['mean_latency_ms']:.1f}ms")
    for record in report["questions"]:
        if not record["answerable"]:
            print(f"  {record['id']} SKIP  unanswerable (excluded from retrieval metrics)")
        elif record.get("error"):
            print(f"  {record['id']} ERROR {record['error']}", file=sys.stderr)
        else:
            status = "HIT" if record["rank"] is not None else "MISS"
            top = record["retrieved_documents"][0] if record["retrieved_documents"] else "-"
            print(f"  {record['id']} {status}  rank={record['rank']}  top={top}")
    print(f"  report: {output.resolve()}")
    return 1 if metrics["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
