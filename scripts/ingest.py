"""Build or update the persistent chunk index.

Usage:
    python scripts/ingest.py
    python scripts/ingest.py --rebuild
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from app.chunking import DOCUMENTS_DIR  # noqa: E402
from app.ingestion import ingest_documents  # noqa: E402
from app.store import DATA_DIR, VectorStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Index the markdown documents in ChromaDB")
    parser.add_argument("--documents-dir", type=Path, default=DOCUMENTS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--rebuild", action="store_true", help="discard and re-embed everything")
    args = parser.parse_args()
    load_dotenv()

    try:
        store = VectorStore(persist_dir=args.data_dir)
        stats = ingest_documents(
            args.documents_dir,
            store=store,
            rebuild=args.rebuild,
            progress=lambda message: print(message, flush=True),
        )
    except Exception as exc:  # noqa: BLE001 - CLI reports the failure
        print(f"ingestion failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print()
    print(f"Indexed {stats.chunks} chunks from {stats.documents} documents.")
    print(
        f"  reused={stats.reused}  embedded={stats.embedded}  "
        f"removed={stats.removed}  rebuilt={stats.rebuilt}"
    )
    print(f"  elapsed={stats.elapsed_seconds:.1f}s")
    print(f"  index: {args.data_dir.resolve()} ({store.count()} chunks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
