"""Idempotent ingestion: load documents, reuse unchanged chunks, verify the index.

The CLI wrapper lives in ``scripts/ingest.py``; this module is importable so the
API startup and evaluation scripts can ensure the index without duplicating the
logic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Sequence

from app import embeddings
from app.chunking import DOCUMENTS_DIR, Chunk, load_documents
from app.store import VectorStore

Progress = Callable[[str], None]


class IngestionError(RuntimeError):
    """The corpus or the resulting index failed validation."""


@dataclass(frozen=True)
class IngestionStats:
    documents: int
    chunks: int
    reused: int
    embedded: int
    removed: int
    rebuilt: bool
    elapsed_seconds: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _unchanged(record: dict[str, str] | None, chunk: Chunk) -> bool:
    if record is None:
        return False
    return (
        record.get("text") == chunk.text
        and record.get("document") == chunk.document
        and record.get("language") == chunk.language
        and record.get("heading") == chunk.heading
    )


def _verify(store: VectorStore, expected: set[str]) -> None:
    actual = set(store.ids())
    if actual != expected or store.count() != len(expected):
        missing = len(expected - actual)
        extra = len(actual - expected)
        raise IngestionError(
            "index verification failed: "
            f"expected {len(expected)} chunks, found {store.count()} "
            f"(missing={missing}, extra={extra})"
        )


def ingest_chunks(
    chunks: Sequence[Chunk],
    *,
    store: VectorStore | None = None,
    model: str | None = None,
    rebuild: bool = False,
    progress: Progress | None = None,
) -> IngestionStats:
    """Index ``chunks``, embedding only new/changed content unless ``rebuild``."""
    started = perf_counter()
    notify = progress or (lambda _message: None)
    chunks = list(chunks)

    if not chunks:
        raise IngestionError("no chunks to index")
    expected = {chunk.id for chunk in chunks}
    if len(expected) != len(chunks):
        raise IngestionError("duplicate chunk IDs in corpus")

    documents = len({chunk.document for chunk in chunks})
    notify(f"loaded {len(chunks)} chunks from {documents} documents")

    store = store or VectorStore()
    model = model or embeddings.embedding_model()

    if rebuild or store.model_name != model:
        reason = "requested rebuild" if rebuild else f"model changed to {model}"
        notify(f"{reason}: embedding all {len(chunks)} chunks")
        vectors = embeddings.embed_documents([chunk.embed_text for chunk in chunks], model=model)
        # Build in memory first so a failed request leaves the old index intact.
        store.clear(model)
        store.add_chunks(chunks, vectors)
        _verify(store, expected)
        elapsed = perf_counter() - started
        notify(f"index verified: {len(expected)} chunks in {elapsed:.1f}s")
        return IngestionStats(
            documents=documents,
            chunks=len(chunks),
            reused=0,
            embedded=len(chunks),
            removed=0,
            rebuilt=True,
            elapsed_seconds=elapsed,
        )

    records = store.records()
    missing = [chunk for chunk in chunks if not _unchanged(records.get(chunk.id), chunk)]
    stale = sorted(set(records) - expected)
    reused = len(chunks) - len(missing)

    notify(f"reusing {reused} chunks; embedding {len(missing)} new/changed chunks")
    vectors = (
        embeddings.embed_documents([chunk.embed_text for chunk in missing], model=model)
        if missing
        else []
    )

    store.add_chunks(missing, vectors)
    store.delete_ids(stale)
    _verify(store, expected)

    elapsed = perf_counter() - started
    notify(f"index verified: {len(expected)} chunks in {elapsed:.1f}s")
    return IngestionStats(
        documents=documents,
        chunks=len(chunks),
        reused=reused,
        embedded=len(missing),
        removed=len(stale),
        rebuilt=False,
        elapsed_seconds=elapsed,
    )


def ingest_documents(
    documents_dir: str | Path = DOCUMENTS_DIR,
    *,
    store: VectorStore | None = None,
    model: str | None = None,
    rebuild: bool = False,
    progress: Progress | None = None,
) -> IngestionStats:
    """Load the markdown corpus and index it."""
    chunks = load_documents(documents_dir)
    return ingest_chunks(
        chunks,
        store=store,
        model=model,
        rebuild=rebuild,
        progress=progress,
    )


__all__ = ["IngestionError", "IngestionStats", "ingest_chunks", "ingest_documents"]
