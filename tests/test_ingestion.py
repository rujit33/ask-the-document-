"""Tests for idempotent ingestion (mocked embeddings, real temp Chroma)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import embeddings, ingestion  # noqa: E402
from app.chunking import Chunk  # noqa: E402
from app.store import VectorStore  # noqa: E402


def _chunk(chunk_id: str, *, text: str = "body", heading: str = "Heading") -> Chunk:
    return Chunk(
        id=chunk_id,
        document="en_01_test.md",
        language="en",
        heading=heading,
        text=text,
    )


def _fake_embedder(monkeypatch, calls: list[tuple[list[str], dict]]) -> None:
    def fake_embed_documents(texts, **kwargs):
        calls.append((list(texts), kwargs))
        return [[float(index + 1), 0.0] for index, _ in enumerate(texts)]

    monkeypatch.setattr(ingestion.embeddings, "embed_documents", fake_embed_documents)


def test_first_run_embeds_everything_and_verifies(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[list[str], dict]] = []
    _fake_embedder(monkeypatch, calls)
    store = VectorStore(persist_dir=tmp_path / "index")
    chunks = [_chunk("a"), _chunk("b", text="other")]

    stats = ingestion.ingest_chunks(chunks, store=store)

    assert stats.chunks == 2
    assert stats.reused == 0
    assert stats.embedded == 2
    assert stats.removed == 0
    assert stats.rebuilt is False
    assert store.count() == 2
    assert calls[0][0] == ["Heading\nbody", "Heading\nother"]


def test_rerun_reuses_unchanged_chunks_without_embedding(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[list[str], dict]] = []
    _fake_embedder(monkeypatch, calls)
    store = VectorStore(persist_dir=tmp_path / "index")
    chunks = [_chunk("a"), _chunk("b", text="other")]

    ingestion.ingest_chunks(chunks, store=store)
    calls.clear()
    stats = ingestion.ingest_chunks(chunks, store=store)

    assert stats.reused == 2
    assert stats.embedded == 0
    assert calls == []
    assert store.count() == 2


def test_changed_chunk_is_reembedded(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[list[str], dict]] = []
    _fake_embedder(monkeypatch, calls)
    store = VectorStore(persist_dir=tmp_path / "index")
    ingestion.ingest_chunks([_chunk("a", text="old")], store=store)

    calls.clear()
    stats = ingestion.ingest_chunks([_chunk("a", text="new")], store=store)

    assert stats.reused == 0
    assert stats.embedded == 1
    assert calls[0][0] == ["Heading\nnew"]
    hits = store.search([1.0, 0.0], k=1)
    assert hits[0].chunk.text == "new"


def test_stale_chunk_is_removed(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[list[str], dict]] = []
    _fake_embedder(monkeypatch, calls)
    store = VectorStore(persist_dir=tmp_path / "index")
    store.add_chunks([_chunk("stale")], [[1.0, 0.0]])

    stats = ingestion.ingest_chunks([_chunk("a")], store=store)

    assert stats.removed == 1
    assert store.ids() == ["a"]


def test_model_change_rebuilds_everything(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[list[str], dict]] = []
    _fake_embedder(monkeypatch, calls)
    store = VectorStore(persist_dir=tmp_path / "index")
    chunks = [_chunk("a"), _chunk("b")]

    stats = ingestion.ingest_chunks(chunks, store=store, model="new-model")

    assert stats.rebuilt is True
    assert stats.embedded == 2
    assert store.model_name == "new-model"
    assert calls[0][1]["model"] == "new-model"


def test_verification_fails_loudly_if_store_does_not_contain_corpus(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[tuple[list[str], dict]] = []
    _fake_embedder(monkeypatch, calls)
    store = VectorStore(persist_dir=tmp_path / "index")
    monkeypatch.setattr(store, "add_chunks", lambda *args, **kwargs: None)

    with pytest.raises(ingestion.IngestionError, match="verification failed"):
        ingestion.ingest_chunks([_chunk("a")], store=store)


def test_empty_and_duplicate_corpora_are_rejected(tmp_path: Path) -> None:
    store = VectorStore(persist_dir=tmp_path / "index")
    with pytest.raises(ingestion.IngestionError, match="no chunks"):
        ingestion.ingest_chunks([], store=store)
    with pytest.raises(ingestion.IngestionError, match="duplicate"):
        ingestion.ingest_chunks([_chunk("a"), _chunk("a")], store=store)


def test_ingest_documents_loads_and_indexes_a_directory(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[list[str], dict]] = []
    _fake_embedder(monkeypatch, calls)
    documents = tmp_path / "docs"
    documents.mkdir()
    (documents / "en_01.md").write_text("# Shipping\n\nDelivery costs 25 NIS.", encoding="utf-8")
    (documents / "he_01.md").write_text("# משלוח\n\nהמשלוח עולה 25 שקלים.", encoding="utf-8")
    store = VectorStore(persist_dir=tmp_path / "index")

    stats = ingestion.ingest_documents(documents, store=store)

    assert stats.documents == 2
    assert stats.chunks == 2
    assert store.count() == 2
    assert {hit.chunk.language for hit in store.search([1.0, 0.0], k=2)} == {"en", "he"}
