"""Tests for the ChromaDB-backed vector store.

Run with:
    python -m pytest tests/test_store.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import chromadb
import pytest
from chromadb.config import Settings

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import store as store_module  # noqa: E402
from app.chunking import Chunk  # noqa: E402
from app.store import VectorStore  # noqa: E402


def _store(tmp_path: Path) -> VectorStore:
    client = chromadb.PersistentClient(
        path=str(tmp_path),
        settings=Settings(anonymized_telemetry=False),
    )
    return VectorStore(client=client)


def _chunk(
    chunk_id: str,
    *,
    document: str = "en_01_test.md",
    language: str = "en",
    heading: str = "Test Heading",
    text: str = "chunk body",
) -> Chunk:
    return Chunk(
        id=chunk_id,
        document=document,
        language=language,
        heading=heading,
        text=text,
    )


def _two_chunks() -> list[Chunk]:
    return [
        _chunk("a", text="standard delivery costs 25 NIS"),
        _chunk("b", document="he_01_test.md", language="he", heading="משלוח", text="המשלוח עולה 25 שקלים"),
    ]


def test_add_chunks_and_count(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.count() == 0

    store.add_chunks(_two_chunks(), [[1.0, 0.0], [0.0, 1.0]])

    assert store.count() == 2


def test_ids_and_delete_ids(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.add_chunks(_two_chunks(), [[1.0, 0.0], [0.0, 1.0]])

    assert sorted(store.ids()) == ["a", "b"]

    store.delete_ids(["a"])
    assert store.ids() == ["b"]
    assert store.count() == 1


def test_chunk_id_is_in_metadata(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.add_chunks([_chunk("a")], [[1.0, 0.0]])

    raw = store._collection.get(ids=["a"], include=["metadatas"])
    assert raw["metadatas"][0]["chunk_id"] == "a"


def test_search_returns_closest_first_with_metadata(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.add_chunks(_two_chunks(), [[1.0, 0.0], [0.0, 1.0]])

    hits = store.search([1.0, 0.0], k=2)

    assert [hit.chunk.id for hit in hits] == ["a", "b"]
    assert hits[0].distance < hits[1].distance
    assert hits[0].chunk.document == "en_01_test.md"
    assert hits[0].chunk.language == "en"
    assert hits[0].chunk.heading == "Test Heading"
    assert hits[0].chunk.text == "standard delivery costs 25 NIS"
    assert hits[1].chunk.language == "he"


def test_search_returns_at_most_available(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.add_chunks(_two_chunks(), [[1.0, 0.0], [0.0, 1.0]])

    assert len(store.search([1.0, 0.0], k=10)) == 2


def test_search_on_empty_store_returns_empty(tmp_path: Path) -> None:
    assert _store(tmp_path).search([1.0, 0.0]) == []


def test_search_rejects_invalid_arguments(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        store.search([1.0, 0.0], k=0)
    with pytest.raises(ValueError):
        store.search([], k=1)


def test_add_chunks_rejects_mismatched_lengths(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        store.add_chunks(_two_chunks(), [[1.0, 0.0]])


def test_add_chunks_rejects_empty_vectors(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        store.add_chunks([_chunk("a")], [[]])


def test_upsert_replaces_an_existing_chunk(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.add_chunks([_chunk("a", text="old")], [[1.0, 0.0]])
    store.add_chunks([_chunk("a", text="new")], [[0.0, 1.0]])

    assert store.count() == 1
    hits = store.search([0.0, 1.0], k=1)
    assert hits[0].chunk.text == "new"
    assert hits[0].distance == pytest.approx(0.0, abs=1e-6)


def test_index_persists_across_instances(tmp_path: Path) -> None:
    first = _store(tmp_path)
    first.add_chunks(_two_chunks(), [[1.0, 0.0], [0.0, 1.0]])

    second = _store(tmp_path)

    assert second.count() == 2
    assert second.search([1.0, 0.0], k=1)[0].chunk.id == "a"


def test_clear_removes_every_chunk(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.add_chunks(_two_chunks(), [[1.0, 0.0], [0.0, 1.0]])

    store.clear()

    assert store.count() == 0
    assert store.search([1.0, 0.0]) == []


def test_load_or_build_embeds_embed_text_once(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[list[str], dict]] = []

    def fake_embed_documents(texts, **kwargs):
        calls.append((list(texts), kwargs))
        return [[float(index + 1), 0.0] for index, _ in enumerate(texts)]

    monkeypatch.setattr(store_module.embeddings, "embed_documents", fake_embed_documents)

    chunks = [_chunk("a", heading="Shipping", text="costs 25 NIS")]
    store = _store(tmp_path)

    assert store.load_or_build(chunks, model="test-model") is True
    assert calls[0][0] == ["Shipping\ncosts 25 NIS"]
    assert calls[0][1]["model"] == "test-model"
    assert store.model_name == "test-model"
    assert store.count() == 1

    reloaded = _store(tmp_path)
    assert reloaded.load_or_build(chunks, model="test-model") is False
    assert len(calls) == 1


def test_load_or_build_rebuilds_when_model_changes(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict] = []

    def fake_embed_documents(texts, **kwargs):
        calls.append(kwargs)
        return [[float(len(text)), 0.0] for text in texts]

    monkeypatch.setattr(store_module.embeddings, "embed_documents", fake_embed_documents)

    store = _store(tmp_path)
    chunks = [_chunk("a", text="hello")]

    store.load_or_build(chunks, model="old-model")
    assert store.model_name == "old-model"

    assert store.load_or_build(chunks, model="new-model") is True
    assert store.model_name == "new-model"
    assert len(calls) == 2
    assert calls[-1]["model"] == "new-model"


def test_rebuild_replaces_the_index(tmp_path: Path, monkeypatch) -> None:
    def fake_embed_documents(texts, **kwargs):
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(store_module.embeddings, "embed_documents", fake_embed_documents)

    store = _store(tmp_path)
    store.add_chunks(_two_chunks(), [[1.0, 0.0], [0.0, 1.0]])
    assert store.count() == 2

    assert store.rebuild([_chunk("c", text="only one")], model="m") == 1
    assert store.count() == 1
    assert store.search([1.0, 0.0], k=1)[0].chunk.id == "c"
