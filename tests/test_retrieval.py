"""Tests for the retrieval pipeline.

Run with:
    python -m pytest tests/test_retrieval.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import chromadb
import pytest
from chromadb.config import Settings

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import embeddings  # noqa: E402
from app.chunking import Chunk  # noqa: E402
from app.retrieval import MAX_TOP_K, retrieve  # noqa: E402
from app.store import DEFAULT_TOP_K, VectorStore  # noqa: E402


class FakeStore:
    def __init__(self, hits):
        self.hits = hits
        self.searches: list[tuple[list[float], int]] = []

    def search(self, query_vector, k):
        self.searches.append((list(query_vector), k))
        return self.hits[:k]


def _store(tmp_path: Path) -> VectorStore:
    client = chromadb.PersistentClient(
        path=str(tmp_path),
        settings=Settings(anonymized_telemetry=False),
    )
    return VectorStore(client=client)


def _chunk(
    chunk_id: str,
    *,
    document: str = "en_02_shipping_policy.md",
    language: str = "en",
    heading: str = "Standard delivery",
    text: str = "Standard delivery costs 25 NIS.",
) -> Chunk:
    return Chunk(
        id=chunk_id,
        document=document,
        language=language,
        heading=heading,
        text=text,
    )


def _shipping_and_rental(tmp_path: Path) -> VectorStore:
    store = _store(tmp_path)
    store.add_chunks(
        [
            _chunk("shipping"),
            _chunk(
                "rental",
                document="he_04_gear_rental.md",
                language="he",
                heading="השכרת ציוד",
                text="אפשר לשכור אוהל תמורת 60 שקלים ללילה.",
            ),
        ],
        [[1.0, 0.0], [0.0, 1.0]],
    )
    return store


def test_embeds_question_then_searches_with_k() -> None:
    hits = [object(), object(), object()]
    store = FakeStore(hits)
    seen: list[str] = []

    result = retrieve(
        "How much is delivery?",
        store,
        k=2,
        embed_query=lambda question: (seen.append(question), [0.1, 0.2])[1],
    )

    assert result == hits[:2]
    assert seen == ["How much is delivery?"]
    assert store.searches == [([0.1, 0.2], 2)]


def test_returns_relevant_passage_first_with_metadata(tmp_path: Path) -> None:
    store = _shipping_and_rental(tmp_path)

    hits = retrieve("delivery cost", store, k=2, embed_query=lambda _: [0.99, 0.01])

    assert [hit.chunk.id for hit in hits] == ["shipping", "rental"]
    assert hits[0].distance < hits[1].distance
    assert hits[0].chunk.document == "en_02_shipping_policy.md"
    assert hits[0].chunk.language == "en"
    assert hits[0].chunk.heading == "Standard delivery"
    assert hits[0].chunk.text == "Standard delivery costs 25 NIS."


def test_cross_language_retrieval_is_not_filtered(tmp_path: Path) -> None:
    store = _shipping_and_rental(tmp_path)

    hits = retrieve("Can I rent a tent?", store, k=2, embed_query=lambda _: [0.0, 1.0])

    assert hits[0].chunk.id == "rental"
    assert hits[0].chunk.language == "he"


def test_limits_context_to_default_top_k(tmp_path: Path) -> None:
    store = _store(tmp_path)
    chunks = [_chunk(f"c{index}") for index in range(DEFAULT_TOP_K + 4)]
    store.add_chunks(chunks, [[float(index + 1), 0.1] for index in range(len(chunks))])

    hits = retrieve("anything", store, embed_query=lambda _: [1.0, 0.0])

    assert len(hits) == DEFAULT_TOP_K


def test_caller_can_choose_fewer_passages(tmp_path: Path) -> None:
    store = _shipping_and_rental(tmp_path)

    assert len(retrieve("q", store, k=1, embed_query=lambda _: [1.0, 0.0])) == 1


def test_accepts_maximum_top_k() -> None:
    hits = list(range(MAX_TOP_K + 4))
    store = FakeStore(hits)

    assert retrieve("q", store, k=MAX_TOP_K, embed_query=lambda _: [1.0]) == hits[:MAX_TOP_K]


def test_empty_index_returns_no_passages(tmp_path: Path) -> None:
    assert retrieve("q", _store(tmp_path), embed_query=lambda _: [1.0, 0.0]) == []


def test_same_question_is_deterministic(tmp_path: Path) -> None:
    store = _shipping_and_rental(tmp_path)

    first = retrieve("delivery", store, k=2, embed_query=lambda _: [0.8, 0.2])
    second = retrieve("delivery", store, k=2, embed_query=lambda _: [0.8, 0.2])

    assert [hit.chunk.id for hit in first] == [hit.chunk.id for hit in second]


@pytest.mark.parametrize("question", ["", "   ", None])
def test_rejects_blank_question(question) -> None:
    with pytest.raises(ValueError):
        retrieve(question, FakeStore([]), embed_query=lambda _: [1.0])


@pytest.mark.parametrize("k", [0, -1, MAX_TOP_K + 1])
def test_rejects_unsensible_k(k: int) -> None:
    with pytest.raises(ValueError):
        retrieve("q", FakeStore([]), k=k, embed_query=lambda _: [1.0])


def test_embedding_failure_propagates(tmp_path: Path) -> None:
    def fail(_):
        raise embeddings.EmbeddingError("quota exhausted")

    with pytest.raises(embeddings.EmbeddingError):
        retrieve("q", _store(tmp_path), embed_query=fail)
