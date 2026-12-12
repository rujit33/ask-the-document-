"""Question -> query embedding -> top-k passages from the vector store.

Retrieval is deliberately unaware of language: both languages are searched so
an English question can surface a Hebrew passage and vice versa.

The context is capped at ``MAX_TOP_K`` (the guide suggests 6 to 8 passages);
the default is the smaller value, which is enough for this corpus and keeps
the prompt cheap.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from app import embeddings
from app.store import DEFAULT_TOP_K, RetrievedChunk, VectorStore

MAX_TOP_K = 8

EmbedQuery = Callable[[str], Sequence[float]]


def retrieve(
    question: str,
    store: VectorStore,
    *,
    k: int = DEFAULT_TOP_K,
    embed_query: EmbedQuery | None = None,
) -> list[RetrievedChunk]:
    """Embed the question and return the ``k`` closest chunks, best first."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if not 1 <= k <= MAX_TOP_K:
        raise ValueError(f"k must be between 1 and {MAX_TOP_K}")

    embed_query = embed_query or embeddings.embed_query
    query_vector = embed_query(question)
    return store.search(query_vector, k=k)


__all__ = ["MAX_TOP_K", "retrieve"]
