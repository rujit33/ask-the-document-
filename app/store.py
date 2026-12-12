"""Persistent ChromaDB vector store for the chunk index.

The store owns three things the rest of the app should not have to know about:

* where the index lives on disk (``./data`` by default),
* the embedding model name it was built with, so a model change rebuilds it,
* the mapping between Chroma results and ``Chunk`` objects.

Embeddings are always passed in by us (``embedding_function=None``), so Chroma
never downloads or runs its own model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chromadb

from app import embeddings
from app.chunking import Chunk

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
COLLECTION_NAME = "chunks"
MODEL_METADATA_KEY = "embedding_model"
DEFAULT_TOP_K = 6

# ponytail: cosine space is fixed here; revisit only if another distance is needed.
_COLLECTION_CONFIGURATION = {"hnsw": {"space": "cosine"}}


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk plus its cosine distance (smaller is closer)."""

    chunk: Chunk
    distance: float


class VectorStore:
    """Thin Chroma wrapper: add chunks, search, and rebuild when needed."""

    def __init__(
        self,
        persist_dir: str | Path = DATA_DIR,
        collection_name: str = COLLECTION_NAME,
        client: chromadb.ClientAPI | None = None,
    ) -> None:
        self._client = client or chromadb.PersistentClient(path=str(persist_dir))
        self._collection_name = collection_name
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            configuration=_COLLECTION_CONFIGURATION,
            metadata={MODEL_METADATA_KEY: embeddings.embedding_model()},
        )

    @property
    def model_name(self) -> str | None:
        """Embedding model this index was built with, if any."""
        metadata = self._collection.metadata or {}
        value = metadata.get(MODEL_METADATA_KEY)
        return str(value) if value is not None else None

    def count(self) -> int:
        return self._collection.count()

    def ids(self) -> list[str]:
        """Return every chunk ID currently indexed."""
        return list(self._collection.get(include=[])["ids"])

    def records(self) -> dict[str, dict[str, str]]:
        """Return stored text and metadata keyed by chunk ID.

        Used by ingestion to reuse unchanged chunks and re-embed edited ones.
        """
        result = self._collection.get(include=["documents", "metadatas"])
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        records: dict[str, dict[str, str]] = {}
        for index, chunk_id in enumerate(result["ids"]):
            metadata = metadatas[index] or {} if index < len(metadatas) else {}
            document = documents[index] or "" if index < len(documents) else ""
            records[chunk_id] = {
                "text": document,
                **{key: str(value) for key, value in metadata.items()},
            }
        return records

    def delete_ids(self, ids: Sequence[str]) -> None:
        """Delete specific chunks by ID."""
        if ids:
            self._collection.delete(ids=list(ids))

    def add_chunks(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        """Insert (or replace) chunks with their precomputed embeddings."""
        if len(chunks) != len(vectors):
            raise ValueError(f"got {len(chunks)} chunks but {len(vectors)} vectors")
        if not chunks:
            return
        for chunk, vector in zip(chunks, vectors):
            if not vector:
                raise ValueError(f"chunk {chunk.id} has an empty embedding")

        self._collection.upsert(
            ids=[chunk.id for chunk in chunks],
            embeddings=[list(vector) for vector in vectors],
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {
                    "chunk_id": chunk.id,
                    "document": chunk.document,
                    "language": chunk.language,
                    "heading": chunk.heading,
                }
                for chunk in chunks
            ],
        )

    def search(self, query_vector: Sequence[float], k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        """Return the ``k`` nearest chunks, closest first (no language filter)."""
        if k <= 0:
            raise ValueError("k must be positive")
        if not query_vector:
            raise ValueError("query_vector must not be empty")

        total = self._collection.count()
        if total == 0:
            return []

        result = self._collection.query(
            query_embeddings=[list(query_vector)],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )

        ids = result["ids"][0]
        documents = result["documents"][0] or []
        metadatas = result["metadatas"][0] or []
        distances = result["distances"][0] or []

        hits: list[RetrievedChunk] = []
        for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
            metadata = metadata or {}
            hits.append(
                RetrievedChunk(
                    chunk=Chunk(
                        id=str(metadata.get("chunk_id", chunk_id)),
                        document=str(metadata.get("document", "")),
                        language=str(metadata.get("language", "")),
                        heading=str(metadata.get("heading", "")),
                        text=document or "",
                    ),
                    distance=float(distance),
                )
            )
        return hits

    def clear(self, model: str | None = None) -> None:
        """Delete every chunk and reset the stored model name."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            embedding_function=None,
            configuration=_COLLECTION_CONFIGURATION,
            metadata={MODEL_METADATA_KEY: model or embeddings.embedding_model()},
        )

    def rebuild(self, chunks: Sequence[Chunk], model: str | None = None) -> int:
        """Drop the index, embed every chunk with ``embed_text``, and store it."""
        model = model or embeddings.embedding_model()
        self.clear(model)
        if not chunks:
            return 0

        vectors = embeddings.embed_documents([chunk.embed_text for chunk in chunks], model=model)
        self.add_chunks(chunks, vectors)
        return len(chunks)

    def load_or_build(self, chunks: Sequence[Chunk], model: str | None = None) -> bool:
        """Reuse the saved index when it matches ``model``; otherwise rebuild it.

        Returns ``True`` when the index was rebuilt.
        """
        model = model or embeddings.embedding_model()
        if self.count() > 0 and self.model_name == model:
            return False
        self.rebuild(chunks, model=model)
        return True


__all__ = [
    "COLLECTION_NAME",
    "DATA_DIR",
    "DEFAULT_TOP_K",
    "RetrievedChunk",
    "VectorStore",
]
