"""Minimal FastAPI app exposing POST /ask over the persistent RAG pipeline."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from app.answer import Answer, AnswerError, answer_question
from app.embeddings import EmbeddingError
from app.ingestion import ingest_documents
from app.retrieval import retrieve
from app.schemas import AskRequest, AskResponse, SourceOut
from app.store import DEFAULT_TOP_K, RetrievedChunk, VectorStore

RetrieveFn = Callable[..., Sequence[RetrievedChunk]]
AnswerFn = Callable[[str, Sequence[RetrievedChunk]], Answer]


def create_app(
    *,
    store: Any | None = None,
    retrieve_fn: RetrieveFn = retrieve,
    answer_fn: AnswerFn = answer_question,
) -> FastAPI:
    """Build the app; tests inject a fake store and deterministic functions."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if store is None:
            load_dotenv()
            app.state.store = VectorStore()
            ingest_documents(store=app.state.store)
        else:
            app.state.store = store
        yield

    app = FastAPI(title="Matat RAG", lifespan=lifespan)

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        try:
            hits = retrieve_fn(request.question, app.state.store, k=DEFAULT_TOP_K)
            answer = answer_fn(request.question, hits)
        except (EmbeddingError, AnswerError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return AskResponse(
            answer=answer.answer,
            answerable=answer.answerable,
            sources=[
                SourceOut(document=source.document, passage=source.passage)
                for source in answer.sources
            ],
        )

    return app


app = create_app()

__all__ = ["app", "create_app"]
