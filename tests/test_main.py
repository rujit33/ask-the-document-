"""API tests with an injected store and mocked retrieval/answer functions."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.answer import Answer, AnswerError, Source  # noqa: E402
from app.embeddings import EmbeddingError  # noqa: E402
from app.main import create_app  # noqa: E402


def _client(*, retrieve_fn=None, answer_fn=None) -> TestClient:
    app = create_app(
        store=object(),
        retrieve_fn=retrieve_fn or (lambda question, store, **kwargs: []),
        answer_fn=answer_fn or (lambda question, hits: Answer("ok", True, [])),
    )
    return TestClient(app)


def test_ask_returns_answer_and_sources() -> None:
    def answer_fn(question, hits):
        assert question == "How much is delivery?"
        return Answer(
            answer="Delivery costs 25 NIS.",
            answerable=True,
            sources=[Source("en_02_shipping_policy.md", "Standard delivery costs 25 NIS.")],
        )

    with _client(answer_fn=answer_fn) as client:
        response = client.post("/ask", json={"question": "How much is delivery?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Delivery costs 25 NIS.",
        "answerable": True,
        "sources": [
            {
                "document": "en_02_shipping_policy.md",
                "passage": "Standard delivery costs 25 NIS.",
            }
        ],
    }


def test_ask_strips_question_before_retrieval() -> None:
    seen: list[str] = []

    def retrieve_fn(question, store, **kwargs):
        seen.append(question)
        return []

    with _client(retrieve_fn=retrieve_fn) as client:
        response = client.post("/ask", json={"question": "  hello  "})

    assert response.status_code == 200
    assert seen == ["hello"]


def test_blank_question_is_rejected() -> None:
    with _client() as client:
        response = client.post("/ask", json={"question": "   "})

    assert response.status_code == 422


def test_missing_question_is_rejected() -> None:
    with _client() as client:
        response = client.post("/ask", json={})

    assert response.status_code == 422


def test_extra_field_is_rejected() -> None:
    with _client() as client:
        response = client.post("/ask", json={"question": "hi", "k": 100})

    assert response.status_code == 422


def test_embedding_failure_returns_503() -> None:
    def retrieve_fn(question, store, **kwargs):
        raise EmbeddingError("quota exceeded")

    with _client(retrieve_fn=retrieve_fn) as client:
        response = client.post("/ask", json={"question": "hi"})

    assert response.status_code == 503
    assert response.json()["detail"] == "quota exceeded"


def test_answer_failure_returns_503() -> None:
    def answer_fn(question, hits):
        raise AnswerError("llm down")

    with _client(answer_fn=answer_fn) as client:
        response = client.post("/ask", json={"question": "hi"})

    assert response.status_code == 503
    assert response.json()["detail"] == "llm down"


def test_unexpected_retrieval_error_is_not_swallowed() -> None:
    def retrieve_fn(question, store, **kwargs):
        raise RuntimeError("boom")

    with _client(retrieve_fn=retrieve_fn) as client:
        with pytest.raises(RuntimeError, match="boom"):
            client.post("/ask", json={"question": "hi"})
