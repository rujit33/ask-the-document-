"""Live end-to-end pipeline test using the real Gemini API.

This makes actual embedding and generation calls (and therefore uses quota).
It is opt-in: set ``RUN_LIVE_PIPELINE_TESTS=1`` (and a key) to run it.

Run it alone:
    set RUN_LIVE_PIPELINE_TESTS=1
    python -m pytest tests/test_live_pipeline.py -v

The index is built once per test session in a temporary directory, not in the
project's ``data/`` folder.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.answer import answer_question  # noqa: E402
from app.chunking import chunk_document  # noqa: E402
from app.retrieval import retrieve  # noqa: E402
from app.store import VectorStore  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()

# A small representative slice (29 chunks) exercises English, Hebrew and
# cross-language retrieval while staying well inside the free-tier embedding
# request quota. The full corpus has 107 chunks, which can exceed 100 embedding
# requests per minute on the free tier.
LIVE_DOCUMENTS = (
    "en_02_shipping_policy.md",
    "en_04_warranty.md",
    "he_04_gear_rental.md",
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("RUN_LIVE_PIPELINE_TESTS") != "1",
        reason="set RUN_LIVE_PIPELINE_TESTS=1 to make live Gemini calls",
    ),
    pytest.mark.skipif(
        not os.environ.get("GEMINI_API_KEY", "").strip(),
        reason="GEMINI_API_KEY is not set",
    ),
]

HEBREW_RE = re.compile(r"[\u0590-\u05FF]")


@pytest.fixture(scope="module")
def indexed_store(tmp_path_factory) -> VectorStore:
    chunks = []
    for name in LIVE_DOCUMENTS:
        path = ROOT / "documents" / name
        chunks.extend(chunk_document(path.read_text(encoding="utf-8"), name))

    store = VectorStore(persist_dir=tmp_path_factory.mktemp("live-pipeline-index"))
    assert store.load_or_build(chunks) is True
    assert store.count() == len(chunks)
    return store


def test_live_english_shipping_question(indexed_store: VectorStore) -> None:
    question = "How much does standard delivery cost?"

    hits = retrieve(question, indexed_store, k=6)
    assert any(hit.chunk.document == "en_02_shipping_policy.md" for hit in hits)

    answer = answer_question(question, hits)
    assert answer.answerable is True
    assert "25" in answer.answer
    assert any(source.document == "en_02_shipping_policy.md" for source in answer.sources)
    assert all(source.passage.strip() for source in answer.sources)


def test_live_hebrew_rental_question(indexed_store: VectorStore) -> None:
    question = "כמה עולה לשכור אוהל?"

    hits = retrieve(question, indexed_store, k=6)
    assert any(hit.chunk.document == "he_04_gear_rental.md" for hit in hits)

    answer = answer_question(question, hits)
    assert answer.answerable is True
    assert "60" in answer.answer
    assert any(source.document == "he_04_gear_rental.md" for source in answer.sources)


def test_live_english_question_answered_from_hebrew_document(indexed_store: VectorStore) -> None:
    question = "How much does it cost to rent a tent?"

    hits = retrieve(question, indexed_store, k=6)
    assert any(hit.chunk.document == "he_04_gear_rental.md" for hit in hits)

    answer = answer_question(question, hits)
    assert answer.answerable is True
    assert "60" in answer.answer
    assert any(source.document == "he_04_gear_rental.md" for source in answer.sources)
    assert not HEBREW_RE.search(answer.answer), "English question must get an English answer"


def test_live_unanswerable_question(indexed_store: VectorStore) -> None:
    question = "What is the warranty on your laptops?"

    hits = retrieve(question, indexed_store, k=6)
    answer = answer_question(question, hits)

    assert answer.answerable is False
    assert answer.sources == []
    assert answer.answer.strip()
