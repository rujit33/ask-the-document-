"""Chunking sanity checks + a readable dump of what the chunker produced.

Run as tests:
    python -m pytest tests/chunking_test.py -s

Or directly, to just print every chunk and a pass/fail summary:
    python tests/chunking_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.chunking import Chunk, load_documents  # noqa: E402

# Windows consoles often can't render Hebrew; force UTF-8 for this script's output.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _by_document(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    grouped: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.document, []).append(chunk)
    return grouped


def _find(chunks: list[Chunk], document: str, needle: str) -> Chunk | None:
    for chunk in chunks:
        if chunk.document == document and needle in chunk.text:
            return chunk
    return None


def test_loads_all_twelve_documents() -> None:
    chunks = load_documents()
    documents = {chunk.document for chunk in chunks}
    assert len(documents) == 12, f"expected 12 documents, got {len(documents)}: {sorted(documents)}"
    assert len(chunks) >= 12, f"expected at least one chunk per document, got {len(chunks)}"


def test_language_tags_follow_file_prefixes() -> None:
    chunks = load_documents()
    for chunk in chunks:
        expected = "he" if chunk.document.startswith("he_") else "en"
        assert chunk.language == expected, f"{chunk.id}: language={chunk.language}, expected {expected}"
    assert {chunk.language for chunk in chunks} == {"en", "he"}


def test_chunks_are_non_empty_and_ids_unique() -> None:
    chunks = load_documents()
    ids = [chunk.id for chunk in chunks]
    assert len(ids) == len(set(ids)), "chunk ids must be unique"
    for chunk in chunks:
        assert chunk.text.strip(), f"{chunk.id} is empty"
        assert chunk.heading.strip(), f"{chunk.id} has no heading context"


def test_heading_is_attached_to_the_body() -> None:
    chunks = load_documents()
    chunk = _find(chunks, "en_02_shipping_policy.md", "25 NIS")
    assert chunk is not None, "shipping standard-delivery price chunk was not found"
    assert "Standard delivery" in chunk.heading, f"heading lost context: {chunk.heading!r}"


def test_table_rows_stay_with_their_header() -> None:
    chunks = load_documents()
    chunk = _find(chunks, "he_04_gear_rental.md", "60")
    assert chunk is not None, "gear rental price table chunk was not found"
    assert "|" in chunk.text, "price table chunk lost its table formatting/header"


def test_embed_text_includes_heading() -> None:
    chunks = load_documents()
    for chunk in chunks:
        assert chunk.embed_text.startswith(chunk.heading)
        assert chunk.text in chunk.embed_text


def main() -> int:
    checks = [
        test_loads_all_twelve_documents,
        test_language_tags_follow_file_prefixes,
        test_chunks_are_non_empty_and_ids_unique,
        test_heading_is_attached_to_the_body,
        test_table_rows_stay_with_their_header,
        test_embed_text_includes_heading,
    ]

    failures = 0
    for check in checks:
        try:
            check()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {check.__name__}: {exc}")
        else:
            print(f"PASS {check.__name__}")

    chunks = load_documents()
    grouped = _by_document(chunks)
    print(f"\n=== {len(chunks)} chunks from {len(grouped)} documents ===")
    for document, doc_chunks in grouped.items():
        print(f"\n## {document}  ({len(doc_chunks)} chunks)")
        for chunk in doc_chunks:
            print(f"  [{chunk.id}] ({chunk.language}) {chunk.heading}")
            for line in chunk.text.splitlines():
                print(f"      {line}")

    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{failures} CHECK(S) FAILED'}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
