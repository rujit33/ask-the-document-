"""Load the markdown knowledge base and split it into heading-aware chunks.

The rest of the app only needs two entry points:

    chunks = load_documents()            # every .md file in the documents dir
    chunks = chunk_document(text, name)  # one document

Each ``Chunk`` keeps the metadata the query/answer pipeline needs
(document file name, language, heading trail) and exposes ``embed_text``
(title + heading + body) for the embedding step, while ``text`` stays the
readable passage returned to the shopper.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


DOCUMENTS_DIR = Path(__file__).resolve().parent.parent / "documents"

# ~350 tokens; token estimate below is chars/4, good enough for these short docs.
MAX_CHUNK_TOKENS = 350
CHARS_PER_TOKEN = 4

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
LIST_OR_TABLE_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)]|\|)")
HEBREW_RE = re.compile(r"[\u0590-\u05FF]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    id: str
    document: str
    language: str
    heading: str
    text: str

    @property
    def embed_text(self) -> str:
        """Text to embed: heading trail first so a bare '25 NIS' is retrievable."""
        return f"{self.heading}\n{self.text}" if self.heading else self.text


def detect_language(filename: str, text: str = "") -> str:
    """en_/he_ file prefix wins; otherwise fall back to Hebrew character detection."""
    name = Path(filename).name.lower()
    if name.startswith(("he_", "he-")):
        return "he"
    if name.startswith(("en_", "en-")):
        return "en"
    return "he" if HEBREW_RE.search(text) else "en"


def _est_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def _heading_path(stack: dict[int, str]) -> str:
    return " > ".join(stack[level] for level in sorted(stack))


def _split_sections(lines: list[str]) -> tuple[str | None, list[tuple[str | None, list[str]]]]:
    """Return (title, [(heading_path, body_lines), ...]) split on markdown headings."""
    stack: dict[int, str] = {}
    title: str | None = None
    sections: list[tuple[str | None, list[str]]] = []
    current_heading: str | None = None
    current_body: list[str] = []

    def flush() -> None:
        nonlocal current_body
        if any(line.strip() for line in current_body):
            sections.append((current_heading, current_body))
        current_body = []

    for line in lines:
        match = HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            for deeper in [lvl for lvl in stack if lvl >= level]:
                del stack[deeper]
            stack[level] = match.group(2).strip()
            if level == 1 and title is None:
                title = stack[level]
            current_heading = _heading_path(stack)
        else:
            current_body.append(line)
    flush()
    return title, sections


def _split_blocks(body_lines: list[str]) -> list[str]:
    """Paragraph blocks separated by blank lines (lists/tables stay contiguous)."""
    blocks: list[str] = []
    current: list[str] = []
    for line in body_lines:
        if line.strip():
            current.append(line)
        elif current:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def _split_long_block(block: str, max_tokens: int) -> list[str]:
    """Fallback for a single oversized paragraph: split on sentence boundaries."""
    pieces: list[str] = []
    current = ""
    for sentence in SENTENCE_SPLIT_RE.split(block.strip()):
        if current and _est_tokens(f"{current} {sentence}") > max_tokens:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces or [block.strip()]


def _pack_blocks(blocks: list[str], max_tokens: int) -> list[str]:
    """Greedily pack paragraphs into chunks. Lists/tables never start a chunk."""
    chunks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            chunks.append("\n\n".join(current))
            current.clear()

    for block in blocks:
        if _est_tokens(block) > max_tokens:
            flush()
            chunks.extend(_split_long_block(block, max_tokens))
            continue
        if not current:
            current.append(block)
        elif LIST_OR_TABLE_RE.match(block) or _est_tokens("\n\n".join([*current, block])) <= max_tokens:
            current.append(block)
        else:
            flush()
            current.append(block)
    flush()
    return chunks


def chunk_document(text: str, document: str, language: str | None = None, max_tokens: int = MAX_CHUNK_TOKENS) -> list[Chunk]:
    """Split one document's markdown into chunks. ``document`` is the file name."""
    title, sections = _split_sections(text.splitlines())
    doc_title = title or Path(document).stem
    if language is None:
        language = detect_language(document, text)

    chunks: list[Chunk] = []
    for heading_path, body in sections:
        heading = heading_path or doc_title
        for chunk_text in _pack_blocks(_split_blocks(body), max_tokens):
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue
            chunks.append(
                Chunk(
                    id=f"{document}#{len(chunks) + 1}",
                    document=document,
                    language=language,
                    heading=heading,
                    text=chunk_text,
                )
            )
    return chunks


def load_documents(documents_dir: str | Path = DOCUMENTS_DIR) -> list[Chunk]:
    """Load and chunk every top-level .md file, sorted for a deterministic index."""
    documents_dir = Path(documents_dir)
    chunks: list[Chunk] = []
    for path in sorted(documents_dir.glob("*.md")):
        chunks.extend(chunk_document(path.read_text(encoding="utf-8"), path.name))
    return chunks


__all__ = ["Chunk", "DOCUMENTS_DIR", "detect_language", "chunk_document", "load_documents"]
