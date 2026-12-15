"""Embed text with Gemini, in batches, with retry on rate limits.

The indexing pipeline embeds chunks with the *document* task type; the query
pipeline embeds the question with the *query* task type. Same model for both.
Batches are used because a corpus is embedded at startup and the free tier is
metered per request.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterable, Sequence

from google import genai
from google.genai import types

DEFAULT_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_OUTPUT_DIM = 3072
DEFAULT_BATCH_SIZE = 100

DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"

MAX_ATTEMPTS = 3
RETRY_BASE_SECONDS = 1.0
RETRY_MARGIN_SECONDS = 0.5
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_RETRY_IN_MESSAGE_RE = re.compile(r"retry in ([\d.]+)s", re.IGNORECASE)


class EmbeddingError(RuntimeError):
    """A Gemini embedding request failed, after retrying where it made sense."""


def _load_env() -> None:
    from dotenv import load_dotenv

    load_dotenv()


def embedding_model() -> str:
    """Model name from the environment, so indexing and querying stay in sync."""
    _load_env()
    return os.environ.get("GEMINI_EMBED_MODEL", "").strip() or DEFAULT_EMBED_MODEL


def _default_client() -> genai.Client:
    _load_env()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EmbeddingError("GEMINI_API_KEY is not set")
    return genai.Client(api_key=api_key)


def _status_code(exc: Exception) -> int | None:
    for attribute in ("code", "status_code"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value
    return None


def server_retry_delay(exc: Exception) -> float | None:
    """Read Google's RetryInfo delay ("39s") so free-tier limits can recover."""
    payload = getattr(exc, "response_json", None) or getattr(exc, "details", None)
    if isinstance(payload, dict):
        error = payload.get("error", payload)
        details = error.get("details", []) if isinstance(error, dict) else []
        for detail in details or []:
            if not isinstance(detail, dict):
                continue
            if not str(detail.get("@type", "")).endswith("RetryInfo"):
                continue
            raw = detail.get("retryDelay")
            if isinstance(raw, str):
                match = re.fullmatch(r"([\d.]+)s", raw.strip())
                if match:
                    return float(match.group(1))

    match = _RETRY_IN_MESSAGE_RE.search(str(exc))
    return float(match.group(1)) if match else None


_server_retry_delay = server_retry_delay


def _parse_vectors(response: types.EmbedContentResponse, expected: int) -> list[list[float]]:
    embeddings = getattr(response, "embeddings", None) or []
    vectors = [list(getattr(embedding, "values", None) or []) for embedding in embeddings]
    if len(vectors) != expected:
        raise EmbeddingError(f"expected {expected} embeddings from Gemini, got {len(vectors)}")
    for index, vector in enumerate(vectors):
        if not vector:
            raise EmbeddingError(f"Gemini returned an empty embedding at position {index}")
    return vectors


def _embed_batch(
    client: genai.Client,
    model: str,
    texts: Sequence[str],
    task_type: str,
    output_dim: int,
) -> list[list[float]]:
    config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=output_dim)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = client.models.embed_content(
                model=model,
                contents=list(texts),
                config=config,
            )
        except Exception as exc:  # noqa: BLE001 - classify by status, then re-raise
            status = _status_code(exc)
            if status in RETRYABLE_STATUS and attempt < MAX_ATTEMPTS:
                delay = server_retry_delay(exc)
                if delay is None:
                    delay = RETRY_BASE_SECONDS * 2 ** (attempt - 1)
                else:
                    delay += RETRY_MARGIN_SECONDS
                time.sleep(delay)
                continue
            raise EmbeddingError(
                f"embedding request failed (status={status}, attempt {attempt}/{MAX_ATTEMPTS})"
            ) from exc

        return _parse_vectors(response, len(texts))

    raise EmbeddingError("embedding request failed: retry loop exhausted")


def embed_texts(
    texts: Iterable[str],
    *,
    task_type: str,
    client: genai.Client | None = None,
    model: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    output_dim: int = DEFAULT_OUTPUT_DIM,
) -> list[list[float]]:
    """Embed texts in order, one vector per text, calling Gemini in batches."""
    texts = list(texts)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if output_dim <= 0:
        raise ValueError("output_dim must be positive")
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("embed_texts expects non-empty strings")
    if not texts:
        return []

    client = client or _default_client()
    model = model or embedding_model()

    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(
            _embed_batch(client, model, texts[start : start + batch_size], task_type, output_dim)
        )
    return vectors


def embed_documents(texts: Iterable[str], **kwargs) -> list[list[float]]:
    """Embed chunks for the index."""
    return embed_texts(texts, task_type=DOCUMENT_TASK, **kwargs)


def embed_query(text: str, **kwargs) -> list[float]:
    """Embed one shopper question."""
    return embed_texts([text], task_type=QUERY_TASK, **kwargs)[0]


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_OUTPUT_DIM",
    "DOCUMENT_TASK",
    "QUERY_TASK",
    "RETRY_MARGIN_SECONDS",
    "EmbeddingError",
    "embed_documents",
    "embed_query",
    "embed_texts",
    "embedding_model",
    "server_retry_delay",
]
