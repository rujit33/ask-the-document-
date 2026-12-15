"""Embedding unit tests + a readable pass/fail and timing summary.

The Gemini API is mocked, so this file runs without a key or network. One
opt-in live smoke test checks the real model when explicitly requested.

Run directly (prints a stats table):
    python tests/embeddings_tests.py

Run under pytest (filename needs the override because it ends in _tests.py):
    python -m pytest tests/embeddings_tests.py -o "python_files=*_tests.py" -s

Live smoke test only:
    set RUN_LIVE_EMBEDDING_TESTS=1 & set GEMINI_API_KEY=... & python tests/embeddings_tests.py
"""

from __future__ import annotations

import math
import os
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from google.genai.errors import APIError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import embeddings  # noqa: E402

# Windows consoles often can't render Hebrew; force UTF-8 for this script's output.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _api_error(status: int) -> APIError:
    return APIError(status, {"error": {"code": status, "message": f"status {status}"}})


def _rate_limit_with_retry_info(seconds: float) -> APIError:
    return APIError(
        429,
        {
            "error": {
                "code": 429,
                "message": "quota exceeded",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": f"{seconds}s",
                    }
                ],
            }
        },
    )


class FakeClient:
    """Minimal stand-in for genai.Client that records every embed_content call."""

    def __init__(self, responder=None, errors=None):
        self.calls: list[dict] = []
        self.responder = responder or (lambda contents: [[float(len(text))] for text in contents])
        self.errors = list(errors or [])
        self.models = SimpleNamespace(embed_content=self._embed_content)

    def _embed_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        if self.errors:
            error = self.errors.pop(0)
            if error is not None:
                raise error
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=values) for values in self.responder(list(contents))]
        )


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def test_embed_documents_uses_document_task_type() -> None:
    client = FakeClient()
    vectors = embeddings.embed_documents(["hello", "world"], client=client)

    assert len(vectors) == 2
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == embeddings.embedding_model() == embeddings.DEFAULT_EMBED_MODEL
    assert call["contents"] == ["hello", "world"]
    assert call["config"].task_type == embeddings.DOCUMENT_TASK
    assert call["config"].output_dimensionality == embeddings.DEFAULT_OUTPUT_DIM


def test_embed_query_uses_query_task_type() -> None:
    client = FakeClient()
    vector = embeddings.embed_query("How much does delivery cost?", client=client)

    assert vector == [float(len("How much does delivery cost?"))]
    assert len(client.calls) == 1
    assert client.calls[0]["config"].task_type == embeddings.QUERY_TASK
    assert client.calls[0]["contents"] == ["How much does delivery cost?"]


def test_batches_preserve_order_and_call_sizes() -> None:
    client = FakeClient(responder=lambda contents: [[float(text)] for text in contents])
    vectors = embeddings.embed_texts(
        ["0", "1", "2", "3", "4"],
        task_type=embeddings.DOCUMENT_TASK,
        client=client,
        batch_size=2,
    )

    assert vectors == [[0.0], [1.0], [2.0], [3.0], [4.0]]
    assert [len(call["contents"]) for call in client.calls] == [2, 2, 1]
    assert [call["contents"] for call in client.calls] == [["0", "1"], ["2", "3"], ["4"]]


def test_empty_input_makes_no_api_call() -> None:
    client = FakeClient()
    assert embeddings.embed_texts([], task_type=embeddings.DOCUMENT_TASK, client=client) == []
    assert client.calls == []


def test_rejects_empty_text_before_calling_api() -> None:
    client = FakeClient()
    with pytest.raises(ValueError):
        embeddings.embed_documents(["ok", "   "], client=client)
    assert client.calls == []


def test_rejects_invalid_batch_size() -> None:
    with pytest.raises(ValueError):
        embeddings.embed_documents(["ok"], client=FakeClient(), batch_size=0)


def test_retries_rate_limit_with_exponential_backoff() -> None:
    client = FakeClient(
        responder=lambda contents: [[1.0] for _ in contents],
        errors=[_api_error(429), _api_error(429), None],
    )
    delays: list[float] = []

    with mock.patch.object(embeddings.time, "sleep", side_effect=delays.append):
        vectors = embeddings.embed_documents(["one", "two"], client=client)

    assert vectors == [[1.0], [1.0]]
    assert len(client.calls) == 3
    assert delays == [embeddings.RETRY_BASE_SECONDS, embeddings.RETRY_BASE_SECONDS * 2]


def test_honours_server_retry_delay_when_present() -> None:
    client = FakeClient(
        responder=lambda contents: [[1.0] for _ in contents],
        errors=[_rate_limit_with_retry_info(39), None],
    )
    delays: list[float] = []

    with mock.patch.object(embeddings.time, "sleep", side_effect=delays.append):
        assert embeddings.embed_query("hello", client=client) == [1.0]

    assert len(client.calls) == 2
    assert delays == [39 + embeddings.RETRY_MARGIN_SECONDS]


def test_gives_up_after_three_rate_limited_attempts() -> None:
    client = FakeClient(errors=[_api_error(429), _api_error(429), _api_error(429)])
    delays: list[float] = []

    with mock.patch.object(embeddings.time, "sleep", side_effect=delays.append):
        with pytest.raises(embeddings.EmbeddingError, match="status=429"):
            embeddings.embed_query("hello", client=client)

    assert len(client.calls) == embeddings.MAX_ATTEMPTS
    assert len(delays) == embeddings.MAX_ATTEMPTS - 1


def test_does_not_retry_non_rate_limit_errors() -> None:
    client = FakeClient(errors=[_api_error(400)])
    delays: list[float] = []

    with mock.patch.object(embeddings.time, "sleep", side_effect=delays.append):
        with pytest.raises(embeddings.EmbeddingError, match="status=400"):
            embeddings.embed_query("hello", client=client)

    assert len(client.calls) == 1
    assert delays == []


def test_raises_when_response_count_mismatches() -> None:
    client = FakeClient(responder=lambda contents: [[1.0]] * (len(contents) - 1))

    with pytest.raises(embeddings.EmbeddingError, match="expected 2 embeddings"):
        embeddings.embed_texts(["a", "b"], task_type=embeddings.DOCUMENT_TASK, client=client)

    assert len(client.calls) == 1


def test_model_name_comes_from_environment() -> None:
    client = FakeClient()
    with mock.patch.dict(os.environ, {"GEMINI_EMBED_MODEL": "test-embed-model"}):
        embeddings.embed_documents(["hello"], client=client)
        assert embeddings.embedding_model() == "test-embed-model"

    assert client.calls[0]["model"] == "test-embed-model"


def test_blank_env_model_falls_back_to_default() -> None:
    with mock.patch.dict(os.environ, {"GEMINI_EMBED_MODEL": "   "}):
        assert embeddings.embedding_model() == embeddings.DEFAULT_EMBED_MODEL


def test_output_dimension_can_be_overridden() -> None:
    client = FakeClient()
    embeddings.embed_documents(["hello"], client=client, output_dim=768)
    assert client.calls[0]["config"].output_dimensionality == 768


def test_live_gemini_embedding_smoke() -> None:
    if os.environ.get("RUN_LIVE_EMBEDDING_TESTS") != "1":
        raise unittest.SkipTest("set RUN_LIVE_EMBEDDING_TESTS=1 and GEMINI_API_KEY to run")

    documents = embeddings.embed_documents(
        [
            "Standard delivery costs 25 NIS.",
            "Our repair lab replaces zippers within three days.",
            "המשלוח הסטנדרטי עולה 25 שקלים.",
        ]
    )
    query = embeddings.embed_query("How much does standard delivery cost?")

    assert all(len(vector) == embeddings.DEFAULT_OUTPUT_DIM for vector in documents)
    related = _cosine(query, documents[0])
    hebrew = _cosine(query, documents[2])
    unrelated = _cosine(query, documents[1])
    print(f"\nlive cosine: related={related:.3f} hebrew={hebrew:.3f} unrelated={unrelated:.3f}")
    assert related > unrelated, "the expected passage should be closer than an unrelated one"
    assert hebrew > unrelated, "cross-language passage should still beat an unrelated one"


def _checks() -> list[tuple[str, object]]:
    return [
        (name, value)
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    ]


def main() -> int:
    print("=== Gemini embeddings test run ===")
    print(f"model={embeddings.embedding_model()}")
    print(
        f"output_dim={embeddings.DEFAULT_OUTPUT_DIM}  "
        f"batch_size={embeddings.DEFAULT_BATCH_SIZE}  "
        f"max_attempts={embeddings.MAX_ATTEMPTS}  "
        f"retry_base={embeddings.RETRY_BASE_SECONDS}s"
    )
    print()

    rows: list[tuple[str, float, str, str]] = []
    for name, check in _checks():
        started = time.perf_counter()
        note = ""
        try:
            check()
        except unittest.SkipTest as exc:
            status = "SKIP"
            note = str(exc)
        except AssertionError as exc:
            status = "FAIL"
            note = str(exc) or "assertion failed"
        except Exception as exc:  # noqa: BLE001 - report unexpected errors per test
            status = "ERROR"
            note = f"{type(exc).__name__}: {exc}"
        else:
            status = "PASS"
        rows.append((status, (time.perf_counter() - started) * 1000, name, note))

    print(f"{'STATUS':<6} {'TIME':>10}  TEST")
    print("-" * 72)
    for status, elapsed_ms, name, note in rows:
        print(f"{status:<6} {elapsed_ms:>8.1f}ms  {name}")
        if note:
            print(f"       {note}")

    passed = sum(1 for status, *_ in rows if status == "PASS")
    skipped = sum(1 for status, *_ in rows if status == "SKIP")
    failed = len(rows) - passed - skipped
    total_ms = sum(elapsed_ms for _, elapsed_ms, *_ in rows)

    print("-" * 72)
    print(
        f"{passed} passed, {failed} failed, {skipped} skipped "
        f"in {total_ms:.1f}ms ({len(rows)} tests)"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
