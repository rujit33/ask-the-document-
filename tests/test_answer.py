"""Tests for grounded answer generation.

The Gemini client is faked, so no key or network is needed.

Run with:
    python -m pytest tests/test_answer.py -v
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from google.genai.errors import APIError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import answer as answer_module  # noqa: E402
from app.answer import (  # noqa: E402
    MAX_SOURCES,
    NOT_IN_DOCUMENTS,
    Answer,
    AnswerError,
    Source,
    _LLMAnswer,
    answer_question,
    detect_language,
    llm_model,
)
from app.chunking import Chunk  # noqa: E402
from app.store import RetrievedChunk  # noqa: E402


class FakeClient:
    def __init__(self, responses=None, errors=None):
        self.calls: list[dict] = []
        self.responses = list(responses or [])
        self.errors = list(errors or [])
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.errors:
            error = self.errors.pop(0)
            if error is not None:
                raise error
        if self.responses:
            return self.responses.pop(0)
        return SimpleNamespace(parsed=None, text="")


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


def _passages(count: int = 3) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                id=f"c{index}",
                document=f"en_0{index}_test.md",
                language="en",
                heading=f"Heading {index}",
                text=f"passage {index}",
            ),
            distance=0.01 * index,
        )
        for index in range(1, count + 1)
    ]


def _payload(**overrides) -> dict:
    payload = {
        "answerable": True,
        "answer": "The answer.",
        "supporting_passages": [1],
    }
    payload.update(overrides)
    return payload


def test_answerable_true_returns_answer_and_exact_sources_in_rank_order() -> None:
    passages = _passages(3)
    client = FakeClient(
        responses=[
            SimpleNamespace(
                parsed=_payload(
                    answer="Standard delivery costs 25 NIS.",
                    supporting_passages=[3, 1],
                )
            )
        ]
    )

    result = answer_question(
        "How much does standard delivery cost?",
        passages,
        client=client,
    )

    assert result == Answer(
        answer="Standard delivery costs 25 NIS.",
        answerable=True,
        sources=[
            Source(document="en_01_test.md", passage="passage 1"),
            Source(document="en_03_test.md", passage="passage 3"),
        ],
    )
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == llm_model()
    assert call["config"].temperature == 0
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].response_schema is _LLMAnswer
    assert "ONLY the numbered passages" in call["contents"]
    assert "[1] (en_01_test.md | Heading 1)\npassage 1" in call["contents"]
    assert "Answer language: English" in call["contents"]
    assert "Question: How much does standard delivery cost?" in call["contents"]


def test_hebrew_question_uses_hebrew_prompt_and_fallback() -> None:
    client = FakeClient(
        responses=[SimpleNamespace(parsed=_payload(answerable=False, answer="ignored"))]
    )

    result = answer_question("כמה עולה משלוח?", _passages(2), client=client)

    assert result == Answer(
        answer=NOT_IN_DOCUMENTS["he"],
        answerable=False,
        sources=[],
    )
    assert "Answer language: Hebrew" in client.calls[0]["contents"]


def test_english_unanswerable_question_uses_english_fallback() -> None:
    client = FakeClient(responses=[SimpleNamespace(parsed=_payload(answerable=False))])

    result = answer_question("Do you sell kayaks?", _passages(2), client=client)

    assert result.answerable is False
    assert result.answer == NOT_IN_DOCUMENTS["en"]
    assert result.sources == []


def test_no_passages_returns_unanswerable_without_calling_llm() -> None:
    client = FakeClient()

    result = answer_question("How much is delivery?", [], client=client)

    assert result == Answer(answer=NOT_IN_DOCUMENTS["en"], answerable=False, sources=[])
    assert client.calls == []


def test_invalid_citations_raise_instead_of_fabricating_a_source() -> None:
    passages = _passages(3)
    client = FakeClient(
        responses=[SimpleNamespace(parsed=_payload(supporting_passages=[99, 0, -2]))]
    )

    with pytest.raises(AnswerError, match="cited no valid passage"):
        answer_question("question", passages, client=client)


def test_sources_are_deduplicated_capped_and_rank_ordered() -> None:
    passages = _passages(8)
    client = FakeClient(
        responses=[
            SimpleNamespace(
                parsed=_payload(supporting_passages=[8, 7, 8, 1, 2, 3, 4, 5, 6])
            )
        ]
    )

    result = answer_question("question", passages, client=client)

    assert len(result.sources) == MAX_SOURCES
    assert [source.document for source in result.sources] == [
        "en_01_test.md",
        "en_02_test.md",
        "en_03_test.md",
        "en_04_test.md",
        "en_05_test.md",
    ]


def test_blank_answer_raises_instead_of_faking_unanswerable() -> None:
    client = FakeClient(responses=[SimpleNamespace(parsed=_payload(answer="   "))])

    with pytest.raises(AnswerError, match="returned no answer"):
        answer_question("question", _passages(2), client=client)


def test_malformed_json_raises_instead_of_masking_the_failure() -> None:
    client = FakeClient(responses=[SimpleNamespace(parsed=None, text="{not valid json")])

    with pytest.raises(AnswerError, match="malformed JSON"):
        answer_question("question", _passages(2), client=client)


def test_text_json_is_parsed_when_parsed_is_absent() -> None:
    client = FakeClient(
        responses=[
            SimpleNamespace(
                parsed=None,
                text=json.dumps(_payload(answer="From JSON text.", supporting_passages=[2])),
            )
        ]
    )

    result = answer_question("question", _passages(2), client=client)

    assert result.answer == "From JSON text."
    assert result.sources == [Source(document="en_02_test.md", passage="passage 2")]


def test_api_errors_are_not_retried_when_not_retryable() -> None:
    client = FakeClient(errors=[_api_error(400)])

    with mock.patch.object(answer_module.time, "sleep"):
        with pytest.raises(AnswerError, match="status=400"):
            answer_question("question", _passages(2), client=client)

    assert len(client.calls) == 1


def test_rate_limits_are_retried_then_succeed() -> None:
    client = FakeClient(
        responses=[SimpleNamespace(parsed=_payload(answer="Recovered."))],
        errors=[_api_error(429)],
    )
    delays: list[float] = []

    with mock.patch.object(answer_module.time, "sleep", side_effect=delays.append):
        result = answer_question("question", _passages(2), client=client)

    assert result.answer == "Recovered."
    assert len(client.calls) == 2
    assert delays == [answer_module.RETRY_BASE_SECONDS]


def test_gives_up_after_three_rate_limited_attempts() -> None:
    client = FakeClient(errors=[_api_error(429), _api_error(429), _api_error(429)])
    delays: list[float] = []

    with mock.patch.object(answer_module.time, "sleep", side_effect=delays.append):
        with pytest.raises(AnswerError, match="status=429"):
            answer_question("question", _passages(2), client=client)

    assert len(client.calls) == answer_module.MAX_ATTEMPTS
    assert delays == [1.0, 2.0]


def test_rate_limits_honour_server_retry_delay() -> None:
    client = FakeClient(
        responses=[SimpleNamespace(parsed=_payload(answer="Recovered."))],
        errors=[_rate_limit_with_retry_info(12)],
    )
    delays: list[float] = []

    with mock.patch.object(answer_module.time, "sleep", side_effect=delays.append):
        result = answer_question("question", _passages(2), client=client)

    assert result.answer == "Recovered."
    assert len(client.calls) == 2
    assert delays == [12 + answer_module.RETRY_MARGIN_SECONDS]


def test_boolean_citations_are_ignored() -> None:
    passages = _passages(2)
    client = FakeClient(
        responses=[SimpleNamespace(parsed=_LLMAnswer.model_construct(answerable=True, answer="Ok.", supporting_passages=[True]))]
    )

    with pytest.raises(AnswerError, match="cited no valid passage"):
        answer_question("question", passages, client=client)


@pytest.mark.parametrize("question", ["", "   ", None])
def test_rejects_blank_question(question) -> None:
    with pytest.raises(ValueError):
        answer_question(question, _passages(1), client=FakeClient())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("How much is delivery?", "en"),
        ("כמה עולה משלוח?", "he"),
        ("iPhone אחריות", "he"),
        ("", "en"),
    ],
)
def test_detect_language(text: str, expected: str) -> None:
    assert detect_language(text) == expected


def test_model_can_be_overridden() -> None:
    client = FakeClient(responses=[SimpleNamespace(parsed=_payload())])

    answer_question("question", _passages(1), client=client, model="custom-model")

    assert client.calls[0]["model"] == "custom-model"


def test_model_comes_from_environment() -> None:
    with mock.patch.dict(os.environ, {"GEMINI_LLM_MODEL": "env-model"}):
        assert llm_model() == "env-model"


def test_blank_env_model_falls_back_to_default() -> None:
    with mock.patch.dict(os.environ, {"GEMINI_LLM_MODEL": "   "}):
        assert llm_model() == answer_module.DEFAULT_LLM_MODEL
