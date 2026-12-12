"""Request and response models for the /ask API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class SourceOut(BaseModel):
    document: str
    passage: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    sources: list[SourceOut]


__all__ = ["AskRequest", "AskResponse", "SourceOut"]
