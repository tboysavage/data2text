"""Schemas for analytical questions derived from a user request."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from data_to_text_ai.schemas._types import (
    Metadata,
    ModelConfig,
    NonEmptyStr,
    NonNegativeInt,
    UnitInterval,
)


class QuestionType(StrEnum):
    """Supported classes of analytical questions."""

    SUMMARY = "summary"
    COMPARISON = "comparison"
    TREND = "trend"
    DISTRIBUTION = "distribution"
    RELATIONSHIP = "relationship"
    RANKING = "ranking"
    ANOMALY = "anomaly"
    DATA_QUALITY = "data_quality"


class QuestionSpec(BaseModel):
    """Structured analytical question to be routed to an analysis pathway."""

    model_config = ModelConfig

    question_id: NonEmptyStr = Field(description="Stable identifier for the question.")
    question_type: QuestionType = Field(description="Class of analytical question.")
    prompt: NonEmptyStr = Field(description="Natural-language question to answer.")
    rationale: NonEmptyStr | None = Field(
        default=None,
        description="Reason this question is relevant to the user request.",
    )
    target_columns: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Columns expected to be important for the question.",
    )
    priority: NonNegativeInt = Field(
        default=0,
        description="Routing priority; lower values can be treated as earlier.",
    )
    confidence: UnitInterval | None = Field(
        default=None,
        description="Confidence that the question is relevant and answerable.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional question metadata.",
    )
