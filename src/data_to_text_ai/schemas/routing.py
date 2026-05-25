"""Schemas for routing analytical questions to pathway implementations."""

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


class Pathway(StrEnum):
    """Available high-level analysis pathways."""

    DATA_QUALITY_NO_ANSWER = "data_quality_no_answer"
    GENERAL_DESCRIPTIVE_SUMMARY = "general_descriptive_summary"
    TARGETED_DESCRIPTIVE_INSIGHTS = "targeted_descriptive_insights"
    QUESTION_ANSWERING = "question_answering"
    TREND_SUMMARY = "trend_summary"
    ANOMALY_EXPLANATION = "anomaly_explanation"
    SEGMENT_COMPARISON = "segment_comparison"
    PASSIVE_PREDICTION_COMMENTARY = "passive_prediction_commentary"
    FORECAST_NARRATIVE = "forecast_narrative"
    CAUSAL_RECOMMENDATION = "causal_recommendation"

    OVERVIEW = "general_descriptive_summary"
    COMPARISON = "segment_comparison"
    TREND = "trend_summary"
    DISTRIBUTION = "distribution"
    RELATIONSHIP = "relationship"
    RANKING = "ranking"
    ANOMALY = "anomaly_explanation"
    DATA_QUALITY = "data_quality_no_answer"


class PathwayRoute(BaseModel):
    """Decision record that assigns a question to an analysis pathway."""

    model_config = ModelConfig

    route_id: NonEmptyStr = Field(description="Stable identifier for the route decision.")
    question_id: NonEmptyStr = Field(description="Question identifier being routed.")
    pathway: Pathway = Field(description="Selected analysis pathway.")
    rationale: NonEmptyStr = Field(description="Why this pathway is appropriate.")
    required_columns: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Columns required or preferred by the pathway.",
    )
    priority: NonNegativeInt = Field(
        default=0,
        description="Execution priority; lower values can be treated as earlier.",
    )
    confidence: UnitInterval = Field(description="Confidence in the route decision.")
    causal_language_allowed: bool = Field(
        default=False,
        description="Whether downstream narrative may use causal language for this route.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional routing metadata.",
    )
