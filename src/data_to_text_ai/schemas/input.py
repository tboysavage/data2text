"""Schemas for uploaded datasets and user-facing generation requests."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from data_to_text_ai.schemas._types import (
    Metadata,
    ModelConfig,
    NonEmptyStr,
    NonNegativeInt,
    UnitInterval,
)


class UploadedDataset(BaseModel):
    """Metadata describing a tabular dataset uploaded for analysis."""

    model_config = ModelConfig

    dataset_id: NonEmptyStr = Field(description="Stable identifier for the uploaded dataset.")
    filename: NonEmptyStr = Field(description="Original filename supplied by the user.")
    content_type: NonEmptyStr = Field(description="MIME type or parser-facing content type.")
    size_bytes: NonNegativeInt = Field(description="Uploaded file size in bytes.")
    row_count: NonNegativeInt | None = Field(
        default=None,
        description="Parsed row count, if known.",
    )
    column_count: NonNegativeInt | None = Field(
        default=None,
        description="Parsed column count, if known.",
    )
    source_uri: NonEmptyStr | None = Field(
        default=None,
        description="Internal storage URI or external source reference.",
    )
    uploaded_at: datetime | None = Field(
        default=None,
        description="Timestamp when the dataset was uploaded.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Non-sensitive dataset metadata for tracing and display.",
    )


class UserRequest(BaseModel):
    """User intent and constraints for generating a data brief."""

    model_config = ModelConfig

    request_id: NonEmptyStr = Field(description="Stable identifier for the generation request.")
    dataset: UploadedDataset = Field(description="Dataset attached to this request.")
    objective: NonEmptyStr = Field(description="User's requested analytical objective.")
    audience: NonEmptyStr | None = Field(
        default=None,
        description="Intended audience for the generated brief.",
    )
    question: NonEmptyStr | None = Field(
        default=None,
        description="Specific question the user wants answered, when provided.",
    )
    constraints: list[NonEmptyStr] = Field(
        default_factory=list,
        description="User-specified constraints on the analysis or narrative.",
    )
    requested_at: datetime | None = Field(
        default=None,
        description="Timestamp when the request was created.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Non-sensitive request metadata for orchestration and tracing.",
    )


class IntakeResult(BaseModel):
    """Structured intake result produced before question generation and routing."""

    model_config = ModelConfig

    request: UserRequest = Field(description="Normalized user request.")
    dataset_id: NonEmptyStr = Field(description="Dataset identifier being briefed.")
    user_goal: NonEmptyStr = Field(description="Concise interpretation of the user's goal.")
    requested_outputs: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Outputs explicitly requested by the user.",
    )
    constraints: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Constraints carried forward into planning and writing.",
    )
    data_quality_notes: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Profile-level issues that may affect answerability.",
    )
    is_answerable: bool = Field(
        description="Whether the request can be attempted from the supplied profile.",
    )
    insufficient_evidence_reason: NonEmptyStr | None = Field(
        default=None,
        description="Reason the request cannot be answered faithfully, when applicable.",
    )
    confidence: UnitInterval = Field(description="Confidence in the intake interpretation.")
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional intake metadata.",
    )
