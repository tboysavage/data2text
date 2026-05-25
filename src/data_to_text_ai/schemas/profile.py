"""Schemas that describe profiled structure and quality of tabular data."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from data_to_text_ai.schemas._types import (
    Metadata,
    ModelConfig,
    NonEmptyStr,
    NonNegativeInt,
    ScalarValue,
    UnitInterval,
)

ColumnSemanticType = Literal[
    "boolean",
    "categorical",
    "datetime",
    "identifier",
    "integer",
    "numeric",
    "text",
    "unknown",
]


class ColumnProfile(BaseModel):
    """Profile information for a single tabular column."""

    model_config = ModelConfig

    column_name: NonEmptyStr = Field(description="Column name exactly as represented in the data.")
    semantic_type: ColumnSemanticType = Field(description="Inferred semantic type for the column.")
    row_count: NonNegativeInt = Field(description="Total number of rows evaluated for the column.")
    non_null_count: NonNegativeInt = Field(description="Number of non-null values observed.")
    null_count: NonNegativeInt = Field(description="Number of null or missing values observed.")
    distinct_count: NonNegativeInt = Field(description="Number of distinct values observed.")
    missing_rate: UnitInterval = Field(description="Fraction of values that are missing.")
    min_value: ScalarValue = Field(
        default=None,
        description="Observed minimum value, when meaningful for the column type.",
    )
    max_value: ScalarValue = Field(
        default=None,
        description="Observed maximum value, when meaningful for the column type.",
    )
    mean: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Observed mean for numeric columns when available.",
    )
    sample_values: list[ScalarValue] = Field(
        default_factory=list,
        description="Small set of representative sample values.",
    )
    warnings: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Column-level data quality warnings.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional profile metadata.",
    )


class DataProfile(BaseModel):
    """Dataset-level profile summarizing rows, columns, and observed quality signals."""

    model_config = ModelConfig

    dataset_id: NonEmptyStr = Field(description="Identifier of the profiled dataset.")
    row_count: NonNegativeInt = Field(description="Total number of parsed data rows.")
    column_count: NonNegativeInt = Field(description="Total number of parsed columns.")
    missing_rate: UnitInterval = Field(description="Overall fraction of missing cells.")
    columns: list[ColumnProfile] = Field(
        default_factory=list,
        description="Profiles for each parsed column.",
    )
    primary_key_candidates: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Column names that may uniquely identify records.",
    )
    generated_at: datetime | None = Field(
        default=None,
        description="Timestamp when the profile was generated.",
    )
    notes: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Dataset-level profile notes.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional dataset profile metadata.",
    )
