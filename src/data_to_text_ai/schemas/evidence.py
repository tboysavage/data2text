"""Schemas for evidence extracted from tabular data and analysis pathways."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from data_to_text_ai.schemas._types import (
    Metadata,
    ModelConfig,
    NonEmptyStr,
    NonNegativeInt,
    ScalarValue,
    UnitInterval,
)


class EvidenceKind(StrEnum):
    """Kinds of evidence that can support narrative claims."""

    AGGREGATE = "aggregate"
    CHART_SPEC = "chart_spec"
    DATA_PROFILE = "data_profile"
    DATA_QUALITY = "data_quality"
    DERIVED_METRIC = "derived_metric"
    CAUSAL_EVIDENCE = "causal_evidence"
    ROW_SLICE = "row_slice"
    STATISTIC = "statistic"


class EvidenceSlice(BaseModel):
    """Atomic, referenceable unit of evidence used to ground a claim."""

    model_config = ModelConfig

    evidence_id: NonEmptyStr = Field(description="Stable non-empty evidence identifier.")
    kind: EvidenceKind = Field(description="Type of evidence represented by this slice.")
    dataset_id: NonEmptyStr = Field(description="Dataset identifier this evidence comes from.")
    title: NonEmptyStr = Field(description="Short evidence title for traceability.")
    description: NonEmptyStr | None = Field(
        default=None,
        description="Human-readable description of the evidence.",
    )
    columns: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Columns used to produce this evidence.",
    )
    source_columns: list[NonEmptyStr] = Field(
        description="Source columns used to calculate the evidence.",
    )
    row_count: NonNegativeInt = Field(
        description="Number of source rows used in the calculation.",
    )
    calculation: NonEmptyStr = Field(
        description="Deterministic calculation used to produce this evidence.",
    )
    caveats: list[NonEmptyStr] = Field(
        description="Caveats that limit interpretation of this evidence.",
    )
    row_filter: NonEmptyStr | None = Field(
        default=None,
        description="Declarative description of row filtering, when applicable.",
    )
    values: dict[str, ScalarValue] = Field(
        default_factory=dict,
        description="Reference values needed to support claims.",
    )
    confidence: UnitInterval | None = Field(
        default=None,
        description="Confidence in the evidence extraction or calculation.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional evidence metadata.",
    )


class EvidencePack(BaseModel):
    """Collection of evidence slices assembled for a question or final brief."""

    model_config = ModelConfig

    pack_id: NonEmptyStr = Field(description="Stable identifier for the evidence pack.")
    dataset_id: NonEmptyStr = Field(description="Dataset identifier shared by the evidence pack.")
    evidence: list[EvidenceSlice] = Field(
        default_factory=list,
        description="Evidence slices included in the pack.",
    )
    question_id: NonEmptyStr | None = Field(
        default=None,
        description="Question this pack answers, if scoped to one question.",
    )
    route_id: NonEmptyStr | None = Field(
        default=None,
        description="Pathway route that produced this evidence, if applicable.",
    )
    coverage_notes: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Notes about evidence coverage, caveats, or omissions.",
    )
    confidence: UnitInterval | None = Field(
        default=None,
        description="Overall confidence in the evidence pack.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional evidence pack metadata.",
    )
