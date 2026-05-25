"""Schemas for final data brief outputs and supporting reports."""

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
from data_to_text_ai.schemas.evidence import EvidencePack
from data_to_text_ai.schemas.faithfulness import FaithfulnessReport
from data_to_text_ai.schemas.input import UserRequest
from data_to_text_ai.schemas.narrative import Finding
from data_to_text_ai.schemas.profile import DataProfile
from data_to_text_ai.schemas.questions import QuestionSpec
from data_to_text_ai.schemas.routing import PathwayRoute


class DataQualityReport(BaseModel):
    """Dataset-level quality summary for the final brief."""

    model_config = ModelConfig

    report_id: NonEmptyStr = Field(description="Stable identifier for the quality report.")
    dataset_id: NonEmptyStr = Field(description="Dataset identifier covered by the report.")
    row_count: NonNegativeInt = Field(description="Number of rows evaluated.")
    column_count: NonNegativeInt = Field(description="Number of columns evaluated.")
    missing_rate: UnitInterval = Field(description="Overall fraction of missing cells.")
    issues: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Data quality issues relevant to interpretation.",
    )
    warnings: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Warnings that should be surfaced with the brief.",
    )
    generated_at: datetime | None = Field(
        default=None,
        description="Timestamp when the quality report was generated.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional quality report metadata.",
    )


class ReproducibilityMetadata(BaseModel):
    """Metadata needed to reproduce or audit a generated brief."""

    model_config = ModelConfig

    run_id: NonEmptyStr = Field(description="Stable identifier for the generation run.")
    dataset_id: NonEmptyStr = Field(description="Dataset identifier used for generation.")
    code_version: NonEmptyStr | None = Field(
        default=None,
        description="Application or package version used for generation.",
    )
    model_name: NonEmptyStr | None = Field(
        default=None,
        description="LLM or agent model name used for narrative generation.",
    )
    prompt_version: NonEmptyStr | None = Field(
        default=None,
        description="Prompt or instruction version used for generation.",
    )
    random_seed: NonNegativeInt | None = Field(
        default=None,
        description="Random seed used by stochastic components, if configured.",
    )
    generated_at: datetime | None = Field(
        default=None,
        description="Timestamp when the run completed.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional reproducibility metadata.",
    )


class FinalDataBrief(BaseModel):
    """Final evidence-backed data brief returned to the user."""

    model_config = ModelConfig

    brief_id: NonEmptyStr = Field(description="Stable identifier for the generated brief.")
    request: UserRequest = Field(description="Original user request.")
    profile: DataProfile | None = Field(
        default=None,
        description="Dataset profile used to inform the brief.",
    )
    questions: list[QuestionSpec] = Field(
        default_factory=list,
        description="Analytical questions considered during generation.",
    )
    routes: list[PathwayRoute] = Field(
        default_factory=list,
        description="Pathway routing decisions used during generation.",
    )
    findings: list[Finding] = Field(
        default_factory=list,
        description="Grounded findings included in the brief.",
    )
    evidence_pack: EvidencePack = Field(description="Evidence supporting the final brief.")
    faithfulness_report: FaithfulnessReport = Field(
        description="Faithfulness report for generated claims.",
    )
    data_quality_report: DataQualityReport = Field(
        description="Data quality report for the source dataset.",
    )
    reproducibility: ReproducibilityMetadata = Field(
        description="Reproducibility and audit metadata.",
    )
    title: NonEmptyStr = Field(description="Brief title.")
    executive_summary: NonEmptyStr = Field(description="Concise summary of the final brief.")
    limitations: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Known limitations of the brief.",
    )
    confidence: UnitInterval = Field(description="Overall confidence in the final brief.")
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional final brief metadata.",
    )
