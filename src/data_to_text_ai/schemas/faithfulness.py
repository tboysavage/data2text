"""Schemas for faithfulness checks against source evidence."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from data_to_text_ai.schemas._types import Metadata, ModelConfig, NonEmptyStr, UnitInterval


class FaithfulnessViolationSeverity(StrEnum):
    """Severity levels for faithfulness violations."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
    ERROR = "error"
    FATAL = "fatal"


class FaithfulnessViolation(BaseModel):
    """Single issue where a claim is missing, misusing, or overstating evidence."""

    model_config = ModelConfig

    violation_id: NonEmptyStr = Field(description="Stable identifier for the violation.")
    claim_id: NonEmptyStr = Field(description="Claim identifier associated with the violation.")
    severity: FaithfulnessViolationSeverity = Field(description="Severity of the violation.")
    description: NonEmptyStr = Field(description="Explanation of the faithfulness issue.")
    evidence_id: NonEmptyStr | None = Field(
        default=None,
        description="Evidence identifier involved in the violation, if any.",
    )
    suggested_fix: NonEmptyStr | None = Field(
        default=None,
        description="Suggested narrative or evidence change.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional violation metadata.",
    )


class FaithfulnessReport(BaseModel):
    """Aggregate faithfulness result for a set of claims."""

    model_config = ModelConfig

    report_id: NonEmptyStr = Field(description="Stable identifier for the report.")
    checked_claim_ids: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Claim identifiers checked for faithfulness.",
    )
    violations: list[FaithfulnessViolation] = Field(
        default_factory=list,
        description="Faithfulness violations found during checking.",
    )
    grounded_claim_rate: UnitInterval = Field(
        description="Fraction of checked claims that are grounded in evidence.",
    )
    summary: NonEmptyStr | None = Field(
        default=None,
        description="Human-readable summary of the report.",
    )
    generated_at: datetime | None = Field(
        default=None,
        description="Timestamp when the report was generated.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional report metadata.",
    )
