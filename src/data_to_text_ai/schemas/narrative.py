"""Schemas for narrative claims and findings produced from evidence."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from data_to_text_ai.schemas._types import Metadata, ModelConfig, NonEmptyStr, UnitInterval
from data_to_text_ai.schemas.routing import PathwayRoute


class ClaimType(StrEnum):
    """Kinds of claims that may appear in a data brief."""

    CAUSAL = "causal"
    COMPARATIVE = "comparative"
    DATA_QUALITY = "data_quality"
    DESCRIPTIVE = "descriptive"
    PREDICTIVE = "predictive"
    PRESCRIPTIVE = "prescriptive"
    TREND = "trend"
    UNCERTAINTY = "uncertainty"


class NarrativeSectionPlan(BaseModel):
    """Planned section for an evidence-backed narrative."""

    model_config = ModelConfig

    section_id: NonEmptyStr = Field(description="Stable identifier for the planned section.")
    heading: NonEmptyStr = Field(description="Brief section heading.")
    purpose: NonEmptyStr = Field(description="What this section should accomplish.")
    evidence_ids: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Evidence identifiers this section may use.",
    )
    allowed_claim_types: list[ClaimType] = Field(
        default_factory=list,
        description="Claim types allowed for this section.",
    )
    limitations: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Limits that must be reflected in the section.",
    )


class NarrativePlan(BaseModel):
    """Evidence-constrained plan for writing a final data brief."""

    model_config = ModelConfig

    plan_id: NonEmptyStr = Field(description="Stable identifier for the narrative plan.")
    route: PathwayRoute = Field(description="Validated route the plan must follow.")
    title: NonEmptyStr = Field(description="Planned brief title.")
    audience: NonEmptyStr | None = Field(
        default=None,
        description="Audience the plan is written for.",
    )
    evidence_pack_id: NonEmptyStr = Field(description="Evidence pack used by the plan.")
    sections: list[NarrativeSectionPlan] = Field(
        default_factory=list,
        description="Ordered sections for the planned brief.",
    )
    evidence_ids: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Evidence identifiers available to the writer.",
    )
    causal_language_allowed: bool = Field(
        default=False,
        description="Whether causal language may be used by the writer.",
    )
    prediction_language_required: bool = Field(
        default=False,
        description="Whether prediction-safe phrasing is required.",
    )
    insufficient_evidence_message: NonEmptyStr | None = Field(
        default=None,
        description="Message to use when evidence is insufficient.",
    )
    limitations: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Global limits the writer must preserve.",
    )
    confidence: UnitInterval = Field(description="Confidence that the plan is evidence-supported.")
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional narrative planning metadata.",
    )


class ExtractedClaim(BaseModel):
    """Referenceable claim extracted from generated narrative text."""

    model_config = ModelConfig

    claim_id: NonEmptyStr = Field(description="Stable non-empty claim identifier.")
    text: NonEmptyStr = Field(description="Claim text as stated or extracted.")
    claim_type: ClaimType = Field(description="Type of claim being made.")
    evidence_ids: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Evidence identifiers cited by the claim.",
    )
    confidence: UnitInterval = Field(description="Confidence in the extracted claim.")
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional claim metadata.",
    )


class Finding(BaseModel):
    """Brief-ready finding composed from grounded claims."""

    model_config = ModelConfig

    finding_id: NonEmptyStr = Field(description="Stable identifier for the finding.")
    headline: NonEmptyStr = Field(description="Concise finding headline.")
    summary: NonEmptyStr = Field(description="Narrative summary of the finding.")
    claims: list[ExtractedClaim] = Field(
        default_factory=list,
        description="Claims that support this finding.",
    )
    evidence_ids: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Evidence identifiers cited at finding level.",
    )
    confidence: UnitInterval = Field(description="Confidence in the finding.")
    limitations: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Known limits or caveats for the finding.",
    )
    metadata: Metadata = Field(
        default_factory=dict,
        description="Additional finding metadata.",
    )


class NarrativeDraftClaim(BaseModel):
    """Compact LLM-facing claim schema used before deterministic final assembly."""

    model_config = ModelConfig

    claim_id: str
    text: str
    claim_type: ClaimType = ClaimType.DESCRIPTIVE
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.8
    metadata: Metadata = Field(default_factory=dict)


class NarrativeDraftFinding(BaseModel):
    """Compact LLM-facing finding schema used before deterministic final assembly."""

    model_config = ModelConfig

    finding_id: str
    headline: str
    summary: str
    claims: list[NarrativeDraftClaim] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.8
    limitations: list[str] = Field(default_factory=list)
    metadata: Metadata = Field(default_factory=dict)


class NarrativeDraft(BaseModel):
    """Compact writer output that avoids provider limits on very large schemas."""

    model_config = ModelConfig

    title: str
    executive_summary: str
    findings: list[NarrativeDraftFinding] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    confidence: float = 0.8
    metadata: Metadata = Field(default_factory=dict)
