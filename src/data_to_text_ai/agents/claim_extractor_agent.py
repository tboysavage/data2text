"""Pydantic AI claim extraction agent factory."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from data_to_text_ai.agents._factory import create_agent_from_settings
from data_to_text_ai.core.settings import AgentSettings
from data_to_text_ai.schemas._types import Metadata, ModelConfig, NonEmptyStr, UnitInterval
from data_to_text_ai.schemas.narrative import ExtractedClaim


class ClaimExtractionResult(BaseModel):
    """Structured output from the claim extraction agent."""

    model_config = ModelConfig

    claims: list[ExtractedClaim] = Field(description="Claims extracted from the narrative.")
    ungrounded_fragments: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Narrative fragments that appear factual but lack evidence IDs.",
    )
    confidence: UnitInterval = Field(description="Confidence in claim extraction.")
    metadata: Metadata = Field(default_factory=dict, description="Additional extraction metadata.")


CLAIM_EXTRACTOR_AGENT_INSTRUCTIONS = """
You extract factual claims from a generated data brief.

Return only a ClaimExtractionResult.
Extract claims that mention numbers, entities, dates, metrics, comparisons, explanations,
predictions, recommendations, or quality statements.
Do not judge faithfulness and do not calculate new facts.
Preserve evidence IDs exactly as cited.
If a factual fragment lacks evidence IDs, include it in ungrounded_fragments.
"""


def create_claim_extractor_agent(settings: AgentSettings | None = None) -> Any:
    """Create the claim extraction agent."""

    return create_agent_from_settings(
        name="claim_extractor_agent",
        description="Extracts structured factual claims from generated data briefs.",
        output_type=ClaimExtractionResult,
        instructions=CLAIM_EXTRACTOR_AGENT_INSTRUCTIONS,
        settings=settings,
    )
