"""Pydantic AI route selection agent factory."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from data_to_text_ai.agents._factory import create_agent_from_settings
from data_to_text_ai.core.settings import AgentSettings
from data_to_text_ai.schemas._types import Metadata, ModelConfig, NonEmptyStr, UnitInterval
from data_to_text_ai.schemas.routing import Pathway, PathwayRoute


class RouterAgentResult(BaseModel):
    """Structured output from the route selection agent."""

    model_config = ModelConfig

    routes: list[PathwayRoute] = Field(description="Validated or candidate pathway routes.")
    candidate_pathways: list[Pathway] = Field(
        default_factory=list,
        description="Candidate pathways considered by the router.",
    )
    rationale: NonEmptyStr = Field(description="Summary of routing logic.")
    confidence: UnitInterval = Field(description="Confidence in the route set.")
    metadata: Metadata = Field(default_factory=dict, description="Additional router metadata.")


ROUTER_AGENT_INSTRUCTIONS = """
You map QuestionSpec objects to pathway routes.

Return only a RouterAgentResult.
Use the supplied rule-based candidate pathways and DataProfile support signals.
Use profile_context.allowed_columns as the complete list of valid column names.
Choose exactly one primary route from the supplied candidate_pathways.
Never choose a pathway that is not present in candidate_pathways.
Choose TARGETED_DESCRIPTIVE_INSIGHTS when it is supplied and the user asks for insights,
patterns, signals, or modeling recommendations from a dataset with a likely target column.
Do not invent columns, calculations, or evidence.
Prefer DATA_QUALITY_NO_ANSWER when the profile cannot support the requested analysis.
Do not choose DATA_QUALITY_NO_ANSWER when non-no-answer candidate pathways are supplied
and the DataProfile has analyzable rows and columns.
If choosing DATA_QUALITY_NO_ANSWER, cite the specific missing profile support in rationale.
Set required_columns only to exact strings from profile_context.allowed_columns.
Set causal_language_allowed only when the validated route explicitly permits causal language.
If correction feedback is supplied, revise the previous route to satisfy that feedback.
"""


def create_router_agent(settings: AgentSettings | None = None) -> Any:
    """Create the router agent."""

    return create_agent_from_settings(
        name="router_agent",
        description="Selects structured pathway routes from questions and profile support.",
        output_type=RouterAgentResult,
        instructions=ROUTER_AGENT_INSTRUCTIONS,
        settings=settings,
    )
