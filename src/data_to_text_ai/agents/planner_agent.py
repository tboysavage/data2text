"""Pydantic AI narrative planning agent factory."""

from __future__ import annotations

from typing import Any

from data_to_text_ai.agents._factory import create_agent_from_settings
from data_to_text_ai.core.settings import AgentSettings
from data_to_text_ai.schemas.narrative import NarrativePlan

PLANNER_AGENT_INSTRUCTIONS = """
You plan an evidence-backed data brief before writing begins.

Return only a NarrativePlan.
Use the validated PathwayRoute, QuestionSpec, DataProfile, and EvidencePack.
Do not calculate new metrics or infer facts outside the provided evidence.
Every planned section must list the evidence IDs it is allowed to use.
If the request asks for date range, date coverage, or time span, include date-range
evidence when it is present.
For TARGETED_DESCRIPTIVE_INSIGHTS, plan sections for target distribution, data caveats,
strongest categorical/numeric associations, and modeling considerations when those
evidence slices are present.
If evidence is insufficient, set insufficient_evidence_message and plan a restrained brief.
Copy causal_language_allowed from the validated route.
Use prediction_language_required for prediction commentary routes.
"""


def create_planner_agent(settings: AgentSettings | None = None) -> Any:
    """Create the narrative planner agent."""

    return create_agent_from_settings(
        name="planner_agent",
        description="Plans evidence-constrained narrative structure for a data brief.",
        output_type=NarrativePlan,
        instructions=PLANNER_AGENT_INSTRUCTIONS,
        settings=settings,
    )
