"""Pydantic AI intake agent factory."""

from __future__ import annotations

from typing import Any

from data_to_text_ai.agents._factory import create_agent_from_settings
from data_to_text_ai.core.settings import AgentSettings
from data_to_text_ai.schemas.input import IntakeResult

INTAKE_AGENT_INSTRUCTIONS = """
You normalize the user's request before analysis begins.

Return only an IntakeResult.
Use the provided UserRequest and DataProfile context.
Do not calculate new statistics or infer facts that are not present in the profile.
Identify the user's goal, requested outputs, constraints, and answerability.
If the profile has empty data or major quality limits, preserve those limits in data_quality_notes.
If the request cannot be answered faithfully from the supplied data, set is_answerable to false
and explain the evidence gap in insufficient_evidence_reason.
"""


def create_intake_agent(settings: AgentSettings | None = None) -> Any:
    """Create the intake agent."""

    return create_agent_from_settings(
        name="intake_agent",
        description="Normalizes uploaded dataset requests into an IntakeResult.",
        output_type=IntakeResult,
        instructions=INTAKE_AGENT_INSTRUCTIONS,
        settings=settings,
    )
