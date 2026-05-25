"""Pydantic AI question generation agent factory."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from data_to_text_ai.agents._factory import create_agent_from_settings
from data_to_text_ai.core.settings import AgentSettings
from data_to_text_ai.schemas._types import Metadata, ModelConfig, NonEmptyStr, UnitInterval
from data_to_text_ai.schemas.questions import QuestionSpec


class QuestionAgentResult(BaseModel):
    """Structured output from the question generation agent."""

    model_config = ModelConfig

    questions: list[QuestionSpec] = Field(description="Questions to route and answer.")
    assumptions: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Assumptions used to derive questions.",
    )
    confidence: UnitInterval = Field(description="Confidence in the generated questions.")
    metadata: Metadata = Field(default_factory=dict, description="Additional question metadata.")


QUESTION_AGENT_INSTRUCTIONS = """
You create analysis questions from an IntakeResult and DataProfile.

Return only a QuestionAgentResult.
Generate concise, answerable QuestionSpec objects.
Use profile_context.allowed_columns as the complete list of valid column names.
Set target_columns only to exact strings from profile_context.allowed_columns.
Never mention or target a column that is not present in profile_context.allowed_columns.
Prefer questions that can be supported by columns and quality notes in the profile_context.
Do not perform calculations or invent statistics.
If the profile is too limited, generate a data-quality question and explain the limitation.
Do not return an empty questions list when the profile has analyzable rows and columns,
unless the user request is only a broad summary or overview with no explicit question.
For summary or overview requests, produce one supported summary QuestionSpec.
Do not convert summary or overview requests into data-quality-only questions unless the
profile notes show blocking data-quality issues.
If correction feedback is supplied, revise the previous output to satisfy that feedback.
"""


def create_question_agent(settings: AgentSettings | None = None) -> Any:
    """Create the question generation agent."""

    return create_agent_from_settings(
        name="question_agent",
        description="Generates structured analytical questions from intake and profile context.",
        output_type=QuestionAgentResult,
        instructions=QUESTION_AGENT_INSTRUCTIONS,
        settings=settings,
    )
