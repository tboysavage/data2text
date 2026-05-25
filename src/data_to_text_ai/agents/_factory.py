"""Shared Pydantic AI agent factory helpers."""

from __future__ import annotations

from dataclasses import dataclass
from textwrap import dedent
from typing import Any

from data_to_text_ai.core.settings import AgentSettings

Agent: Any
try:  # pragma: no cover - exercised with a fake Agent in unit tests when absent.
    from pydantic_ai import Agent as _Agent
except ImportError:  # pragma: no cover
    Agent = None
else:  # pragma: no cover
    Agent = _Agent

ToolOutput: Any
try:  # pragma: no cover - depends on installed pydantic-ai version.
    from pydantic_ai import ToolOutput as _ToolOutput
except ImportError:  # pragma: no cover
    ToolOutput = None
else:  # pragma: no cover
    ToolOutput = _ToolOutput


@dataclass(frozen=True)
class StrictOutputType:
    """Local test stand-in for pydantic_ai.ToolOutput when pydantic-ai is absent."""

    output: Any
    strict: bool = True


def create_agent_from_settings(
    *,
    name: str,
    description: str,
    output_type: Any,
    instructions: str,
    settings: AgentSettings | None = None,
) -> Any:
    """Create a Pydantic AI Agent with a strict structured output type."""

    if Agent is None:
        raise RuntimeError(
            "pydantic-ai is required to create agents. Install project dependencies first."
        )

    resolved_settings = settings or AgentSettings.from_env()
    strict_output_type = _strict_output_type(output_type)
    return Agent(
        resolved_settings.model_name,
        output_type=strict_output_type,
        instructions=dedent(instructions).strip(),
        name=name,
        description=description,
        defer_model_check=True,
    )


def _strict_output_type(output_type: Any) -> Any:
    """Wrap an output model in a strict Pydantic AI output tool."""

    if ToolOutput is None:
        return StrictOutputType(output_type)
    return ToolOutput(output_type, strict=True)
