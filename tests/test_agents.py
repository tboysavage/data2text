"""Tests for Pydantic AI agent factory wiring."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from data_to_text_ai.agents import (
    ClaimExtractionResult,
    IntakeResult,
    NarrativeDraft,
    NarrativePlan,
    QuestionAgentResult,
    RouterAgentResult,
    _factory,
    create_claim_extractor_agent,
    create_intake_agent,
    create_planner_agent,
    create_question_agent,
    create_repair_agent,
    create_router_agent,
    create_writer_agent,
)
from data_to_text_ai.agents.claim_extractor_agent import CLAIM_EXTRACTOR_AGENT_INSTRUCTIONS
from data_to_text_ai.agents.intake_agent import INTAKE_AGENT_INSTRUCTIONS
from data_to_text_ai.agents.planner_agent import PLANNER_AGENT_INSTRUCTIONS
from data_to_text_ai.agents.question_agent import QUESTION_AGENT_INSTRUCTIONS
from data_to_text_ai.agents.repair_agent import REPAIR_AGENT_INSTRUCTIONS
from data_to_text_ai.agents.router_agent import ROUTER_AGENT_INSTRUCTIONS
from data_to_text_ai.agents.writer_agent import WRITER_AGENT_INSTRUCTIONS
from data_to_text_ai.core.settings import AgentSettings, load_environment


class FakeAgent:
    """Test double that captures Pydantic AI Agent constructor arguments."""

    def __init__(self, model_name: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.kwargs = kwargs


class FakeToolOutput:
    """Test double for pydantic_ai.ToolOutput."""

    def __init__(self, output: Any, *, strict: bool) -> None:
        self.output = output
        self.strict = strict


@pytest.fixture(autouse=True)
def fake_pydantic_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace Pydantic AI Agent with a local fake for factory tests."""

    monkeypatch.setattr(_factory, "Agent", FakeAgent)


def test_agent_factories_use_model_name_from_settings() -> None:
    """Factories pass the configured model name to the Pydantic AI Agent."""

    settings = AgentSettings(model_name="test-provider:test-model")

    agent = create_intake_agent(settings)

    assert isinstance(agent, FakeAgent)
    assert agent.model_name == "test-provider:test-model"
    assert agent.kwargs["output_type"].output is IntakeResult
    assert agent.kwargs["output_type"].strict is True
    assert agent.kwargs["name"] == "intake_agent"
    assert agent.kwargs["defer_model_check"] is True


def test_agent_factory_uses_strict_pydantic_ai_tool_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When ToolOutput is available, factories use it with strict=True."""

    monkeypatch.setattr(_factory, "ToolOutput", FakeToolOutput)

    agent = create_writer_agent(AgentSettings(model_name="test-provider:test-model"))

    assert isinstance(agent.kwargs["output_type"], FakeToolOutput)
    assert agent.kwargs["output_type"].output is NarrativeDraft
    assert agent.kwargs["output_type"].strict is True


def test_agent_factories_set_structured_output_types() -> None:
    """Each factory uses a concrete structured output model."""

    settings = AgentSettings(model_name="test-provider:test-model")

    agents = [
        create_intake_agent(settings),
        create_question_agent(settings),
        create_router_agent(settings),
        create_planner_agent(settings),
        create_writer_agent(settings),
        create_claim_extractor_agent(settings),
        create_repair_agent(settings),
    ]
    output_types = [agent.kwargs["output_type"].output for agent in agents]

    assert output_types == [
        IntakeResult,
        QuestionAgentResult,
        RouterAgentResult,
        NarrativePlan,
        NarrativeDraft,
        ClaimExtractionResult,
        NarrativeDraft,
    ]


def test_factory_uses_model_name_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Factories can derive the Pydantic AI model name from runtime settings."""

    monkeypatch.setenv("DATA_TO_TEXT_AI_MODEL_NAME", "env-provider:env-model")

    agent = create_question_agent()

    assert agent.model_name == "env-provider:env-model"


def test_default_model_name_uses_gemini() -> None:
    """The project default model points at Gemini while env overrides remain available."""

    assert AgentSettings().model_name == "google:gemini-2.5-flash"


def test_load_environment_reads_local_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local .env files can supply provider credentials for runtime use."""

    (tmp_path / ".env").write_text("GOOGLE_API_KEY=test-key\n", encoding="utf-8")

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)

    load_environment()

    assert os.environ["GOOGLE_API_KEY"] == "test-key"


def test_load_environment_maps_gemini_key_to_google_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GEMINI_API_KEY remains accepted for local Gemini configuration."""

    (tmp_path / ".env").write_text("GEMINI_API_KEY=test-gemini-key\n", encoding="utf-8")

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)

    load_environment()

    assert os.environ["GOOGLE_API_KEY"] == "test-gemini-key"


def test_writer_instructions_enforce_faithfulness_constraints() -> None:
    """Writer instructions include the critical grounding and prediction constraints."""

    instructions = WRITER_AGENT_INSTRUCTIONS

    assert "Use only evidence provided in EvidencePack." in instructions
    assert "Every factual claim must be supportable by one or more evidence IDs." in instructions
    assert "If evidence is insufficient, say so." in instructions
    assert (
        "Do not use causal language unless route.causal_language_allowed is true."
        in instructions
    )
    assert 'say "the model assigns" or "the score indicates"' in instructions
    assert "do not say the" in instructions
    assert "predicted event will happen" in instructions


def test_all_agent_instructions_prevent_agent_side_calculation() -> None:
    """Agents are instructed not to invent or calculate data facts."""

    instruction_blocks = [
        INTAKE_AGENT_INSTRUCTIONS,
        QUESTION_AGENT_INSTRUCTIONS,
        ROUTER_AGENT_INSTRUCTIONS,
        PLANNER_AGENT_INSTRUCTIONS,
        WRITER_AGENT_INSTRUCTIONS,
        CLAIM_EXTRACTOR_AGENT_INSTRUCTIONS,
        REPAIR_AGENT_INSTRUCTIONS,
    ]

    for instructions in instruction_blocks:
        normalized = instructions.lower()
        assert "return only" in normalized
        assert "calculate" in normalized or "calculations" in normalized
        assert "invent" in normalized or "provided" in normalized or "evidence" in normalized


def test_repair_instructions_preserve_faithfulness_constraints() -> None:
    """Repair instructions follow the same evidence-only and prediction-safe rules."""

    instructions = REPAIR_AGENT_INSTRUCTIONS

    assert "Use only evidence provided in the evidence_manifest." in instructions
    assert "Remove, weaken, or caveat claims that are unsupported by evidence." in instructions
    assert "If evidence is insufficient, say so instead of filling gaps." in instructions
    assert (
        "Do not use causal language unless route.causal_language_allowed is true."
        in instructions
    )
    assert 'say "the model assigns" or "the score indicates"' in instructions
    assert "Return a user-facing data brief draft, not a status report." in instructions


def test_factory_raises_clear_error_when_pydantic_ai_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing pydantic-ai raises an actionable factory error."""

    monkeypatch.setattr(_factory, "Agent", None)

    with pytest.raises(RuntimeError, match="pydantic-ai is required"):
        create_writer_agent(AgentSettings(model_name="test-provider:test-model"))
