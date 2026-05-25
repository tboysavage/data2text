"""Integration tests for the end-to-end orchestration runner with mocked agents."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from data_to_text_ai.agents.claim_extractor_agent import ClaimExtractionResult
from data_to_text_ai.agents.question_agent import QuestionAgentResult
from data_to_text_ai.agents.router_agent import RouterAgentResult
from data_to_text_ai.orchestration import runner
from data_to_text_ai.orchestration.runner import run_data_to_text_job
from data_to_text_ai.schemas.evidence import EvidencePack
from data_to_text_ai.schemas.input import IntakeResult, UploadedDataset, UserRequest
from data_to_text_ai.schemas.narrative import (
    ClaimType,
    NarrativeDraft,
    NarrativeDraftClaim,
    NarrativeDraftFinding,
    NarrativePlan,
)
from data_to_text_ai.schemas.questions import QuestionSpec, QuestionType
from data_to_text_ai.schemas.routing import Pathway, PathwayRoute

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def anyio_backend() -> str:
    """Run async integration tests with the installed asyncio backend."""

    return "asyncio"


class AgentResult:
    """Small object shaped like a Pydantic AI run result."""

    def __init__(self, output: Any) -> None:
        self.output = output


class FakeAgent:
    """Async fake agent that returns structured outputs from a builder."""

    def __init__(self, builder: Any) -> None:
        self.builder = builder

    async def run(self, payload: Any) -> AgentResult:
        return AgentResult(self.builder(payload))


class SequenceFakeAgent:
    """Async fake agent that returns builder outputs in sequence."""

    def __init__(self, builders: list[Any]) -> None:
        self.builders = builders
        self.payloads: list[Any] = []

    async def run(self, payload: Any) -> AgentResult:
        self.payloads.append(payload)
        index = min(len(self.payloads) - 1, len(self.builders) - 1)
        return AgentResult(self.builders[index](payload))


def make_request(path: Path) -> UserRequest:
    """Build a user request that points to a local CSV fixture."""

    return UserRequest(
        request_id="request-1",
        dataset=UploadedDataset(
            dataset_id="retail",
            filename=path.name,
            content_type="text/csv",
            size_bytes=path.stat().st_size,
            source_uri=str(path),
        ),
        objective="Create a summary of revenue.",
        question="What is the revenue summary?",
    )


def make_broad_summary_request(path: Path) -> UserRequest:
    """Build a broad summary request without an explicit analytical question."""

    return UserRequest(
        request_id="request-summary",
        dataset=UploadedDataset(
            dataset_id="retail",
            filename=path.name,
            content_type="text/csv",
            size_bytes=path.stat().st_size,
            source_uri=str(path),
        ),
        objective="Summarise this",
    )


def make_targeted_insights_request(path: Path) -> UserRequest:
    """Build a summary-and-insights request for a target-bearing fixture."""

    return UserRequest(
        request_id="request-targeted",
        dataset=UploadedDataset(
            dataset_id="retail",
            filename=path.name,
            content_type="text/csv",
            size_bytes=path.stat().st_size,
            source_uri=str(path),
        ),
        objective="summary and insights",
    )


def install_happy_path_agents(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch runner agent factories with valid structured fake outputs."""

    def intake(payload: dict[str, Any]) -> IntakeResult:
        request = payload["request"]
        return IntakeResult(
            request=request,
            dataset_id=request.dataset.dataset_id,
            user_goal=request.objective,
            requested_outputs=["data brief"],
            constraints=[],
            data_quality_notes=[],
            is_answerable=True,
            confidence=0.9,
        )

    def questions(_: dict[str, Any]) -> QuestionAgentResult:
        question = QuestionSpec(
            question_id="question-1",
            question_type=QuestionType.SUMMARY,
            prompt="What is the revenue summary?",
            target_columns=["revenue"],
            confidence=0.9,
        )
        return QuestionAgentResult(
            questions=[question],
            confidence=0.9,
        )

    def routes(_: dict[str, Any]) -> RouterAgentResult:
        route = PathwayRoute(
            route_id="route-1",
            question_id="question-1",
            pathway=Pathway.GENERAL_DESCRIPTIVE_SUMMARY,
            rationale="Summary route.",
            confidence=0.9,
        )
        return RouterAgentResult(
            routes=[route],
            candidate_pathways=[Pathway.GENERAL_DESCRIPTIVE_SUMMARY],
            rationale="Summary route.",
            confidence=0.9,
        )

    def planner(payload: dict[str, Any]) -> NarrativePlan:
        evidence_pack: EvidencePack = payload["evidence_pack"]
        route: PathwayRoute = payload["route"]
        return NarrativePlan(
            plan_id="plan-1",
            route=route,
            title="Retail revenue brief",
            evidence_pack_id=evidence_pack.pack_id,
            evidence_ids=[item.evidence_id for item in evidence_pack.evidence],
            confidence=0.9,
        )

    def writer(payload: dict[str, Any]) -> NarrativeDraft:
        evidence_pack: EvidencePack = payload["evidence_pack"]
        revenue_evidence = next(
            item for item in evidence_pack.evidence if item.title == "Numeric summary for revenue"
        )
        claim = NarrativeDraftClaim(
            claim_id="claim-1",
            text="Revenue mean was 111.4375.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[revenue_evidence.evidence_id],
            confidence=0.9,
        )
        finding = NarrativeDraftFinding(
            finding_id="finding-1",
            headline="Revenue has a measured average",
            summary="Revenue mean was 111.4375.",
            claims=[claim],
            evidence_ids=[revenue_evidence.evidence_id],
            confidence=0.9,
        )
        return NarrativeDraft(
            title="Retail revenue brief",
            executive_summary="Revenue mean was 111.4375.",
            findings=[finding],
            confidence=0.9,
        )

    def claim_extractor(payload: dict[str, Any]) -> ClaimExtractionResult:
        claims = [claim for finding in payload["findings"] for claim in finding.claims]
        return ClaimExtractionResult(claims=claims, confidence=0.9)

    monkeypatch.setattr(runner, "create_intake_agent", lambda: FakeAgent(intake))
    monkeypatch.setattr(runner, "create_question_agent", lambda: FakeAgent(questions))
    monkeypatch.setattr(runner, "create_router_agent", lambda: FakeAgent(routes))
    monkeypatch.setattr(runner, "create_planner_agent", lambda: FakeAgent(planner))
    monkeypatch.setattr(runner, "create_writer_agent", lambda: FakeAgent(writer))
    monkeypatch.setattr(runner, "create_claim_extractor_agent", lambda: FakeAgent(claim_extractor))
    monkeypatch.setattr(runner, "create_repair_agent", lambda: FakeAgent(writer))


@pytest.mark.anyio
async def test_run_data_to_text_job_returns_verified_brief(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The full runner returns a final brief only after deterministic faithfulness checks."""

    install_happy_path_agents(monkeypatch)

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "retail.csv"))

    assert brief.title == "Retail revenue brief"
    assert brief.profile is not None
    assert brief.evidence_pack.evidence
    assert brief.faithfulness_report.checked_claim_ids == ["claim-1"]
    assert brief.faithfulness_report.violations == []
    assert brief.faithfulness_report.grounded_claim_rate == 1.0
    assert brief.metadata.get("status") != "faithfulness_failed"


@pytest.mark.anyio
async def test_run_data_to_text_job_builds_targeted_insight_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Targeted insight routes build target-aware evidence and verify claims."""

    install_happy_path_agents(monkeypatch)

    def targeted_route(_: dict[str, Any]) -> RouterAgentResult:
        route = PathwayRoute(
            route_id="route-targeted",
            question_id="question-1",
            pathway=Pathway.TARGETED_DESCRIPTIVE_INSIGHTS,
            rationale="Summary and insights with a likely target.",
            confidence=0.9,
        )
        return RouterAgentResult(
            routes=[route],
            candidate_pathways=[Pathway.TARGETED_DESCRIPTIVE_INSIGHTS],
            rationale="Targeted insights.",
            confidence=0.9,
        )

    def targeted_writer(payload: dict[str, Any]) -> NarrativeDraft:
        evidence_pack: EvidencePack = payload["evidence_pack"]
        target_evidence = next(
            item
            for item in evidence_pack.evidence
            if item.title == "Target distribution for actual_churn"
        )
        claim = NarrativeDraftClaim(
            claim_id="claim-targeted",
            text="The positive target count is 2 and the negative target count is 2.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[target_evidence.evidence_id],
            confidence=0.9,
        )
        finding = NarrativeDraftFinding(
            finding_id="finding-targeted",
            headline="Target distribution is balanced",
            summary="The positive target count is 2 and the negative target count is 2.",
            claims=[claim],
            evidence_ids=[target_evidence.evidence_id],
            confidence=0.9,
        )
        return NarrativeDraft(
            title="Retail targeted insights",
            executive_summary="The positive target count is 2 and the negative target count is 2.",
            findings=[finding],
            confidence=0.9,
        )

    monkeypatch.setattr(runner, "create_router_agent", lambda: FakeAgent(targeted_route))
    monkeypatch.setattr(runner, "create_writer_agent", lambda: FakeAgent(targeted_writer))

    brief = await run_data_to_text_job(make_targeted_insights_request(FIXTURE_DIR / "retail.csv"))

    assert brief.routes[0].pathway == Pathway.TARGETED_DESCRIPTIVE_INSIGHTS
    assert brief.evidence_pack.metadata["pathway"] == "targeted_descriptive_insights"
    assert any(
        item.title == "Target distribution for actual_churn"
        for item in brief.evidence_pack.evidence
    )
    assert brief.faithfulness_report.violations == []


@pytest.mark.anyio
async def test_run_data_to_text_job_returns_no_answer_when_route_is_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocked validated route returns a no-answer brief with a faithfulness report."""

    install_happy_path_agents(monkeypatch)

    def blocked_routes(_: dict[str, Any]) -> RouterAgentResult:
        route = PathwayRoute(
            route_id="route-blocked",
            question_id="question-1",
            pathway=Pathway.TREND_SUMMARY,
            rationale="Trend requested.",
            confidence=0.9,
        )
        return RouterAgentResult(
            routes=[route],
            candidate_pathways=[Pathway.TREND_SUMMARY],
            rationale="Trend route.",
            confidence=0.9,
        )

    monkeypatch.setattr(runner, "create_router_agent", lambda: FakeAgent(blocked_routes))

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "header_only.csv"))

    assert brief.title == "Unable to produce a faithful data brief"
    assert brief.routes[0].pathway == Pathway.DATA_QUALITY_NO_ANSWER
    assert brief.faithfulness_report is not None
    assert brief.faithfulness_report.summary is not None
    assert brief.metadata["status"] == "blocked_route"


@pytest.mark.anyio
async def test_run_data_to_text_job_retries_router_when_it_overblocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A spurious LLM no-answer route is corrected by an agent retry."""

    install_happy_path_agents(monkeypatch)

    def overblocked_route(_: dict[str, Any]) -> RouterAgentResult:
        route = PathwayRoute(
            route_id="route-overblocked",
            question_id="question-1",
            pathway=Pathway.DATA_QUALITY_NO_ANSWER,
            rationale="Insufficient information provided to route the question.",
            confidence=0.9,
        )
        return RouterAgentResult(
            routes=[route],
            candidate_pathways=[Pathway.DATA_QUALITY_NO_ANSWER],
            rationale="No-answer route.",
            confidence=0.9,
        )

    def corrected_route(_: dict[str, Any]) -> RouterAgentResult:
        route = PathwayRoute(
            route_id="route-corrected",
            question_id="question-1",
            pathway=Pathway.GENERAL_DESCRIPTIVE_SUMMARY,
            rationale="The profile supports a descriptive summary.",
            confidence=0.9,
        )
        return RouterAgentResult(
            routes=[route],
            candidate_pathways=[Pathway.GENERAL_DESCRIPTIVE_SUMMARY],
            rationale="Corrected route.",
            confidence=0.9,
        )

    router_agent = SequenceFakeAgent([overblocked_route, corrected_route])
    monkeypatch.setattr(runner, "create_router_agent", lambda: router_agent)

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "retail.csv"))

    assert brief.title == "Retail revenue brief"
    assert brief.routes[0].pathway == Pathway.GENERAL_DESCRIPTIVE_SUMMARY
    assert len(router_agent.payloads) == 2
    assert "correction_feedback" in router_agent.payloads[1]


@pytest.mark.anyio
async def test_run_data_to_text_job_retries_question_agent_when_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero questions on analyzable data trigger correction instead of a hard-coded fallback."""

    install_happy_path_agents(monkeypatch)

    def empty_questions(_: dict[str, Any]) -> QuestionAgentResult:
        return QuestionAgentResult(questions=[], confidence=0.2)

    def corrected_questions(_: dict[str, Any]) -> QuestionAgentResult:
        question = QuestionSpec(
            question_id="question-corrected",
            question_type=QuestionType.SUMMARY,
            prompt="Summarise this dataset.",
            target_columns=["revenue"],
            confidence=0.9,
        )
        return QuestionAgentResult(questions=[question], confidence=0.9)

    question_agent = SequenceFakeAgent([empty_questions, corrected_questions])
    monkeypatch.setattr(runner, "create_question_agent", lambda: question_agent)

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "retail.csv"))

    assert brief.title == "Retail revenue brief"
    assert brief.questions[0].question_id == "question-corrected"
    assert len(question_agent.payloads) == 2
    assert "correction_feedback" in question_agent.payloads[1]


@pytest.mark.anyio
async def test_run_data_to_text_job_allows_no_question_for_broad_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Broad summaries can route from user intent when no explicit question is needed."""

    install_happy_path_agents(monkeypatch)

    def empty_questions(_: dict[str, Any]) -> QuestionAgentResult:
        return QuestionAgentResult(questions=[], confidence=0.2)

    question_agent = SequenceFakeAgent([empty_questions])
    monkeypatch.setattr(runner, "create_question_agent", lambda: question_agent)

    brief = await run_data_to_text_job(make_broad_summary_request(FIXTURE_DIR / "retail.csv"))

    assert brief.title == "Retail revenue brief"
    assert brief.questions == []
    assert len(question_agent.payloads) == 1
    assert question_agent.payloads[0]["profile_context"]["allowed_columns"] == [
        "order_id",
        "order_date",
        "customer_segment",
        "revenue",
        "order_count",
        "churn_score",
        "actual_churn",
        "feedback",
    ]


@pytest.mark.anyio
async def test_run_data_to_text_job_drops_hallucinated_questions_for_broad_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hallucinated question columns do not block broad summary generation."""

    install_happy_path_agents(monkeypatch)

    def hallucinated_questions(_: dict[str, Any]) -> QuestionAgentResult:
        question = QuestionSpec(
            question_id="gender_distribution_q1",
            question_type=QuestionType.DISTRIBUTION,
            prompt="What is the gender distribution?",
            target_columns=["gender"],
            confidence=0.8,
        )
        return QuestionAgentResult(questions=[question], confidence=0.8)

    monkeypatch.setattr(runner, "create_question_agent", lambda: FakeAgent(hallucinated_questions))

    brief = await run_data_to_text_job(make_broad_summary_request(FIXTURE_DIR / "retail.csv"))

    assert brief.title == "Retail revenue brief"
    assert brief.questions == []


@pytest.mark.anyio
async def test_run_data_to_text_job_retries_question_agent_when_summary_becomes_quality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Summary requests cannot be converted into data-quality-only questions."""

    install_happy_path_agents(monkeypatch)

    def quality_question(_: dict[str, Any]) -> QuestionAgentResult:
        question = QuestionSpec(
            question_id="question-quality",
            question_type=QuestionType.DATA_QUALITY,
            prompt="What is the quality of the data?",
            confidence=0.8,
        )
        return QuestionAgentResult(questions=[question], confidence=0.8)

    def corrected_question(_: dict[str, Any]) -> QuestionAgentResult:
        question = QuestionSpec(
            question_id="question-summary",
            question_type=QuestionType.SUMMARY,
            prompt="Summarise the dataset.",
            target_columns=["revenue"],
            confidence=0.9,
        )
        return QuestionAgentResult(questions=[question], confidence=0.9)

    question_agent = SequenceFakeAgent([quality_question, corrected_question])
    monkeypatch.setattr(runner, "create_question_agent", lambda: question_agent)

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "retail.csv"))

    assert brief.title == "Retail revenue brief"
    assert brief.questions[0].question_id == "question-summary"
    assert len(question_agent.payloads) == 2
    assert "data-quality" in question_agent.payloads[1]["correction_feedback"]


@pytest.mark.anyio
async def test_run_data_to_text_job_blocks_router_route_drift_after_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The router cannot escape supplied pathway candidates after correction."""

    install_happy_path_agents(monkeypatch)

    def drifting_route(_: dict[str, Any]) -> RouterAgentResult:
        route = PathwayRoute(
            route_id="route-drift",
            question_id="question-1",
            pathway=Pathway.TREND_SUMMARY,
            rationale="The dataset has a date column.",
            confidence=0.9,
        )
        return RouterAgentResult(
            routes=[route],
            candidate_pathways=[Pathway.TREND_SUMMARY],
            rationale="Trend route.",
            confidence=0.9,
        )

    router_agent = SequenceFakeAgent([drifting_route, drifting_route])
    monkeypatch.setattr(runner, "create_router_agent", lambda: router_agent)

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "retail.csv"))

    assert brief.title == "Unable to produce a faithful data brief"
    assert brief.metadata["status"] == "agent_contract_failed"
    assert brief.routes[0].pathway == Pathway.DATA_QUALITY_NO_ANSWER
    assert len(router_agent.payloads) == runner.MAX_AGENT_CONTRACT_RETRIES + 1
    assert "outside candidate pathways" in brief.executive_summary


@pytest.mark.anyio
async def test_run_data_to_text_job_normalizes_evidence_aliases_before_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Common LLM citation aliases like E1 are resolved before faithfulness checks."""

    install_happy_path_agents(monkeypatch)

    def alias_writer(_: dict[str, Any]) -> NarrativeDraft:
        claim = NarrativeDraftClaim(
            claim_id="claim-shape",
            text="The dataset has 4 rows.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=["E1"],
            confidence=0.9,
        )
        finding = NarrativeDraftFinding(
            finding_id="finding-shape",
            headline="Dataset size is known",
            summary="The dataset has 4 rows.",
            claims=[claim],
            evidence_ids=["E1"],
            confidence=0.9,
        )
        return NarrativeDraft(
            title="Retail dataset brief",
            executive_summary="The dataset has 4 rows.",
            findings=[finding],
            confidence=0.9,
        )

    monkeypatch.setattr(runner, "create_writer_agent", lambda: FakeAgent(alias_writer))

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "retail.csv"))

    actual_id = brief.evidence_pack.evidence[0].evidence_id
    assert brief.title == "Retail dataset brief"
    assert brief.findings[0].claims[0].evidence_ids == [actual_id]
    assert brief.faithfulness_report.violations == []
    assert brief.faithfulness_report.grounded_claim_rate == 1.0


@pytest.mark.anyio
async def test_run_data_to_text_job_repairs_planning_placeholder_findings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Planner-style finding summaries are blocked and repaired before release."""

    install_happy_path_agents(monkeypatch)
    repair_payloads: list[dict[str, Any]] = []

    def placeholder_writer(payload: dict[str, Any]) -> NarrativeDraft:
        evidence_pack: EvidencePack = payload["evidence_pack"]
        revenue_evidence = next(
            item for item in evidence_pack.evidence if item.title == "Numeric summary for revenue"
        )
        claim = NarrativeDraftClaim(
            claim_id="claim-1",
            text="Revenue mean was 111.4375.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[revenue_evidence.evidence_id],
            confidence=0.9,
        )
        finding = NarrativeDraftFinding(
            finding_id="finding-1",
            headline="Revenue has a measured average",
            summary="Provide a high-level summary of the dataset's revenue.",
            claims=[claim],
            evidence_ids=[revenue_evidence.evidence_id],
            confidence=0.9,
        )
        return NarrativeDraft(
            title="Retail revenue brief",
            executive_summary="Revenue mean was 111.4375.",
            findings=[finding],
            confidence=0.9,
        )

    def repaired_writer(payload: dict[str, Any]) -> NarrativeDraft:
        repair_payloads.append(payload)
        evidence_id = next(
            item["evidence_id"]
            for item in payload["evidence_manifest"]
            if item["title"] == "Numeric summary for revenue"
        )
        claim = NarrativeDraftClaim(
            claim_id="claim-1",
            text="Revenue mean was 111.4375.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[evidence_id],
            confidence=0.9,
        )
        finding = NarrativeDraftFinding(
            finding_id="finding-1",
            headline="Revenue has a measured average",
            summary="Revenue mean was 111.4375.",
            claims=[claim],
            evidence_ids=[evidence_id],
            confidence=0.9,
        )
        return NarrativeDraft(
            title="Retail revenue brief",
            executive_summary="Revenue mean was 111.4375.",
            findings=[finding],
            confidence=0.9,
        )

    monkeypatch.setattr(runner, "create_writer_agent", lambda: FakeAgent(placeholder_writer))
    monkeypatch.setattr(runner, "create_repair_agent", lambda: FakeAgent(repaired_writer))

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "retail.csv"))

    assert brief.findings[0].summary == "Revenue mean was 111.4375."
    assert brief.faithfulness_report.violations == []
    assert repair_payloads
    assert any(
        violation["check_type"] == "narrative_contract"
        for violation in repair_payloads[0]["violations"]
    )


@pytest.mark.anyio
async def test_run_data_to_text_job_verifies_executive_summary_prose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported factual prose in the executive summary is not released."""

    install_happy_path_agents(monkeypatch)
    repair_payloads: list[dict[str, Any]] = []

    def unsupported_summary_writer(payload: dict[str, Any]) -> NarrativeDraft:
        evidence_pack: EvidencePack = payload["evidence_pack"]
        revenue_evidence = next(
            item for item in evidence_pack.evidence if item.title == "Numeric summary for revenue"
        )
        claim = NarrativeDraftClaim(
            claim_id="claim-1",
            text="Revenue mean was 111.4375.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[revenue_evidence.evidence_id],
            confidence=0.9,
        )
        finding = NarrativeDraftFinding(
            finding_id="finding-1",
            headline="Revenue has a measured average",
            summary="Revenue mean was 111.4375.",
            claims=[claim],
            evidence_ids=[revenue_evidence.evidence_id],
            confidence=0.9,
        )
        return NarrativeDraft(
            title="Retail revenue brief",
            executive_summary="National Holidays accounted for 4 rows.",
            findings=[finding],
            confidence=0.9,
        )

    def repaired_summary_writer(payload: dict[str, Any]) -> NarrativeDraft:
        repair_payloads.append(payload)
        evidence_id = next(
            item["evidence_id"]
            for item in payload["evidence_manifest"]
            if item["title"] == "Numeric summary for revenue"
        )
        claim = NarrativeDraftClaim(
            claim_id="claim-1",
            text="Revenue mean was 111.4375.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[evidence_id],
            confidence=0.9,
        )
        finding = NarrativeDraftFinding(
            finding_id="finding-1",
            headline="Revenue has a measured average",
            summary="Revenue mean was 111.4375.",
            claims=[claim],
            evidence_ids=[evidence_id],
            confidence=0.9,
        )
        return NarrativeDraft(
            title="Retail revenue brief",
            executive_summary="Revenue mean was 111.4375.",
            findings=[finding],
            confidence=0.9,
        )

    monkeypatch.setattr(
        runner,
        "create_writer_agent",
        lambda: FakeAgent(unsupported_summary_writer),
    )
    monkeypatch.setattr(runner, "create_repair_agent", lambda: FakeAgent(repaired_summary_writer))

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "retail.csv"))

    assert brief.executive_summary == "Revenue mean was 111.4375."
    assert brief.faithfulness_report.violations == []
    assert repair_payloads
    assert any(
        violation["check_type"] == "entity"
        and "National Holidays" in violation["description"]
        for violation in repair_payloads[0]["violations"]
    )


@pytest.mark.anyio
async def test_run_data_to_text_job_repairs_raw_evidence_key_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw evidence field labels in user-facing narrative are blocked and repaired."""

    install_happy_path_agents(monkeypatch)
    repair_payloads: list[dict[str, Any]] = []

    def raw_key_writer(payload: dict[str, Any]) -> NarrativeDraft:
        evidence_pack: EvidencePack = payload["evidence_pack"]
        date_evidence = next(
            item for item in evidence_pack.evidence if item.title == "Date range for order_date"
        )
        claim = NarrativeDraftClaim(
            claim_id="claim-date",
            text="The date column spans from January 1, 2024 to January 4, 2024.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[date_evidence.evidence_id],
            confidence=0.9,
        )
        finding = NarrativeDraftFinding(
            finding_id="finding-date",
            headline="Date coverage",
            summary=(
                "The date column spans from January 1, 2024 to January 4, 2024 "
                "(min_date: 2024-01-01)."
            ),
            claims=[claim],
            evidence_ids=[date_evidence.evidence_id],
            confidence=0.9,
        )
        return NarrativeDraft(
            title="Retail date brief",
            executive_summary="The date column spans from January 1, 2024 to January 4, 2024.",
            findings=[finding],
            confidence=0.9,
        )

    def repaired_date_writer(payload: dict[str, Any]) -> NarrativeDraft:
        repair_payloads.append(payload)
        evidence_id = next(
            item["evidence_id"]
            for item in payload["evidence_manifest"]
            if item["title"] == "Date range for order_date"
        )
        claim = NarrativeDraftClaim(
            claim_id="claim-date",
            text="The date column spans from January 1, 2024 to January 4, 2024.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[evidence_id],
            confidence=0.9,
        )
        finding = NarrativeDraftFinding(
            finding_id="finding-date",
            headline="Date coverage",
            summary="The date column spans from January 1, 2024 to January 4, 2024.",
            claims=[claim],
            evidence_ids=[evidence_id],
            confidence=0.9,
        )
        return NarrativeDraft(
            title="Retail date brief",
            executive_summary="The date column spans from January 1, 2024 to January 4, 2024.",
            findings=[finding],
            confidence=0.9,
        )

    monkeypatch.setattr(runner, "create_writer_agent", lambda: FakeAgent(raw_key_writer))
    monkeypatch.setattr(runner, "create_repair_agent", lambda: FakeAgent(repaired_date_writer))

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "retail.csv"))

    assert "min_date:" not in brief.findings[0].summary
    assert brief.faithfulness_report.violations == []
    assert repair_payloads
    assert any(
        violation["check_type"] == "narrative_contract"
        and violation["metadata"].get("raw_evidence_keys") == "min_date"
        for violation in repair_payloads[0]["violations"]
    )


@pytest.mark.anyio
async def test_run_data_to_text_job_returns_safe_partial_after_failed_repairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If repair does not resolve violations, the runner returns a safe partial brief."""

    install_happy_path_agents(monkeypatch)

    def hallucinating_writer(payload: dict[str, Any]) -> NarrativeDraft:
        if "evidence_pack" in payload:
            evidence_id = next(
                item.evidence_id
                for item in payload["evidence_pack"].evidence
                if item.title == "Numeric summary for revenue"
            )
        else:
            evidence_id = next(
                item["evidence_id"]
                for item in payload["evidence_manifest"]
                if item["title"] == "Numeric summary for revenue"
            )
        claim = NarrativeDraftClaim(
            claim_id="claim-bad",
            text="Revenue mean was 999.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[evidence_id],
            confidence=0.9,
        )
        finding = NarrativeDraftFinding(
            finding_id="finding-bad",
            headline="Unsupported revenue average",
            summary="Revenue mean was 999.",
            claims=[claim],
            evidence_ids=[evidence_id],
            confidence=0.9,
        )
        return NarrativeDraft(
            title="Bad brief",
            executive_summary="Revenue mean was 999.",
            findings=[finding],
            confidence=0.9,
        )

    def bad_claim_extractor(payload: dict[str, Any]) -> ClaimExtractionResult:
        claims = [claim for finding in payload["findings"] for claim in finding.claims]
        return ClaimExtractionResult(claims=claims, confidence=0.9)

    monkeypatch.setattr(runner, "create_writer_agent", lambda: FakeAgent(hallucinating_writer))
    monkeypatch.setattr(runner, "create_repair_agent", lambda: FakeAgent(hallucinating_writer))
    monkeypatch.setattr(
        runner,
        "create_claim_extractor_agent",
        lambda: FakeAgent(bad_claim_extractor),
    )

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "retail.csv"))

    assert brief.title == "Unable to produce a faithful data brief"
    assert brief.metadata["status"] == "faithfulness_failed"
    assert brief.faithfulness_report.violations
    assert brief.faithfulness_report.grounded_claim_rate == 0.0


@pytest.mark.anyio
async def test_run_data_to_text_job_returns_safe_partial_when_repair_agent_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provider/runtime repair failures fail closed instead of crashing the CLI."""

    install_happy_path_agents(monkeypatch)

    def bad_writer(payload: dict[str, Any]) -> NarrativeDraft:
        evidence_pack: EvidencePack = payload["evidence_pack"]
        revenue_evidence = next(
            item for item in evidence_pack.evidence if item.title == "Numeric summary for revenue"
        )
        claim = NarrativeDraftClaim(
            claim_id="claim-bad",
            text="Revenue mean was 999.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[revenue_evidence.evidence_id],
            confidence=0.9,
        )
        finding = NarrativeDraftFinding(
            finding_id="finding-bad",
            headline="Unsupported revenue average",
            summary="Revenue mean was 999.",
            claims=[claim],
            evidence_ids=[revenue_evidence.evidence_id],
            confidence=0.9,
        )
        return NarrativeDraft(
            title="Bad brief",
            executive_summary="Revenue mean was 999.",
            findings=[finding],
            confidence=0.9,
        )

    def failing_repair(_: dict[str, Any]) -> NarrativeDraft:
        raise RuntimeError("provider disconnected")

    monkeypatch.setattr(runner, "create_writer_agent", lambda: FakeAgent(bad_writer))
    monkeypatch.setattr(runner, "create_repair_agent", lambda: FakeAgent(failing_repair))

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "retail.csv"))

    assert brief.title == "Unable to produce a faithful data brief"
    assert brief.metadata["status"] == "repair_agent_failed"
    assert "Repair agent failed during attempt 1" in brief.executive_summary
    assert brief.faithfulness_report.violations


@pytest.mark.anyio
async def test_run_data_to_text_job_does_not_release_empty_repair_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty or meta repair drafts fail closed instead of being released."""

    install_happy_path_agents(monkeypatch)

    def bad_writer(payload: dict[str, Any]) -> NarrativeDraft:
        evidence_pack: EvidencePack = payload["evidence_pack"]
        revenue_evidence = next(
            item for item in evidence_pack.evidence if item.title == "Numeric summary for revenue"
        )
        claim = NarrativeDraftClaim(
            claim_id="claim-bad",
            text="Revenue mean was 999.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[revenue_evidence.evidence_id],
            confidence=0.9,
        )
        finding = NarrativeDraftFinding(
            finding_id="finding-bad",
            headline="Unsupported revenue average",
            summary="Revenue mean was 999.",
            claims=[claim],
            evidence_ids=[revenue_evidence.evidence_id],
            confidence=0.9,
        )
        return NarrativeDraft(
            title="Bad brief",
            executive_summary="Revenue mean was 999.",
            findings=[finding],
            confidence=0.9,
        )

    def empty_repair(_: dict[str, Any]) -> NarrativeDraft:
        return NarrativeDraft(
            title="Brief Repair Status",
            executive_summary="The brief could not be repaired.",
            findings=[],
            limitations=["Repair process failed."],
            confidence=0.0,
        )

    monkeypatch.setattr(runner, "create_writer_agent", lambda: FakeAgent(bad_writer))
    monkeypatch.setattr(runner, "create_repair_agent", lambda: FakeAgent(empty_repair))

    brief = await run_data_to_text_job(make_request(FIXTURE_DIR / "retail.csv"))

    assert brief.title == "Unable to produce a faithful data brief"
    assert brief.title != "Brief Repair Status"
    assert brief.metadata["status"] == "faithfulness_failed"
