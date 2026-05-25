"""End-to-end orchestration for data-to-text jobs."""

from __future__ import annotations

import inspect
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, TypeVar

from data_to_text_ai.agents import (
    create_claim_extractor_agent,
    create_intake_agent,
    create_planner_agent,
    create_question_agent,
    create_repair_agent,
    create_router_agent,
    create_writer_agent,
)
from data_to_text_ai.agents.claim_extractor_agent import ClaimExtractionResult
from data_to_text_ai.agents.question_agent import QuestionAgentResult
from data_to_text_ai.agents.router_agent import RouterAgentResult
from data_to_text_ai.data.loader import load_csv
from data_to_text_ai.data.profiler import profile_loaded_dataset
from data_to_text_ai.faithfulness.claim_parser import claims_from_findings, parse_claims_from_text
from data_to_text_ai.faithfulness.release_gate import evaluate_release_gate
from data_to_text_ai.faithfulness.verifier import verify_claims
from data_to_text_ai.orchestration.route_validator import validate_route
from data_to_text_ai.orchestration.router_rules import rule_based_route
from data_to_text_ai.pathways.anomaly import generate_anomaly_evidence
from data_to_text_ai.pathways.base import is_empty_profile
from data_to_text_ai.pathways.data_quality import generate_data_quality_evidence
from data_to_text_ai.pathways.descriptive import generate_descriptive_evidence
from data_to_text_ai.pathways.prediction import generate_prediction_evidence
from data_to_text_ai.pathways.segment import generate_segment_evidence
from data_to_text_ai.pathways.targeted import generate_targeted_descriptive_evidence
from data_to_text_ai.pathways.trend import generate_trend_evidence
from data_to_text_ai.schemas.evidence import EvidencePack
from data_to_text_ai.schemas.faithfulness import (
    FaithfulnessReport,
    FaithfulnessViolation,
    FaithfulnessViolationSeverity,
)
from data_to_text_ai.schemas.input import IntakeResult, UserRequest
from data_to_text_ai.schemas.narrative import (
    ExtractedClaim,
    Finding,
    NarrativeDraft,
    NarrativeDraftClaim,
    NarrativeDraftFinding,
    NarrativePlan,
)
from data_to_text_ai.schemas.output import (
    DataQualityReport,
    FinalDataBrief,
    ReproducibilityMetadata,
)
from data_to_text_ai.schemas.profile import DataProfile
from data_to_text_ai.schemas.questions import QuestionSpec, QuestionType
from data_to_text_ai.schemas.routing import Pathway, PathwayRoute

MAX_REPAIR_ATTEMPTS = 5
MAX_AGENT_CONTRACT_RETRIES = 2
T = TypeVar("T")
logger = logging.getLogger(__name__)


class AgentContractError(RuntimeError):
    """Raised when an agent cannot satisfy a required workflow contract."""


async def run_data_to_text_job(request: UserRequest) -> FinalDataBrief:
    """Run the full data-to-text workflow for a user request."""

    dataset_path = _dataset_path(request)
    logger.info("Starting data-to-text job for %s.", request.dataset.filename)
    logger.info("Interpreting the user request.")
    intake = await _run_intake(request)
    logger.info("Loading CSV from %s.", dataset_path)
    loaded = load_csv(dataset_path, dataset_id=request.dataset.dataset_id)
    dataframe = loaded.dataframe
    logger.info(
        "Loaded %s total rows, %s in-memory rows, and %s columns.",
        loaded.full_row_count,
        len(dataframe),
        len(loaded.original_columns),
    )
    if loaded.was_truncated:
        logger.info("The loaded frame was truncated for profiling; full row count was preserved.")
    logger.info("Profiling columns and data quality.")
    profile = profile_loaded_dataset(loaded)
    logger.info(
        "Profile complete: %s rows, %s columns, %.1f%% missing cells.",
        profile.row_count,
        profile.column_count,
        profile.missing_rate * 100,
    )
    if profile.notes:
        logger.info("Profile notes: %s", "; ".join(profile.notes))
    logger.info("Extracting answerable analysis questions.")
    try:
        questions = await _run_question_agent(intake, profile)
    except AgentContractError as exc:
        logger.error("Question agent contract failed: %s", exc)
        route = _contract_failure_route(str(exc), "question-agent-contract")
        evidence_pack = generate_data_quality_evidence(dataframe, profile)
        return _safe_brief(
            request,
            profile,
            [],
            [route],
            evidence_pack,
            reason=str(exc),
            status="agent_contract_failed",
        )
    logger.info("Question extraction produced %s question(s).", len(questions))
    if questions:
        logger.info("Primary question: %s", questions[0].prompt)
    logger.info("Generating deterministic route hints.")
    route_hints = rule_based_route(_routing_message(request), profile)
    logger.info("Route hints: %s.", _format_pathways(route_hints))
    logger.info("Running router agent.")
    try:
        router_result = await _run_router_agent(intake, questions, profile, route_hints)
        candidate_route = _select_route(router_result, route_hints)
    except AgentContractError as exc:
        logger.error("Router agent contract failed: %s", exc)
        route = _contract_failure_route(str(exc), "router-agent-contract")
        evidence_pack = generate_data_quality_evidence(dataframe, profile)
        return _safe_brief(
            request,
            profile,
            questions,
            [route],
            evidence_pack,
            reason=str(exc),
            status="agent_contract_failed",
        )
    validated_route = validate_route(candidate_route, profile)
    logger.info(
        "Validated route: %s (%s).",
        validated_route.pathway.value,
        validated_route.metadata.get("validation_action", "selected"),
    )
    logger.info("Building deterministic evidence for %s.", validated_route.pathway.value)
    evidence_pack = _build_evidence_pack(validated_route.pathway, dataframe, profile)
    logger.info("Evidence pack contains %s evidence slice(s).", len(evidence_pack.evidence))

    if validated_route.pathway == Pathway.DATA_QUALITY_NO_ANSWER:
        logger.warning("Route is blocked: %s", validated_route.rationale)
        return _safe_brief(
            request,
            profile,
            questions,
            [validated_route],
            evidence_pack,
            reason=validated_route.rationale,
            status="blocked_route",
        )

    logger.info("Planning the narrative from evidence IDs.")
    plan = await _run_planner_agent(
        intake,
        questions,
        validated_route,
        profile,
        evidence_pack,
    )
    logger.info("Writing the narrative draft.")
    written_brief = await _run_writer_agent(
        request,
        profile,
        questions,
        validated_route,
        evidence_pack,
        plan,
    )
    written_brief = _attach_runtime_context(
        written_brief,
        request=request,
        profile=profile,
        questions=questions,
        routes=[validated_route],
        evidence_pack=evidence_pack,
    )
    logger.info("Verifying factual claims against evidence.")
    report = await _verify_brief(written_brief, evidence_pack, validated_route, profile)
    gate = evaluate_release_gate(report, require_claims=_route_requires_claims(validated_route))
    _log_faithfulness_report(report)

    repaired_brief = written_brief
    for attempt in range(1, MAX_REPAIR_ATTEMPTS + 1):
        if gate.approved:
            logger.info("Release gate approved the brief.")
            return _attach_report(repaired_brief, gate.report)
        logger.warning(
            "Release gate blocked the draft; starting repair attempt %s of %s.",
            attempt,
            MAX_REPAIR_ATTEMPTS,
        )
        try:
            repaired_brief = await _run_repair_agent(
                repaired_brief,
                gate.report,
                evidence_pack,
                validated_route,
            )
        except Exception as exc:
            reason = f"Repair agent failed during attempt {attempt}: {exc}"
            logger.error(reason)
            return _safe_brief(
                request,
                profile,
                questions,
                [validated_route],
                evidence_pack,
                reason=reason,
                status="repair_agent_failed",
                faithfulness_report=gate.report,
            )
        repaired_brief = _attach_runtime_context(
            repaired_brief,
            request=request,
            profile=profile,
            questions=questions,
            routes=[validated_route],
            evidence_pack=evidence_pack,
        )
        logger.info("Rechecking repaired draft against evidence.")
        report = await _verify_brief(repaired_brief, evidence_pack, validated_route, profile)
        gate = evaluate_release_gate(report, require_claims=_route_requires_claims(validated_route))
        _log_faithfulness_report(report)

    if gate.approved:
        logger.info("Release gate approved the repaired brief.")
        return _attach_report(repaired_brief, gate.report)

    logger.error("Faithfulness verification failed after repair attempts.")
    return _safe_brief(
        request,
        profile,
        questions,
        [validated_route],
        evidence_pack,
        reason="Faithfulness verification failed after repair attempts.",
        status="faithfulness_failed",
        faithfulness_report=gate.report,
    )


async def _run_intake(request: UserRequest) -> IntakeResult:
    result = await _run_agent(create_intake_agent(), {"request": request})
    return _expect_type(result, IntakeResult, "intake agent")


async def _run_question_agent(
    intake: IntakeResult,
    profile: DataProfile,
) -> list[QuestionSpec]:
    agent = create_question_agent()
    payload = {
        "intake": intake,
        "profile": profile,
        "profile_context": _profile_context(profile),
        "question_contract": {
            "allowed_target_columns": [column.column_name for column in profile.columns],
            "unknown_columns_must_not_be_used": True,
            "broad_summary_requests_may_return_no_questions": True,
        },
    }
    result = await _run_agent(
        agent,
        payload,
    )
    question_result = _sanitize_question_result(
        _expect_type(result, QuestionAgentResult, "question agent"),
        profile,
    )
    question_issues = _question_contract_issues(question_result, intake, profile)
    for attempt in range(1, MAX_AGENT_CONTRACT_RETRIES + 1):
        if not question_issues:
            break
        logger.warning(
            "Question agent output needs correction, attempt %s of %s: %s",
            attempt,
            MAX_AGENT_CONTRACT_RETRIES,
            "; ".join(question_issues),
        )
        question_result = await _retry_question_agent(
            agent,
            payload,
            question_result,
            question_issues,
        )
        question_result = _sanitize_question_result(question_result, profile)
        question_issues = _question_contract_issues(question_result, intake, profile)
    if question_issues:
        raise AgentContractError("; ".join(question_issues))
    return question_result.questions


async def _run_router_agent(
    intake: IntakeResult,
    questions: list[QuestionSpec],
    profile: DataProfile,
    route_hints: list[Pathway],
) -> RouterAgentResult:
    agent = create_router_agent()
    payload = {
        "intake": intake,
        "questions": questions,
        "profile": profile,
        "profile_context": _profile_context(profile),
        "candidate_pathways": route_hints,
    }
    result = await _run_agent(
        agent,
        payload,
    )
    router_result = _expect_type(result, RouterAgentResult, "router agent")
    router_issues = _router_contract_issues(router_result, route_hints, profile)
    for attempt in range(1, MAX_AGENT_CONTRACT_RETRIES + 1):
        if not router_issues:
            break
        logger.warning(
            "Router agent output needs correction, attempt %s of %s: %s",
            attempt,
            MAX_AGENT_CONTRACT_RETRIES,
            "; ".join(router_issues),
        )
        router_result = await _retry_router_agent(
            agent,
            payload,
            router_result,
            router_issues,
        )
        router_issues = _router_contract_issues(router_result, route_hints, profile)
    if router_issues:
        raise AgentContractError("; ".join(router_issues))
    return router_result


async def _run_planner_agent(
    intake: IntakeResult,
    questions: list[QuestionSpec],
    route: PathwayRoute,
    profile: DataProfile,
    evidence_pack: EvidencePack,
) -> NarrativePlan:
    result = await _run_agent(
        create_planner_agent(),
        {
            "intake": intake,
            "questions": questions,
            "route": route,
            "profile": profile,
            "profile_context": _profile_context(profile),
            "evidence_pack": evidence_pack,
            "evidence_manifest": _evidence_manifest(evidence_pack),
        },
    )
    return _expect_type(result, NarrativePlan, "planner agent")


async def _run_writer_agent(
    request: UserRequest,
    profile: DataProfile,
    questions: list[QuestionSpec],
    route: PathwayRoute,
    evidence_pack: EvidencePack,
    plan: NarrativePlan,
) -> FinalDataBrief:
    result = await _run_agent(
        create_writer_agent(),
        {
            "request": request,
            "profile": profile,
            "profile_context": _profile_context(profile),
            "questions": questions,
            "route": route,
            "evidence_pack": evidence_pack,
            "evidence_manifest": _evidence_manifest(evidence_pack),
            "plan": plan,
        },
    )
    brief = _final_brief_from_agent_output(
        result,
        request=request,
        profile=profile,
        questions=questions,
        routes=[route],
        evidence_pack=evidence_pack,
        source="writer agent",
    )
    return _normalize_brief_evidence_references(brief, evidence_pack)


async def _run_repair_agent(
    brief: FinalDataBrief,
    report: FaithfulnessReport,
    evidence_pack: EvidencePack,
    route: PathwayRoute,
) -> FinalDataBrief:
    result = await _run_agent(
        create_repair_agent(),
        _repair_payload(brief, report, evidence_pack, route),
    )
    brief = _final_brief_from_agent_output(
        result,
        request=brief.request,
        profile=brief.profile,
        questions=brief.questions,
        routes=brief.routes or [route],
        evidence_pack=evidence_pack,
        source="repair agent",
    )
    return _normalize_brief_evidence_references(brief, evidence_pack)


async def _verify_brief(
    brief: FinalDataBrief,
    evidence_pack: EvidencePack,
    route: PathwayRoute,
    profile: DataProfile,
) -> FaithfulnessReport:
    claims = await _extract_claims(brief, evidence_pack)
    report = verify_claims(claims, evidence_pack, route, profile=profile)
    return _with_narrative_contract_violations(report, brief)


async def _extract_claims(
    brief: FinalDataBrief,
    evidence_pack: EvidencePack,
) -> list[ExtractedClaim]:
    structured_claims = claims_from_findings(brief.findings)
    prose_claims = _prose_claims_from_brief(brief, evidence_pack)
    claims = _dedupe_claims([*structured_claims, *prose_claims])
    if claims:
        logger.info(
            "Using %s structured claim(s) and %s prose claim(s) from the narrative draft.",
            len(structured_claims),
            len(prose_claims),
        )
        return claims

    try:
        result = await _run_agent(
            create_claim_extractor_agent(),
            {
                "title": brief.title,
                "executive_summary": brief.executive_summary,
                "findings": brief.findings,
            },
        )
        extraction = _expect_type(result, ClaimExtractionResult, "claim extractor agent")
        if extraction.claims:
            logger.info(
                "Claim extractor recovered %s claim(s) from unstructured narrative.",
                len(extraction.claims),
            )
            return extraction.claims
    except Exception as exc:
        logger.warning("Claim extractor failed; falling back to text parsing: %s", exc)

    return parse_claims_from_text(f"{brief.title}. {brief.executive_summary}")


def _prose_claims_from_brief(
    brief: FinalDataBrief,
    evidence_pack: EvidencePack,
) -> list[ExtractedClaim]:
    evidence_ids = [evidence.evidence_id for evidence in evidence_pack.evidence]
    claims: list[ExtractedClaim] = []
    claims.extend(
        _prose_claims_from_text(
            "executive_summary",
            brief.executive_summary,
            evidence_ids,
        )
    )
    for finding in brief.findings:
        finding_evidence_ids = _finding_evidence_ids(finding, evidence_ids)
        claims.extend(
            _prose_claims_from_text(
                f"finding:{finding.finding_id}:summary",
                finding.summary,
                finding_evidence_ids,
            )
        )
    for index, limitation in enumerate(brief.limitations, start=1):
        claims.extend(
            _prose_claims_from_text(
                f"limitation:{index}",
                limitation,
                evidence_ids,
            )
        )
    return claims


def _prose_claims_from_text(
    source_field: str,
    text: str,
    fallback_evidence_ids: list[str],
) -> list[ExtractedClaim]:
    claims: list[ExtractedClaim] = []
    for claim in parse_claims_from_text(text):
        evidence_ids = claim.evidence_ids or fallback_evidence_ids
        claims.append(
            claim.model_copy(
                update={
                    "evidence_ids": evidence_ids,
                    "metadata": {**claim.metadata, "source_field": source_field},
                }
            )
        )
    return claims


def _finding_evidence_ids(
    finding: Finding,
    fallback_evidence_ids: list[str],
) -> list[str]:
    if finding.evidence_ids:
        return finding.evidence_ids
    claim_evidence_ids = [
        evidence_id for claim in finding.claims for evidence_id in claim.evidence_ids
    ]
    return _dedupe_strings(claim_evidence_ids) or fallback_evidence_ids


def _dedupe_claims(claims: list[ExtractedClaim]) -> list[ExtractedClaim]:
    seen: set[str] = set()
    deduped: list[ExtractedClaim] = []
    for claim in claims:
        key = _normalize_text_for_matching(claim.text)
        if not key or key in seen:
            continue
        deduped.append(claim)
        seen.add(key)
    return deduped


async def _run_agent(agent: Any, payload: Any) -> Any:
    if hasattr(agent, "run"):
        try:
            if _is_pydantic_ai_agent(agent):
                result = agent.run(_json_prompt(payload))
            else:
                result = agent.run(payload)
        except TypeError:
            result = agent.run(_json_prompt(payload))
    elif callable(agent):
        result = agent(payload)
    else:
        raise TypeError(f"Agent object {agent!r} is not callable and has no run method.")

    if inspect.isawaitable(result):
        result = await result
    return _unwrap_agent_result(result)


def _is_pydantic_ai_agent(agent: Any) -> bool:
    module_name = type(agent).__module__
    return module_name.startswith("pydantic_ai.")


def _unwrap_agent_result(result: Any) -> Any:
    for attribute in ("output", "data", "result"):
        if hasattr(result, attribute):
            return getattr(result, attribute)
    return result


def _expect_type(value: Any, expected_type: type[T], source: str) -> T:
    if isinstance(value, expected_type):
        return value
    raise TypeError(f"{source} returned {type(value).__name__}; expected {expected_type.__name__}.")


def _select_route(
    router_result: RouterAgentResult,
    route_hints: list[Pathway],
) -> PathwayRoute:
    if router_result.routes:
        return router_result.routes[0]
    if _first_answerable_hint(route_hints) is not None:
        raise AgentContractError("Router agent returned no routes for an answerable request.")
    return PathwayRoute(
        route_id="route-router-empty",
        question_id="question-rule-fallback",
        pathway=Pathway.DATA_QUALITY_NO_ANSWER,
        rationale="Router agent returned no routes after correction.",
        confidence=0.0,
        metadata={
            "candidate_pathways": ",".join(pathway.value for pathway in route_hints),
            "selection_action": "router_empty_failed_closed",
        },
    )


def _first_answerable_hint(route_hints: list[Pathway]) -> Pathway | None:
    for pathway in route_hints:
        if pathway != Pathway.DATA_QUALITY_NO_ANSWER:
            return pathway
    return None


def _question_contract_issues(
    result: QuestionAgentResult,
    intake: IntakeResult,
    profile: DataProfile,
) -> list[str]:
    if is_empty_profile(profile):
        return []

    issues: list[str] = []
    if not result.questions:
        if not _is_broad_summary_request(intake):
            issues.append("Question agent returned no questions for an analyzable dataset.")
        return issues

    profile_columns = {column.column_name for column in profile.columns}
    for question in result.questions:
        unknown_columns = sorted(set(question.target_columns) - profile_columns)
        if unknown_columns:
            issues.append(
                "Question "
                f"{question.question_id} references unknown target column(s): "
                f"{', '.join(unknown_columns)}."
            )

    if _is_summary_request(intake) and not any(
        question.question_type == QuestionType.SUMMARY for question in result.questions
    ):
        issues.append("Summary request did not produce a summary QuestionSpec.")

    if (
        not _asks_for_data_quality(intake)
        and not profile.notes
        and all(
            question.question_type == QuestionType.DATA_QUALITY
            for question in result.questions
        )
    ):
        issues.append("Question agent converted a non-quality request into data-quality only.")

    return issues


def _sanitize_question_result(
    result: QuestionAgentResult,
    profile: DataProfile,
) -> QuestionAgentResult:
    profile_columns = {column.column_name for column in profile.columns}
    sanitized_questions: list[QuestionSpec] = []
    dropped_count = 0
    stripped_count = 0

    for question in result.questions:
        valid_target_columns = [
            column for column in question.target_columns if column in profile_columns
        ]
        invalid_target_columns = [
            column for column in question.target_columns if column not in profile_columns
        ]
        if invalid_target_columns:
            stripped_count += len(invalid_target_columns)
        if invalid_target_columns and not valid_target_columns and _question_depends_on_columns(
            question,
            invalid_target_columns,
        ):
            dropped_count += 1
            continue
        sanitized_questions.append(
            question.model_copy(update={"target_columns": valid_target_columns})
        )

    if stripped_count:
        logger.info(
            "Removed %s hallucinated target column reference(s) from question output.",
            stripped_count,
        )
    if dropped_count:
        logger.warning(
            "Dropped %s question(s) that depended only on columns absent from the profile.",
            dropped_count,
        )

    return result.model_copy(update={"questions": sanitized_questions})


def _question_depends_on_columns(
    question: QuestionSpec,
    column_names: list[str],
) -> bool:
    prompt = question.prompt.lower()
    normalized_prompt = _normalize_text_for_matching(question.prompt)
    for column_name in column_names:
        normalized_column = _normalize_text_for_matching(column_name)
        if (
            column_name.lower() in prompt
            or normalized_column in normalized_prompt
            or normalized_column.replace("_", " ") in normalized_prompt.replace("_", " ")
        ):
            return True
    return False


async def _retry_question_agent(
    agent: Any,
    original_payload: dict[str, Any],
    previous_output: QuestionAgentResult,
    issues: list[str],
) -> QuestionAgentResult:
    result = await _run_agent(
        agent,
        {
            **original_payload,
            "previous_output": previous_output,
            "correction_feedback": (
                "The previous QuestionAgentResult violated the workflow contract: "
                f"{'; '.join(issues)} Return at least one relevant, supported QuestionSpec "
                "using only columns present in the profile. For summary or overview requests, "
                "return a summary QuestionSpec instead of a data-quality question unless the "
                "profile has blocking quality issues."
            ),
        },
    )
    return _expect_type(result, QuestionAgentResult, "question agent correction")


def _router_contract_issues(
    result: RouterAgentResult,
    route_hints: list[Pathway],
    profile: DataProfile,
) -> list[str]:
    issues: list[str] = []
    answerable_hint = _first_answerable_hint(route_hints)
    if answerable_hint is None or is_empty_profile(profile):
        return issues
    if not result.routes:
        return ["Router agent returned no routes for an answerable request."]
    route = result.routes[0]
    if route.pathway == Pathway.DATA_QUALITY_NO_ANSWER:
        issues.append("Router agent selected no-answer despite supported candidate pathways.")
    if route.pathway not in route_hints:
        issues.append(
            f"Router agent selected {route.pathway.value}, which is outside candidate pathways: "
            f"{_format_pathways(route_hints)}."
        )
    if (
        route_hints
        and route_hints[0] == Pathway.TARGETED_DESCRIPTIVE_INSIGHTS
        and route.pathway != Pathway.TARGETED_DESCRIPTIVE_INSIGHTS
    ):
        issues.append(
            "Router agent did not select targeted_descriptive_insights even though it was "
            "the highest-ranked supported candidate."
        )
    return issues


async def _retry_router_agent(
    agent: Any,
    original_payload: dict[str, Any],
    previous_output: RouterAgentResult,
    issues: list[str],
) -> RouterAgentResult:
    result = await _run_agent(
        agent,
        {
            **original_payload,
            "previous_output": previous_output,
            "correction_feedback": (
                "Your previous RouterAgentResult violated the workflow contract: "
                f"{'; '.join(issues)} Choose exactly one supported route from "
                "candidate_pathways. Do not choose DATA_QUALITY_NO_ANSWER unless all supplied "
                "candidate pathways are unsupported by the profile."
            ),
        },
    )
    return _expect_type(result, RouterAgentResult, "router agent correction")


def _format_pathways(pathways: list[Pathway]) -> str:
    if not pathways:
        return "none"
    return ", ".join(pathway.value for pathway in pathways)


_SUMMARY_REQUEST_PATTERN = re.compile(r"\b(summarise|summarize|summary|overview)\b", re.I)
_DATA_QUALITY_REQUEST_PATTERN = re.compile(
    r"\b(data quality|quality|missing|missingness|null|duplicate|schema|valid|clean)\b",
    re.I,
)
_NARRATIVE_INSTRUCTION_PATTERN = re.compile(
    r"^\s*(provide|describe|summari[sz]e|explain|compare|discuss|identify|"
    r"outline|analy[sz]e)\b",
    re.I,
)
_RAW_EVIDENCE_KEY_LABEL_PATTERN = re.compile(
    r"\b(?:"
    r"min_date|max_date|min_year|max_year|min_month|max_month|min_day|max_day|"
    r"min_month_name|max_month_name|profile_row_count|profile_column_count|"
    r"dataframe_row_count|dataframe_column_count|dataset_missing_rate|"
    r"warning_\d+_[a-z_]+|top_\d+_[a-z_]+|category_count|top_category_count|"
    r"bin_\d+_[a-z_]+|positive_definition_number_\d+|negative_definition_number_\d+|"
    r"standardized_difference_positive_minus_negative|top_\d+_signed_score|"
    r"non_null_count"
    r")\s*:",
    re.I,
)


def _is_summary_request(intake: IntakeResult) -> bool:
    return bool(_SUMMARY_REQUEST_PATTERN.search(_request_text(intake)))


def _is_broad_summary_request(intake: IntakeResult) -> bool:
    request = intake.request
    return _is_summary_request(intake) and request.question is None


def _asks_for_data_quality(intake: IntakeResult) -> bool:
    return bool(_DATA_QUALITY_REQUEST_PATTERN.search(_request_text(intake)))


def _request_text(intake: IntakeResult) -> str:
    request = intake.request
    return " ".join(
        part
        for part in (request.objective, request.question or "", intake.user_goal)
        if part.strip()
    )


def _profile_context(profile: DataProfile) -> dict[str, Any]:
    columns = [
        {
            "name": column.column_name,
            "semantic_type": column.semantic_type,
            "missing_rate": column.missing_rate,
            "is_likely_metric": bool(column.metadata.get("is_likely_metric")),
            "is_likely_dimension": bool(column.metadata.get("is_likely_dimension")),
            "is_likely_prediction": bool(column.metadata.get("is_likely_prediction")),
            "is_likely_target": bool(column.metadata.get("is_likely_target")),
            "sample_values": column.sample_values[:3],
        }
        for column in profile.columns
    ]
    return {
        "dataset_id": profile.dataset_id,
        "row_count": profile.row_count,
        "column_count": profile.column_count,
        "missing_rate": profile.missing_rate,
        "allowed_columns": [column["name"] for column in columns],
        "columns": columns,
        "notes": profile.notes,
    }


def _normalize_text_for_matching(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _log_faithfulness_report(report: FaithfulnessReport) -> None:
    logger.info(
        "Faithfulness result: %.1f%% grounded claim rate across %s checked claim(s).",
        report.grounded_claim_rate * 100,
        len(report.checked_claim_ids),
    )
    if report.violations:
        logger.warning("Faithfulness found %s violation(s).", len(report.violations))
        check_counts = Counter(
            str(violation.metadata.get("check_type", "unknown"))
            for violation in report.violations
        )
        logger.warning(
            "Violation types: %s.",
            ", ".join(
                f"{check_type}={count}" for check_type, count in sorted(check_counts.items())
            ),
        )
        for violation in report.violations[:3]:
            logger.warning("Violation detail: %s", violation.description)


def _with_narrative_contract_violations(
    report: FaithfulnessReport,
    brief: FinalDataBrief,
) -> FaithfulnessReport:
    violations = _narrative_contract_violations(brief)
    if not violations:
        return report
    summary = report.summary or "Deterministic verification completed."
    return report.model_copy(
        update={
            "violations": [*report.violations, *violations],
            "summary": (
                f"{summary} Narrative contract found {len(violations)} "
                "non-user-facing field(s)."
            ),
            "metadata": {
                **report.metadata,
                "narrative_contract_violations": len(violations),
            },
        }
    )


def _narrative_contract_violations(brief: FinalDataBrief) -> list[FaithfulnessViolation]:
    violations: list[FaithfulnessViolation] = []
    fields = [
        ("executive_summary", brief.executive_summary),
        *[
            (f"finding:{finding.finding_id}:headline", finding.headline)
            for finding in brief.findings
        ],
        *[
            (f"finding:{finding.finding_id}:summary", finding.summary)
            for finding in brief.findings
        ],
    ]
    for field_ref, text in fields:
        field_id = _normalize_text_for_matching(field_ref)
        if _looks_like_planning_instruction(text):
            violations.append(
                _narrative_contract_violation(
                    field_id,
                    field_ref,
                    description=(
                        "Narrative field appears to contain a planning instruction rather "
                        f"than user-facing finding text: {field_ref}."
                    ),
                    suggested_fix=(
                        "Rewrite the field as evidence-backed user-facing narrative text, "
                        "or remove it if the evidence is insufficient."
                    ),
                    issue="planning_instruction",
                )
            )
        leaked_keys = _raw_evidence_key_labels(text)
        if leaked_keys:
            violations.append(
                _narrative_contract_violation(
                    field_id,
                    field_ref,
                    description=(
                        "Narrative field exposes raw evidence field label(s) instead of "
                        f"user-facing prose: {', '.join(leaked_keys)}."
                    ),
                    suggested_fix=(
                        "Rewrite raw evidence keys as natural language, preserving only "
                        "the evidence-backed values needed by the reader."
                    ),
                    issue="raw_evidence_key_label",
                    metadata={"raw_evidence_keys": ", ".join(leaked_keys)},
                )
            )
    return violations


def _narrative_contract_violation(
    field_id: str,
    field_ref: str,
    *,
    description: str,
    suggested_fix: str,
    issue: str,
    metadata: dict[str, str | int | float | bool | None] | None = None,
) -> FaithfulnessViolation:
    return FaithfulnessViolation(
        violation_id=f"violation-narrative-contract-{issue}-{field_id}",
        claim_id=f"narrative_contract_{issue}_{field_id}",
        severity=FaithfulnessViolationSeverity.ERROR,
        description=description,
        suggested_fix=suggested_fix,
        metadata={
            "check_type": "narrative_contract",
            "field": field_ref,
            "issue": issue,
            **(metadata or {}),
        },
    )


def _looks_like_planning_instruction(text: str) -> bool:
    stripped = text.strip()
    return len(stripped.split()) >= 3 and bool(_NARRATIVE_INSTRUCTION_PATTERN.search(stripped))


def _raw_evidence_key_labels(text: str) -> list[str]:
    return _dedupe_strings(
        [
            match.group(0).rstrip(":").strip()
            for match in _RAW_EVIDENCE_KEY_LABEL_PATTERN.finditer(text)
        ]
    )


def _route_requires_claims(route: PathwayRoute) -> bool:
    return route.pathway != Pathway.DATA_QUALITY_NO_ANSWER


def _build_evidence_pack(
    pathway: Pathway,
    dataframe: Any,
    profile: DataProfile,
) -> EvidencePack:
    if pathway in {Pathway.DATA_QUALITY_NO_ANSWER, Pathway.DATA_QUALITY}:
        return generate_data_quality_evidence(dataframe, profile)
    if pathway == Pathway.TARGETED_DESCRIPTIVE_INSIGHTS:
        return generate_targeted_descriptive_evidence(dataframe, profile)
    if pathway in {Pathway.TREND_SUMMARY, Pathway.FORECAST_NARRATIVE, Pathway.TREND}:
        return generate_trend_evidence(dataframe, profile)
    if pathway in {Pathway.SEGMENT_COMPARISON, Pathway.COMPARISON}:
        return generate_segment_evidence(dataframe, profile)
    if pathway in {Pathway.ANOMALY_EXPLANATION, Pathway.ANOMALY}:
        return generate_anomaly_evidence(dataframe, profile)
    if pathway == Pathway.PASSIVE_PREDICTION_COMMENTARY:
        return generate_prediction_evidence(dataframe, profile)
    return generate_descriptive_evidence(dataframe, profile)


def _safe_brief(
    request: UserRequest,
    profile: DataProfile,
    questions: list[QuestionSpec],
    routes: list[PathwayRoute],
    evidence_pack: EvidencePack,
    *,
    reason: str,
    status: str,
    faithfulness_report: FaithfulnessReport | None = None,
) -> FinalDataBrief:
    report = faithfulness_report or FaithfulnessReport(
        report_id=f"faithfulness-{request.request_id}-{status}",
        checked_claim_ids=[],
        violations=[],
        grounded_claim_rate=1.0,
        summary=f"No narrative claims returned. Reason: {reason}",
        metadata={"status": status},
    )
    return FinalDataBrief(
        brief_id=f"brief-{request.request_id}-{status}",
        request=request,
        profile=profile,
        questions=questions,
        routes=routes,
        findings=[],
        evidence_pack=evidence_pack,
        faithfulness_report=report,
        data_quality_report=_data_quality_report(profile),
        reproducibility=_reproducibility(request, status=status),
        title="Unable to produce a faithful data brief",
        executive_summary=reason,
        limitations=[reason],
        confidence=0.0,
        metadata={"status": status},
    )


def _contract_failure_route(reason: str, route_id: str) -> PathwayRoute:
    return PathwayRoute(
        route_id=route_id,
        question_id="agent-contract",
        pathway=Pathway.DATA_QUALITY_NO_ANSWER,
        rationale=reason,
        confidence=0.0,
        metadata={
            "validation_action": "blocked",
            "validation_reason": reason,
            "agent_contract_failure": True,
        },
    )


def _final_brief_from_agent_output(
    value: Any,
    *,
    request: UserRequest,
    profile: DataProfile | None,
    questions: list[QuestionSpec],
    routes: list[PathwayRoute],
    evidence_pack: EvidencePack,
    source: str,
) -> FinalDataBrief:
    if isinstance(value, FinalDataBrief):
        return value

    draft = _expect_type(value, NarrativeDraft, source)
    title = _required_text(draft.title, "Data brief")
    executive_summary = _required_text(draft.executive_summary, title)
    findings = [
        _finding_from_draft(index, finding)
        for index, finding in enumerate(draft.findings, start=1)
        if _required_text(finding.summary, "")
    ]
    return FinalDataBrief(
        brief_id=f"brief-{request.request_id}-draft",
        request=request,
        profile=profile,
        questions=questions,
        routes=routes,
        findings=findings,
        evidence_pack=evidence_pack,
        faithfulness_report=FaithfulnessReport(
            report_id=f"faithfulness-{request.request_id}-pending",
            checked_claim_ids=[],
            violations=[],
            grounded_claim_rate=1.0,
            summary="Pending deterministic verification.",
        ),
        data_quality_report=_data_quality_report(profile)
        if profile is not None
        else _fallback_data_quality_report(request),
        reproducibility=_reproducibility(request, status="generated"),
        title=title,
        executive_summary=executive_summary,
        limitations=_non_empty_strings(draft.limitations),
        confidence=_confidence(draft.confidence),
        metadata=draft.metadata,
    )


def _finding_from_draft(index: int, draft: NarrativeDraftFinding) -> Finding:
    fallback_id = f"finding-{index}"
    claims = [
        _claim_from_draft(claim_index, claim)
        for claim_index, claim in enumerate(draft.claims, start=1)
        if _required_text(claim.text, "")
    ]
    evidence_ids = _non_empty_strings(draft.evidence_ids)
    if not evidence_ids:
        evidence_ids = [
            evidence_id for claim in claims for evidence_id in claim.evidence_ids
        ]
    return Finding(
        finding_id=_required_text(draft.finding_id, fallback_id),
        headline=_required_text(draft.headline, f"Finding {index}"),
        summary=_required_text(draft.summary, draft.headline or f"Finding {index}"),
        claims=claims,
        evidence_ids=evidence_ids,
        confidence=_confidence(draft.confidence),
        limitations=_non_empty_strings(draft.limitations),
        metadata=draft.metadata,
    )


def _claim_from_draft(index: int, draft: NarrativeDraftClaim) -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=_required_text(draft.claim_id, f"claim-{index}"),
        text=_required_text(draft.text, f"Claim {index}"),
        claim_type=draft.claim_type,
        evidence_ids=_non_empty_strings(draft.evidence_ids),
        confidence=_confidence(draft.confidence),
        metadata=draft.metadata,
    )


def _normalize_brief_evidence_references(
    brief: FinalDataBrief,
    evidence_pack: EvidencePack,
) -> FinalDataBrief:
    reference_map = _evidence_reference_map(evidence_pack)
    changed_count = 0
    normalized_findings: list[Finding] = []

    for finding in brief.findings:
        finding_evidence_ids, finding_changed = _normalize_evidence_ids(
            finding.evidence_ids,
            reference_map,
        )
        changed_count += finding_changed

        normalized_claims: list[ExtractedClaim] = []
        for claim in finding.claims:
            claim_evidence_ids, claim_changed = _normalize_evidence_ids(
                claim.evidence_ids,
                reference_map,
            )
            changed_count += claim_changed
            normalized_claims.append(
                claim.model_copy(update={"evidence_ids": claim_evidence_ids})
            )

        if not finding_evidence_ids:
            finding_evidence_ids = [
                evidence_id
                for claim in normalized_claims
                for evidence_id in claim.evidence_ids
            ]

        normalized_findings.append(
            finding.model_copy(
                update={
                    "claims": normalized_claims,
                    "evidence_ids": _dedupe_strings(finding_evidence_ids),
                }
            )
        )

    if changed_count:
        logger.debug(
            "Normalized %s evidence reference alias(es) to generated evidence IDs.",
            changed_count,
        )
    return brief.model_copy(update={"findings": normalized_findings})


def _normalize_evidence_ids(
    evidence_ids: list[str],
    reference_map: dict[str, str],
) -> tuple[list[str], int]:
    normalized: list[str] = []
    changed_count = 0
    for evidence_id in evidence_ids:
        stripped = evidence_id.strip()
        mapped = reference_map.get(_evidence_reference_key(stripped), stripped)
        if mapped != stripped:
            changed_count += 1
        normalized.append(mapped)
    return _dedupe_strings(normalized), changed_count


def _evidence_reference_map(evidence_pack: EvidencePack) -> dict[str, str]:
    reference_map: dict[str, str] = {}
    for index, evidence in enumerate(evidence_pack.evidence, start=1):
        actual_id = evidence.evidence_id
        alias = str(evidence.metadata.get("evidence_alias") or f"E{index}")
        references = {
            actual_id,
            alias,
            f"E{index}",
            f"E{index:02d}",
            f"E{index:03d}",
            f"EID{index}",
            f"EID{index:02d}",
            f"EID{index:03d}",
            f"evidence_{index}",
            f"evidence-{index}",
            f"evidence {index}",
        }
        for reference in references:
            reference_map[_evidence_reference_key(reference)] = actual_id
    return reference_map


def _evidence_reference_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _dedupe_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value and value not in seen:
            deduped.append(value)
            seen.add(value)
    return deduped


def _repair_payload(
    brief: FinalDataBrief,
    report: FaithfulnessReport,
    evidence_pack: EvidencePack,
    route: PathwayRoute,
) -> dict[str, Any]:
    return {
        "failed_draft": {
            "title": brief.title,
            "executive_summary": brief.executive_summary,
            "findings": [_jsonable(finding) for finding in brief.findings],
            "limitations": brief.limitations,
        },
        "faithfulness_summary": report.summary,
        "violations": [
            {
                "claim_id": violation.claim_id,
                "severity": violation.severity.value,
                "check_type": violation.metadata.get("check_type"),
                "description": violation.description,
                "suggested_fix": violation.suggested_fix,
                "evidence_id": violation.evidence_id,
                "metadata": violation.metadata,
            }
            for violation in report.violations
        ],
        "evidence_manifest": _evidence_manifest(evidence_pack),
        "route": _jsonable(route),
        "contract": {
            "return_type": "NarrativeDraft",
            "allowed_evidence_ids": [evidence.evidence_id for evidence in evidence_pack.evidence],
            "allowed_evidence_aliases": [
                str(evidence.metadata.get("evidence_alias") or f"E{index}")
                for index, evidence in enumerate(evidence_pack.evidence, start=1)
            ],
            "must_be_user_facing": True,
            "must_not_discuss_repair_process": True,
        },
    }


def _evidence_manifest(evidence_pack: EvidencePack) -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "alias": str(evidence.metadata.get("evidence_alias") or f"E{index}"),
            "evidence_id": evidence.evidence_id,
            "kind": evidence.kind.value,
            "title": evidence.title,
            "source_columns": evidence.source_columns,
            "row_count": evidence.row_count,
            "calculation": evidence.calculation,
            "caveats": evidence.caveats,
            "values": evidence.values,
        }
        for index, evidence in enumerate(evidence_pack.evidence, start=1)
    ]


def _fallback_data_quality_report(request: UserRequest) -> DataQualityReport:
    return DataQualityReport(
        report_id=f"quality-{request.dataset.dataset_id}",
        dataset_id=request.dataset.dataset_id,
        row_count=0,
        column_count=0,
        missing_rate=0.0,
    )


def _attach_runtime_context(
    brief: FinalDataBrief,
    *,
    request: UserRequest,
    profile: DataProfile,
    questions: list[QuestionSpec],
    routes: list[PathwayRoute],
    evidence_pack: EvidencePack,
) -> FinalDataBrief:
    return brief.model_copy(
        update={
            "request": request,
            "profile": profile,
            "questions": questions,
            "routes": routes,
            "evidence_pack": evidence_pack,
            "data_quality_report": _data_quality_report(profile),
            "reproducibility": _reproducibility(request, status="generated"),
        }
    )


def _attach_report(brief: FinalDataBrief, report: FaithfulnessReport) -> FinalDataBrief:
    return brief.model_copy(update={"faithfulness_report": report})


def _data_quality_report(profile: DataProfile) -> DataQualityReport:
    return DataQualityReport(
        report_id=f"quality-{profile.dataset_id}",
        dataset_id=profile.dataset_id,
        row_count=profile.row_count,
        column_count=profile.column_count,
        missing_rate=profile.missing_rate,
        issues=profile.notes,
        warnings=[warning for column in profile.columns for warning in column.warnings],
    )


def _required_text(value: str, fallback: str) -> str:
    stripped = value.strip()
    if stripped:
        return stripped
    return fallback


def _non_empty_strings(values: list[str]) -> list[str]:
    return [value.strip() for value in values if value.strip()]


def _confidence(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def _reproducibility(request: UserRequest, *, status: str) -> ReproducibilityMetadata:
    model_name = request.metadata.get("model_name")
    return ReproducibilityMetadata(
        run_id=f"run-{request.request_id}-{status}",
        dataset_id=request.dataset.dataset_id,
        model_name=str(model_name) if model_name else None,
        prompt_version="v1",
        metadata={"status": status},
    )


def _dataset_path(request: UserRequest) -> Path:
    source_uri = request.dataset.source_uri or str(request.dataset.metadata.get("path") or "")
    if source_uri.startswith("file://"):
        source_uri = source_uri.removeprefix("file://")
    if source_uri:
        return Path(source_uri)
    return Path(request.dataset.filename)


def _routing_message(request: UserRequest) -> str:
    parts = [request.objective]
    if request.question:
        parts.append(request.question)
    return " ".join(parts)


def _json_prompt(payload: Any) -> str:
    return json.dumps(_jsonable(payload), sort_keys=True, default=str)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    return value
