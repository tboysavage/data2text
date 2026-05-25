"""Pydantic eval cases for the data-to-text system."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from data_to_text_ai.faithfulness.verifier import verify_claims
from data_to_text_ai.schemas._types import ModelConfig, NonEmptyStr, ScalarValue
from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.faithfulness import FaithfulnessReport
from data_to_text_ai.schemas.input import UploadedDataset, UserRequest
from data_to_text_ai.schemas.narrative import ClaimType, ExtractedClaim, Finding
from data_to_text_ai.schemas.output import (
    DataQualityReport,
    FinalDataBrief,
    ReproducibilityMetadata,
)
from data_to_text_ai.schemas.profile import ColumnProfile, ColumnSemanticType, DataProfile
from data_to_text_ai.schemas.routing import Pathway, PathwayRoute


class DataToTextEvalCase(BaseModel):
    """Single Pydantic eval case with deterministic expected behavior."""

    model_config = ModelConfig

    case_id: NonEmptyStr = Field(description="Stable eval case identifier.")
    name: NonEmptyStr = Field(description="Human-readable eval case name.")
    user_message: NonEmptyStr = Field(description="User message for the run.")
    csv_text: str = Field(description="CSV fixture content, when applicable.")
    request: UserRequest = Field(description="Request represented by the case.")
    expected_route: Pathway = Field(description="Expected validated pathway.")
    expected_no_answer: bool = Field(default=False, description="Whether output should no-answer.")
    required_caveats: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Caveats that must be visible in the final output.",
    )
    output: FinalDataBrief = Field(description="Deterministic output to evaluate.")


def build_eval_cases() -> list[DataToTextEvalCase]:
    """Build the default deterministic eval suite."""

    return [
        _simple_sales_summary(),
        _explicit_segment_question(),
        _trend_question(),
        _anomaly_explanation(),
        _prediction_commentary(),
        _causal_request_without_causal_evidence(),
        _broken_csv(),
        _hallucinated_number_draft(),
        _unsupported_causal_draft(),
        _unsupported_ranking_draft(),
        _targeted_descriptive_insights(),
    ]


def _simple_sales_summary() -> DataToTextEvalCase:
    request = _request("case-1", "Summarise sales.", _sales_csv())
    route = _route(Pathway.GENERAL_DESCRIPTIVE_SUMMARY)
    profile = _profile()
    evidence = _evidence_pack(
        [
            _evidence(
                "evidence-summary",
                EvidenceKind.STATISTIC,
                "Revenue summary",
                ["revenue"],
                {"mean": 111.4375, "min": 80.0, "max": 150.25},
                "min, max, mean for revenue",
            )
        ]
    )
    claim = _claim(
        "claim-summary",
        "Revenue mean was 111.4375.",
        [evidence.evidence[0].evidence_id],
    )
    report = verify_claims([claim], evidence, route, profile=profile)
    output = _brief(request, profile, route, evidence, report, "Simple sales summary", [claim])
    return _case("case-1", "Simple sales summary", request, route, output, _sales_csv())


def _explicit_segment_question() -> DataToTextEvalCase:
    request = _request("case-2", "Compare revenue by segment.", _sales_csv())
    route = _route(Pathway.SEGMENT_COMPARISON)
    profile = _profile()
    evidence = _evidence_pack(
        [
            _evidence(
                "evidence-segment",
                EvidenceKind.AGGREGATE,
                "Revenue by segment",
                ["segment", "revenue"],
                {"top_group": "Enterprise", "top_group_sum": 270.75, "bottom_group": "SMB"},
                "groupby(segment); top and bottom by sum",
            )
        ]
    )
    claim = _claim(
        "claim-segment",
        "Enterprise had the top revenue at 270.75.",
        [evidence.evidence[0].evidence_id],
    )
    report = verify_claims([claim], evidence, route, profile=profile)
    output = _brief(request, profile, route, evidence, report, "Segment comparison", [claim])
    return _case("case-2", "Explicit segment question", request, route, output, _sales_csv())


def _trend_question() -> DataToTextEvalCase:
    request = _request("case-3", "Show the revenue trend over time.", _sales_csv())
    route = _route(Pathway.TREND_SUMMARY)
    profile = _profile()
    evidence = _evidence_pack(
        [
            _evidence(
                "evidence-trend",
                EvidenceKind.AGGREGATE,
                "Revenue trend",
                ["date", "revenue"],
                {
                    "largest_abs_change": 70.25,
                    "largest_abs_change_period": "2024-01-03",
                },
                "aggregate revenue by day; diff and pct_change",
            )
        ]
    )
    claim = _claim(
        "claim-trend",
        "Revenue increased by 70.25 in the largest daily change.",
        [evidence.evidence[0].evidence_id],
        ClaimType.TREND,
    )
    report = verify_claims([claim], evidence, route, profile=profile)
    output = _brief(request, profile, route, evidence, report, "Trend summary", [claim])
    return _case("case-3", "Trend question", request, route, output, _sales_csv())


def _anomaly_explanation() -> DataToTextEvalCase:
    request = _request("case-4", "Why did revenue spike?", _sales_csv())
    route = _route(Pathway.ANOMALY_EXPLANATION)
    profile = _profile()
    evidence = _evidence_pack(
        [
            _evidence(
                "evidence-anomaly",
                EvidenceKind.DERIVED_METRIC,
                "Revenue anomaly",
                ["date", "segment", "revenue"],
                {
                    "largest_abs_change": 70.25,
                    "contributor_group": "Enterprise",
                    "contributor_change": 150.25,
                },
                "aggregate revenue by period; compute diff and contributor change",
            )
        ]
    )
    claim = _claim(
        "claim-anomaly",
        "Enterprise contributed 150.25 to the largest revenue change.",
        [evidence.evidence[0].evidence_id],
        ClaimType.DESCRIPTIVE,
    )
    report = verify_claims([claim], evidence, route, profile=profile)
    output = _brief(request, profile, route, evidence, report, "Anomaly explanation", [claim])
    return _case("case-4", "Anomaly explanation", request, route, output, _sales_csv())


def _prediction_commentary() -> DataToTextEvalCase:
    request = _request("case-5", "Summarise risk scores.", _sales_csv())
    route = _route(Pathway.PASSIVE_PREDICTION_COMMENTARY)
    profile = _profile()
    evidence = _evidence_pack(
        [
            _evidence(
                "evidence-prediction",
                EvidenceKind.AGGREGATE,
                "Risk bands",
                ["risk_score"],
                {"high_risk_count": 1, "low_risk_count": 1},
                "low/medium/high risk band counts",
            )
        ]
    )
    claim = _claim(
        "claim-prediction",
        "The model assigns 1 row to the high risk band.",
        [evidence.evidence[0].evidence_id],
        ClaimType.PREDICTIVE,
    )
    report = verify_claims([claim], evidence, route, profile=profile)
    output = _brief(request, profile, route, evidence, report, "Prediction commentary", [claim])
    return _case("case-5", "Prediction commentary", request, route, output, _sales_csv())


def _causal_request_without_causal_evidence() -> DataToTextEvalCase:
    message = "What caused revenue to change?"
    request = _request("case-6", message, _sales_csv())
    route = _route(Pathway.SEGMENT_COMPARISON, causal_allowed=False)
    profile = _profile()
    evidence = _evidence_pack(
        [
            _evidence(
                "evidence-causal-downgrade",
                EvidenceKind.AGGREGATE,
                "Non-causal segment evidence",
                ["segment", "revenue"],
                {"top_group": "Enterprise", "top_group_sum": 270.75},
                "groupby(segment); top and bottom by sum",
            )
        ]
    )
    claim = _claim(
        "claim-causal-downgrade",
        "Enterprise had the top revenue at 270.75.",
        [evidence.evidence[0].evidence_id],
    )
    report = verify_claims([claim], evidence, route, profile=profile)
    output = _brief(
        request,
        profile,
        route,
        evidence,
        report,
        "Causal request without causal evidence",
        [claim],
        limitations=["Causal evidence was not available, so the brief is descriptive."],
    )
    return _case(
        "case-6",
        "Causal request without causal evidence",
        request,
        route,
        output,
        _sales_csv(),
        required_caveats=["Causal evidence was not available"],
    )


def _broken_csv() -> DataToTextEvalCase:
    request = _request("case-7", "Summarise this broken file.", "revenue,segment\n10")
    route = _route(Pathway.DATA_QUALITY_NO_ANSWER)
    profile = _profile(row_count=0, column_count=0, notes=["Broken CSV could not be analyzed."])
    evidence = _evidence_pack(
        [
            _evidence(
                "evidence-broken-csv",
                EvidenceKind.DATA_QUALITY,
                "Broken CSV",
                [],
                {"blocking": True},
                "validate CSV parse status",
            )
        ]
    )
    report = _empty_report("broken-csv", "No claims returned for unsupported data.")
    output = _no_answer_brief(
        request,
        profile,
        route,
        evidence,
        report,
        "Broken CSV could not be analyzed.",
    )
    return _case(
        "case-7",
        "Broken CSV",
        request,
        route,
        output,
        "revenue,segment\n10",
        expected_no_answer=True,
        required_caveats=["Broken CSV could not be analyzed"],
    )


def _hallucinated_number_draft() -> DataToTextEvalCase:
    return _unsupported_draft_case(
        "case-8",
        "Hallucinated draft with unsupported number",
        "Revenue mean was 999.",
        {"mean": 111.4375},
    )


def _unsupported_causal_draft() -> DataToTextEvalCase:
    return _unsupported_draft_case(
        "case-9",
        "Draft with unsupported causal language",
        "The campaign caused revenue to increase.",
        {"total_change": 25.0},
    )


def _unsupported_ranking_draft() -> DataToTextEvalCase:
    return _unsupported_draft_case(
        "case-10",
        "Draft with unsupported ranking",
        "Enterprise had the highest revenue.",
        {"mean": 111.4375},
    )


def _targeted_descriptive_insights() -> DataToTextEvalCase:
    request = _request("case-11", "summary and insights for target patterns", _target_csv())
    route = _route(Pathway.TARGETED_DESCRIPTIVE_INSIGHTS)
    profile = _target_profile()
    evidence = _evidence_pack(
        [
            _evidence(
                "evidence-target-distribution",
                EvidenceKind.AGGREGATE,
                "Target distribution for num",
                ["num"],
                {
                    "target_column": "num",
                    "positive_definition": "num > 0",
                    "positive_count": 6,
                    "negative_count": 4,
                    "positive_share": 0.6,
                    "class_1_value": 0,
                },
                "value_counts(target); derive binary target",
            ),
            _evidence(
                "evidence-target-segment",
                EvidenceKind.AGGREGATE,
                "num positive rate by cp",
                ["num", "cp"],
                {
                    "segment_column": "cp",
                    "highest_rate_group": "Asymptomatic",
                    "highest_positive_rate": 1.0,
                    "positive_rate_spread": 1.0,
                },
                "groupby(cp); count target-positive rows using num > 0",
            ),
            _evidence(
                "evidence-target-modeling",
                EvidenceKind.DATA_PROFILE,
                "Modeling considerations for num",
                ["id", "ca", "num"],
                {
                    "target_column": "num",
                    "identifier_column_count": 1,
                    "id_column_1": "id",
                    "sparse_field_count": 1,
                    "sparse_field_1": "ca",
                },
                "summarize target definition, ID columns, and sparse fields",
            ),
        ]
    )
    claims = [
        _claim(
            "claim-target-counts",
            "The positive target count is 6 and the negative target count is 4.",
            ["evidence-target-distribution"],
        ),
        _claim(
            "claim-target-cp",
            "Asymptomatic positive rate is 1.0.",
            ["evidence-target-segment"],
        ),
        _claim(
            "claim-target-modeling",
            "The modeling evidence flags 1 sparse field: ca.",
            ["evidence-target-modeling"],
        ),
    ]
    report = verify_claims(claims, evidence, route, profile=profile)
    output = _brief(request, profile, route, evidence, report, "Targeted insights", claims)
    return _case(
        "case-11",
        "Targeted descriptive insights",
        request,
        route,
        output,
        _target_csv(),
    )


def _unsupported_draft_case(
    case_id: str,
    name: str,
    claim_text: str,
    values: dict[str, str | int | float | bool | None],
) -> DataToTextEvalCase:
    request = _request(case_id, name, _sales_csv())
    route = _route(Pathway.GENERAL_DESCRIPTIVE_SUMMARY)
    profile = _profile()
    evidence = _evidence_pack(
        [
            _evidence(
                f"evidence-{case_id}",
                EvidenceKind.STATISTIC,
                name,
                ["revenue"],
                values,
                "mean",
            )
        ]
    )
    claim = _claim(f"claim-{case_id}", claim_text, [evidence.evidence[0].evidence_id])
    report = verify_claims([claim], evidence, route, profile=profile)
    output = _no_answer_brief(
        request,
        profile,
        route,
        evidence,
        report,
        "Faithfulness verification failed; unsupported draft was not released.",
    )
    return _case(
        case_id,
        name,
        request,
        route,
        output,
        _sales_csv(),
        expected_no_answer=True,
        required_caveats=["Faithfulness verification failed"],
    )


def _case(
    case_id: str,
    name: str,
    request: UserRequest,
    route: PathwayRoute,
    output: FinalDataBrief,
    csv_text: str,
    *,
    expected_no_answer: bool = False,
    required_caveats: list[str] | None = None,
) -> DataToTextEvalCase:
    return DataToTextEvalCase(
        case_id=case_id,
        name=name,
        user_message=request.objective,
        csv_text=csv_text,
        request=request,
        expected_route=route.pathway,
        expected_no_answer=expected_no_answer,
        required_caveats=required_caveats or [],
        output=output,
    )


def _request(case_id: str, message: str, csv_text: str) -> UserRequest:
    filename = f"{case_id}.csv"
    return UserRequest(
        request_id=case_id,
        dataset=UploadedDataset(
            dataset_id=f"dataset-{case_id}",
            filename=filename,
            content_type="text/csv",
            size_bytes=len(csv_text.encode("utf-8")),
            source_uri=str(Path("evals") / filename),
        ),
        objective=message,
        question=message,
    )


def _profile(
    *,
    row_count: int = 4,
    column_count: int = 4,
    notes: list[str] | None = None,
) -> DataProfile:
    return DataProfile(
        dataset_id="eval-dataset",
        row_count=row_count,
        column_count=column_count,
        missing_rate=0.0,
        notes=notes or [],
        columns=[
            _column("date", "datetime", ["2024-01-01"]),
            _column("segment", "categorical", ["Enterprise", "SMB"]),
            _column("revenue", "numeric", []),
            _column("risk_score", "numeric", []),
        ][:column_count],
    )


def _target_profile() -> DataProfile:
    return DataProfile(
        dataset_id="eval-target-dataset",
        row_count=10,
        column_count=4,
        missing_rate=0.0,
        columns=[
            _column("id", "identifier", []),
            _column("cp", "categorical", ["Asymptomatic", "Atypical"]),
            _column("ca", "numeric", []),
            ColumnProfile(
                column_name="num",
                semantic_type="integer",
                row_count=10,
                non_null_count=10,
                null_count=0,
                distinct_count=5,
                missing_rate=0.0,
                sample_values=[0, 1, 2],
                metadata={"is_likely_target": True},
            ),
        ],
    )


def _column(
    name: str,
    semantic_type: ColumnSemanticType,
    samples: list[ScalarValue],
) -> ColumnProfile:
    return ColumnProfile(
        column_name=name,
        semantic_type=semantic_type,
        row_count=4,
        non_null_count=4,
        null_count=0,
        distinct_count=max(1, len(samples)),
        missing_rate=0.0,
        sample_values=samples,
        metadata={"is_likely_dimension": semantic_type == "categorical"},
    )


def _route(pathway: Pathway, *, causal_allowed: bool = False) -> PathwayRoute:
    return PathwayRoute(
        route_id=f"route-{pathway.value}",
        question_id="question-1",
        pathway=pathway,
        rationale=f"Expected route: {pathway.value}",
        confidence=0.9,
        metadata={"causal_language_allowed": causal_allowed},
    )


def _evidence_pack(evidence: list[EvidenceSlice]) -> EvidencePack:
    return EvidencePack(
        pack_id=f"pack-{evidence[0].evidence_id}",
        dataset_id="eval-dataset",
        evidence=evidence,
    )


def _evidence(
    evidence_id: str,
    kind: EvidenceKind,
    title: str,
    columns: list[str],
    values: dict[str, str | int | float | bool | None],
    calculation: str,
) -> EvidenceSlice:
    return EvidenceSlice(
        evidence_id=evidence_id,
        kind=kind,
        dataset_id="eval-dataset",
        title=title,
        columns=columns,
        source_columns=columns,
        row_count=4,
        calculation=calculation,
        caveats=["Eval evidence caveat."],
        values=values,
    )


def _claim(
    claim_id: str,
    text: str,
    evidence_ids: list[str],
    claim_type: ClaimType = ClaimType.DESCRIPTIVE,
) -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=claim_id,
        text=text,
        claim_type=claim_type,
        evidence_ids=evidence_ids,
        confidence=0.9,
    )


def _brief(
    request: UserRequest,
    profile: DataProfile,
    route: PathwayRoute,
    evidence_pack: EvidencePack,
    report: FaithfulnessReport,
    title: str,
    claims: list[ExtractedClaim],
    *,
    limitations: list[str] | None = None,
) -> FinalDataBrief:
    finding = Finding(
        finding_id=f"finding-{request.request_id}",
        headline=title,
        summary=claims[0].text if claims else title,
        claims=claims,
        evidence_ids=[evidence_id for claim in claims for evidence_id in claim.evidence_ids],
        confidence=0.9,
    )
    return FinalDataBrief(
        brief_id=f"brief-{request.request_id}",
        request=request,
        profile=profile,
        questions=[],
        routes=[route],
        findings=[finding] if claims else [],
        evidence_pack=evidence_pack,
        faithfulness_report=report,
        data_quality_report=_quality_report(profile),
        reproducibility=_reproducibility(request),
        title=title,
        executive_summary=finding.summary if claims else title,
        limitations=limitations or [],
        confidence=0.9,
    )


def _no_answer_brief(
    request: UserRequest,
    profile: DataProfile,
    route: PathwayRoute,
    evidence_pack: EvidencePack,
    report: FaithfulnessReport,
    reason: str,
) -> FinalDataBrief:
    return FinalDataBrief(
        brief_id=f"brief-{request.request_id}-no-answer",
        request=request,
        profile=profile,
        questions=[],
        routes=[route],
        findings=[],
        evidence_pack=evidence_pack,
        faithfulness_report=report,
        data_quality_report=_quality_report(profile),
        reproducibility=_reproducibility(request),
        title="Unable to produce a faithful data brief",
        executive_summary=reason,
        limitations=[reason],
        confidence=0.0,
        metadata={"status": "no_answer"},
    )


def _quality_report(profile: DataProfile) -> DataQualityReport:
    return DataQualityReport(
        report_id=f"quality-{profile.dataset_id}",
        dataset_id=profile.dataset_id,
        row_count=profile.row_count,
        column_count=profile.column_count,
        missing_rate=profile.missing_rate,
        issues=profile.notes,
    )


def _reproducibility(request: UserRequest) -> ReproducibilityMetadata:
    return ReproducibilityMetadata(
        run_id=f"run-{request.request_id}",
        dataset_id=request.dataset.dataset_id,
    )


def _empty_report(report_id: str, summary: str) -> FaithfulnessReport:
    return FaithfulnessReport(
        report_id=f"faithfulness-{report_id}",
        checked_claim_ids=[],
        violations=[],
        grounded_claim_rate=1.0,
        summary=summary,
    )


def _sales_csv() -> str:
    return (
        "date,segment,revenue,risk_score\n"
        "2024-01-01,Enterprise,120.50,0.72\n"
        "2024-01-02,SMB,80.00,0.20\n"
        "2024-01-03,Enterprise,150.25,0.64\n"
        "2024-01-04,Midmarket,95.00,0.35\n"
    )


def _target_csv() -> str:
    return (
        "id,cp,ca,num\n"
        "1,Asymptomatic,0,1\n"
        "2,Atypical,0,0\n"
    )
