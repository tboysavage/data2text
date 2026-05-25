"""Validation tests for the public Pydantic schema layer."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from data_to_text_ai.schemas import (
    ClaimType,
    ColumnProfile,
    DataProfile,
    DataQualityReport,
    EvidenceKind,
    EvidencePack,
    EvidenceSlice,
    ExtractedClaim,
    FaithfulnessReport,
    FaithfulnessViolation,
    FaithfulnessViolationSeverity,
    FinalDataBrief,
    Finding,
    Pathway,
    PathwayRoute,
    QuestionSpec,
    QuestionType,
    ReproducibilityMetadata,
    UploadedDataset,
    UserRequest,
)


def make_uploaded_dataset() -> UploadedDataset:
    """Build a valid uploaded dataset model for nested schema tests."""

    return UploadedDataset(
        dataset_id="dataset-1",
        filename="sales.csv",
        content_type="text/csv",
        size_bytes=2048,
        row_count=100,
        column_count=3,
    )


def make_user_request() -> UserRequest:
    """Build a valid user request model for final brief tests."""

    return UserRequest(
        request_id="request-1",
        dataset=make_uploaded_dataset(),
        objective="Explain sales performance.",
        audience="analyst",
    )


def make_column_profile() -> ColumnProfile:
    """Build a valid column profile model."""

    return ColumnProfile(
        column_name="revenue",
        semantic_type="numeric",
        row_count=100,
        non_null_count=95,
        null_count=5,
        distinct_count=90,
        missing_rate=0.05,
        min_value=-10.0,
        max_value=100.0,
        mean=-1.5,
    )


def make_data_profile() -> DataProfile:
    """Build a valid data profile model."""

    return DataProfile(
        dataset_id="dataset-1",
        row_count=100,
        column_count=1,
        missing_rate=0.05,
        columns=[make_column_profile()],
    )


def make_question_spec() -> QuestionSpec:
    """Build a valid question specification."""

    return QuestionSpec(
        question_id="question-1",
        question_type=QuestionType.SUMMARY,
        prompt="What changed in sales?",
        target_columns=["revenue"],
        confidence=0.8,
    )


def make_pathway_route() -> PathwayRoute:
    """Build a valid pathway route."""

    return PathwayRoute(
        route_id="route-1",
        question_id="question-1",
        pathway=Pathway.OVERVIEW,
        rationale="The request asks for a summary.",
        required_columns=["revenue"],
        confidence=0.9,
    )


def make_evidence_slice() -> EvidenceSlice:
    """Build a valid evidence slice."""

    return EvidenceSlice(
        evidence_id="evidence-1",
        kind=EvidenceKind.STATISTIC,
        dataset_id="dataset-1",
        title="Revenue average",
        columns=["revenue"],
        source_columns=["revenue"],
        row_count=100,
        calculation="mean(revenue)",
        caveats=[],
        values={"mean": 12.5},
        confidence=0.95,
    )


def make_evidence_pack() -> EvidencePack:
    """Build a valid evidence pack."""

    return EvidencePack(
        pack_id="pack-1",
        dataset_id="dataset-1",
        evidence=[make_evidence_slice()],
        question_id="question-1",
        route_id="route-1",
        confidence=0.9,
    )


def make_extracted_claim() -> ExtractedClaim:
    """Build a valid extracted claim."""

    return ExtractedClaim(
        claim_id="claim-1",
        text="Average revenue was 12.5.",
        claim_type=ClaimType.DESCRIPTIVE,
        evidence_ids=["evidence-1"],
        confidence=0.9,
    )


def make_finding() -> Finding:
    """Build a valid finding."""

    return Finding(
        finding_id="finding-1",
        headline="Revenue is positive",
        summary="The dataset shows positive average revenue.",
        claims=[make_extracted_claim()],
        evidence_ids=["evidence-1"],
        confidence=0.85,
    )


def make_faithfulness_report() -> FaithfulnessReport:
    """Build a valid faithfulness report."""

    return FaithfulnessReport(
        report_id="faithfulness-1",
        checked_claim_ids=["claim-1"],
        violations=[],
        grounded_claim_rate=1.0,
        summary="All checked claims are grounded.",
    )


def make_data_quality_report() -> DataQualityReport:
    """Build a valid data quality report."""

    return DataQualityReport(
        report_id="quality-1",
        dataset_id="dataset-1",
        row_count=100,
        column_count=1,
        missing_rate=0.05,
    )


def make_reproducibility_metadata() -> ReproducibilityMetadata:
    """Build valid reproducibility metadata."""

    return ReproducibilityMetadata(
        run_id="run-1",
        dataset_id="dataset-1",
        code_version="0.1.0",
        model_name="test-model",
    )


def test_final_data_brief_accepts_valid_nested_schema() -> None:
    """The final brief schema accepts a fully populated valid payload."""

    brief = FinalDataBrief(
        brief_id="brief-1",
        request=make_user_request(),
        profile=make_data_profile(),
        questions=[make_question_spec()],
        routes=[make_pathway_route()],
        findings=[make_finding()],
        evidence_pack=make_evidence_pack(),
        faithfulness_report=make_faithfulness_report(),
        data_quality_report=make_data_quality_report(),
        reproducibility=make_reproducibility_metadata(),
        title="Sales brief",
        executive_summary="Revenue has a positive average in the uploaded dataset.",
        confidence=0.88,
    )

    assert brief.brief_id == "brief-1"
    assert brief.findings[0].claims[0].evidence_ids == ["evidence-1"]


def test_confidence_fields_must_be_between_zero_and_one() -> None:
    """Confidence fields reject values outside the unit interval."""

    with pytest.raises(ValidationError):
        ExtractedClaim(
            claim_id="claim-1",
            text="Average revenue was 12.5.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=["evidence-1"],
            confidence=1.01,
        )

    with pytest.raises(ValidationError):
        PathwayRoute(
            route_id="route-1",
            question_id="question-1",
            pathway=Pathway.OVERVIEW,
            rationale="The request asks for a summary.",
            confidence=-0.01,
        )


def test_grounded_claim_rate_must_be_between_zero_and_one() -> None:
    """Faithfulness reports reject invalid grounded claim rates."""

    with pytest.raises(ValidationError):
        FaithfulnessReport(
            report_id="faithfulness-1",
            checked_claim_ids=["claim-1"],
            violations=[],
            grounded_claim_rate=1.2,
        )


def test_missing_rates_must_be_between_zero_and_one() -> None:
    """Column, dataset, and quality missing rates reject invalid proportions."""

    with pytest.raises(ValidationError):
        ColumnProfile(
            column_name="revenue",
            semantic_type="numeric",
            row_count=100,
            non_null_count=95,
            null_count=5,
            distinct_count=90,
            missing_rate=-0.1,
        )

    with pytest.raises(ValidationError):
        DataProfile(
            dataset_id="dataset-1",
            row_count=100,
            column_count=1,
            missing_rate=1.1,
        )

    with pytest.raises(ValidationError):
        DataQualityReport(
            report_id="quality-1",
            dataset_id="dataset-1",
            row_count=100,
            column_count=1,
            missing_rate=2.0,
        )


def test_row_counts_cannot_be_negative() -> None:
    """Every schema-level row count rejects negative values."""

    with pytest.raises(ValidationError):
        UploadedDataset(
            dataset_id="dataset-1",
            filename="sales.csv",
            content_type="text/csv",
            size_bytes=2048,
            row_count=-1,
        )

    with pytest.raises(ValidationError):
        ColumnProfile(
            column_name="revenue",
            semantic_type="numeric",
            row_count=-1,
            non_null_count=0,
            null_count=0,
            distinct_count=0,
            missing_rate=0.0,
        )

    with pytest.raises(ValidationError):
        DataQualityReport(
            report_id="quality-1",
            dataset_id="dataset-1",
            row_count=-1,
            column_count=1,
            missing_rate=0.0,
        )


def test_evidence_and_claim_ids_must_be_non_empty() -> None:
    """Evidence identifiers and claim identifiers reject blank strings."""

    with pytest.raises(ValidationError):
        EvidenceSlice(
            evidence_id=" ",
            kind=EvidenceKind.STATISTIC,
            dataset_id="dataset-1",
            title="Revenue average",
            source_columns=["revenue"],
            row_count=100,
            calculation="mean(revenue)",
            caveats=[],
        )

    with pytest.raises(ValidationError):
        ExtractedClaim(
            claim_id="",
            text="Average revenue was 12.5.",
            claim_type=ClaimType.DESCRIPTIVE,
            confidence=0.9,
        )

    with pytest.raises(ValidationError):
        FaithfulnessViolation(
            violation_id="violation-1",
            claim_id=" ",
            severity=FaithfulnessViolationSeverity.HIGH,
            description="Claim is unsupported.",
        )


def test_extra_fields_are_forbidden() -> None:
    """Schemas reject undeclared fields to keep contracts explicit."""

    with pytest.raises(ValidationError):
        UploadedDataset.model_validate(
            {
                "dataset_id": "dataset-1",
                "filename": "sales.csv",
                "content_type": "text/csv",
                "size_bytes": 2048,
                "unexpected": "value",
            }
        )
