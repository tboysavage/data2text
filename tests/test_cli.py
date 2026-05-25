"""Tests for command-line interface behavior."""

from __future__ import annotations

import logging

import pytest

from data_to_text_ai.app.cli import configure_logging, render_brief_markdown
from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.faithfulness import FaithfulnessReport
from data_to_text_ai.schemas.input import UploadedDataset, UserRequest
from data_to_text_ai.schemas.narrative import ClaimType, ExtractedClaim, Finding
from data_to_text_ai.schemas.output import (
    DataQualityReport,
    FinalDataBrief,
    ReproducibilityMetadata,
)


def test_cli_logging_shows_progress_messages(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI logging speaks to the user by default."""

    configure_logging(quiet=False)

    logging.getLogger("data_to_text_ai.test").info("Profiling columns.")

    captured = capsys.readouterr()
    assert "[data-to-text] Profiling columns." in captured.err


def test_cli_quiet_logging_hides_progress_messages(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Quiet mode keeps progress chatter out of stderr."""

    configure_logging(quiet=True)

    logger = logging.getLogger("data_to_text_ai.test")
    logger.info("This should be hidden.")
    logger.warning("This should remain visible.")

    captured = capsys.readouterr()
    assert "This should be hidden." not in captured.err
    assert "[data-to-text] This should remain visible." in captured.err


def test_cli_logging_hides_http_provider_logs_by_default(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Provider HTTP logs stay hidden unless explicitly requested."""

    configure_logging(quiet=False)

    logging.getLogger("httpx").info("HTTP Request: POST example")

    captured = capsys.readouterr()
    assert "HTTP Request" not in captured.err


def test_cli_debug_http_keeps_http_provider_logs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Debug HTTP mode shows provider request logs for troubleshooting."""

    configure_logging(quiet=False, debug_http=True)

    logging.getLogger("httpx").info("HTTP Request: POST example")

    captured = capsys.readouterr()
    assert "[data-to-text] HTTP Request: POST example" in captured.err


def test_render_brief_markdown_shows_non_duplicate_verified_claims() -> None:
    """Terminal output includes useful structured claim detail without duplicating summaries."""

    brief = _brief_with_claims()

    rendered = render_brief_markdown(brief)

    assert "- Holiday appears 221 times." in rendered
    assert "- Event appears 56 times." in rendered
    assert "- The most common event type is Holiday." not in rendered


def test_render_brief_markdown_hides_reworded_duplicate_claims() -> None:
    """Terminal output suppresses claim bullets that restate summary facts."""

    rendered = render_brief_markdown(_brief_with_reworded_duplicate_claim())

    assert "The dataset comprises 350 rows and 6 columns." in rendered
    assert "- The dataset contains 350 rows and 6 columns." not in rendered


def test_render_brief_markdown_caps_claims_and_evidence_ids() -> None:
    """Terminal output stays concise for findings with many claims and evidence IDs."""

    rendered = render_brief_markdown(
        _brief_with_many_claims_and_evidence_ids(),
        max_claims_per_finding=2,
        max_evidence_ids_per_finding=3,
    )

    assert "- Claim detail 1." in rendered
    assert "- Claim detail 2." in rendered
    assert "- Claim detail 3." not in rendered
    assert "Evidence: evidence-1, evidence-2, evidence-3 (+3 more)" in rendered


def _brief_with_claims() -> FinalDataBrief:
    request = UserRequest(
        request_id="request-1",
        dataset=UploadedDataset(
            dataset_id="holidays",
            filename="holidays.csv",
            content_type="text/csv",
            size_bytes=100,
        ),
        objective="Summary and insights",
    )
    evidence = EvidenceSlice(
        evidence_id="evidence-1",
        kind=EvidenceKind.AGGREGATE,
        dataset_id="holidays",
        title="Top categories for type",
        columns=["type"],
        source_columns=["type"],
        row_count=350,
        calculation="value_counts(type).head(5)",
        values={"top_1_category": "Holiday", "top_1_count": 221},
        caveats=["Missing values are excluded from category counts."],
    )
    finding = Finding(
        finding_id="finding-1",
        headline="Distribution of event types",
        summary="The most common event type is Holiday.",
        claims=[
            ExtractedClaim(
                claim_id="claim-1",
                text="The most common event type is Holiday.",
                claim_type=ClaimType.DESCRIPTIVE,
                evidence_ids=["evidence-1"],
                confidence=0.9,
            ),
            ExtractedClaim(
                claim_id="claim-2",
                text="Holiday appears 221 times.",
                claim_type=ClaimType.DESCRIPTIVE,
                evidence_ids=["evidence-1"],
                confidence=0.9,
            ),
            ExtractedClaim(
                claim_id="claim-3",
                text="Event appears 56 times.",
                claim_type=ClaimType.DESCRIPTIVE,
                evidence_ids=["evidence-1"],
                confidence=0.9,
            ),
        ],
        evidence_ids=["evidence-1"],
        confidence=0.9,
    )
    return FinalDataBrief(
        brief_id="brief-1",
        request=request,
        findings=[finding],
        evidence_pack=EvidencePack(pack_id="pack-1", dataset_id="holidays", evidence=[evidence]),
        faithfulness_report=FaithfulnessReport(
            report_id="faithfulness-1",
            checked_claim_ids=["claim-1", "claim-2", "claim-3"],
            violations=[],
            grounded_claim_rate=1.0,
        ),
        data_quality_report=DataQualityReport(
            report_id="quality-1",
            dataset_id="holidays",
            row_count=350,
            column_count=6,
            missing_rate=0.0,
        ),
        reproducibility=ReproducibilityMetadata(run_id="run-1", dataset_id="holidays"),
        title="Holiday brief",
        executive_summary="Holiday is the most common event type.",
        confidence=0.9,
    )


def _brief_with_reworded_duplicate_claim() -> FinalDataBrief:
    brief = _brief_with_claims()
    duplicate_claim = ExtractedClaim(
        claim_id="claim-rows-columns",
        text="The dataset contains 350 rows and 6 columns.",
        claim_type=ClaimType.DESCRIPTIVE,
        evidence_ids=["evidence-1"],
        confidence=0.9,
    )
    finding = Finding(
        finding_id="finding-shape",
        headline="Dataset shape",
        summary="The dataset comprises 350 rows and 6 columns.",
        claims=[duplicate_claim],
        evidence_ids=["evidence-1"],
        confidence=0.9,
    )
    return brief.model_copy(update={"findings": [finding]})


def _brief_with_many_claims_and_evidence_ids() -> FinalDataBrief:
    brief = _brief_with_claims()
    claims = [
        ExtractedClaim(
            claim_id=f"claim-detail-{index}",
            text=f"Claim detail {index}.",
            claim_type=ClaimType.DESCRIPTIVE,
            evidence_ids=[f"evidence-{index}"],
            confidence=0.9,
        )
        for index in range(1, 7)
    ]
    finding = Finding(
        finding_id="finding-many",
        headline="Many supported details",
        summary="This finding has many supported details.",
        claims=claims,
        evidence_ids=[f"evidence-{index}" for index in range(1, 7)],
        confidence=0.9,
    )
    return brief.model_copy(update={"findings": [finding]})
