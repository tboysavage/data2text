"""Release gate for faithfulness reports."""

from __future__ import annotations

import hashlib

from pydantic import BaseModel, Field

from data_to_text_ai.faithfulness.coverage import CoverageSettings, release_fails_coverage
from data_to_text_ai.schemas._types import ModelConfig, NonEmptyStr
from data_to_text_ai.schemas.faithfulness import (
    FaithfulnessReport,
    FaithfulnessViolation,
    FaithfulnessViolationSeverity,
)

_BLOCKING_SEVERITIES = {
    FaithfulnessViolationSeverity.ERROR,
    FaithfulnessViolationSeverity.FATAL,
    FaithfulnessViolationSeverity.HIGH,
    FaithfulnessViolationSeverity.CRITICAL,
}


class ReleaseGateResult(BaseModel):
    """Decision from the faithfulness release gate."""

    model_config = ModelConfig

    approved: bool = Field(description="Whether the brief can be released without repair.")
    report: FaithfulnessReport = Field(description="Report to use directly or pass to repair.")
    reason: NonEmptyStr = Field(description="Human-readable release gate decision reason.")


def evaluate_release_gate(
    report: FaithfulnessReport,
    *,
    settings: CoverageSettings | None = None,
    require_claims: bool = False,
) -> ReleaseGateResult:
    """Approve only reports with no blocking violations and sufficient coverage."""

    resolved_settings = settings or CoverageSettings()
    gated_report = report
    if require_claims and not report.checked_claim_ids:
        gated_report = _with_empty_answer_violation(gated_report)
    if release_fails_coverage(report.grounded_claim_rate, resolved_settings):
        gated_report = _with_coverage_violation(report, resolved_settings)

    blocking = [
        violation
        for violation in gated_report.violations
        if violation.severity in _BLOCKING_SEVERITIES
    ]
    approved = not blocking
    reason = (
        "Faithfulness release approved."
        if approved
        else f"Faithfulness release blocked by {len(blocking)} blocking violations."
    )
    return ReleaseGateResult(approved=approved, report=gated_report, reason=reason)


def _with_empty_answer_violation(report: FaithfulnessReport) -> FaithfulnessReport:
    if any(
        violation.metadata.get("check_type") == "empty_answer"
        for violation in report.violations
    ):
        return report

    digest = hashlib.sha256(f"{report.report_id}:empty_answer".encode()).hexdigest()[:10]
    violation = FaithfulnessViolation(
        violation_id=f"violation-{digest}",
        claim_id="empty_answer",
        severity=FaithfulnessViolationSeverity.ERROR,
        description="Answerable route produced no checkable claims.",
        suggested_fix="Return at least one evidence-backed claim or use a no-answer route.",
        metadata={"check_type": "empty_answer"},
    )
    return report.model_copy(update={"violations": [*report.violations, violation]})


def _with_coverage_violation(
    report: FaithfulnessReport,
    settings: CoverageSettings,
) -> FaithfulnessReport:
    if any(violation.metadata.get("check_type") == "coverage" for violation in report.violations):
        return report

    description = (
        "Grounded claim rate "
        f"{report.grounded_claim_rate:.1%} is below required threshold "
        f"{settings.minimum_grounded_claim_rate:.1%}."
    )
    digest = hashlib.sha256(
        f"{report.report_id}:coverage:{report.grounded_claim_rate}".encode()
    ).hexdigest()[:10]
    coverage_violation = FaithfulnessViolation(
        violation_id=f"violation-{digest}",
        claim_id="coverage",
        severity=FaithfulnessViolationSeverity.ERROR,
        description=description,
        suggested_fix=(
            "Repair unsupported claims until the grounded claim rate meets the threshold."
        ),
        metadata={
            "check_type": "coverage",
            "threshold": settings.minimum_grounded_claim_rate,
        },
    )
    return report.model_copy(update={"violations": [*report.violations, coverage_violation]})
