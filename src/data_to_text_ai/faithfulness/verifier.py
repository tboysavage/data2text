"""Deterministic faithfulness verifier for extracted claims."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from data_to_text_ai.faithfulness.causal_language import check_causal_language
from data_to_text_ai.faithfulness.comparison_checks import check_comparison_claim
from data_to_text_ai.faithfulness.coverage import compute_grounded_claim_rate
from data_to_text_ai.faithfulness.entity_checks import check_claim_entities
from data_to_text_ai.faithfulness.numeric_checks import (
    NumericCheckSettings,
    check_claim_numbers,
)
from data_to_text_ai.faithfulness.ranking_checks import check_ranking_claim
from data_to_text_ai.schemas.evidence import EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.faithfulness import (
    FaithfulnessReport,
    FaithfulnessViolation,
    FaithfulnessViolationSeverity,
)
from data_to_text_ai.schemas.narrative import ExtractedClaim
from data_to_text_ai.schemas.profile import DataProfile
from data_to_text_ai.schemas.routing import PathwayRoute


@dataclass(frozen=True)
class VerifierSettings:
    """Settings for deterministic faithfulness verification."""

    numeric: NumericCheckSettings = field(default_factory=NumericCheckSettings)


def verify_claims(
    claims: list[ExtractedClaim],
    evidence_pack: EvidencePack,
    route: PathwayRoute,
    *,
    profile: DataProfile | None = None,
    settings: VerifierSettings | None = None,
) -> FaithfulnessReport:
    """Verify extracted claims against linked evidence using deterministic checks."""

    resolved_settings = settings or VerifierSettings()
    evidence_by_id = {item.evidence_id: item for item in evidence_pack.evidence}
    violations: list[FaithfulnessViolation] = []

    for claim in claims:
        linked_evidence, link_violations = _linked_evidence(claim, evidence_by_id)
        violations.extend(link_violations)
        if link_violations:
            continue

        violations.extend(
            _numeric_violations(
                claim,
                linked_evidence,
                settings=resolved_settings.numeric,
            )
        )
        violations.extend(_entity_violations(claim, linked_evidence, profile))
        violations.extend(_ranking_violations(claim, linked_evidence))
        violations.extend(_comparison_violations(claim, linked_evidence))
        violations.extend(_causal_violations(claim, linked_evidence, route))

    grounded_claim_rate = compute_grounded_claim_rate(claims, violations)
    return FaithfulnessReport(
        report_id=_report_id(claims, evidence_pack.pack_id, violations),
        checked_claim_ids=[claim.claim_id for claim in claims],
        violations=violations,
        grounded_claim_rate=grounded_claim_rate,
        summary=_summary(claims, violations, grounded_claim_rate),
        metadata={
            "claim_count": len(claims),
            "violation_count": len(violations),
            "evidence_pack_id": evidence_pack.pack_id,
        },
    )


def _linked_evidence(
    claim: ExtractedClaim,
    evidence_by_id: dict[str, EvidenceSlice],
) -> tuple[list[EvidenceSlice], list[FaithfulnessViolation]]:
    if not claim.evidence_ids:
        return [], [
            _violation(
                claim,
                "missing_evidence",
                "Claim has no linked evidence IDs.",
                FaithfulnessViolationSeverity.ERROR,
                suggested_fix="Attach evidence IDs or remove the unsupported claim.",
            )
        ]

    linked: list[EvidenceSlice] = []
    violations: list[FaithfulnessViolation] = []
    for evidence_id in claim.evidence_ids:
        evidence = evidence_by_id.get(evidence_id)
        if evidence is None:
            violations.append(
                _violation(
                    claim,
                    "unknown_evidence",
                    f"Claim links to unknown evidence ID: {evidence_id}.",
                    FaithfulnessViolationSeverity.ERROR,
                    evidence_id=evidence_id,
                    suggested_fix="Use an evidence ID present in the EvidencePack.",
                )
            )
        else:
            linked.append(evidence)
    return linked, violations


def _numeric_violations(
    claim: ExtractedClaim,
    evidence: list[EvidenceSlice],
    *,
    settings: NumericCheckSettings,
) -> list[FaithfulnessViolation]:
    violations: list[FaithfulnessViolation] = []
    for result in check_claim_numbers(claim, evidence, settings=settings):
        if result.supported:
            continue
        violations.append(
            _violation(
                claim,
                "numeric",
                f"Claim number {result.number.text!r} is not supported by linked evidence.",
                FaithfulnessViolationSeverity.ERROR,
                suggested_fix="Remove the number or replace it with a linked evidence value.",
                value=result.number.text,
            )
        )
    return violations


def _entity_violations(
    claim: ExtractedClaim,
    evidence: list[EvidenceSlice],
    profile: DataProfile | None,
) -> list[FaithfulnessViolation]:
    violations: list[FaithfulnessViolation] = []
    for result in check_claim_entities(claim, evidence, profile):
        if result.supported:
            continue
        violations.append(
            _violation(
                claim,
                "entity",
                f"Claim entity {result.entity!r} is not present in evidence or profile context.",
                FaithfulnessViolationSeverity.ERROR,
                suggested_fix="Remove the entity or cite evidence that contains it.",
                value=result.entity,
            )
        )
    return violations


def _ranking_violations(
    claim: ExtractedClaim,
    evidence: list[EvidenceSlice],
) -> list[FaithfulnessViolation]:
    result = check_ranking_claim(claim, evidence)
    if result.supported:
        return []
    return [
        _violation(
            claim,
            "ranking",
            "Ranking language is not supported by linked ranking evidence.",
            FaithfulnessViolationSeverity.ERROR,
            suggested_fix="Remove the ranking wording or cite ranking evidence.",
        )
    ]


def _comparison_violations(
    claim: ExtractedClaim,
    evidence: list[EvidenceSlice],
) -> list[FaithfulnessViolation]:
    result = check_comparison_claim(claim, evidence)
    if result.supported:
        return []
    return [
        _violation(
            claim,
            "comparison",
            "Comparison or change language is not supported by comparator evidence.",
            FaithfulnessViolationSeverity.ERROR,
            suggested_fix="Remove the comparison or cite comparator/change evidence.",
        )
    ]


def _causal_violations(
    claim: ExtractedClaim,
    evidence: list[EvidenceSlice],
    route: PathwayRoute,
) -> list[FaithfulnessViolation]:
    result = check_causal_language(claim, evidence, route)
    if result.supported:
        return []
    return [
        _violation(
            claim,
            "causal_language",
            "Causal language is not allowed without route permission and causal evidence.",
            FaithfulnessViolationSeverity.FATAL,
            suggested_fix=(
                "Replace causal wording with descriptive language or add causal evidence."
            ),
        )
    ]


def _violation(
    claim: ExtractedClaim,
    check_type: str,
    description: str,
    severity: FaithfulnessViolationSeverity,
    *,
    evidence_id: str | None = None,
    suggested_fix: str | None = None,
    value: str | None = None,
) -> FaithfulnessViolation:
    payload = f"{claim.claim_id}:{check_type}:{description}:{evidence_id}:{value}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    metadata: dict[str, str | int | float | bool | None] = {"check_type": check_type}
    if value is not None:
        metadata["value"] = value
    return FaithfulnessViolation(
        violation_id=f"violation-{digest}",
        claim_id=claim.claim_id,
        severity=severity,
        description=description,
        evidence_id=evidence_id,
        suggested_fix=suggested_fix,
        metadata=metadata,
    )


def _report_id(
    claims: list[ExtractedClaim],
    evidence_pack_id: str,
    violations: list[FaithfulnessViolation],
) -> str:
    payload = "|".join(
        [evidence_pack_id]
        + [claim.claim_id for claim in claims]
        + [violation.violation_id for violation in violations]
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    return f"faithfulness-{digest}"


def _summary(
    claims: list[ExtractedClaim],
    violations: list[FaithfulnessViolation],
    grounded_claim_rate: float,
) -> str:
    return (
        f"Checked {len(claims)} claims; found {len(violations)} violations; "
        f"grounded claim rate is {grounded_claim_rate:.1%}."
    )
