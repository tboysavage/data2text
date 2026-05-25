"""Deterministic checks for comparison/change claims."""

from __future__ import annotations

import re
from dataclasses import dataclass

from data_to_text_ai.schemas.evidence import EvidenceSlice
from data_to_text_ai.schemas.narrative import ExtractedClaim

COMPARISON_PATTERN = re.compile(
    r"\b(increased|increase|decreased|decrease|more|less|higher|lower|"
    r"rose|fell|change|changed|compared)\b",
    flags=re.IGNORECASE,
)
_COMPARISON_VALUE_KEYS = {
    "bottom_group",
    "bottom_group_mean",
    "bottom_group_sum",
    "contributor_change",
    "largest_abs_change",
    "largest_pct_change",
    "top_group",
    "top_group_mean",
    "top_group_sum",
    "total_change",
    "total_pct_change",
    "change_absolute",
    "change_percent",
    "highest_positive_rate",
    "group_1_issue_rate",
    "group_1_positive_rate",
    "lowest_positive_rate",
    "mean_difference_positive_minus_negative",
    "negative_mean",
    "positive_mean",
    "positive_rate_spread",
    "rate_ratio_highest_to_lowest",
}


@dataclass(frozen=True)
class ComparisonCheckResult:
    """Result for comparison support checks."""

    requires_comparison: bool
    supported: bool


def check_comparison_claim(
    claim: ExtractedClaim,
    evidence: list[EvidenceSlice],
) -> ComparisonCheckResult:
    """Verify comparison/change wording has comparator evidence."""

    requires_comparison = bool(COMPARISON_PATTERN.search(claim.text))
    if not requires_comparison:
        return ComparisonCheckResult(requires_comparison=False, supported=True)
    return ComparisonCheckResult(
        requires_comparison=True,
        supported=any(_has_comparison_support(item) for item in evidence),
    )


def _has_comparison_support(evidence: EvidenceSlice) -> bool:
    keys = set(evidence.values)
    calculation = evidence.calculation.lower()
    return bool(keys.intersection(_COMPARISON_VALUE_KEYS)) or any(
        token in calculation for token in ("diff", "pct_change", "top and bottom", "compare")
    )
