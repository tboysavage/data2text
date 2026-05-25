"""Deterministic checks for ranking-style claims."""

from __future__ import annotations

import re
from dataclasses import dataclass

from data_to_text_ai.schemas.evidence import EvidenceSlice
from data_to_text_ai.schemas.narrative import ExtractedClaim

RANKING_PATTERN = re.compile(
    r"\b(largest|smallest|top|bottom|highest|lowest|leader|laggard|"
    r"strongest|weakest|most|least|promising)\b",
    flags=re.IGNORECASE,
)
_RANKING_VALUE_KEYS = {
    "candidate_feature_1",
    "bottom_group",
    "group_1_issue_rate",
    "group_1_positive_rate",
    "highest_positive_rate",
    "highest_rate_group",
    "largest_abs_change",
    "largest_abs_change_period",
    "largest_pct_change",
    "largest_pct_change_period",
    "lowest_positive_rate",
    "lowest_rate_group",
    "ranked_feature_count",
    "rate_ratio_highest_to_lowest",
    "top_1_category",
    "top_1_feature",
    "top_group",
}


@dataclass(frozen=True)
class RankingCheckResult:
    """Result for ranking support checks."""

    requires_ranking: bool
    supported: bool


def check_ranking_claim(
    claim: ExtractedClaim,
    evidence: list[EvidenceSlice],
) -> RankingCheckResult:
    """Verify ranking wording has linked ranking evidence."""

    requires_ranking = bool(RANKING_PATTERN.search(claim.text))
    if not requires_ranking:
        return RankingCheckResult(requires_ranking=False, supported=True)
    return RankingCheckResult(
        requires_ranking=True,
        supported=any(_has_ranking_support(item) for item in evidence),
    )


def _has_ranking_support(evidence: EvidenceSlice) -> bool:
    keys = set(evidence.values)
    calculation = evidence.calculation.lower()
    return (
        bool(keys.intersection(_RANKING_VALUE_KEYS))
        or any(_is_ranked_value_key(key) for key in keys)
        or any(
            token in calculation
            for token in (
                "rank",
                "top",
                "bottom",
                "largest",
                "smallest",
                "highest",
                "lowest",
            )
        )
    )


def _is_ranked_value_key(key: str) -> bool:
    return bool(
        re.fullmatch(r"top_\d+_.+", key)
        or re.fullmatch(r"candidate_feature_\d+", key)
        or re.fullmatch(r"group_1_(issue_rate|positive_rate|zero_rate|missing_rate)", key)
    )
