"""Coverage and grounded-claim-rate helpers."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from data_to_text_ai.schemas.faithfulness import FaithfulnessViolation
from data_to_text_ai.schemas.narrative import ExtractedClaim


class CoverageSettings(BaseModel):
    """Configurable release threshold for claim grounding coverage."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    minimum_grounded_claim_rate: float = Field(default=0.95, ge=0.0, le=1.0)


def compute_grounded_claim_rate(
    claims: list[ExtractedClaim],
    violations: list[FaithfulnessViolation],
) -> float:
    """Compute the fraction of claims without faithfulness violations."""

    if not claims:
        return 1.0
    violated_claim_ids = {violation.claim_id for violation in violations}
    grounded_count = sum(1 for claim in claims if claim.claim_id not in violated_claim_ids)
    return grounded_count / len(claims)


def release_fails_coverage(
    grounded_claim_rate: float,
    settings: CoverageSettings | None = None,
) -> bool:
    """Return whether coverage fails the configured release threshold."""

    resolved_settings = settings or CoverageSettings()
    return grounded_claim_rate < resolved_settings.minimum_grounded_claim_rate
