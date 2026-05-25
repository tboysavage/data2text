"""Deterministic causal-language checks."""

from __future__ import annotations

import re
from dataclasses import dataclass

from data_to_text_ai.schemas.evidence import EvidenceKind, EvidenceSlice
from data_to_text_ai.schemas.narrative import ExtractedClaim
from data_to_text_ai.schemas.routing import PathwayRoute

CAUSAL_LANGUAGE_PATTERN = re.compile(
    r"\b(caused|effect|impact|drove|driver)\b|"
    r"\bbecause\s+of\b|\bdue\s+to\b|\bled\s+to\b|\bresulted\s+in\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class CausalLanguageResult:
    """Result for causal-language checking."""

    has_causal_language: bool
    allowed: bool
    has_causal_evidence: bool

    @property
    def supported(self) -> bool:
        """Return whether causal wording is acceptable for the claim."""

        return not self.has_causal_language or (self.allowed and self.has_causal_evidence)


def detect_causal_language(text: str) -> bool:
    """Return whether a claim uses causal wording."""

    return bool(CAUSAL_LANGUAGE_PATTERN.search(text))


def check_causal_language(
    claim: ExtractedClaim,
    evidence: list[EvidenceSlice],
    route: PathwayRoute,
) -> CausalLanguageResult:
    """Block causal language unless route and evidence explicitly allow it."""

    has_causal = detect_causal_language(claim.text)
    allowed = bool(route.metadata.get("causal_language_allowed"))
    has_causal_evidence = any(is_causal_evidence(item) for item in evidence)
    return CausalLanguageResult(
        has_causal_language=has_causal,
        allowed=allowed,
        has_causal_evidence=has_causal_evidence,
    )


def is_causal_evidence(evidence: EvidenceSlice) -> bool:
    """Return whether an evidence slice is explicitly marked as causal evidence."""

    return (
        evidence.kind == EvidenceKind.CAUSAL_EVIDENCE
        or evidence.metadata.get("evidence_type") == "CAUSAL_EVIDENCE"
        or evidence.values.get("evidence_type") == "CAUSAL_EVIDENCE"
    )
