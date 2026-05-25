"""Claim extraction helpers for faithfulness verification."""

from __future__ import annotations

import hashlib
import re

from data_to_text_ai.schemas.narrative import ClaimType, ExtractedClaim, Finding

_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
_FACTUAL_HINT_PATTERN = re.compile(
    r"\d|%|\b(increase|decrease|largest|smallest|top|highest|lowest|"
    r"common|frequent|primarily|predominantly|row|rows|column|columns|"
    r"date|dates|period|span|range|missing|complete|category|categories|"
    r"type|types|locale|locales|occurrence|occurrences|count|counts|"
    r"caused|because of|due to|led to|resulted in|effect|impact)\b",
    flags=re.IGNORECASE,
)


def parse_claims_from_text(text: str) -> list[ExtractedClaim]:
    """Deterministically split factual-looking sentences into ExtractedClaim models."""

    claims: list[ExtractedClaim] = []
    for sentence in _SENTENCE_SPLIT_PATTERN.split(text.strip()):
        cleaned = sentence.strip()
        if not cleaned or not _FACTUAL_HINT_PATTERN.search(cleaned):
            continue
        claims.append(
            ExtractedClaim(
                claim_id=_claim_id(cleaned),
                text=cleaned,
                claim_type=_infer_claim_type(cleaned),
                evidence_ids=_extract_evidence_ids(cleaned),
                confidence=0.5,
            )
        )
    return claims


def claims_from_findings(findings: list[Finding]) -> list[ExtractedClaim]:
    """Return claims already attached to findings."""

    return [claim for finding in findings for claim in finding.claims]


def _extract_evidence_ids(text: str) -> list[str]:
    return re.findall(r"\b[a-z0-9][a-z0-9-]*-[a-f0-9]{10}\b", text.lower())


def _infer_claim_type(text: str) -> ClaimType:
    normalized = text.lower()
    if any(word in normalized for word in ("caused", "because of", "due to", "led to")):
        return ClaimType.CAUSAL
    if any(word in normalized for word in ("increase", "decrease", "trend")):
        return ClaimType.TREND
    if any(word in normalized for word in ("score", "model assigns", "probability", "risk")):
        return ClaimType.PREDICTIVE
    if any(word in normalized for word in ("more", "less", "higher", "lower")):
        return ClaimType.COMPARATIVE
    return ClaimType.DESCRIPTIVE


def _claim_id(text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return f"claim-{digest}"
