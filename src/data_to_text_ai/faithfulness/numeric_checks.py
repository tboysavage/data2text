"""Deterministic numeric faithfulness checks for extracted claims."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from data_to_text_ai.schemas.evidence import EvidenceSlice
from data_to_text_ai.schemas.narrative import ExtractedClaim

_NUMBER_PATTERN = re.compile(
    r"(?<![\w-])(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?P<percent>\s*%)?"
)
_LIKELY_EVIDENCE_REF_PATTERN = re.compile(r"\b(?:evidence|claim|route|pack)[-_]?\d+\b", re.I)


class NumericCheckSettings(BaseModel):
    """Configurable tolerances for numeric claim checks."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    absolute_tolerance: float = Field(default=1e-6, ge=0.0)
    relative_tolerance: float = Field(default=0.01, ge=0.0)


@dataclass(frozen=True)
class ClaimNumber:
    """Number parsed from claim text."""

    text: str
    value: float
    is_percent: bool


@dataclass(frozen=True)
class NumericCheckResult:
    """Result for one numeric check."""

    number: ClaimNumber
    supported: bool
    matched_value: float | None = None
    matched_key: str | None = None
    evidence_id: str | None = None


def extract_numbers(text: str) -> list[ClaimNumber]:
    """Extract numeric mentions from claim text, excluding likely citation IDs."""

    numbers: list[ClaimNumber] = []
    for match in _NUMBER_PATTERN.finditer(text):
        token = match.group(0).strip()
        if _is_inside_evidence_ref(text, match.start(), match.end()) or _is_rank_or_list_index(
            text,
            match.start(),
            match.end(),
        ):
            continue
        raw_value = float(match.group("number").replace(",", ""))
        is_percent = bool(match.group("percent"))
        numbers.append(
            ClaimNumber(
                text=token,
                value=raw_value / 100 if is_percent else raw_value,
                is_percent=is_percent,
            )
        )
    return numbers


def check_claim_numbers(
    claim: ExtractedClaim,
    evidence: list[EvidenceSlice],
    *,
    settings: NumericCheckSettings | None = None,
) -> list[NumericCheckResult]:
    """Check that every number in a claim is present in linked evidence values."""

    resolved_settings = settings or NumericCheckSettings()
    evidence_numbers = _evidence_numbers(evidence)
    results: list[NumericCheckResult] = []
    for number in extract_numbers(claim.text):
        match = _find_numeric_match(number, evidence_numbers, resolved_settings)
        results.append(
            NumericCheckResult(
                number=number,
                supported=match is not None,
                matched_value=match[0] if match else None,
                matched_key=match[1] if match else None,
                evidence_id=match[2] if match else None,
            )
        )
    return results


def _find_numeric_match(
    number: ClaimNumber,
    evidence_numbers: list[tuple[float, str, str]],
    settings: NumericCheckSettings,
) -> tuple[float, str, str] | None:
    for evidence_value, key, evidence_id in evidence_numbers:
        candidates = [number.value]
        if number.is_percent:
            candidates.append(number.value * 100)
        for candidate in candidates:
            if _within_tolerance(candidate, evidence_value, settings):
                return evidence_value, key, evidence_id
    return None


def _within_tolerance(
    claim_value: float,
    evidence_value: float,
    settings: NumericCheckSettings,
) -> bool:
    absolute_delta = abs(claim_value - evidence_value)
    if absolute_delta <= settings.absolute_tolerance:
        return True
    scale = max(abs(evidence_value), settings.absolute_tolerance, 1.0)
    return absolute_delta / scale <= settings.relative_tolerance


def _evidence_numbers(evidence: list[EvidenceSlice]) -> list[tuple[float, str, str]]:
    numbers: list[tuple[float, str, str]] = []
    for evidence_slice in evidence:
        for key, value in evidence_slice.values.items():
            if isinstance(value, bool) or value is None:
                continue
            if isinstance(value, int | float):
                numbers.append((float(value), key, evidence_slice.evidence_id))
    return numbers


def _is_inside_evidence_ref(text: str, start: int, end: int) -> bool:
    window_start = max(0, start - 16)
    window_end = min(len(text), end + 16)
    return bool(_LIKELY_EVIDENCE_REF_PATTERN.search(text[window_start:window_end]))


def _is_rank_or_list_index(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 24) : start].lower()
    after = text[end : min(len(text), end + 8)].lower()
    if after.startswith(("st", "nd", "rd", "th")):
        return True
    if re.search(r"\b(top|bottom|rank|ranked|ranking|number|no\.?)\s*$", before):
        return True
    sentence_prefix = text[:start].strip()
    return not sentence_prefix and after.startswith((".", ")"))
