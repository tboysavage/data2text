"""Deterministic entity checks against evidence and profile context."""

from __future__ import annotations

import re
from dataclasses import dataclass

from data_to_text_ai.schemas.evidence import EvidenceSlice
from data_to_text_ai.schemas.narrative import ExtractedClaim
from data_to_text_ai.schemas.profile import DataProfile

_ENTITY_PATTERN = re.compile(r"\b[A-Z][A-Za-z0-9&_.-]*(?:\s+[A-Z][A-Za-z0-9&_.-]*)*\b")
_STOP_ENTITIES = {
    "A",
    "Additionally",
    "Also",
    "Among",
    "An",
    "And",
    "Average",
    "Because",
    "Caveats",
    "Data",
    "Dataset",
    "Evidence",
    "Following",
    "For",
    "Groups",
    "In",
    "Individuals",
    "It",
    "Key",
    "Measurements",
    "Missing",
    "Most",
    "Observations",
    "Other",
    "Patients",
    "Records",
    "The",
    "There",
    "This",
    "Values",
    "Variables",
    "When",
}
_QUOTED_STOP_ENTITIES_KEEP_CHECKING = {"Other"}


@dataclass(frozen=True)
class EntityCheckResult:
    """Result for one entity mention."""

    entity: str
    supported: bool


def extract_entities(text: str) -> list[str]:
    """Extract simple proper-noun/entity mentions from claim text."""

    entities: list[str] = []
    for match in _ENTITY_PATTERN.finditer(text):
        entity = _strip_stop_prefix(match.group(0).strip())
        if not entity:
            continue
        if _should_skip_entity(text, match.start(), match.end(), entity):
            continue
        if re.fullmatch(r"Evidence\s+\d+", entity, flags=re.I):
            continue
        entities.append(entity)
    return entities


def check_claim_entities(
    claim: ExtractedClaim,
    evidence: list[EvidenceSlice],
    profile: DataProfile | None = None,
) -> list[EntityCheckResult]:
    """Check that mentioned entities exist in evidence or profile context."""

    known_entities = collect_supported_entities(evidence, profile)
    return [
        EntityCheckResult(entity=entity, supported=_entity_supported(entity, known_entities))
        for entity in extract_entities(claim.text)
    ]


def collect_supported_entities(
    evidence: list[EvidenceSlice],
    profile: DataProfile | None = None,
) -> set[str]:
    """Collect entity strings from evidence values, filters, source columns, and profile columns."""

    entities: set[str] = set()
    if profile is not None:
        entities.add(profile.dataset_id)
        for column in profile.columns:
            entities.add(column.column_name)
            entities.update(str(value) for value in column.sample_values if value is not None)

    for evidence_slice in evidence:
        entities.add(evidence_slice.dataset_id)
        entities.add(evidence_slice.title)
        if evidence_slice.description:
            entities.add(evidence_slice.description)
        entities.update(evidence_slice.source_columns)
        entities.update(evidence_slice.columns)
        if evidence_slice.row_filter:
            entities.update(_tokens_from_filter(evidence_slice.row_filter))
        for key, value in evidence_slice.values.items():
            entities.add(key)
            if isinstance(value, str):
                entities.add(value)
    return {_normalize_entity(entity) for entity in entities if entity}


def _entity_supported(entity: str, known_entities: set[str]) -> bool:
    normalized = _normalize_entity(entity)
    return normalized in known_entities or any(normalized in known for known in known_entities)


def _should_skip_entity(text: str, start: int, end: int, entity: str) -> bool:
    if entity.isupper() and len(entity) <= 3:
        return True
    if entity not in _STOP_ENTITIES:
        return False
    return entity not in _QUOTED_STOP_ENTITIES_KEEP_CHECKING or not _is_quoted(text, start, end)


def _strip_stop_prefix(entity: str) -> str:
    parts = entity.split()
    while len(parts) > 1 and parts[0] in _STOP_ENTITIES:
        parts = parts[1:]
    return " ".join(parts)


def _is_quoted(text: str, start: int, end: int) -> bool:
    previous_char = text[start - 1] if start > 0 else ""
    next_char = text[end] if end < len(text) else ""
    return previous_char in {"'", '"'} and next_char in {"'", '"'}


def _normalize_entity(entity: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", entity.lower()).strip()


def _tokens_from_filter(row_filter: str) -> set[str]:
    return {
        token.strip("'\" ")
        for token in re.split(r"[=,;()]+|\band\b|\bor\b", row_filter)
        if token
    }
