"""Helpers for constructing deterministic evidence slices and packs."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from typing import Any, cast

import numpy as np
import pandas as pd

from data_to_text_ai.schemas._types import ScalarValue
from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.profile import ColumnProfile, DataProfile

DEFAULT_CAVEAT = "Evidence is computed deterministically from the profiled dataframe."


def make_evidence_slice(
    *,
    dataset_id: str,
    pathway: str,
    kind: EvidenceKind,
    title: str,
    source_columns: Iterable[str],
    row_count: int,
    calculation: str,
    values: Mapping[str, Any],
    caveats: Iterable[str] | None = None,
    description: str | None = None,
    row_filter: str | None = None,
    confidence: float | None = None,
) -> EvidenceSlice:
    """Create a deterministic EvidenceSlice with a stable content-derived ID."""

    resolved_source_columns = tuple(source_columns)
    resolved_caveats = tuple(caveats or (DEFAULT_CAVEAT,))
    normalized_values = normalize_values(values)
    evidence_id = stable_evidence_id(
        dataset_id=dataset_id,
        pathway=pathway,
        title=title,
        source_columns=resolved_source_columns,
        calculation=calculation,
        values=normalized_values,
    )

    return EvidenceSlice(
        evidence_id=evidence_id,
        kind=kind,
        dataset_id=dataset_id,
        title=title,
        description=description,
        columns=list(resolved_source_columns),
        source_columns=list(resolved_source_columns),
        row_count=max(0, int(row_count)),
        calculation=calculation,
        caveats=list(resolved_caveats),
        row_filter=row_filter,
        values=normalized_values,
        confidence=confidence,
    )


def make_evidence_pack(
    *,
    dataset_id: str,
    pathway: str,
    evidence: Iterable[EvidenceSlice],
    coverage_notes: Iterable[str] | None = None,
) -> EvidencePack:
    """Create an EvidencePack with a deterministic content-derived pack ID."""

    evidence_list = [
        _with_evidence_alias(index, item) for index, item in enumerate(evidence, start=1)
    ]
    evidence_ids = [item.evidence_id for item in evidence_list]
    digest = _stable_digest(
        {"dataset_id": dataset_id, "pathway": pathway, "evidence_ids": evidence_ids}
    )
    return EvidencePack(
        pack_id=f"{_slug(dataset_id)}-{_slug(pathway)}-{digest[:10]}",
        dataset_id=dataset_id,
        evidence=evidence_list,
        coverage_notes=list(coverage_notes or ()),
        metadata={"pathway": pathway, "evidence_count": len(evidence_list)},
    )


def _with_evidence_alias(index: int, evidence: EvidenceSlice) -> EvidenceSlice:
    metadata = dict(evidence.metadata)
    metadata.setdefault("evidence_alias", f"E{index}")
    metadata.setdefault("evidence_index", index)
    return evidence.model_copy(update={"metadata": metadata})


def stable_evidence_id(
    *,
    dataset_id: str,
    pathway: str,
    title: str,
    source_columns: Iterable[str],
    calculation: str,
    values: Mapping[str, ScalarValue],
) -> str:
    """Return a stable evidence ID for the evidence content."""

    payload = {
        "dataset_id": dataset_id,
        "pathway": pathway,
        "title": title,
        "source_columns": list(source_columns),
        "calculation": calculation,
        "values": dict(values),
    }
    digest = _stable_digest(payload)
    return f"{_slug(dataset_id)}-{_slug(pathway)}-{_slug(title)}-{digest[:10]}"


def normalize_values(values: Mapping[str, Any]) -> dict[str, ScalarValue]:
    """Normalize arbitrary pandas/numpy values into schema-supported scalar values."""

    return {str(key): to_scalar(value) for key, value in values.items()}


def to_scalar(value: Any) -> ScalarValue:
    """Convert pandas and numpy scalar values into plain JSON-like scalars."""

    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        return str(value.isoformat())
    if isinstance(value, np.generic):
        return to_scalar(value.item())
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if isinstance(value, str | int | float | bool):
        return cast(ScalarValue, value)
    if pd.isna(value):
        return None
    return str(value)


def likely_metric_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return likely metric columns, falling back to any numeric profile columns."""

    numeric_columns = [
        column for column in profile.columns if column.semantic_type in {"integer", "numeric"}
    ]
    likely_columns = [
        column for column in numeric_columns if bool(column.metadata.get("is_likely_metric"))
    ]
    return likely_columns or numeric_columns


def likely_dimension_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return likely dimension columns from the profile."""

    return [
        column
        for column in profile.columns
        if column.semantic_type == "categorical"
        and bool(column.metadata.get("is_likely_dimension", True))
    ]


def likely_date_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return date columns from the profile."""

    return [column for column in profile.columns if column.semantic_type == "datetime"]


def likely_prediction_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return prediction-like columns from the profile."""

    prediction_tokens = {"forecast", "prediction", "prob", "risk", "score"}
    return [
        column
        for column in profile.columns
        if bool(column.metadata.get("is_likely_prediction"))
        or _contains_any_token(column.column_name, prediction_tokens)
        or "probability" in _slug(column.column_name).replace("-", "_")
    ]


def likely_outcome_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return target or outcome-like columns from the profile."""

    outcome_tokens = {"actual", "label", "outcome", "target"}
    return [
        column
        for column in profile.columns
        if bool(column.metadata.get("is_likely_target"))
        or _contains_any_token(column.column_name, outcome_tokens)
    ]


def _stable_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "evidence"


def _contains_any_token(column_name: str, tokens: set[str]) -> bool:
    normalized_tokens = set(re.sub(r"[^a-z0-9]+", "_", column_name.lower()).split("_"))
    return bool(normalized_tokens.intersection(tokens))
