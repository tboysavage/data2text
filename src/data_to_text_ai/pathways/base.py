"""Shared pathway support checks used by hybrid routing and validation."""

from __future__ import annotations

import re
from collections.abc import Iterable

from data_to_text_ai.schemas.profile import ColumnProfile, DataProfile
from data_to_text_ai.schemas.routing import Pathway

_TREATMENT_TOKENS = {
    "arm",
    "campaign",
    "experiment",
    "exposure",
    "intervention",
    "policy",
    "program",
    "treatment",
}
_OUTCOME_TOKENS = {
    "actual",
    "class",
    "diagnosis",
    "label",
    "num",
    "outcome",
    "result",
    "status",
    "target",
}
_COMPARATOR_TOKENS = {"baseline", "cohort", "comparator", "control", "group", "variant"}
_CAUSAL_METADATA_KEYS = {
    "causal",
    "causal_metadata",
    "causal_ready",
    "has_causal_metadata",
    "intervention",
    "treatment",
}


def is_empty_profile(profile: DataProfile) -> bool:
    """Return whether a profile has no analyzable data."""

    return profile.row_count == 0 or profile.column_count == 0


def date_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return columns inferred as dates."""

    return [column for column in profile.columns if column.semantic_type == "datetime"]


def numeric_metric_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return numeric columns that can support metric-oriented analysis."""

    return [
        column
        for column in profile.columns
        if column.semantic_type in {"integer", "numeric"}
        and not bool(column.metadata.get("is_identifier"))
    ]


def prediction_like_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return columns with prediction-like names or metadata."""

    prediction_tokens = {"forecast", "prediction", "prob", "risk", "score"}
    return [
        column
        for column in profile.columns
        if bool(column.metadata.get("is_likely_prediction"))
        or _contains_any_token(column.column_name, prediction_tokens)
        or "probability" in _normalize(column.column_name)
    ]


def dimension_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return categorical columns that can support segment comparisons."""

    return [
        column
        for column in profile.columns
        if column.semantic_type == "categorical"
        and not bool(column.metadata.get("is_identifier"))
        and bool(column.metadata.get("is_likely_dimension", True))
    ]


def outcome_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return columns that look like observed targets or outcomes."""

    return [
        column
        for column in profile.columns
        if bool(column.metadata.get("is_likely_target"))
        or _contains_any_token(column.column_name, _OUTCOME_TOKENS)
    ]


def target_candidate_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return likely target columns suitable for target-aware descriptive evidence."""

    candidates: list[tuple[int, ColumnProfile]] = []
    for column in profile.columns:
        score = _target_candidate_score(column)
        if score >= 40:
            candidates.append((score, column))
    return [
        column
        for _, column in sorted(
            candidates,
            key=lambda item: (-item[0], item[1].column_name),
        )
    ]


def likely_target_column(profile: DataProfile) -> ColumnProfile | None:
    """Return the strongest likely target column, if one exists."""

    candidates = target_candidate_columns(profile)
    return candidates[0] if candidates else None


def treatment_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return columns that look like treatments or interventions."""

    return [
        column
        for column in profile.columns
        if _contains_any_token(column.column_name, _TREATMENT_TOKENS)
        or column.metadata.get("causal_role") in {"intervention", "treatment"}
    ]


def comparator_columns(profile: DataProfile) -> list[ColumnProfile]:
    """Return columns with explicit comparator-like names or metadata."""

    return [
        column
        for column in profile.columns
        if _contains_any_token(column.column_name, _COMPARATOR_TOKENS)
        or column.metadata.get("causal_role") == "comparator"
    ]


def has_date_column(profile: DataProfile) -> bool:
    """Return whether a profile has at least one date column."""

    return bool(date_columns(profile))


def has_numeric_metric(profile: DataProfile) -> bool:
    """Return whether a profile has at least one numeric metric column."""

    return bool(numeric_metric_columns(profile))


def has_prediction_like_column(profile: DataProfile) -> bool:
    """Return whether a profile has prediction-like columns."""

    return bool(prediction_like_columns(profile))


def has_likely_target_column(profile: DataProfile) -> bool:
    """Return whether a profile has a likely target or outcome column."""

    return likely_target_column(profile) is not None


def has_segment_column(profile: DataProfile) -> bool:
    """Return whether a profile has segment/dimension columns."""

    return bool(dimension_columns(profile))


def has_comparator(profile: DataProfile) -> bool:
    """Return whether a profile has explicit comparator columns."""

    return bool(comparator_columns(profile))


def has_anomaly_context(profile: DataProfile) -> bool:
    """Return whether anomaly explanation has a date, segment, or comparator context."""

    return has_comparator(profile) or has_date_column(profile) or has_segment_column(profile)


def supports_anomaly_explanation(profile: DataProfile) -> bool:
    """Return whether the profile can support anomaly explanation."""

    return has_numeric_metric(profile) and has_anomaly_context(profile)


def supports_causal_recommendation(profile: DataProfile) -> bool:
    """Return whether the profile has enough causal structure for causal language."""

    return (
        bool(treatment_columns(profile))
        or bool(outcome_columns(profile))
        or has_comparator(profile)
        or has_causal_metadata(profile)
    )


def has_causal_metadata(profile: DataProfile) -> bool:
    """Return whether profile or column metadata explicitly marks causal readiness."""

    if any(bool(profile.metadata.get(key)) for key in _CAUSAL_METADATA_KEYS):
        return True
    return any(
        column.metadata.get("causal_role") in {"comparator", "intervention", "outcome", "treatment"}
        for column in profile.columns
    )


def is_supported(pathway: Pathway, profile: DataProfile) -> bool:
    """Return whether a pathway is supportable for a profile."""

    if is_empty_profile(profile):
        return pathway == Pathway.DATA_QUALITY_NO_ANSWER
    if pathway == Pathway.DATA_QUALITY_NO_ANSWER:
        return True
    if pathway in {Pathway.GENERAL_DESCRIPTIVE_SUMMARY, Pathway.QUESTION_ANSWERING}:
        return True
    if pathway == Pathway.TARGETED_DESCRIPTIVE_INSIGHTS:
        return has_likely_target_column(profile)
    if pathway == Pathway.TREND_SUMMARY:
        return has_date_column(profile)
    if pathway == Pathway.FORECAST_NARRATIVE:
        return has_date_column(profile)
    if pathway == Pathway.PASSIVE_PREDICTION_COMMENTARY:
        return has_prediction_like_column(profile)
    if pathway == Pathway.ANOMALY_EXPLANATION:
        return supports_anomaly_explanation(profile)
    if pathway == Pathway.SEGMENT_COMPARISON:
        return has_segment_column(profile)
    if pathway == Pathway.CAUSAL_RECOMMENDATION:
        return supports_causal_recommendation(profile)
    return False


def dedupe_pathways(pathways: Iterable[Pathway]) -> list[Pathway]:
    """Return pathways in first-seen order without duplicates."""

    seen: set[Pathway] = set()
    deduped: list[Pathway] = []
    for pathway in pathways:
        if pathway not in seen:
            deduped.append(pathway)
            seen.add(pathway)
    return deduped


def _contains_any_token(column_name: str, tokens: set[str]) -> bool:
    normalized_tokens = set(_normalize(column_name).split("_"))
    return bool(normalized_tokens.intersection(tokens))


def _target_candidate_score(column: ColumnProfile) -> int:
    if column.semantic_type in {"datetime", "identifier", "text", "unknown"}:
        return 0
    if bool(column.metadata.get("is_likely_prediction")):
        return 0

    normalized_name = _normalize(column.column_name)
    tokens = set(normalized_name.split("_"))
    score = 0
    if bool(column.metadata.get("is_likely_target")):
        score += 80
    if tokens.intersection(_OUTCOME_TOKENS):
        score += 60
    if column.semantic_type == "boolean":
        score += 20
    if column.semantic_type in {"categorical", "integer", "numeric"}:
        if column.distinct_count == 2:
            score += 25
        elif 2 < column.distinct_count <= 10:
            score += 15
    if column.metadata.get("distinct_rate") == 1.0:
        score -= 50
    return score


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
