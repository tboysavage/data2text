"""Deterministic descriptive evidence generation."""

from __future__ import annotations

from collections import Counter

import pandas as pd

from data_to_text_ai.data.evidence_store import (
    likely_dimension_columns,
    make_evidence_pack,
    make_evidence_slice,
    to_scalar,
)
from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.profile import DataProfile

PATHWAY = "descriptive"


def generate_descriptive_evidence(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    *,
    top_n: int = 5,
) -> EvidencePack:
    """Generate deterministic descriptive evidence for a profiled dataframe."""

    evidence: list[EvidenceSlice] = [
        _dataset_shape_slice(dataframe, profile),
        _column_type_summary_slice(dataframe, profile),
    ]
    missingness_slice = _missingness_warnings_slice(dataframe, profile)
    if missingness_slice is not None:
        evidence.append(missingness_slice)
    evidence.extend(_datetime_summary_slices(dataframe, profile))
    evidence.extend(_numeric_summary_slices(dataframe, profile))
    evidence.extend(_top_category_slices(dataframe, profile, top_n=top_n))

    return make_evidence_pack(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        evidence=evidence,
    )


def _dataset_shape_slice(dataframe: pd.DataFrame, profile: DataProfile) -> EvidenceSlice:
    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.DATA_PROFILE,
        title="Dataset shape",
        source_columns=list(dataframe.columns),
        row_count=int(dataframe.shape[0]),
        calculation="count rows and columns from dataframe and profile",
        values={
            "profile_row_count": profile.row_count,
            "profile_column_count": profile.column_count,
            "dataframe_row_count": int(dataframe.shape[0]),
            "dataframe_column_count": int(dataframe.shape[1]),
        },
        caveats=["Profile row count may exceed dataframe row count when loading is capped."],
    )


def _column_type_summary_slice(dataframe: pd.DataFrame, profile: DataProfile) -> EvidenceSlice:
    counts = Counter(column.semantic_type for column in profile.columns)
    values = {f"{semantic_type}_columns": count for semantic_type, count in sorted(counts.items())}
    values["total_columns"] = len(profile.columns)
    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.DATA_PROFILE,
        title="Column type summary",
        source_columns=list(dataframe.columns),
        row_count=int(dataframe.shape[0]),
        calculation="count profiled columns by semantic_type",
        values=values,
        caveats=[
            "Column semantic types are deterministic inferences from names, dtypes, and values."
        ],
    )


def _missingness_warnings_slice(
    dataframe: pd.DataFrame,
    profile: DataProfile,
) -> EvidenceSlice | None:
    warning_columns = [column for column in profile.columns if column.warnings]
    if not warning_columns and not profile.notes and profile.missing_rate == 0:
        return None

    values: dict[str, object] = {
        "dataset_missing_rate": profile.missing_rate,
        "warning_column_count": len(warning_columns),
        "profile_note_count": len(profile.notes),
    }
    for index, column in enumerate(warning_columns[:5], start=1):
        values[f"warning_{index}_column"] = column.column_name
        values[f"warning_{index}_missing_rate"] = column.missing_rate

    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.DATA_QUALITY,
        title="Missingness warnings",
        source_columns=[column.column_name for column in warning_columns]
        or list(dataframe.columns),
        row_count=int(dataframe.shape[0]),
        calculation="collect profile notes and column warnings related to missingness",
        values=values,
        caveats=profile.notes or ["No dataset-level caveats were emitted by profiling."],
    )


def _numeric_summary_slices(dataframe: pd.DataFrame, profile: DataProfile) -> list[EvidenceSlice]:
    evidence: list[EvidenceSlice] = []
    numeric_columns = [
        column for column in profile.columns if column.semantic_type in {"integer", "numeric"}
    ]
    for column in numeric_columns:
        if column.column_name not in dataframe.columns:
            continue
        numeric = pd.to_numeric(dataframe[column.column_name], errors="coerce").dropna()
        if numeric.empty:
            continue
        evidence.append(
            make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.STATISTIC,
                title=f"Numeric summary for {column.column_name}",
                source_columns=[column.column_name],
                row_count=int(numeric.shape[0]),
                calculation=f"to_numeric({column.column_name}); min, max, mean, median",
                values={
                    "column": column.column_name,
                    "min": to_scalar(numeric.min()),
                    "max": to_scalar(numeric.max()),
                    "mean": float(numeric.mean()),
                    "median": float(numeric.median()),
                    "non_null_count": int(numeric.shape[0]),
                },
                caveats=["Non-numeric and missing values are excluded from numeric summaries."],
            )
        )
    return evidence


def _datetime_summary_slices(dataframe: pd.DataFrame, profile: DataProfile) -> list[EvidenceSlice]:
    evidence: list[EvidenceSlice] = []
    datetime_columns = [column for column in profile.columns if column.semantic_type == "datetime"]
    for column in datetime_columns:
        if column.column_name not in dataframe.columns:
            continue
        parsed = pd.to_datetime(dataframe[column.column_name], errors="coerce").dropna()
        if parsed.empty:
            continue
        min_date = parsed.min()
        max_date = parsed.max()
        evidence.append(
            make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.STATISTIC,
                title=f"Date range for {column.column_name}",
                source_columns=[column.column_name],
                row_count=int(parsed.shape[0]),
                calculation=f"to_datetime({column.column_name}); min, max, year bounds",
                values={
                    "column": column.column_name,
                    "min_date": to_scalar(min_date),
                    "max_date": to_scalar(max_date),
                    "min_year": int(min_date.year),
                    "min_month": int(min_date.month),
                    "min_day": int(min_date.day),
                    "min_month_name": str(min_date.month_name()),
                    "max_year": int(max_date.year),
                    "max_month": int(max_date.month),
                    "max_day": int(max_date.day),
                    "max_month_name": str(max_date.month_name()),
                    "non_null_count": int(parsed.shape[0]),
                },
                caveats=["Missing or unparsable date values are excluded from date summaries."],
            )
        )
    return evidence


def _top_category_slices(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    *,
    top_n: int,
) -> list[EvidenceSlice]:
    evidence: list[EvidenceSlice] = []
    for column in likely_dimension_columns(profile):
        if column.column_name not in dataframe.columns:
            continue
        counts = dataframe[column.column_name].dropna().astype("string").value_counts().head(top_n)
        if counts.empty:
            continue
        values: dict[str, object] = {
            "column": column.column_name,
            "category_count": int(column.distinct_count),
            "top_category_count": int(counts.shape[0]),
        }
        for index, (category, count) in enumerate(counts.items(), start=1):
            values[f"top_{index}_category"] = str(category)
            values[f"top_{index}_count"] = int(count)

        evidence.append(
            make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.AGGREGATE,
                title=f"Top categories for {column.column_name}",
                source_columns=[column.column_name],
                row_count=int(dataframe[column.column_name].notna().sum()),
                calculation=(
                    f"nunique({column.column_name}); "
                    f"value_counts({column.column_name}).head({top_n})"
                ),
                values=values,
                caveats=[
                    "Missing values are excluded from distinct and top-category counts.",
                    "Top categories may be a subset when total distinct categories exceed "
                    "the display limit.",
                ],
            )
        )
    return evidence
