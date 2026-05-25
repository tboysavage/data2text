"""Deterministic trend evidence generation."""

from __future__ import annotations

from typing import cast

import pandas as pd

from data_to_text_ai.data.evidence_store import (
    likely_date_columns,
    likely_metric_columns,
    make_evidence_pack,
    make_evidence_slice,
    to_scalar,
)
from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.profile import DataProfile

PATHWAY = "trend"


def generate_trend_evidence(dataframe: pd.DataFrame, profile: DataProfile) -> EvidencePack:
    """Aggregate likely metrics by detected date grain and compute period changes."""

    date_column = _first_existing_column(
        dataframe,
        [column.column_name for column in likely_date_columns(profile)],
    )
    metric_columns = [
        column.column_name
        for column in likely_metric_columns(profile)
        if column.column_name in dataframe.columns
    ]
    evidence: list[EvidenceSlice] = []

    if date_column is None or not metric_columns:
        evidence.append(
            make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.DATA_QUALITY,
                title="Trend pathway unsupported",
                source_columns=[date_column] if date_column else metric_columns,
                row_count=int(dataframe.shape[0]),
                calculation="check for at least one date column and likely metric column",
                values={
                    "has_date_column": date_column is not None,
                    "metric_column_count": len(metric_columns),
                },
                caveats=["Trend evidence requires a date column and at least one numeric metric."],
            )
        )
        return make_evidence_pack(dataset_id=profile.dataset_id, pathway=PATHWAY, evidence=evidence)

    periods = _period_series(dataframe[date_column])
    grain = str(periods.attrs["grain"])
    working = dataframe.assign(__period=periods).dropna(subset=["__period"])

    for metric_column in metric_columns:
        numeric = pd.to_numeric(working[metric_column], errors="coerce")
        grouped = (
            working.assign(__metric=numeric)
            .dropna(subset=["__metric"])
            .groupby("__period", sort=True)["__metric"]
            .sum()
        )
        if grouped.empty:
            continue
        evidence.append(
            _trend_slice(
                profile,
                date_column,
                metric_column,
                grain,
                grouped,
                row_count=int(numeric.notna().sum()),
            )
        )

    return make_evidence_pack(dataset_id=profile.dataset_id, pathway=PATHWAY, evidence=evidence)


def _trend_slice(
    profile: DataProfile,
    date_column: str,
    metric_column: str,
    grain: str,
    grouped: pd.Series,
    row_count: int,
) -> EvidenceSlice:
    changes = grouped.diff()
    pct_changes = grouped.pct_change().replace([float("inf"), float("-inf")], pd.NA)
    largest_abs_period = _largest_abs_index(changes)
    largest_pct_period = _largest_abs_index(pct_changes)
    values = {
        "date_column": date_column,
        "metric_column": metric_column,
        "date_grain": grain,
        "period_count": int(grouped.shape[0]),
        "first_period": str(grouped.index[0]),
        "last_period": str(grouped.index[-1]),
        "first_value": to_scalar(grouped.iloc[0]),
        "last_value": to_scalar(grouped.iloc[-1]),
        "total_change": to_scalar(grouped.iloc[-1] - grouped.iloc[0]),
        "total_pct_change": to_scalar((grouped.iloc[-1] - grouped.iloc[0]) / grouped.iloc[0])
        if grouped.iloc[0] != 0
        else None,
        "largest_abs_change_period": str(largest_abs_period)
        if largest_abs_period is not None
        else None,
        "largest_abs_change": to_scalar(changes.loc[largest_abs_period])
        if largest_abs_period is not None
        else None,
        "largest_pct_change_period": str(largest_pct_period)
        if largest_pct_period is not None
        else None,
        "largest_pct_change": to_scalar(pct_changes.loc[largest_pct_period])
        if largest_pct_period is not None
        else None,
    }
    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.AGGREGATE,
        title=f"Trend for {metric_column} by {grain}",
        source_columns=[date_column, metric_column],
        row_count=row_count,
        calculation=(
            f"parse {date_column}; aggregate sum({metric_column}) by {grain}; "
            "diff and pct_change"
        ),
        values=values,
        caveats=["Missing dates or metric values are excluded from trend aggregation."],
    )


def _period_series(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    grain = _detect_date_grain(parsed)
    period_code = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}[grain]
    periods = parsed.dt.to_period(period_code).astype("string")
    periods.attrs["grain"] = grain
    return periods


def _detect_date_grain(parsed: pd.Series) -> str:
    unique_dates = parsed.dropna().drop_duplicates().sort_values()
    if unique_dates.shape[0] < 2:
        return "day"
    median_days = unique_dates.diff().dropna().dt.total_seconds().median() / 86_400
    if median_days <= 1.5:
        return "day"
    if median_days <= 8:
        return "week"
    if median_days <= 35:
        return "month"
    if median_days <= 100:
        return "quarter"
    return "year"


def _largest_abs_index(series: pd.Series) -> object | None:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return None
    return cast(object, clean.abs().idxmax())


def _first_existing_column(dataframe: pd.DataFrame, columns: list[str]) -> str | None:
    for column in columns:
        if column in dataframe.columns:
            return column
    return None
