"""Deterministic anomaly evidence generation."""

from __future__ import annotations

from typing import cast

import pandas as pd

from data_to_text_ai.data.evidence_store import (
    likely_date_columns,
    likely_dimension_columns,
    likely_metric_columns,
    make_evidence_pack,
    make_evidence_slice,
    to_scalar,
)
from data_to_text_ai.pathways.trend import _detect_date_grain
from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.profile import DataProfile

PATHWAY = "anomaly"


def generate_anomaly_evidence(dataframe: pd.DataFrame, profile: DataProfile) -> EvidencePack:
    """Identify largest absolute and percentage metric changes over time."""

    date_columns = [column.column_name for column in likely_date_columns(profile)]
    date_column = next((column for column in date_columns if column in dataframe.columns), None)
    metrics = [
        column.column_name
        for column in likely_metric_columns(profile)
        if column.column_name in dataframe.columns
    ]
    dimensions = [
        column.column_name
        for column in likely_dimension_columns(profile)
        if column.column_name in dataframe.columns
    ]
    evidence: list[EvidenceSlice] = []

    if date_column is None or not metrics:
        evidence.append(
            make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.DATA_QUALITY,
                title="Anomaly pathway unsupported",
                source_columns=([date_column] if date_column else []) + metrics,
                row_count=int(dataframe.shape[0]),
                calculation="check for date column and likely metric columns",
                values={"has_date_column": date_column is not None, "metric_count": len(metrics)},
                caveats=["Anomaly evidence requires a date column and a numeric metric."],
            )
        )
        return make_evidence_pack(dataset_id=profile.dataset_id, pathway=PATHWAY, evidence=evidence)

    period_data = _period_dataframe(dataframe, date_column)
    for metric in metrics:
        grouped = _metric_by_period(period_data, metric)
        if grouped.empty:
            continue
        evidence.append(
            _anomaly_slice(profile, date_column, metric, grouped, period_data, dimensions)
        )

    return make_evidence_pack(dataset_id=profile.dataset_id, pathway=PATHWAY, evidence=evidence)


def _period_dataframe(dataframe: pd.DataFrame, date_column: str) -> pd.DataFrame:
    parsed = pd.to_datetime(dataframe[date_column], errors="coerce")
    grain = _detect_date_grain(parsed)
    period_code = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}[grain]
    working = dataframe.copy()
    working["__period"] = parsed.dt.to_period(period_code).astype("string")
    working.attrs["grain"] = grain
    return working.dropna(subset=["__period"])


def _metric_by_period(period_data: pd.DataFrame, metric: str) -> pd.Series:
    working = period_data[["__period", metric]].copy()
    working[metric] = pd.to_numeric(working[metric], errors="coerce")
    return working.dropna().groupby("__period", sort=True)[metric].sum()


def _anomaly_slice(
    profile: DataProfile,
    date_column: str,
    metric: str,
    grouped: pd.Series,
    period_data: pd.DataFrame,
    dimensions: list[str],
) -> EvidenceSlice:
    changes = grouped.diff()
    pct_changes = grouped.pct_change().replace([float("inf"), float("-inf")], pd.NA)
    largest_abs_period = _largest_abs_index(changes)
    largest_pct_period = _largest_abs_index(pct_changes)
    contributor_values = _top_contributor(period_data, metric, dimensions, largest_abs_period)
    values = {
        "date_column": date_column,
        "metric_column": metric,
        "date_grain": str(period_data.attrs["grain"]),
        "largest_abs_change_period": str(largest_abs_period) if largest_abs_period else None,
        "largest_abs_change": to_scalar(changes.loc[largest_abs_period])
        if largest_abs_period is not None
        else None,
        "largest_pct_change_period": str(largest_pct_period) if largest_pct_period else None,
        "largest_pct_change": to_scalar(pct_changes.loc[largest_pct_period])
        if largest_pct_period is not None
        else None,
        **contributor_values,
    }
    source_columns = [date_column, metric]
    if contributor_values.get("contributor_dimension"):
        source_columns.append(str(contributor_values["contributor_dimension"]))
    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.DERIVED_METRIC,
        title=f"Largest change for {metric}",
        source_columns=source_columns,
        row_count=int(period_data.shape[0]),
        calculation=f"aggregate sum({metric}) by period; compute diff and pct_change",
        values=values,
        caveats=["Largest changes are descriptive and do not imply causality."],
    )


def _top_contributor(
    period_data: pd.DataFrame,
    metric: str,
    dimensions: list[str],
    period: object | None,
) -> dict[str, object]:
    if period is None or not dimensions:
        return {}
    periods = sorted(period_data["__period"].dropna().unique().tolist())
    if period not in periods:
        return {}
    period_index = periods.index(period)
    if period_index == 0:
        return {}
    previous_period = periods[period_index - 1]
    current_period = str(period)
    for dimension in dimensions:
        if dimension not in period_data.columns:
            continue
        working = period_data[[dimension, "__period", metric]].copy()
        working[metric] = pd.to_numeric(working[metric], errors="coerce")
        grouped = (
            working.dropna()
            .groupby(["__period", dimension], sort=True)[metric]
            .sum()
            .unstack(fill_value=0)
        )
        if previous_period not in grouped.index or current_period not in grouped.index:
            continue
        deltas = grouped.loc[current_period] - grouped.loc[previous_period]
        if deltas.empty:
            continue
        contributor = deltas.abs().idxmax()
        return {
            "contributor_dimension": dimension,
            "contributor_group": str(contributor),
            "contributor_change": to_scalar(deltas.loc[contributor]),
        }
    return {}


def _largest_abs_index(series: pd.Series) -> object | None:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return None
    return cast(object, clean.abs().idxmax())
