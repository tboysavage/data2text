"""Deterministic segment-comparison evidence generation."""

from __future__ import annotations

import pandas as pd

from data_to_text_ai.data.evidence_store import (
    likely_dimension_columns,
    likely_metric_columns,
    make_evidence_pack,
    make_evidence_slice,
    to_scalar,
)
from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.profile import DataProfile

PATHWAY = "segment"


def generate_segment_evidence(dataframe: pd.DataFrame, profile: DataProfile) -> EvidencePack:
    """Aggregate likely metrics by likely dimension columns."""

    evidence: list[EvidenceSlice] = []
    dimensions = [
        column.column_name
        for column in likely_dimension_columns(profile)
        if column.column_name in dataframe.columns
    ]
    metrics = [
        column.column_name
        for column in likely_metric_columns(profile)
        if column.column_name in dataframe.columns
    ]

    if not dimensions or not metrics:
        evidence.append(
            make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.DATA_QUALITY,
                title="Segment pathway unsupported",
                source_columns=dimensions + metrics,
                row_count=int(dataframe.shape[0]),
                calculation="check for likely dimension columns and likely metric columns",
                values={"dimension_count": len(dimensions), "metric_count": len(metrics)},
                caveats=[
                    "Segment evidence requires a dimension column and a numeric metric column."
                ],
            )
        )
        return make_evidence_pack(dataset_id=profile.dataset_id, pathway=PATHWAY, evidence=evidence)

    for dimension in dimensions:
        for metric in metrics:
            grouped = _group_metric_by_dimension(dataframe, dimension, metric)
            if grouped.empty:
                continue
            evidence.append(_segment_slice(profile, dimension, metric, grouped))

    return make_evidence_pack(dataset_id=profile.dataset_id, pathway=PATHWAY, evidence=evidence)


def _group_metric_by_dimension(
    dataframe: pd.DataFrame,
    dimension: str,
    metric: str,
) -> pd.DataFrame:
    working = dataframe[[dimension, metric]].copy()
    working[metric] = pd.to_numeric(working[metric], errors="coerce")
    working = working.dropna(subset=[dimension, metric])
    if working.empty:
        return pd.DataFrame()
    return (
        working.groupby(dimension, dropna=True, sort=True)[metric]
        .agg(["count", "sum", "mean"])
        .sort_values(["sum", "mean"], ascending=[False, False])
    )


def _segment_slice(
    profile: DataProfile,
    dimension: str,
    metric: str,
    grouped: pd.DataFrame,
) -> EvidenceSlice:
    top_group = grouped.index[0]
    bottom_group = grouped.sort_values(["sum", "mean"], ascending=[True, True]).index[0]
    values = {
        "dimension_column": dimension,
        "metric_column": metric,
        "group_count": int(grouped.shape[0]),
        "top_group": str(top_group),
        "top_group_sum": to_scalar(grouped.loc[top_group, "sum"]),
        "top_group_mean": to_scalar(grouped.loc[top_group, "mean"]),
        "bottom_group": str(bottom_group),
        "bottom_group_sum": to_scalar(grouped.loc[bottom_group, "sum"]),
        "bottom_group_mean": to_scalar(grouped.loc[bottom_group, "mean"]),
    }
    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.AGGREGATE,
        title=f"{metric} by {dimension}",
        source_columns=[dimension, metric],
        row_count=int(grouped["count"].sum()),
        calculation=(
            f"groupby({dimension}).agg(count, sum, mean) for {metric}; "
            "top and bottom by sum"
        ),
        values=values,
        caveats=["Rows with missing segment or metric values are excluded."],
    )
