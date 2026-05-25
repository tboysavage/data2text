"""Deterministic prediction-column evidence generation."""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from data_to_text_ai.data.evidence_store import (
    likely_outcome_columns,
    likely_prediction_columns,
    make_evidence_pack,
    make_evidence_slice,
    to_scalar,
)
from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.profile import DataProfile

PATHWAY = "prediction"


class PredictionEvidenceSettings(BaseModel):
    """Configurable thresholds for deterministic prediction commentary evidence."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    low_risk_max: float = Field(default=0.33, ge=0.0, le=1.0)
    high_risk_min: float = Field(default=0.66, ge=0.0, le=1.0)
    positive_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


def generate_prediction_evidence(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    *,
    settings: PredictionEvidenceSettings | None = None,
) -> EvidencePack:
    """Summarize prediction-like score columns and simple observed-label checks."""

    resolved_settings = settings or PredictionEvidenceSettings()
    prediction_columns = [
        column.column_name
        for column in likely_prediction_columns(profile)
        if column.column_name in dataframe.columns
    ]
    outcome_columns = [
        column.column_name
        for column in likely_outcome_columns(profile)
        if column.column_name in dataframe.columns
    ]
    evidence: list[EvidenceSlice] = []

    if not prediction_columns:
        evidence.append(
            make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.DATA_QUALITY,
                title="Prediction pathway unsupported",
                source_columns=[],
                row_count=int(dataframe.shape[0]),
                calculation="check for prediction-like columns",
                values={"prediction_column_count": 0},
                caveats=["Prediction commentary requires a prediction-like score column."],
            )
        )
        return make_evidence_pack(dataset_id=profile.dataset_id, pathway=PATHWAY, evidence=evidence)

    for prediction_column in prediction_columns:
        scores = pd.to_numeric(dataframe[prediction_column], errors="coerce").dropna()
        if scores.empty:
            continue
        evidence.append(_score_distribution_slice(profile, prediction_column, scores))
        evidence.append(_risk_band_slice(profile, prediction_column, scores, resolved_settings))
        if outcome_columns:
            label_series = _binary_labels(dataframe[outcome_columns[0]])
            if label_series.notna().any():
                evidence.append(
                    _calibration_slice(
                        profile,
                        prediction_column,
                        outcome_columns[0],
                        dataframe[prediction_column],
                        label_series,
                        resolved_settings,
                    )
                )

    return make_evidence_pack(dataset_id=profile.dataset_id, pathway=PATHWAY, evidence=evidence)


def _score_distribution_slice(
    profile: DataProfile,
    prediction_column: str,
    scores: pd.Series,
) -> EvidenceSlice:
    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.STATISTIC,
        title=f"Score distribution for {prediction_column}",
        source_columns=[prediction_column],
        row_count=int(scores.shape[0]),
        calculation=f"to_numeric({prediction_column}); min, max, mean, median",
        values={
            "prediction_column": prediction_column,
            "min": to_scalar(scores.min()),
            "max": to_scalar(scores.max()),
            "mean": float(scores.mean()),
            "median": float(scores.median()),
            "non_null_count": int(scores.shape[0]),
        },
        caveats=["Scores that cannot be parsed numerically are excluded."],
    )


def _risk_band_slice(
    profile: DataProfile,
    prediction_column: str,
    scores: pd.Series,
    settings: PredictionEvidenceSettings,
) -> EvidenceSlice:
    low_count = int((scores <= settings.low_risk_max).sum())
    high_count = int((scores >= settings.high_risk_min).sum())
    medium_count = int(scores.shape[0] - low_count - high_count)
    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.AGGREGATE,
        title=f"Risk bands for {prediction_column}",
        source_columns=[prediction_column],
        row_count=int(scores.shape[0]),
        calculation=(
            f"low <= {settings.low_risk_max}; medium between thresholds; "
            f"high >= {settings.high_risk_min}"
        ),
        values={
            "prediction_column": prediction_column,
            "low_risk_count": low_count,
            "medium_risk_count": medium_count,
            "high_risk_count": high_count,
            "low_risk_max": settings.low_risk_max,
            "high_risk_min": settings.high_risk_min,
        },
        caveats=["Risk bands are threshold-based and not model performance guarantees."],
    )


def _calibration_slice(
    profile: DataProfile,
    prediction_column: str,
    outcome_column: str,
    raw_scores: pd.Series,
    labels: pd.Series,
    settings: PredictionEvidenceSettings,
) -> EvidenceSlice:
    scores = pd.to_numeric(raw_scores, errors="coerce")
    working = pd.DataFrame({"score": scores, "label": labels}).dropna()
    predictions = working["score"] >= settings.positive_threshold
    positives = working["label"] == 1
    true_positive = int((predictions & positives).sum())
    false_positive = int((predictions & ~positives).sum())
    true_negative = int((~predictions & ~positives).sum())
    false_negative = int((~predictions & positives).sum())
    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.DERIVED_METRIC,
        title=f"Calibration summary for {prediction_column}",
        source_columns=[prediction_column, outcome_column],
        row_count=int(working.shape[0]),
        calculation=(
            f"threshold {prediction_column} at {settings.positive_threshold}; "
            f"compare to binary {outcome_column}"
        ),
        values={
            "prediction_column": prediction_column,
            "outcome_column": outcome_column,
            "positive_threshold": settings.positive_threshold,
            "observed_positive_rate": float(positives.mean()),
            "mean_score_for_positive": to_scalar(working.loc[positives, "score"].mean()),
            "mean_score_for_negative": to_scalar(working.loc[~positives, "score"].mean()),
            "true_positive": true_positive,
            "false_positive": false_positive,
            "true_negative": true_negative,
            "false_negative": false_negative,
        },
        caveats=["Calibration is descriptive and not a full model validation study."],
    )


def _binary_labels(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip().str.lower()
    mapped = normalized.map(
        {
            "1": 1,
            "true": 1,
            "yes": 1,
            "y": 1,
            "0": 0,
            "false": 0,
            "no": 0,
            "n": 0,
        }
    )
    numeric = pd.to_numeric(series, errors="coerce")
    mapped = mapped.fillna(numeric.where(numeric.isin([0, 1])))
    return mapped.astype("float")
