"""Analysis pathway definitions for turning tabular evidence into brief-ready findings."""

from data_to_text_ai.pathways.anomaly import generate_anomaly_evidence
from data_to_text_ai.pathways.base import (
    comparator_columns,
    date_columns,
    dedupe_pathways,
    dimension_columns,
    has_anomaly_context,
    has_causal_metadata,
    has_comparator,
    has_date_column,
    has_likely_target_column,
    has_numeric_metric,
    has_prediction_like_column,
    has_segment_column,
    is_empty_profile,
    is_supported,
    likely_target_column,
    numeric_metric_columns,
    outcome_columns,
    prediction_like_columns,
    supports_anomaly_explanation,
    supports_causal_recommendation,
    treatment_columns,
)
from data_to_text_ai.pathways.data_quality import generate_data_quality_evidence
from data_to_text_ai.pathways.descriptive import generate_descriptive_evidence
from data_to_text_ai.pathways.prediction import (
    PredictionEvidenceSettings,
    generate_prediction_evidence,
)
from data_to_text_ai.pathways.segment import generate_segment_evidence
from data_to_text_ai.pathways.targeted import (
    TargetedEvidenceSettings,
    generate_targeted_descriptive_evidence,
)
from data_to_text_ai.pathways.trend import generate_trend_evidence

__all__ = [
    "PredictionEvidenceSettings",
    "TargetedEvidenceSettings",
    "comparator_columns",
    "date_columns",
    "dedupe_pathways",
    "dimension_columns",
    "generate_anomaly_evidence",
    "generate_data_quality_evidence",
    "generate_descriptive_evidence",
    "generate_prediction_evidence",
    "generate_segment_evidence",
    "generate_targeted_descriptive_evidence",
    "generate_trend_evidence",
    "has_anomaly_context",
    "has_causal_metadata",
    "has_comparator",
    "has_date_column",
    "has_likely_target_column",
    "has_numeric_metric",
    "has_prediction_like_column",
    "has_segment_column",
    "is_empty_profile",
    "is_supported",
    "likely_target_column",
    "numeric_metric_columns",
    "outcome_columns",
    "prediction_like_columns",
    "supports_anomaly_explanation",
    "supports_causal_recommendation",
    "treatment_columns",
]
