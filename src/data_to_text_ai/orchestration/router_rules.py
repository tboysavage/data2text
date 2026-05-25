"""Rule-based pathway routing for the hybrid router."""

from __future__ import annotations

import re

from data_to_text_ai.pathways.base import (
    dedupe_pathways,
    has_date_column,
    has_likely_target_column,
    has_prediction_like_column,
    is_empty_profile,
)
from data_to_text_ai.schemas.profile import DataProfile
from data_to_text_ai.schemas.routing import Pathway

_SUMMARY_PATTERN = re.compile(r"\b(summarise|summarize|summary|overview)\b")
_INSIGHTS_PATTERN = re.compile(
    r"\b(insight|insights|patterns?|drivers?|signals?|modeling|modelling|recommendations?)\b"
)
_QUESTION_PATTERN = re.compile(
    r"(^|\b)(what|why|how|which|when|where|who|can|could|do|does|did|is|are|should)\b"
)
_TREND_PATTERN = re.compile(r"\b(trend|over time|month|week|quarter)\b")
_ANOMALY_PATTERN = re.compile(r"\b(why|drop|spike|decline|increase|anomaly)\b")
_SEGMENT_PATTERN = re.compile(r"\b(compare|by region|by product|segment)\b")
_PREDICTION_PATTERN = re.compile(r"\b(predict|score|probability|risk)\b")
_FORECAST_PATTERN = re.compile(r"\bforecast\b")
_CAUSAL_PATTERN = re.compile(r"\b(should|recommend|impact|effect|cause)\b")


def rule_based_route(message: str, profile: DataProfile) -> list[Pathway]:
    """Return candidate pathways from deterministic message/profile rules."""

    if is_empty_profile(profile):
        return [Pathway.DATA_QUALITY_NO_ANSWER]

    normalized_message = re.sub(r"\s+", " ", message.strip().lower())
    pathways: list[Pathway] = []

    if (
        _SUMMARY_PATTERN.search(normalized_message)
        and _INSIGHTS_PATTERN.search(normalized_message)
        and has_likely_target_column(profile)
    ):
        pathways.append(Pathway.TARGETED_DESCRIPTIVE_INSIGHTS)
    if _SUMMARY_PATTERN.search(normalized_message):
        pathways.append(Pathway.GENERAL_DESCRIPTIVE_SUMMARY)
    if _is_explicit_question(normalized_message):
        pathways.append(Pathway.QUESTION_ANSWERING)
    if _TREND_PATTERN.search(normalized_message) and has_date_column(profile):
        pathways.append(Pathway.TREND_SUMMARY)
    if _ANOMALY_PATTERN.search(normalized_message):
        pathways.append(Pathway.ANOMALY_EXPLANATION)
    if _SEGMENT_PATTERN.search(normalized_message):
        pathways.append(Pathway.SEGMENT_COMPARISON)
    if _PREDICTION_PATTERN.search(normalized_message) and has_prediction_like_column(profile):
        pathways.append(Pathway.PASSIVE_PREDICTION_COMMENTARY)
    if _FORECAST_PATTERN.search(normalized_message) and has_date_column(profile):
        pathways.append(Pathway.FORECAST_NARRATIVE)
    if _CAUSAL_PATTERN.search(normalized_message):
        pathways.append(Pathway.CAUSAL_RECOMMENDATION)

    if not pathways:
        pathways.append(Pathway.GENERAL_DESCRIPTIVE_SUMMARY)

    return dedupe_pathways(pathways)


def _is_explicit_question(message: str) -> bool:
    return "?" in message or bool(_QUESTION_PATTERN.search(message))
