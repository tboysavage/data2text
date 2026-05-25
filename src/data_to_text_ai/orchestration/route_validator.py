"""Validation and downgrade rules for hybrid pathway routes."""

from __future__ import annotations

from data_to_text_ai.pathways.base import (
    has_date_column,
    has_prediction_like_column,
    has_segment_column,
    is_empty_profile,
    is_supported,
    supports_anomaly_explanation,
    supports_causal_recommendation,
)
from data_to_text_ai.schemas.profile import DataProfile
from data_to_text_ai.schemas.routing import Pathway, PathwayRoute

_CAUSAL_UNSUPPORTED_REASON = (
    "Causal route lacks treatment/intervention, outcome, comparator, or causal metadata."
)


def validate_route(route: PathwayRoute, profile: DataProfile) -> PathwayRoute:
    """Validate a pathway route against profile support, downgrading or blocking if needed."""

    if is_empty_profile(profile):
        return _block(route, "Profile has no analyzable rows or columns.")

    if route.pathway == Pathway.CAUSAL_RECOMMENDATION:
        if supports_causal_recommendation(profile):
            return _with_metadata(
                route,
                route_updates={"causal_language_allowed": True},
                causal_language_allowed=True,
                validation_action="supported",
            )
        if has_segment_column(profile):
            return _downgrade(
                route,
                Pathway.SEGMENT_COMPARISON,
                _CAUSAL_UNSUPPORTED_REASON,
                causal_language_allowed=False,
            )
        if supports_anomaly_explanation(profile):
            return _downgrade(
                route,
                Pathway.ANOMALY_EXPLANATION,
                _CAUSAL_UNSUPPORTED_REASON,
                causal_language_allowed=False,
            )
        return _block(
            route,
            _CAUSAL_UNSUPPORTED_REASON,
            causal_language_allowed=False,
        )

    if route.pathway == Pathway.ANOMALY_EXPLANATION and not supports_anomaly_explanation(profile):
        return _downgrade(
            route,
            Pathway.GENERAL_DESCRIPTIVE_SUMMARY,
            "Anomaly route lacks a numeric metric plus comparator, date, or segment.",
        )

    if route.pathway in {Pathway.TREND_SUMMARY, Pathway.FORECAST_NARRATIVE} and not has_date_column(
        profile
    ):
        return _block(route, "Trend or forecast route requires a date column.")

    if (
        route.pathway == Pathway.PASSIVE_PREDICTION_COMMENTARY
        and not has_prediction_like_column(profile)
    ):
        return _block(route, "Prediction commentary requires a prediction-like column.")

    if not is_supported(route.pathway, profile):
        return _block(route, "Route cannot be supported by the data profile.")

    return _with_metadata(route, validation_action="supported")


def _downgrade(
    route: PathwayRoute,
    pathway: Pathway,
    reason: str,
    *,
    causal_language_allowed: bool | None = None,
) -> PathwayRoute:
    metadata = dict(route.metadata)
    metadata["original_pathway"] = route.pathway.value
    metadata["validation_action"] = "downgraded"
    metadata["validation_reason"] = reason
    if causal_language_allowed is not None:
        metadata["causal_language_allowed"] = causal_language_allowed
    return route.model_copy(
        update={
            "causal_language_allowed": False,
            "pathway": pathway,
            "rationale": reason,
            "metadata": metadata,
        }
    )


def _block(
    route: PathwayRoute,
    reason: str,
    *,
    causal_language_allowed: bool | None = None,
) -> PathwayRoute:
    metadata = dict(route.metadata)
    metadata["original_pathway"] = route.pathway.value
    metadata["validation_action"] = "blocked"
    metadata["validation_reason"] = reason
    if causal_language_allowed is not None:
        metadata["causal_language_allowed"] = causal_language_allowed
    return route.model_copy(
        update={
            "causal_language_allowed": False,
            "pathway": Pathway.DATA_QUALITY_NO_ANSWER,
            "rationale": reason,
            "metadata": metadata,
        }
    )


def _with_metadata(
    route: PathwayRoute,
    *,
    route_updates: dict[str, bool | str] | None = None,
    **updates: bool | str,
) -> PathwayRoute:
    metadata = dict(route.metadata)
    metadata.update(updates)
    return route.model_copy(update={"metadata": metadata, **(route_updates or {})})
