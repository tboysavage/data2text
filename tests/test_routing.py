"""Tests for hybrid rule-based routing and route validation."""

from __future__ import annotations

from data_to_text_ai.orchestration.route_validator import validate_route
from data_to_text_ai.orchestration.router_rules import rule_based_route
from data_to_text_ai.schemas.profile import ColumnProfile, ColumnSemanticType, DataProfile
from data_to_text_ai.schemas.routing import Pathway, PathwayRoute


def make_column(
    name: str,
    semantic_type: ColumnSemanticType,
    *,
    distinct_count: int = 3,
    metadata: dict[str, str | int | float | bool | None] | None = None,
) -> ColumnProfile:
    """Build a minimal valid column profile for routing tests."""

    return ColumnProfile(
        column_name=name,
        semantic_type=semantic_type,
        row_count=10,
        non_null_count=10,
        null_count=0,
        distinct_count=distinct_count,
        missing_rate=0.0,
        metadata=metadata or {},
    )


def make_profile(
    columns: list[ColumnProfile],
    *,
    row_count: int = 10,
    metadata: dict[str, str | int | float | bool | None] | None = None,
) -> DataProfile:
    """Build a minimal valid data profile for routing tests."""

    return DataProfile(
        dataset_id="dataset-1",
        row_count=row_count,
        column_count=len(columns),
        missing_rate=0.0,
        columns=columns,
        metadata=metadata or {},
    )


def make_route(pathway: Pathway) -> PathwayRoute:
    """Build a valid pathway route for validation tests."""

    return PathwayRoute(
        route_id=f"route-{pathway.value}",
        question_id="question-1",
        pathway=pathway,
        rationale="Test route.",
        confidence=0.8,
    )


def rich_profile() -> DataProfile:
    """Build a profile with date, metric, segment, prediction, and target signals."""

    return make_profile(
        [
            make_column("order_date", "datetime"),
            make_column("revenue", "numeric", metadata={"is_likely_metric": True}),
            make_column(
                "region",
                "categorical",
                metadata={"is_likely_dimension": True},
            ),
            make_column(
                "churn_score",
                "numeric",
                metadata={"is_likely_prediction": True},
            ),
            make_column(
                "actual_churn",
                "boolean",
                distinct_count=2,
                metadata={"is_likely_target": True},
            ),
        ]
    )


def test_rule_based_route_returns_supported_candidates_in_order() -> None:
    """Keyword rules produce deterministic route candidates."""

    routes = rule_based_route(
        "Summary: why did revenue spike over time by region? "
        "Should we recommend action based on risk score forecast?",
        rich_profile(),
    )

    assert routes == [
        Pathway.GENERAL_DESCRIPTIVE_SUMMARY,
        Pathway.QUESTION_ANSWERING,
        Pathway.TREND_SUMMARY,
        Pathway.ANOMALY_EXPLANATION,
        Pathway.SEGMENT_COMPARISON,
        Pathway.PASSIVE_PREDICTION_COMMENTARY,
        Pathway.FORECAST_NARRATIVE,
        Pathway.CAUSAL_RECOMMENDATION,
    ]


def test_rule_based_route_sends_empty_data_to_no_answer() -> None:
    """Empty profiles always route to data-quality no-answer."""

    profile = make_profile([], row_count=0)

    assert rule_based_route("summary overview", profile) == [Pathway.DATA_QUALITY_NO_ANSWER]


def test_validate_route_sends_empty_data_to_no_answer() -> None:
    """Validation blocks any analytical route for empty profiles."""

    profile = make_profile([], row_count=0)
    validated = validate_route(make_route(Pathway.GENERAL_DESCRIPTIVE_SUMMARY), profile)

    assert validated.pathway == Pathway.DATA_QUALITY_NO_ANSWER
    assert validated.metadata["validation_action"] == "blocked"


def test_rule_based_route_requires_support_for_trend_forecast_and_prediction() -> None:
    """Routes with required column support are not emitted when support is missing."""

    profile = make_profile([make_column("revenue", "numeric")])
    routes = rule_based_route("forecast the trend and explain probability risk", profile)

    assert Pathway.TREND_SUMMARY not in routes
    assert Pathway.FORECAST_NARRATIVE not in routes
    assert Pathway.PASSIVE_PREDICTION_COMMENTARY not in routes
    assert Pathway.GENERAL_DESCRIPTIVE_SUMMARY in routes


def test_rule_based_route_uses_targeted_insights_when_target_and_insight_request_exist() -> None:
    """Summary-and-insights requests with likely targets route to target-aware evidence."""

    routes = rule_based_route("summary and insights with modeling recommendations", rich_profile())

    assert routes[0] == Pathway.TARGETED_DESCRIPTIVE_INSIGHTS
    assert Pathway.GENERAL_DESCRIPTIVE_SUMMARY in routes


def test_validate_targeted_insights_requires_likely_target() -> None:
    """Targeted insights are blocked when no target/outcome column is present."""

    profile = make_profile([make_column("revenue", "numeric")])
    validated = validate_route(make_route(Pathway.TARGETED_DESCRIPTIVE_INSIGHTS), profile)

    assert validated.pathway == Pathway.DATA_QUALITY_NO_ANSWER
    assert validated.metadata["validation_action"] == "blocked"


def test_validate_causal_route_allows_explicit_causal_support() -> None:
    """Causal routes are supported when target/treatment/comparator metadata exists."""

    route = make_route(Pathway.CAUSAL_RECOMMENDATION)
    validated = validate_route(route, rich_profile())

    assert validated.pathway == Pathway.CAUSAL_RECOMMENDATION
    assert validated.metadata["causal_language_allowed"] is True
    assert validated.metadata["validation_action"] == "supported"


def test_validate_causal_route_downgrades_to_segment_when_no_causal_support() -> None:
    """Causal routes downgrade to segment comparison when only segments are available."""

    profile = make_profile(
        [
            make_column("revenue", "numeric"),
            make_column("region", "categorical", metadata={"is_likely_dimension": True}),
        ]
    )
    validated = validate_route(make_route(Pathway.CAUSAL_RECOMMENDATION), profile)

    assert validated.pathway == Pathway.SEGMENT_COMPARISON
    assert validated.metadata["causal_language_allowed"] is False
    assert validated.metadata["validation_action"] == "downgraded"


def test_validate_causal_route_downgrades_to_anomaly_when_supported() -> None:
    """Causal routes downgrade to anomaly when date/numeric context exists."""

    profile = make_profile(
        [
            make_column("revenue", "numeric"),
            make_column("order_date", "datetime"),
        ]
    )
    validated = validate_route(make_route(Pathway.CAUSAL_RECOMMENDATION), profile)

    assert validated.pathway == Pathway.ANOMALY_EXPLANATION
    assert validated.metadata["causal_language_allowed"] is False


def test_validate_causal_route_blocks_when_no_fallback_is_supported() -> None:
    """Unsupported causal routes block with data-quality no-answer."""

    profile = make_profile([make_column("revenue", "numeric")])
    validated = validate_route(make_route(Pathway.CAUSAL_RECOMMENDATION), profile)

    assert validated.pathway == Pathway.DATA_QUALITY_NO_ANSWER
    assert validated.metadata["causal_language_allowed"] is False
    assert validated.metadata["validation_action"] == "blocked"


def test_validate_anomaly_route_requires_metric_and_context() -> None:
    """Anomaly routes without metric plus context downgrade to descriptive summary."""

    profile = make_profile([make_column("revenue", "numeric")])
    validated = validate_route(make_route(Pathway.ANOMALY_EXPLANATION), profile)

    assert validated.pathway == Pathway.GENERAL_DESCRIPTIVE_SUMMARY
    assert validated.metadata["validation_action"] == "downgraded"


def test_validate_trend_forecast_and_prediction_routes_block_without_support() -> None:
    """Routes with hard support requirements block when required columns are absent."""

    profile = make_profile([make_column("revenue", "numeric")])

    assert validate_route(make_route(Pathway.TREND_SUMMARY), profile).pathway == (
        Pathway.DATA_QUALITY_NO_ANSWER
    )
    assert validate_route(make_route(Pathway.FORECAST_NARRATIVE), profile).pathway == (
        Pathway.DATA_QUALITY_NO_ANSWER
    )
    assert validate_route(make_route(Pathway.PASSIVE_PREDICTION_COMMENTARY), profile).pathway == (
        Pathway.DATA_QUALITY_NO_ANSWER
    )
