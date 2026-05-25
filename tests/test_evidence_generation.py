"""Tests for deterministic evidence generation pathways."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from data_to_text_ai.data.profiler import DataProfilerSettings, profile_csv
from data_to_text_ai.pathways.anomaly import generate_anomaly_evidence
from data_to_text_ai.pathways.data_quality import generate_data_quality_evidence
from data_to_text_ai.pathways.descriptive import generate_descriptive_evidence
from data_to_text_ai.pathways.prediction import (
    PredictionEvidenceSettings,
    generate_prediction_evidence,
)
from data_to_text_ai.pathways.segment import generate_segment_evidence
from data_to_text_ai.pathways.targeted import generate_targeted_descriptive_evidence
from data_to_text_ai.pathways.trend import generate_trend_evidence
from data_to_text_ai.schemas.evidence import EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.profile import DataProfile

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def retail_frame_and_profile() -> tuple[pd.DataFrame, DataProfile]:
    """Return the retail fixture dataframe and profile."""

    path = FIXTURE_DIR / "retail.csv"
    return pd.read_csv(path), profile_csv(path, dataset_id="retail")


def heart_like_frame() -> pd.DataFrame:
    """Return a small target-bearing clinical-style dataframe."""

    return pd.DataFrame(
        [
            [1, "Cleveland", 45, "Male", "asymptomatic", 250, 130, 1.5, True, 0, 1],
            [2, "Cleveland", 50, "Female", "atypical", 230, 160, 0.0, False, 0, 0],
            [3, "Hungary", 38, "Female", "atypical", 0, 170, 0.0, False, None, 0],
            [4, "Hungary", 60, "Male", "asymptomatic", 0, 120, 2.0, True, None, 2],
            [5, "VA Long Beach", 62, "Male", "asymptomatic", 210, 110, 1.0, True, 1, 1],
            [6, "VA Long Beach", 55, "Male", "typical", 240, 140, 0.5, False, 2, 0],
            [7, "Switzerland", 70, "Male", "asymptomatic", 0, 100, 3.0, True, None, 3],
            [8, "Switzerland", 65, "Female", "non-anginal", 0, 125, 1.2, True, None, 1],
            [9, "Cleveland", 48, "Male", "non-anginal", 260, 150, 0.2, False, 0, 0],
            [10, "Hungary", 58, "Male", "typical", 0, 115, 2.4, True, None, 4],
        ],
        columns=[
            "id",
            "dataset",
            "age",
            "sex",
            "cp",
            "chol",
            "thalch",
            "oldpeak",
            "exang",
            "ca",
            "num",
        ],
    )


def evidence_by_title(pack: EvidencePack, title: str) -> EvidenceSlice:
    """Find an evidence slice by exact title."""

    for evidence in pack.evidence:
        if evidence.title == title:
            return evidence
    raise AssertionError(f"Evidence title not found: {title}")


def assert_required_evidence_fields(pack: EvidencePack) -> None:
    """Every slice must expose deterministic provenance fields."""

    assert pack.pack_id
    for evidence in pack.evidence:
        assert evidence.evidence_id
        assert evidence.source_columns == evidence.columns
        assert evidence.row_count >= 0
        assert evidence.calculation
        assert evidence.caveats


def test_descriptive_evidence_has_stable_ids_and_numeric_values() -> None:
    """Descriptive evidence includes shape, summaries, and top category values."""

    dataframe, profile = retail_frame_and_profile()
    first_pack = generate_descriptive_evidence(dataframe, profile)
    second_pack = generate_descriptive_evidence(dataframe, profile)

    assert [item.evidence_id for item in first_pack.evidence] == [
        item.evidence_id for item in second_pack.evidence
    ]
    assert_required_evidence_fields(first_pack)

    shape = evidence_by_title(first_pack, "Dataset shape")
    assert shape.values["profile_row_count"] == 4
    assert shape.values["dataframe_column_count"] == 8

    revenue = evidence_by_title(first_pack, "Numeric summary for revenue")
    assert revenue.source_columns == ["revenue"]
    assert "min, max, mean, median" in revenue.calculation
    assert revenue.values["min"] == 80.0
    assert revenue.values["max"] == 150.25
    assert revenue.values["mean"] == 111.4375
    assert revenue.values["median"] == 107.75

    segments = evidence_by_title(first_pack, "Top categories for customer_segment")
    assert segments.values["category_count"] == 3
    assert segments.values["top_category_count"] == 3
    assert segments.values["top_1_category"] == "Enterprise"
    assert segments.values["top_1_count"] == 2


def test_descriptive_top_category_evidence_distinguishes_total_and_displayed_categories(
    tmp_path: Path,
) -> None:
    """Top-category evidence separates total distinct categories from displayed rows."""

    dataframe = pd.DataFrame(
        {
            "category": ["A", "B", "C", "D", "E", "F"],
            "value": [1, 2, 3, 4, 5, 6],
        }
    )
    path = tmp_path / "categories.csv"
    dataframe.to_csv(path, index=False)
    profile = profile_csv(path, dataset_id="categories")

    pack = generate_descriptive_evidence(dataframe, profile, top_n=5)

    categories = evidence_by_title(pack, "Top categories for category")
    assert categories.values["category_count"] == 6
    assert categories.values["top_category_count"] == 5
    assert "nunique(category)" in categories.calculation


def test_descriptive_evidence_includes_date_ranges() -> None:
    """Descriptive evidence exposes date bounds for datetime columns."""

    dataframe, profile = retail_frame_and_profile()
    pack = generate_descriptive_evidence(dataframe, profile)

    date_range = evidence_by_title(pack, "Date range for order_date")
    assert date_range.source_columns == ["order_date"]
    assert "year bounds" in date_range.calculation
    assert date_range.values["min_date"] == "2024-01-01T00:00:00"
    assert date_range.values["max_date"] == "2024-01-04T00:00:00"
    assert date_range.values["min_year"] == 2024
    assert date_range.values["min_month"] == 1
    assert date_range.values["min_day"] == 1
    assert date_range.values["min_month_name"] == "January"
    assert date_range.values["max_year"] == 2024
    assert date_range.values["max_month"] == 1
    assert date_range.values["max_day"] == 4
    assert date_range.values["max_month_name"] == "January"


def test_trend_evidence_calculates_period_changes() -> None:
    """Trend evidence aggregates metrics by detected day grain and computes changes."""

    dataframe, profile = retail_frame_and_profile()
    pack = generate_trend_evidence(dataframe, profile)
    assert_required_evidence_fields(pack)

    trend = evidence_by_title(pack, "Trend for revenue by day")
    assert "aggregate sum(revenue) by day" in trend.calculation
    assert trend.values["date_grain"] == "day"
    assert trend.values["first_period"] == "2024-01-01"
    assert trend.values["last_period"] == "2024-01-04"
    assert trend.values["largest_abs_change_period"] == "2024-01-03"
    assert trend.values["largest_abs_change"] == 70.25


def test_segment_evidence_calculates_top_and_bottom_groups() -> None:
    """Segment evidence computes aggregate metric leaders and laggards."""

    dataframe, profile = retail_frame_and_profile()
    pack = generate_segment_evidence(dataframe, profile)
    assert_required_evidence_fields(pack)

    segment = evidence_by_title(pack, "revenue by customer_segment")
    assert "groupby(customer_segment)" in segment.calculation
    assert segment.values["top_group"] == "Enterprise"
    assert segment.values["top_group_sum"] == 270.75
    assert segment.values["bottom_group"] == "SMB"
    assert segment.values["bottom_group_sum"] == 80.0


def test_anomaly_evidence_identifies_largest_changes_and_contributors() -> None:
    """Anomaly evidence finds the largest metric movement and contributing segment."""

    dataframe, profile = retail_frame_and_profile()
    pack = generate_anomaly_evidence(dataframe, profile)
    assert_required_evidence_fields(pack)

    anomaly = evidence_by_title(pack, "Largest change for revenue")
    assert "compute diff and pct_change" in anomaly.calculation
    assert anomaly.values["largest_abs_change_period"] == "2024-01-03"
    assert anomaly.values["largest_abs_change"] == 70.25
    assert anomaly.values["contributor_dimension"] == "customer_segment"
    assert anomaly.values["contributor_group"] == "Enterprise"
    assert anomaly.values["contributor_change"] == 150.25


def test_prediction_evidence_calculates_bands_and_confusion_summary() -> None:
    """Prediction evidence summarizes scores, risk bands, and binary label checks."""

    dataframe, profile = retail_frame_and_profile()
    settings = PredictionEvidenceSettings(
        low_risk_max=0.33,
        high_risk_min=0.66,
        positive_threshold=0.5,
    )
    pack = generate_prediction_evidence(dataframe, profile, settings=settings)
    assert_required_evidence_fields(pack)

    score = evidence_by_title(pack, "Score distribution for churn_score")
    assert score.values["mean"] == pytest.approx(0.4775)
    assert score.values["median"] == 0.495

    bands = evidence_by_title(pack, "Risk bands for churn_score")
    assert bands.values["low_risk_count"] == 1
    assert bands.values["medium_risk_count"] == 2
    assert bands.values["high_risk_count"] == 1

    calibration = evidence_by_title(pack, "Calibration summary for churn_score")
    assert calibration.values["observed_positive_rate"] == 0.5
    assert calibration.values["true_positive"] == 2
    assert calibration.values["false_positive"] == 0
    assert calibration.values["true_negative"] == 2
    assert calibration.values["false_negative"] == 0


def test_targeted_descriptive_evidence_generates_target_and_association_slices(
    tmp_path: Path,
) -> None:
    """Target-aware evidence covers target distribution, rates, caveats, and ranking."""

    dataframe = heart_like_frame()
    path = tmp_path / "heart_like.csv"
    dataframe.to_csv(path, index=False)
    profile = profile_csv(path, dataset_id="heart-like")

    pack = generate_targeted_descriptive_evidence(dataframe, profile)
    assert_required_evidence_fields(pack)

    target = evidence_by_title(pack, "Target distribution for num")
    assert target.values["positive_definition"] == "num > 0"
    assert target.values["positive_definition_number_1"] == 0.0
    assert target.values["negative_definition_number_1"] == 0.0
    assert target.values["positive_count"] == 6
    assert target.values["negative_count"] == 4
    assert target.values["positive_share"] == 0.6
    assert target.values["class_1_value"] == 0
    assert target.values["class_1_count"] == 4

    caveats = evidence_by_title(pack, "Sparse and suspect-value fields")
    issue_field_count = caveats.values["issue_field_count"]
    assert isinstance(issue_field_count, int)
    assert issue_field_count >= 2
    assert "chol" in set(caveats.values.values())
    assert "ca" in set(caveats.values.values())

    cp_rates = evidence_by_title(pack, "num positive rate by cp")
    assert cp_rates.values["highest_rate_group"] == "asymptomatic"
    assert cp_rates.values["highest_positive_rate"] == 1.0
    assert cp_rates.values["positive_rate_spread"] == 1.0

    thalch = evidence_by_title(pack, "thalch summary by num target")
    assert thalch.values["direction"] == "lower_in_positive"
    signed_difference = thalch.values["standardized_difference_positive_minus_negative"]
    assert isinstance(signed_difference, int | float)
    assert signed_difference < 0
    positive_mean = thalch.values["positive_mean"]
    negative_mean = thalch.values["negative_mean"]
    assert isinstance(positive_mean, int | float)
    assert isinstance(negative_mean, int | float)
    assert positive_mean < negative_mean

    ranking = evidence_by_title(pack, "Association ranking for num")
    ranked_feature_count = ranking.values["ranked_feature_count"]
    assert isinstance(ranked_feature_count, int)
    assert ranked_feature_count >= 1
    assert ranking.values["top_1_feature"]
    assert any(
        key.startswith("top_") and key.endswith("_signed_score")
        for key in ranking.values
    )

    age_bins = evidence_by_title(pack, "num positive rate by age bins")
    assert age_bins.values["bin_1_label"]
    assert "bin_1_lower_bound" in age_bins.values
    assert "bin_1_upper_bound" in age_bins.values
    assert "bin_1_positive_rate" in age_bins.values

    modeling = evidence_by_title(pack, "Modeling considerations for num")
    assert modeling.values["target_column"] == "num"
    assert modeling.values["identifier_column_count"] == 1
    assert modeling.values["id_column_1"] == "id"
    suspect_zero_field_count = modeling.values["suspect_zero_field_count"]
    assert isinstance(suspect_zero_field_count, int)
    assert suspect_zero_field_count >= 1


def test_data_quality_evidence_reports_blocking_and_column_warnings() -> None:
    """Data-quality evidence captures blocking state and high-missingness warnings."""

    missing_path = FIXTURE_DIR / "missing.csv"
    missing_dataframe = pd.read_csv(missing_path)
    missing_profile = profile_csv(
        missing_path,
        dataset_id="missing",
        settings=DataProfilerSettings(high_missingness_threshold=0.5),
    )
    missing_pack = generate_data_quality_evidence(missing_dataframe, missing_profile)
    assert_required_evidence_fields(missing_pack)

    warning = evidence_by_title(missing_pack, "Column warning for region")
    assert warning.values["missing_rate"] == 0.75
    assert warning.values["warning_count"] == 1

    header_path = FIXTURE_DIR / "header_only.csv"
    header_dataframe = pd.read_csv(header_path)
    header_profile = profile_csv(header_path, dataset_id="header-only")
    header_pack = generate_data_quality_evidence(header_dataframe, header_profile)
    assert_required_evidence_fields(header_pack)

    status = evidence_by_title(header_pack, "Dataset quality status")
    assert status.values["blocking"] is True
    assert status.values["profile_row_count"] == 0
    assert "Empty file: no data rows were found." in status.caveats
