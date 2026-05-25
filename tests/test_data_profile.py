"""Tests for deterministic CSV loading and data profiling."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from data_to_text_ai.data.loader import DataLoadSettings, find_duplicate_columns, load_csv
from data_to_text_ai.data.profiler import DataProfilerSettings, profile_csv
from data_to_text_ai.data.semantic_columns import is_likely_metric_name
from data_to_text_ai.schemas.profile import ColumnProfile

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def column_by_name(profile_name: str, columns: list[ColumnProfile]) -> ColumnProfile:
    """Return a profile column by name from a list of column-like objects."""

    for column in columns:
        if column.column_name == profile_name:
            return column
    raise AssertionError(f"Missing column profile: {profile_name}")


def test_load_csv_computes_hash_and_preserves_full_row_count_with_limit() -> None:
    """Loading honors max_rows but still records the source file's full row count."""

    path = FIXTURE_DIR / "retail.csv"
    loaded = load_csv(path, dataset_id="retail", settings=DataLoadSettings(max_rows=2))
    expected_hash = hashlib.sha256(path.read_bytes()).hexdigest()

    assert loaded.file_sha256 == expected_hash
    assert loaded.full_row_count == 4
    assert loaded.dataframe.shape[0] == 2
    assert loaded.was_truncated is True


def test_profile_csv_detects_semantic_column_roles() -> None:
    """The profiler detects core semantic types and name-based roles."""

    profile = profile_csv(
        FIXTURE_DIR / "retail.csv",
        dataset_id="retail",
        settings=DataProfilerSettings(max_rows=10),
    )
    columns = {column.column_name: column for column in profile.columns}

    assert profile.row_count == 4
    assert profile.metadata["profiled_row_count"] == 4
    assert profile.metadata["was_truncated"] is False
    assert columns["order_id"].semantic_type == "identifier"
    assert columns["order_date"].semantic_type == "datetime"
    assert columns["customer_segment"].semantic_type == "categorical"
    assert columns["customer_segment"].metadata["is_likely_dimension"] is True
    assert columns["revenue"].semantic_type == "numeric"
    assert columns["revenue"].metadata["is_likely_metric"] is True
    assert columns["order_count"].semantic_type == "integer"
    assert columns["order_count"].metadata["is_likely_metric"] is True
    assert columns["churn_score"].metadata["is_likely_prediction"] is True
    assert columns["actual_churn"].metadata["is_likely_target"] is True
    assert columns["feedback"].semantic_type == "text"
    assert "No numeric columns detected." not in profile.notes
    assert "No date columns detected." not in profile.notes


def test_profile_csv_uses_column_name_to_detect_short_text_fields() -> None:
    """Text-like column names classify short high-cardinality strings as text."""

    profile = profile_csv(FIXTURE_DIR / "holidays_events.csv", dataset_id="holidays")
    description = column_by_name("description", list(profile.columns))

    assert description.semantic_type == "text"
    assert description.metadata["semantic_reason"] == "name suggests free-text content"


def test_profile_csv_uses_full_row_count_when_frame_is_truncated() -> None:
    """The returned DataProfile keeps full row count and records profiled row count."""

    profile = profile_csv(
        FIXTURE_DIR / "retail.csv",
        dataset_id="retail",
        settings=DataProfilerSettings(max_rows=2),
    )

    assert profile.row_count == 4
    assert profile.metadata["profiled_row_count"] == 2
    assert profile.metadata["was_truncated"] is True
    assert all(column.row_count == 2 for column in profile.columns)


def test_profile_csv_emits_high_missingness_warnings() -> None:
    """Columns with high missingness receive column-level warnings."""

    profile = profile_csv(
        FIXTURE_DIR / "missing.csv",
        dataset_id="missing",
        settings=DataProfilerSettings(high_missingness_threshold=0.5),
    )
    columns = {column.column_name: column for column in profile.columns}

    assert profile.missing_rate == 0.5625
    assert columns["region"].missing_rate == 0.75
    assert columns["region"].warnings == ["High missingness: 75.0% of profiled values are missing."]


def test_profile_csv_emits_duplicate_column_warning() -> None:
    """Duplicate source headers are preserved as a dataset-level quality warning."""

    profile = profile_csv(FIXTURE_DIR / "duplicate_columns.csv", dataset_id="duplicate")

    assert profile.metadata["duplicate_column_count"] == 1
    assert "Duplicate column names detected: id." in profile.notes


def test_profile_csv_emits_empty_and_no_type_warnings() -> None:
    """Header-only files are reported as empty and lacking numeric/date columns."""

    profile = profile_csv(FIXTURE_DIR / "header_only.csv", dataset_id="header-only")

    assert profile.row_count == 0
    assert profile.missing_rate == 0.0
    assert "Empty file: no data rows were found." in profile.notes
    assert "No numeric columns detected." in profile.notes
    assert "No date columns detected." in profile.notes


def test_name_helpers_and_duplicate_detection_are_deterministic() -> None:
    """Small helper functions return deterministic results independent of pandas."""

    assert find_duplicate_columns(["id", "name", "id", "name", "id"]) == ["id", "name"]
    assert is_likely_metric_name("account_id") is False
    assert is_likely_metric_name("order_count") is True


def test_profile_csv_matches_pandas_inferred_dtype_metadata() -> None:
    """Column metadata includes pandas' inferred dtype for downstream consumers."""

    profile = profile_csv(FIXTURE_DIR / "retail.csv", dataset_id="retail")
    revenue = column_by_name("revenue", list(profile.columns))

    assert revenue.metadata["pandas_dtype"] == str(
        pd.read_csv(FIXTURE_DIR / "retail.csv")["revenue"].dtype
    )
