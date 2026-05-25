"""Deterministic data profiling that returns Pydantic DataProfile models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from pydantic import ConfigDict, Field

from data_to_text_ai.data.loader import DataLoadSettings, LoadedDataset, load_csv
from data_to_text_ai.data.quality import (
    column_quality_warnings,
    dataset_quality_notes,
    missing_rate,
    overall_missing_rate,
)
from data_to_text_ai.data.semantic_columns import ColumnSemantics, infer_column_semantics
from data_to_text_ai.schemas.profile import ColumnProfile, DataProfile


class DataProfilerSettings(DataLoadSettings):
    """Settings for deterministic CSV loading and profiling."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    high_missingness_threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    date_parse_threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    id_distinct_rate_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    categorical_distinct_threshold: int = Field(default=50, ge=1)
    categorical_distinct_rate_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    text_average_length_threshold: int = Field(default=30, ge=1)
    sample_value_limit: int = Field(default=5, ge=0)


def profile_csv(
    path: str | Path,
    *,
    dataset_id: str | None = None,
    settings: DataProfilerSettings | None = None,
) -> DataProfile:
    """Load and profile a CSV file, returning a deterministic DataProfile."""

    resolved_settings = settings or DataProfilerSettings()
    loaded = load_csv(path, dataset_id=dataset_id, settings=resolved_settings)
    return profile_loaded_dataset(loaded, settings=resolved_settings)


def profile_loaded_dataset(
    loaded: LoadedDataset,
    *,
    settings: DataProfilerSettings | None = None,
) -> DataProfile:
    """Profile an already loaded dataset."""

    resolved_settings = settings or DataProfilerSettings()
    dataframe = loaded.dataframe
    profiled_row_count = int(dataframe.shape[0])
    column_profiles = [
        profile_column(column_name, dataframe[column_name], settings=resolved_settings)
        for column_name in dataframe.columns
    ]
    missing_cells = int(dataframe.isna().sum().sum()) if not dataframe.empty else 0
    total_cells = int(profiled_row_count * len(dataframe.columns))
    has_numeric_columns = any(
        column.semantic_type in {"integer", "numeric"} for column in column_profiles
    )
    has_date_columns = any(column.semantic_type == "datetime" for column in column_profiles)
    primary_key_candidates = [
        column.column_name
        for column in column_profiles
        if column.semantic_type == "identifier" and column.metadata.get("distinct_rate") == 1.0
    ]

    return DataProfile(
        dataset_id=loaded.dataset_id,
        row_count=loaded.full_row_count,
        column_count=int(dataframe.shape[1]),
        missing_rate=overall_missing_rate(missing_cells, total_cells),
        columns=column_profiles,
        primary_key_candidates=primary_key_candidates,
        notes=dataset_quality_notes(
            full_row_count=loaded.full_row_count,
            duplicate_columns=loaded.duplicate_columns,
            has_numeric_columns=has_numeric_columns,
            has_date_columns=has_date_columns,
        ),
        metadata={
            "file_sha256": loaded.file_sha256,
            "source_path": str(loaded.path),
            "full_row_count": loaded.full_row_count,
            "profiled_row_count": profiled_row_count,
            "was_truncated": loaded.was_truncated,
            "duplicate_column_count": len(loaded.duplicate_columns),
            "original_column_count": len(loaded.original_columns),
            "missing_cell_count": missing_cells,
        },
    )


def profile_column(
    column_name: str,
    series: pd.Series,
    *,
    settings: DataProfilerSettings | None = None,
) -> ColumnProfile:
    """Profile a single pandas Series into a ColumnProfile."""

    resolved_settings = settings or DataProfilerSettings()
    semantics = infer_column_semantics(
        column_name,
        series,
        date_parse_threshold=resolved_settings.date_parse_threshold,
        id_distinct_rate_threshold=resolved_settings.id_distinct_rate_threshold,
        categorical_distinct_threshold=resolved_settings.categorical_distinct_threshold,
        categorical_distinct_rate_threshold=resolved_settings.categorical_distinct_rate_threshold,
        text_average_length_threshold=resolved_settings.text_average_length_threshold,
    )
    row_count = int(series.shape[0])
    null_count = int(series.isna().sum())
    non_null_count = int(row_count - null_count)
    distinct_count = int(series.nunique(dropna=True))
    column_missing_rate = missing_rate(null_count, row_count)
    min_value, max_value, mean = _summary_statistics(series, semantics)

    return ColumnProfile(
        column_name=column_name,
        semantic_type=semantics.semantic_type,
        row_count=row_count,
        non_null_count=non_null_count,
        null_count=null_count,
        distinct_count=distinct_count,
        missing_rate=column_missing_rate,
        min_value=min_value,
        max_value=max_value,
        mean=mean,
        sample_values=_sample_values(series, resolved_settings.sample_value_limit),
        warnings=column_quality_warnings(
            missingness=column_missing_rate,
            high_missingness_threshold=resolved_settings.high_missingness_threshold,
        ),
        metadata={
            "pandas_dtype": semantics.pandas_dtype,
            "pandas_inferred_dtype": pd.api.types.infer_dtype(series, skipna=True),
            "semantic_reason": semantics.reason,
            "distinct_rate": semantics.distinct_rate,
            "numeric_parse_rate": semantics.numeric_parse_rate,
            "date_parse_rate": semantics.date_parse_rate,
            "is_likely_metric": semantics.is_likely_metric,
            "is_likely_dimension": semantics.is_likely_dimension,
            "is_likely_prediction": semantics.is_likely_prediction,
            "is_likely_target": semantics.is_likely_target,
        },
    )


def _summary_statistics(
    series: pd.Series,
    semantics: ColumnSemantics,
) -> tuple[str | int | float | bool | None, str | int | float | bool | None, float | None]:
    if semantics.semantic_type in {"integer", "numeric"}:
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if numeric.empty:
            return None, None, None
        return (
            _to_scalar(numeric.min()),
            _to_scalar(numeric.max()),
            float(numeric.mean()),
        )

    if semantics.semantic_type == "datetime":
        parsed = pd.to_datetime(series.dropna().astype("string"), errors="coerce").dropna()
        if parsed.empty:
            return None, None, None
        return _to_scalar(parsed.min()), _to_scalar(parsed.max()), None

    return None, None, None


def _sample_values(series: pd.Series, limit: int) -> list[str | int | float | bool | None]:
    if limit == 0:
        return []
    samples: list[str | int | float | bool | None] = []
    for value in series.dropna().drop_duplicates().head(limit).tolist():
        samples.append(_to_scalar(value))
    return samples


def _to_scalar(value: Any) -> str | int | float | bool | None:
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return str(value.isoformat())
    if isinstance(value, np.generic):
        return _to_scalar(value.item())
    if isinstance(value, str | int | float | bool):
        return cast(str | int | float | bool | None, value)
    return str(value)
