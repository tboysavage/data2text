"""Deterministic data quality checks used by profiling."""

from __future__ import annotations


def missing_rate(null_count: int, row_count: int) -> float:
    """Return a bounded missingness rate for a column."""

    if row_count <= 0:
        return 0.0
    return null_count / row_count


def overall_missing_rate(total_missing_cells: int, total_cells: int) -> float:
    """Return a bounded overall missingness rate for a loaded frame."""

    if total_cells <= 0:
        return 0.0
    return total_missing_cells / total_cells


def column_quality_warnings(
    *,
    missingness: float,
    high_missingness_threshold: float,
) -> list[str]:
    """Return column-level quality warnings."""

    warnings: list[str] = []
    if missingness >= high_missingness_threshold and missingness > 0:
        warnings.append(f"High missingness: {missingness:.1%} of profiled values are missing.")
    return warnings


def dataset_quality_notes(
    *,
    full_row_count: int,
    duplicate_columns: tuple[str, ...],
    has_numeric_columns: bool,
    has_date_columns: bool,
) -> list[str]:
    """Return dataset-level quality notes and warnings."""

    notes: list[str] = []
    if full_row_count == 0:
        notes.append("Empty file: no data rows were found.")
    if duplicate_columns:
        duplicate_summary = ", ".join(duplicate_columns)
        notes.append(f"Duplicate column names detected: {duplicate_summary}.")
    if not has_numeric_columns:
        notes.append("No numeric columns detected.")
    if not has_date_columns:
        notes.append("No date columns detected.")
    return notes
