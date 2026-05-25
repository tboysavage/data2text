"""Deterministic CSV loading utilities for tabular data profiling."""

from __future__ import annotations

import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class DataLoadSettings(BaseModel):
    """Settings that control deterministic tabular file loading."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    max_rows: int | None = Field(
        default=10_000,
        ge=0,
        description="Maximum number of rows to load into memory; full row count is retained.",
    )
    encoding: str = Field(
        default="utf-8",
        min_length=1,
        description="Text encoding used when reading CSV files.",
    )


@dataclass(frozen=True)
class LoadedDataset:
    """Loaded CSV data and deterministic file-level metadata."""

    dataset_id: str
    path: Path
    dataframe: pd.DataFrame
    file_sha256: str
    full_row_count: int
    original_columns: tuple[str, ...]
    duplicate_columns: tuple[str, ...]
    was_truncated: bool


def load_csv(
    path: str | Path,
    *,
    dataset_id: str | None = None,
    settings: DataLoadSettings | None = None,
) -> LoadedDataset:
    """Load a CSV file with pandas while preserving deterministic file metadata."""

    csv_path = Path(path)
    resolved_settings = settings or DataLoadSettings()
    file_sha256 = compute_file_sha256(csv_path)
    original_columns, full_row_count = inspect_csv_shape(
        csv_path,
        encoding=resolved_settings.encoding,
    )
    dataframe = read_csv_frame(csv_path, settings=resolved_settings)
    duplicate_columns = find_duplicate_columns(original_columns)
    resolved_dataset_id = dataset_id or csv_path.stem or "dataset"

    return LoadedDataset(
        dataset_id=resolved_dataset_id,
        path=csv_path,
        dataframe=dataframe,
        file_sha256=file_sha256,
        full_row_count=full_row_count,
        original_columns=tuple(original_columns),
        duplicate_columns=tuple(duplicate_columns),
        was_truncated=resolved_settings.max_rows is not None
        and full_row_count > resolved_settings.max_rows,
    )


def read_csv_frame(path: Path, *, settings: DataLoadSettings) -> pd.DataFrame:
    """Read a CSV file into a pandas DataFrame using the configured row limit."""

    try:
        return pd.read_csv(path, nrows=settings.max_rows, encoding=settings.encoding)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def inspect_csv_shape(path: Path, *, encoding: str) -> tuple[list[str], int]:
    """Return the CSV header and total number of data records without loading all rows."""

    with path.open("r", encoding=encoding, newline="") as file:
        reader = csv.reader(file)
        try:
            header = next(reader)
        except StopIteration:
            return [], 0

        row_count = sum(1 for _ in reader)
        return header, row_count


def compute_file_sha256(path: Path) -> str:
    """Compute a SHA-256 hash for a file using a deterministic streaming read."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_duplicate_columns(columns: list[str]) -> list[str]:
    """Return duplicate column names in first-seen order."""

    counts = Counter(columns)
    seen: set[str] = set()
    duplicates: list[str] = []
    for column in columns:
        if counts[column] > 1 and column not in seen:
            duplicates.append(column)
            seen.add(column)
    return duplicates
