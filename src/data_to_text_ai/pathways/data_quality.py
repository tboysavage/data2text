"""Deterministic data-quality evidence generation."""

from __future__ import annotations

import pandas as pd

from data_to_text_ai.data.evidence_store import make_evidence_pack, make_evidence_slice
from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.profile import DataProfile

PATHWAY = "data_quality"


def generate_data_quality_evidence(dataframe: pd.DataFrame, profile: DataProfile) -> EvidencePack:
    """Produce blocking evidence and warnings from a DataProfile."""

    evidence: list[EvidenceSlice] = [_dataset_quality_slice(dataframe, profile)]
    evidence.extend(_column_warning_slices(dataframe, profile))
    return make_evidence_pack(dataset_id=profile.dataset_id, pathway=PATHWAY, evidence=evidence)


def _dataset_quality_slice(dataframe: pd.DataFrame, profile: DataProfile) -> EvidenceSlice:
    blocking = profile.row_count == 0 or profile.column_count == 0
    no_numeric = any(note == "No numeric columns detected." for note in profile.notes)
    no_date = any(note == "No date columns detected." for note in profile.notes)
    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.DATA_QUALITY,
        title="Dataset quality status",
        source_columns=list(dataframe.columns),
        row_count=int(dataframe.shape[0]),
        calculation="read profile row count, column count, missing rate, and quality notes",
        values={
            "blocking": blocking,
            "profile_row_count": profile.row_count,
            "profile_column_count": profile.column_count,
            "dataframe_row_count": int(dataframe.shape[0]),
            "missing_rate": profile.missing_rate,
            "note_count": len(profile.notes),
            "no_numeric_columns": no_numeric,
            "no_date_columns": no_date,
        },
        caveats=profile.notes or ["No dataset-level data quality warnings were emitted."],
    )


def _column_warning_slices(dataframe: pd.DataFrame, profile: DataProfile) -> list[EvidenceSlice]:
    evidence: list[EvidenceSlice] = []
    for column in profile.columns:
        if not column.warnings:
            continue
        evidence.append(
            make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.DATA_QUALITY,
                title=f"Column warning for {column.column_name}",
                source_columns=[column.column_name],
                row_count=int(dataframe.shape[0]),
                calculation="read column profile warnings and missingness",
                values={
                    "column": column.column_name,
                    "missing_rate": column.missing_rate,
                    "warning_count": len(column.warnings),
                },
                caveats=column.warnings,
            )
        )
    return evidence
