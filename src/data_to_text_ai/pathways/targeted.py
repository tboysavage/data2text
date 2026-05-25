"""Target-aware descriptive evidence generation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from data_to_text_ai.data.evidence_store import (
    make_evidence_pack,
    make_evidence_slice,
    to_scalar,
)
from data_to_text_ai.pathways.base import likely_target_column
from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.profile import ColumnProfile, DataProfile

PATHWAY = "targeted_descriptive_insights"


class TargetedEvidenceSettings(BaseModel):
    """Settings for target-aware descriptive evidence generation."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    top_n_groups: int = Field(default=6, ge=1)
    top_n_features: int = Field(default=10, ge=1)
    max_segment_features: int = Field(default=12, ge=1)
    max_numeric_features: int = Field(default=12, ge=1)
    max_binned_features: int = Field(default=6, ge=1)
    quantile_bins: int = Field(default=5, ge=2, le=10)
    suspect_zero_rate_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    sparse_missing_rate_threshold: float = Field(default=0.10, ge=0.0, le=1.0)
    group_issue_spread_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    group_validation_rate_spread_threshold: float = Field(default=0.20, ge=0.0, le=1.0)


@dataclass(frozen=True)
class TargetSpec:
    """Resolved target column and binary interpretation used for evidence."""

    column: ColumnProfile
    valid_mask: pd.Series
    positive_mask: pd.Series
    negative_mask: pd.Series
    positive_definition: str
    negative_definition: str
    missing_count: int
    non_null_count: int
    binary_supported: bool


@dataclass(frozen=True)
class FieldIssue:
    """Missingness or suspect-value issue for a field."""

    column_name: str
    issue_kind: str
    missing_count: int
    missing_rate: float
    zero_count: int
    zero_rate: float
    issue_rate: float
    reason: str


@dataclass(frozen=True)
class AssociationRecord:
    """Feature association summary used for ranking evidence."""

    feature: str
    association_kind: str
    score: float
    direction: str
    evidence_title: str
    signed_score: float | None = None


def generate_targeted_descriptive_evidence(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    *,
    settings: TargetedEvidenceSettings | None = None,
) -> EvidencePack:
    """Generate deterministic target-aware descriptive insight evidence."""

    resolved_settings = settings or TargetedEvidenceSettings()
    target_column = likely_target_column(profile)
    if target_column is None or target_column.column_name not in dataframe.columns:
        unsupported_evidence = [
            make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.DATA_QUALITY,
                title="Targeted insights unsupported",
                source_columns=list(dataframe.columns),
                row_count=int(dataframe.shape[0]),
                calculation="check for a likely target column in the data profile",
                values={"has_likely_target": False},
                caveats=[
                    "Target-aware insights require a likely target/outcome column."
                ],
            )
        ]
        return make_evidence_pack(
            dataset_id=profile.dataset_id,
            pathway=PATHWAY,
            evidence=unsupported_evidence,
            coverage_notes=["No likely target column was detected."],
        )

    target = _resolve_target(dataframe, target_column)
    evidence: list[EvidenceSlice] = [_target_distribution_slice(dataframe, profile, target)]
    field_issues = _field_issues(dataframe, profile, target, resolved_settings)
    issue_slice = _field_issue_slice(dataframe, profile, field_issues)
    if issue_slice is not None:
        evidence.append(issue_slice)
    evidence.extend(
        _source_specific_issue_slices(
            dataframe,
            profile,
            target,
            field_issues,
            settings=resolved_settings,
        )
    )

    association_records: list[AssociationRecord] = []
    if target.binary_supported:
        segment_slices, segment_records = _segment_target_rate_slices(
            dataframe,
            profile,
            target,
            settings=resolved_settings,
        )
        numeric_slices, numeric_records = _numeric_target_summary_slices(
            dataframe,
            profile,
            target,
            settings=resolved_settings,
        )
        binned_slices = _binned_numeric_target_slices(
            dataframe,
            profile,
            target,
            settings=resolved_settings,
        )
        evidence.extend(segment_slices)
        evidence.extend(numeric_slices)
        evidence.extend(binned_slices)
        association_records.extend(segment_records)
        association_records.extend(numeric_records)

    ranking_slice = _association_ranking_slice(dataframe, profile, target, association_records)
    if ranking_slice is not None:
        evidence.append(ranking_slice)
    evidence.append(
        _modeling_considerations_slice(
            dataframe,
            profile,
            target,
            field_issues,
            association_records,
            settings=resolved_settings,
        )
    )

    return make_evidence_pack(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        evidence=evidence,
    )


def _resolve_target(dataframe: pd.DataFrame, column: ColumnProfile) -> TargetSpec:
    series = dataframe[column.column_name]
    missing_count = int(series.isna().sum())
    non_null_count = int(series.notna().sum())

    if column.semantic_type in {"integer", "numeric"}:
        numeric = pd.to_numeric(series, errors="coerce")
        valid_mask = numeric.notna()
        numeric_values = sorted(
            float(value) for value in numeric[valid_mask].drop_duplicates().tolist()
        )
        if 0.0 in numeric_values and any(value > 0 for value in numeric_values):
            positive_mask = numeric.gt(0) & valid_mask
            negative_mask = numeric.eq(0) & valid_mask
            return TargetSpec(
                column=column,
                valid_mask=valid_mask,
                positive_mask=positive_mask,
                negative_mask=negative_mask,
                positive_definition=f"{column.column_name} > 0",
                negative_definition=f"{column.column_name} = 0",
                missing_count=missing_count,
                non_null_count=non_null_count,
                binary_supported=True,
            )
        if len(numeric_values) == 2:
            negative_value, positive_value = numeric_values
            positive_mask = numeric.eq(positive_value) & valid_mask
            negative_mask = numeric.eq(negative_value) & valid_mask
            return TargetSpec(
                column=column,
                valid_mask=valid_mask,
                positive_mask=positive_mask,
                negative_mask=negative_mask,
                positive_definition=f"{column.column_name} = {to_scalar(positive_value)}",
                negative_definition=f"{column.column_name} = {to_scalar(negative_value)}",
                missing_count=missing_count,
                non_null_count=non_null_count,
                binary_supported=True,
            )
        return _unsupported_binary_target(column, valid_mask, missing_count, non_null_count)

    normalized = series.astype("string").str.strip()
    valid_mask = series.notna()
    if column.semantic_type == "boolean":
        lowered = normalized.str.lower()
        positive_mask = lowered.isin({"1", "true", "yes", "y"}) & valid_mask
        negative_mask = lowered.isin({"0", "false", "no", "n"}) & valid_mask
        return TargetSpec(
            column=column,
            valid_mask=valid_mask,
            positive_mask=positive_mask,
            negative_mask=negative_mask,
            positive_definition=f"{column.column_name} is true",
            negative_definition=f"{column.column_name} is false",
            missing_count=missing_count,
            non_null_count=non_null_count,
            binary_supported=True,
        )

    string_values = sorted(
        str(value) for value in normalized[valid_mask].drop_duplicates().tolist()
    )
    if len(string_values) == 2:
        negative_label, positive_label = string_values
        positive_mask = normalized.eq(positive_label) & valid_mask
        negative_mask = normalized.eq(negative_label) & valid_mask
        return TargetSpec(
            column=column,
            valid_mask=valid_mask,
            positive_mask=positive_mask,
            negative_mask=negative_mask,
            positive_definition=f"{column.column_name} = {positive_label}",
            negative_definition=f"{column.column_name} = {negative_label}",
            missing_count=missing_count,
            non_null_count=non_null_count,
            binary_supported=True,
        )
    return _unsupported_binary_target(column, valid_mask, missing_count, non_null_count)


def _unsupported_binary_target(
    column: ColumnProfile,
    valid_mask: pd.Series,
    missing_count: int,
    non_null_count: int,
) -> TargetSpec:
    false_mask = pd.Series(False, index=valid_mask.index)
    return TargetSpec(
        column=column,
        valid_mask=valid_mask,
        positive_mask=false_mask,
        negative_mask=false_mask,
        positive_definition="no binary target definition inferred",
        negative_definition="no binary target definition inferred",
        missing_count=missing_count,
        non_null_count=non_null_count,
        binary_supported=False,
    )


def _target_distribution_slice(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    target: TargetSpec,
) -> EvidenceSlice:
    series = dataframe[target.column.column_name]
    counts = series.dropna().value_counts().sort_index()
    values: dict[str, Any] = {
        "target_column": target.column.column_name,
        "target_semantic_type": target.column.semantic_type,
        "non_null_count": target.non_null_count,
        "missing_count": target.missing_count,
        "class_count": int(counts.shape[0]),
        "binary_target_supported": target.binary_supported,
        "positive_definition": target.positive_definition,
        "negative_definition": target.negative_definition,
    }
    values.update(_target_definition_values(target))
    if target.binary_supported:
        positive_count = int(target.positive_mask.sum())
        negative_count = int(target.negative_mask.sum())
        values.update(
            {
                "positive_count": positive_count,
                "negative_count": negative_count,
                "positive_share": _safe_rate(positive_count, target.non_null_count),
                "negative_share": _safe_rate(negative_count, target.non_null_count),
            }
        )

    for index, (class_value, count) in enumerate(counts.items(), start=1):
        values[f"class_{index}_value"] = to_scalar(class_value)
        values[f"class_{index}_count"] = int(count)
        values[f"class_{index}_share"] = _safe_rate(int(count), target.non_null_count)

    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.AGGREGATE,
        title=f"Target distribution for {target.column.column_name}",
        source_columns=[target.column.column_name],
        row_count=int(series.shape[0]),
        calculation="value_counts(target); derive binary target when values support it",
        values=values,
        caveats=[
            "Target meaning is inferred from column name and values; labels should be "
            "confirmed with domain metadata."
        ],
    )


def _field_issues(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    target: TargetSpec,
    settings: TargetedEvidenceSettings,
) -> list[FieldIssue]:
    issues: list[FieldIssue] = []
    for column in profile.columns:
        if column.column_name == target.column.column_name or column.column_name not in dataframe:
            continue
        missing_count = int(dataframe[column.column_name].isna().sum())
        missing_rate = _rate_value(missing_count, int(dataframe.shape[0]))
        zero_count = _zero_count(dataframe[column.column_name], column)
        zero_rate = _rate_value(zero_count, column.non_null_count)
        reasons: list[str] = []
        issue_kind = ""
        if missing_rate >= settings.sparse_missing_rate_threshold:
            reasons.append("missingness above threshold")
            issue_kind = "missingness"
        if zero_rate >= settings.suspect_zero_rate_threshold:
            reasons.append("zero-heavy numeric values")
            issue_kind = "suspect_zero" if not issue_kind else "missingness_and_suspect_zero"
        if not reasons:
            continue
        issues.append(
            FieldIssue(
                column_name=column.column_name,
                issue_kind=issue_kind,
                missing_count=missing_count,
                missing_rate=missing_rate,
                zero_count=zero_count,
                zero_rate=zero_rate,
                issue_rate=max(missing_rate, zero_rate),
                reason="; ".join(reasons),
            )
        )
    return sorted(issues, key=lambda issue: (-issue.issue_rate, issue.column_name))


def _field_issue_slice(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    issues: list[FieldIssue],
) -> EvidenceSlice | None:
    if not issues:
        return None
    values: dict[str, Any] = {"issue_field_count": len(issues)}
    for index, issue in enumerate(issues[:12], start=1):
        values[f"field_{index}_column"] = issue.column_name
        values[f"field_{index}_issue_kind"] = issue.issue_kind
        values[f"field_{index}_missing_count"] = issue.missing_count
        values[f"field_{index}_missing_rate"] = issue.missing_rate
        values[f"field_{index}_zero_count"] = issue.zero_count
        values[f"field_{index}_zero_rate"] = issue.zero_rate
        values[f"field_{index}_reason"] = issue.reason

    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.DATA_QUALITY,
        title="Sparse and suspect-value fields",
        source_columns=[issue.column_name for issue in issues[:12]],
        row_count=int(dataframe.shape[0]),
        calculation="count missing values and zero-heavy numeric values by field",
        values=values,
        caveats=[
            "Zero-heavy numeric values are flagged for review, not automatically treated "
            "as missing."
        ],
    )


def _source_specific_issue_slices(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    target: TargetSpec,
    issues: list[FieldIssue],
    *,
    settings: TargetedEvidenceSettings,
) -> list[EvidenceSlice]:
    if not issues:
        return []
    slices: list[tuple[float, EvidenceSlice]] = []
    dimensions = _segment_columns(profile, target.column.column_name)
    for dimension in dimensions:
        if dimension.column_name not in dataframe.columns:
            continue
        groups = dataframe[dimension.column_name].dropna().astype("string")
        if groups.nunique() < 2 or groups.nunique() > settings.top_n_groups * 3:
            continue
        for issue in issues[:8]:
            if issue.column_name not in dataframe.columns:
                continue
            issue_rates = _issue_rates_by_group(dataframe, dimension.column_name, issue)
            if len(issue_rates) < 2:
                continue
            spread = max(item["issue_rate"] for item in issue_rates) - min(
                item["issue_rate"] for item in issue_rates
            )
            if spread < settings.group_issue_spread_threshold:
                continue
            values: dict[str, Any] = {
                "dimension_column": dimension.column_name,
                "field_column": issue.column_name,
                "issue_kind": issue.issue_kind,
                "issue_rate_spread": spread,
                "group_count": len(issue_rates),
            }
            for index, item in enumerate(issue_rates[: settings.top_n_groups], start=1):
                values[f"group_{index}_value"] = item["group"]
                values[f"group_{index}_row_count"] = item["row_count"]
                values[f"group_{index}_missing_count"] = item["missing_count"]
                values[f"group_{index}_missing_rate"] = item["missing_rate"]
                values[f"group_{index}_zero_count"] = item["zero_count"]
                values[f"group_{index}_zero_rate"] = item["zero_rate"]
                values[f"group_{index}_issue_rate"] = item["issue_rate"]
            evidence = make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.DATA_QUALITY,
                title=f"{issue.column_name} issue rates by {dimension.column_name}",
                source_columns=[dimension.column_name, issue.column_name],
                row_count=int(dataframe.shape[0]),
                calculation=(
                    f"groupby({dimension.column_name}); count missing and suspect-zero "
                    f"rates for {issue.column_name}"
                ),
                values=values,
                caveats=[
                    "Group-specific missingness can confound descriptive patterns and "
                    "model validation."
                ],
            )
            slices.append((spread, evidence))
    return [evidence for _, evidence in sorted(slices, key=lambda item: -item[0])[:8]]


def _segment_target_rate_slices(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    target: TargetSpec,
    *,
    settings: TargetedEvidenceSettings,
) -> tuple[list[EvidenceSlice], list[AssociationRecord]]:
    slices: list[EvidenceSlice] = []
    records: list[AssociationRecord] = []
    segment_columns = _segment_columns(profile, target.column.column_name)
    for column in segment_columns[: settings.max_segment_features]:
        if column.column_name not in dataframe.columns:
            continue
        grouped = _target_rates_by_group(
            dataframe[column.column_name],
            target,
            top_n=settings.top_n_groups,
        )
        if len(grouped) < 2:
            continue
        rate_spread = max(item["positive_rate"] for item in grouped) - min(
            item["positive_rate"] for item in grouped
        )
        values: dict[str, Any] = {
            "target_column": target.column.column_name,
            "segment_column": column.column_name,
            "positive_definition": target.positive_definition,
            **_target_definition_values(target),
            "overall_positive_rate": _safe_rate(
                int(target.positive_mask.sum()),
                target.non_null_count,
            ),
            "group_count": len(grouped),
            "positive_rate_spread": rate_spread,
            "highest_rate_group": grouped[0]["group"],
            "highest_positive_rate": grouped[0]["positive_rate"],
            "lowest_rate_group": grouped[-1]["group"],
            "lowest_positive_rate": grouped[-1]["positive_rate"],
            "rate_ratio_highest_to_lowest": _safe_ratio(
                grouped[0]["positive_rate"],
                grouped[-1]["positive_rate"],
            ),
        }
        for index, item in enumerate(grouped, start=1):
            values[f"group_{index}_value"] = item["group"]
            values[f"group_{index}_row_count"] = item["row_count"]
            values[f"group_{index}_positive_count"] = item["positive_count"]
            values[f"group_{index}_negative_count"] = item["negative_count"]
            values[f"group_{index}_positive_rate"] = item["positive_rate"]
        title = f"{target.column.column_name} positive rate by {column.column_name}"
        slices.append(
            make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.AGGREGATE,
                title=title,
                source_columns=[target.column.column_name, column.column_name],
                row_count=int(target.valid_mask.sum()),
                calculation=(
                    f"groupby({column.column_name}); count target-positive rows using "
                    f"{target.positive_definition}"
                ),
                values=values,
                caveats=[
                    "Target-rate differences are descriptive associations, not causal effects."
                ],
            )
        )
        records.append(
            AssociationRecord(
                feature=column.column_name,
                association_kind="categorical_target_rate_spread",
                score=rate_spread,
                direction=f"highest positive rate: {grouped[0]['group']}",
                evidence_title=title,
            )
        )
    return slices, records


def _numeric_target_summary_slices(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    target: TargetSpec,
    *,
    settings: TargetedEvidenceSettings,
) -> tuple[list[EvidenceSlice], list[AssociationRecord]]:
    slices: list[EvidenceSlice] = []
    records: list[AssociationRecord] = []
    numeric_columns = _numeric_columns(profile, target.column.column_name)
    for column in numeric_columns[: settings.max_numeric_features]:
        if column.column_name not in dataframe.columns:
            continue
        numeric = pd.to_numeric(dataframe[column.column_name], errors="coerce")
        valid = target.valid_mask & numeric.notna()
        positive_values = numeric[valid & target.positive_mask]
        negative_values = numeric[valid & target.negative_mask]
        if positive_values.empty or negative_values.empty:
            continue
        positive_mean = float(positive_values.mean())
        negative_mean = float(negative_values.mean())
        mean_difference = positive_mean - negative_mean
        std_diff = _standardized_difference(positive_values, negative_values)
        direction = (
            "higher_in_positive"
            if mean_difference > 0
            else "lower_in_positive"
            if mean_difference < 0
            else "same_mean"
        )
        zero_count = int(numeric.eq(0).sum())
        values: dict[str, Any] = {
            "target_column": target.column.column_name,
            "numeric_column": column.column_name,
            "positive_definition": target.positive_definition,
            **_target_definition_values(target),
            "positive_count": int(positive_values.shape[0]),
            "negative_count": int(negative_values.shape[0]),
            "positive_mean": positive_mean,
            "negative_mean": negative_mean,
            "mean_difference_positive_minus_negative": mean_difference,
            "standardized_difference_positive_minus_negative": std_diff,
            "absolute_standardized_difference": abs(std_diff),
            "direction": direction,
            "missing_count": int(numeric.isna().sum()),
            "zero_count": zero_count,
            "zero_rate": _safe_rate(zero_count, int(numeric.notna().sum())),
        }
        nonzero = numeric.ne(0) & numeric.notna()
        positive_nonzero = numeric[valid & target.positive_mask & nonzero]
        negative_nonzero = numeric[valid & target.negative_mask & nonzero]
        if not positive_nonzero.empty and not negative_nonzero.empty and zero_count:
            values.update(
                {
                    "positive_nonzero_mean": float(positive_nonzero.mean()),
                    "negative_nonzero_mean": float(negative_nonzero.mean()),
                    "nonzero_mean_difference_positive_minus_negative": float(
                        positive_nonzero.mean() - negative_nonzero.mean()
                    ),
                    "nonzero_count": int(nonzero.sum()),
                }
            )
        title = f"{column.column_name} summary by {target.column.column_name} target"
        slices.append(
            make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.STATISTIC,
                title=title,
                source_columns=[target.column.column_name, column.column_name],
                row_count=int(valid.sum()),
                calculation=(
                    f"group {column.column_name} by binary target definition "
                    f"{target.positive_definition}; compare means"
                ),
                values=values,
                caveats=[
                    "Numeric group differences are descriptive associations and may be confounded."
                ],
            )
        )
        records.append(
            AssociationRecord(
                feature=column.column_name,
                association_kind="numeric_standardized_mean_difference",
                score=abs(std_diff),
                direction=direction,
                evidence_title=title,
                signed_score=std_diff,
            )
        )
    return slices, records


def _binned_numeric_target_slices(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    target: TargetSpec,
    *,
    settings: TargetedEvidenceSettings,
) -> list[EvidenceSlice]:
    slices: list[EvidenceSlice] = []
    numeric_columns = _numeric_columns(profile, target.column.column_name)
    for column in numeric_columns[: settings.max_binned_features]:
        numeric = pd.to_numeric(dataframe[column.column_name], errors="coerce")
        valid_numeric = numeric[target.valid_mask & numeric.notna()]
        if valid_numeric.nunique() < settings.quantile_bins:
            continue
        try:
            bins = pd.qcut(valid_numeric, q=settings.quantile_bins, duplicates="drop")
        except ValueError:
            continue
        if bins.nunique() < 2:
            continue
        working = pd.DataFrame(
            {
                "bin": bins,
                "positive": target.positive_mask.loc[valid_numeric.index].astype(int),
            }
        )
        grouped = working.groupby("bin", observed=True)["positive"].agg(["count", "sum"])
        if grouped.empty:
            continue
        values: dict[str, Any] = {
            "target_column": target.column.column_name,
            "numeric_column": column.column_name,
            "positive_definition": target.positive_definition,
            **_target_definition_values(target),
            "bin_count": int(grouped.shape[0]),
        }
        for index, (bin_label, row) in enumerate(grouped.iterrows(), start=1):
            row_count = int(row["count"])
            positive_count = int(row["sum"])
            values[f"bin_{index}_label"] = str(bin_label)
            if isinstance(bin_label, pd.Interval):
                values[f"bin_{index}_lower_bound"] = to_scalar(bin_label.left)
                values[f"bin_{index}_upper_bound"] = to_scalar(bin_label.right)
                values[f"bin_{index}_left_inclusive"] = bin_label.closed in {"left", "both"}
                values[f"bin_{index}_right_inclusive"] = bin_label.closed in {"right", "both"}
            values[f"bin_{index}_row_count"] = row_count
            values[f"bin_{index}_positive_count"] = positive_count
            values[f"bin_{index}_positive_rate"] = _safe_rate(positive_count, row_count)
        slices.append(
            make_evidence_slice(
                dataset_id=profile.dataset_id,
                pathway=PATHWAY,
                kind=EvidenceKind.AGGREGATE,
                title=f"{target.column.column_name} positive rate by {column.column_name} bins",
                source_columns=[target.column.column_name, column.column_name],
                row_count=int(valid_numeric.shape[0]),
                calculation=f"qcut({column.column_name}); target-positive rate by quantile bin",
                values=values,
                caveats=[
                    "Bins are data-driven quantiles, not domain-specific clinical thresholds."
                ],
            )
        )
    return slices


def _association_ranking_slice(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    target: TargetSpec,
    records: list[AssociationRecord],
) -> EvidenceSlice | None:
    if not records:
        return None
    ranked = sorted(records, key=lambda record: (-record.score, record.feature))
    values: dict[str, Any] = {
        "target_column": target.column.column_name,
        "positive_definition": target.positive_definition,
        **_target_definition_values(target),
        "ranked_feature_count": len(ranked),
    }
    for index, record in enumerate(ranked[:10], start=1):
        values[f"top_{index}_feature"] = record.feature
        values[f"top_{index}_association_kind"] = record.association_kind
        values[f"top_{index}_score"] = record.score
        if record.signed_score is not None:
            values[f"top_{index}_signed_score"] = record.signed_score
        values[f"top_{index}_direction"] = record.direction
        values[f"top_{index}_evidence_title"] = record.evidence_title
    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.DERIVED_METRIC,
        title=f"Association ranking for {target.column.column_name}",
        source_columns=[target.column.column_name]
        + [record.feature for record in ranked[:10] if record.feature in dataframe.columns],
        row_count=int(target.valid_mask.sum()),
        calculation="rank categorical rate spreads and numeric standardized mean differences",
        values=values,
        caveats=[
            "Association ranking is descriptive and should not be interpreted as causal "
            "or model performance evidence."
        ],
    )


def _modeling_considerations_slice(
    dataframe: pd.DataFrame,
    profile: DataProfile,
    target: TargetSpec,
    field_issues: list[FieldIssue],
    records: list[AssociationRecord],
    *,
    settings: TargetedEvidenceSettings,
) -> EvidenceSlice:
    ranked = sorted(records, key=lambda record: (-record.score, record.feature))
    id_columns = [
        column.column_name for column in profile.columns if column.semantic_type == "identifier"
    ]
    sparse_fields = [
        issue.column_name
        for issue in field_issues
        if issue.missing_rate >= settings.sparse_missing_rate_threshold
    ]
    suspect_zero_fields = [
        issue.column_name
        for issue in field_issues
        if issue.zero_rate >= settings.suspect_zero_rate_threshold
    ]
    group_validation_column = _group_validation_candidate(records, settings)
    values: dict[str, Any] = {
        "target_column": target.column.column_name,
        "binary_target_supported": target.binary_supported,
        "positive_definition": target.positive_definition,
        **_target_definition_values(target),
        "identifier_column_count": len(id_columns),
        "sparse_field_count": len(sparse_fields),
        "suspect_zero_field_count": len(suspect_zero_fields),
        "ranked_feature_count": len(ranked),
        "group_validation_recommended": group_validation_column is not None,
        "group_validation_column": group_validation_column,
    }
    for index, column_name in enumerate(id_columns[:5], start=1):
        values[f"id_column_{index}"] = column_name
    for index, column_name in enumerate(sparse_fields[:8], start=1):
        values[f"sparse_field_{index}"] = column_name
    for index, column_name in enumerate(suspect_zero_fields[:8], start=1):
        values[f"suspect_zero_field_{index}"] = column_name
    for index, record in enumerate(ranked[:8], start=1):
        values[f"candidate_feature_{index}"] = record.feature
        values[f"candidate_feature_{index}_score"] = record.score
    return make_evidence_slice(
        dataset_id=profile.dataset_id,
        pathway=PATHWAY,
        kind=EvidenceKind.DATA_PROFILE,
        title=f"Modeling considerations for {target.column.column_name}",
        source_columns=list(dataframe.columns),
        row_count=int(dataframe.shape[0]),
        calculation=(
            "summarize target definition, ID columns, sparse/suspect fields, "
            "association-ranked features, and grouped-validation signals"
        ),
        values=values,
        caveats=[
            "Modeling recommendations are methodological safeguards derived from profile "
            "and association evidence."
        ],
    )


def _target_rates_by_group(
    series: pd.Series,
    target: TargetSpec,
    *,
    top_n: int,
) -> list[dict[str, Any]]:
    valid = target.valid_mask & series.notna()
    working = pd.DataFrame(
        {
            "group": series[valid].astype("string"),
            "positive": target.positive_mask[valid].astype(int),
            "negative": target.negative_mask[valid].astype(int),
        }
    )
    grouped = working.groupby("group", observed=True).agg(
        row_count=("positive", "count"),
        positive_count=("positive", "sum"),
        negative_count=("negative", "sum"),
    )
    rows: list[dict[str, Any]] = []
    for group, row in grouped.iterrows():
        row_count = int(row["row_count"])
        positive_count = int(row["positive_count"])
        rows.append(
            {
                "group": str(group),
                "row_count": row_count,
                "positive_count": positive_count,
                "negative_count": int(row["negative_count"]),
                "positive_rate": _safe_rate(positive_count, row_count),
            }
        )
    return sorted(
        rows,
        key=lambda row: (-float(row["positive_rate"]), -int(row["row_count"]), str(row["group"])),
    )[:top_n]


_TARGET_DEFINITION_NUMBER_PATTERN = re.compile(r"(?<![\w.-])[+-]?\d+(?:\.\d+)?")


def _target_definition_values(target: TargetSpec) -> dict[str, Any]:
    values: dict[str, Any] = {}
    definitions = {
        "positive": target.positive_definition,
        "negative": target.negative_definition,
    }
    for prefix, definition in definitions.items():
        for index, number_text in enumerate(
            _TARGET_DEFINITION_NUMBER_PATTERN.findall(definition),
            start=1,
        ):
            values[f"{prefix}_definition_number_{index}"] = to_scalar(float(number_text))
    return values


def _issue_rates_by_group(
    dataframe: pd.DataFrame,
    dimension_column: str,
    issue: FieldIssue,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group, group_frame in dataframe.groupby(dimension_column, dropna=True):
        row_count = int(group_frame.shape[0])
        missing_count = int(group_frame[issue.column_name].isna().sum())
        zero_count = _zero_count_for_series(group_frame[issue.column_name])
        issue_count = max(missing_count, zero_count)
        rows.append(
            {
                "group": str(group),
                "row_count": row_count,
                "missing_count": missing_count,
                "missing_rate": _safe_rate(missing_count, row_count),
                "zero_count": zero_count,
                "zero_rate": _safe_rate(zero_count, row_count - missing_count),
                "issue_rate": _safe_rate(issue_count, row_count),
            }
        )
    return sorted(rows, key=lambda row: (-float(row["issue_rate"]), str(row["group"])))


def _segment_columns(profile: DataProfile, target_column_name: str) -> list[ColumnProfile]:
    return [
        column
        for column in profile.columns
        if column.column_name != target_column_name
        and column.semantic_type in {"boolean", "categorical"}
        and not bool(column.metadata.get("is_likely_prediction"))
    ]


def _numeric_columns(profile: DataProfile, target_column_name: str) -> list[ColumnProfile]:
    return [
        column
        for column in profile.columns
        if column.column_name != target_column_name
        and column.semantic_type in {"integer", "numeric"}
        and not bool(column.metadata.get("is_likely_prediction"))
    ]


def _zero_count(series: pd.Series, column: ColumnProfile) -> int:
    if column.semantic_type not in {"integer", "numeric"}:
        return 0
    return _zero_count_for_series(series)


def _zero_count_for_series(series: pd.Series) -> int:
    numeric = pd.to_numeric(series, errors="coerce")
    return int(numeric.eq(0).sum())


def _standardized_difference(positive_values: pd.Series, negative_values: pd.Series) -> float:
    positive_std = float(positive_values.std(ddof=0) or 0.0)
    negative_std = float(negative_values.std(ddof=0) or 0.0)
    pooled_std = ((positive_std**2 + negative_std**2) / 2) ** 0.5
    if pooled_std == 0:
        return 0.0
    return float((positive_values.mean() - negative_values.mean()) / pooled_std)


def _group_validation_candidate(
    records: list[AssociationRecord],
    settings: TargetedEvidenceSettings,
) -> str | None:
    for record in sorted(records, key=lambda item: (-item.score, item.feature)):
        if (
            record.association_kind == "categorical_target_rate_spread"
            and record.score >= settings.group_validation_rate_spread_threshold
        ):
            return record.feature
    return None


def _safe_rate(numerator: int | float, denominator: int | float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _rate_value(numerator: int | float, denominator: int | float) -> float:
    return _safe_rate(numerator, denominator) or 0.0


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return float(numerator / denominator)
