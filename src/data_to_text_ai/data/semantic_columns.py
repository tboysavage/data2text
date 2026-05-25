"""Deterministic semantic column inference for tabular profiles."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import cast

import pandas as pd
from pandas.api import types as pandas_types

from data_to_text_ai.schemas.profile import ColumnSemanticType

_DATE_LIKE_PATTERN = re.compile(
    r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})|"
    r"(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})|"
    r"([a-z]{3,9}\s+\d{1,2})|"
    r"(\d{1,2}\s+[a-z]{3,9})",
    flags=re.IGNORECASE,
)
_BOOLEAN_STRINGS = {"0", "1", "false", "n", "no", "true", "y", "yes"}
_METRIC_SUBSTRINGS = {"churn", "cost", "margin", "orders", "retention", "revenue", "sales"}
_METRIC_TOKENS = {"count", "order"}
_PREDICTION_SUBSTRINGS = {"forecast", "prediction", "probability"}
_PREDICTION_TOKENS = {"prob", "risk", "score"}
_TARGET_TOKENS = {
    "actual",
    "class",
    "diagnosis",
    "label",
    "num",
    "outcome",
    "result",
    "status",
    "target",
}
_ID_TOKENS = {"guid", "id", "identifier", "uuid"}
_TEXT_TOKENS = {
    "comment",
    "comments",
    "description",
    "detail",
    "details",
    "feedback",
    "note",
    "notes",
    "reason",
    "text",
}


@dataclass(frozen=True)
class ColumnSemantics:
    """Semantic classification and reusable inference details for a column."""

    semantic_type: ColumnSemanticType
    pandas_dtype: str
    reason: str
    distinct_rate: float
    numeric_parse_rate: float
    date_parse_rate: float
    is_likely_metric: bool
    is_likely_dimension: bool
    is_likely_prediction: bool
    is_likely_target: bool


def infer_column_semantics(
    column_name: str,
    series: pd.Series,
    *,
    date_parse_threshold: float = 0.9,
    id_distinct_rate_threshold: float = 0.95,
    categorical_distinct_threshold: int = 50,
    categorical_distinct_rate_threshold: float = 0.2,
    text_average_length_threshold: int = 30,
) -> ColumnSemantics:
    """Infer semantic type and useful column roles from name, dtype, and values."""

    pandas_dtype = str(series.dtype)
    non_null = series.dropna()
    non_null_count = int(non_null.shape[0])
    distinct_count = int(series.nunique(dropna=True))
    distinct_rate = distinct_count / non_null_count if non_null_count else 0.0
    numeric_parse_rate = _numeric_parse_rate(non_null)
    date_parse_rate = _date_parse_rate(non_null)
    normalized_name = _normalize_name(column_name)

    semantic_type, reason = _infer_semantic_type(
        column_name=column_name,
        normalized_name=normalized_name,
        series=series,
        non_null=non_null,
        non_null_count=non_null_count,
        distinct_count=distinct_count,
        distinct_rate=distinct_rate,
        numeric_parse_rate=numeric_parse_rate,
        date_parse_rate=date_parse_rate,
        date_parse_threshold=date_parse_threshold,
        id_distinct_rate_threshold=id_distinct_rate_threshold,
        categorical_distinct_threshold=categorical_distinct_threshold,
        categorical_distinct_rate_threshold=categorical_distinct_rate_threshold,
        text_average_length_threshold=text_average_length_threshold,
    )
    is_numeric_semantic = semantic_type in {"integer", "numeric"}
    is_id_like = semantic_type == "identifier"
    is_likely_dimension = (
        semantic_type == "categorical"
        and not is_id_like
        and distinct_count > 0
        and distinct_count <= categorical_distinct_threshold
    )

    return ColumnSemantics(
        semantic_type=semantic_type,
        pandas_dtype=pandas_dtype,
        reason=reason,
        distinct_rate=distinct_rate,
        numeric_parse_rate=numeric_parse_rate,
        date_parse_rate=date_parse_rate,
        is_likely_metric=is_numeric_semantic and is_likely_metric_name(normalized_name),
        is_likely_dimension=is_likely_dimension,
        is_likely_prediction=is_prediction_like_name(normalized_name),
        is_likely_target=is_target_like_name(normalized_name),
    )


def _infer_semantic_type(
    *,
    column_name: str,
    normalized_name: str,
    series: pd.Series,
    non_null: pd.Series,
    non_null_count: int,
    distinct_count: int,
    distinct_rate: float,
    numeric_parse_rate: float,
    date_parse_rate: float,
    date_parse_threshold: float,
    id_distinct_rate_threshold: float,
    categorical_distinct_threshold: int,
    categorical_distinct_rate_threshold: float,
    text_average_length_threshold: int,
) -> tuple[ColumnSemanticType, str]:
    """Apply deterministic semantic type rules in conservative priority order."""

    if non_null_count == 0:
        return "unknown", "all values are missing"

    if _is_boolean_like(series, non_null):
        return "boolean", "values are boolean-like"

    if pandas_types.is_datetime64_any_dtype(series):
        return "datetime", "pandas dtype is datetime-like"

    if (
        _has_date_like_strings(non_null)
        and date_parse_rate >= date_parse_threshold
        and _parsed_date_count(non_null) >= 2
    ):
        return "datetime", "date-like strings parse above threshold"

    if is_id_like_name(normalized_name) or (
        distinct_rate >= id_distinct_rate_threshold and _looks_identifierish(column_name, non_null)
    ):
        return "identifier", "name or high-cardinality values are ID-like"

    if _is_integer_like(series, non_null, numeric_parse_rate):
        return "integer", "values are integer-like"

    if _is_numeric_like(series, numeric_parse_rate):
        return "numeric", "values are numeric-like"

    if is_text_like_name(normalized_name) and (
        pandas_types.is_object_dtype(series) or pandas_types.is_string_dtype(series)
    ):
        return "text", "name suggests free-text content"

    if _is_free_text_like(non_null, distinct_rate, text_average_length_threshold):
        return "text", "string values are long or mostly unique"

    if _is_categorical_like(
        series,
        distinct_count,
        distinct_rate,
        categorical_distinct_threshold,
        categorical_distinct_rate_threshold,
    ):
        return "categorical", "values have categorical cardinality"

    return "unknown", "no deterministic semantic rule matched"


def is_likely_metric_name(normalized_name: str) -> bool:
    """Return whether a normalized column name suggests a metric."""

    tokens = set(_name_tokens(normalized_name))
    return bool(
        tokens.intersection(_METRIC_TOKENS)
        or any(keyword in normalized_name for keyword in _METRIC_SUBSTRINGS)
    )


def is_prediction_like_name(normalized_name: str) -> bool:
    """Return whether a normalized column name suggests a model prediction."""

    tokens = set(_name_tokens(normalized_name))
    return bool(
        tokens.intersection(_PREDICTION_TOKENS)
        or any(keyword in normalized_name for keyword in _PREDICTION_SUBSTRINGS)
    )


def is_target_like_name(normalized_name: str) -> bool:
    """Return whether a normalized column name suggests an observed target."""

    return bool(set(_name_tokens(normalized_name)).intersection(_TARGET_TOKENS))


def is_id_like_name(normalized_name: str) -> bool:
    """Return whether a normalized column name suggests an identifier."""

    tokens = _name_tokens(normalized_name)
    return (
        bool(set(tokens).intersection(_ID_TOKENS))
        or normalized_name.endswith("id")
        or normalized_name.endswith("_id")
    )


def is_text_like_name(normalized_name: str) -> bool:
    """Return whether a normalized column name suggests free-text content."""

    return bool(set(_name_tokens(normalized_name)).intersection(_TEXT_TOKENS))


def _normalize_name(column_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", column_name.lower()).strip("_")


def _name_tokens(normalized_name: str) -> list[str]:
    return [token for token in normalized_name.split("_") if token]


def _numeric_parse_rate(non_null: pd.Series) -> float:
    if non_null.empty:
        return 0.0
    parsed = pd.to_numeric(non_null, errors="coerce")
    return float(parsed.notna().sum() / non_null.shape[0])


def _date_parse_rate(non_null: pd.Series) -> float:
    if non_null.empty or not _has_date_like_strings(non_null):
        return 0.0
    parsed = pd.to_datetime(non_null.astype("string"), errors="coerce")
    return float(parsed.notna().sum() / non_null.shape[0])


def _parsed_date_count(non_null: pd.Series) -> int:
    if non_null.empty:
        return 0
    parsed = pd.to_datetime(non_null.astype("string"), errors="coerce")
    return int(parsed.notna().sum())


def _has_date_like_strings(non_null: pd.Series) -> bool:
    if non_null.empty or pandas_types.is_numeric_dtype(non_null):
        return False
    values = non_null.astype("string").head(25)
    return any(bool(_DATE_LIKE_PATTERN.search(str(value))) for value in values)


def _is_boolean_like(series: pd.Series, non_null: pd.Series) -> bool:
    if pandas_types.is_bool_dtype(series):
        return True
    if non_null.empty:
        return False

    if pandas_types.is_numeric_dtype(series):
        unique_values = set(pd.to_numeric(non_null, errors="coerce").dropna().unique().tolist())
        return bool(unique_values) and unique_values.issubset({0, 1}) and len(unique_values) <= 2

    normalized = {str(value).strip().lower() for value in non_null.unique().tolist()}
    return bool(normalized) and normalized.issubset(_BOOLEAN_STRINGS) and len(normalized) <= 2


def _is_integer_like(series: pd.Series, non_null: pd.Series, numeric_parse_rate: float) -> bool:
    if pandas_types.is_integer_dtype(series) and not pandas_types.is_bool_dtype(series):
        return True
    if numeric_parse_rate < 0.95 or non_null.empty:
        return False
    parsed = pd.to_numeric(non_null, errors="coerce").dropna()
    if parsed.empty:
        return False
    return bool((parsed % 1 == 0).all())


def _is_numeric_like(series: pd.Series, numeric_parse_rate: float) -> bool:
    if pandas_types.is_numeric_dtype(series) and not pandas_types.is_bool_dtype(series):
        return True
    return numeric_parse_rate >= 0.95


def _looks_identifierish(column_name: str, non_null: pd.Series) -> bool:
    values = non_null.astype("string").head(25)
    if values.empty:
        return False
    average_length = float(values.str.len().mean())
    no_whitespace_rate = float(values.str.contains(r"\s", regex=True).eq(False).mean())
    compact_token_rate = float(values.str.fullmatch(r"[A-Za-z0-9._:-]+").fillna(False).mean())
    return (
        bool(re.search(r"[_-]id$", column_name, flags=re.IGNORECASE))
        or average_length >= 6
        and no_whitespace_rate >= 0.9
        and compact_token_rate >= 0.9
    )


def _is_free_text_like(
    non_null: pd.Series,
    distinct_rate: float,
    text_average_length_threshold: int,
) -> bool:
    if non_null.empty:
        return False
    values = non_null.astype("string")
    average_length = float(values.str.len().mean())
    return average_length >= text_average_length_threshold or (
        distinct_rate >= 0.9 and average_length >= text_average_length_threshold / 2
    )


def _is_categorical_like(
    series: pd.Series,
    distinct_count: int,
    distinct_rate: float,
    categorical_distinct_threshold: int,
    categorical_distinct_rate_threshold: float,
) -> bool:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return True
    if pandas_types.is_object_dtype(series) or pandas_types.is_string_dtype(series):
        return distinct_count <= categorical_distinct_threshold or (
            distinct_rate <= categorical_distinct_rate_threshold
        )
    return False


def column_semantic_type(value: str) -> ColumnSemanticType:
    """Cast a known schema semantic type string for callers that need the literal type."""

    return cast(ColumnSemanticType, value)
