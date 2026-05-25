"""Shared constrained types used by the public schema models."""

from __future__ import annotations

from typing import Annotated

from pydantic import ConfigDict, Field, StringConstraints

ModelConfig = ConfigDict(extra="forbid", validate_assignment=True)

NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, strict=True),
]
NonNegativeInt = Annotated[int, Field(ge=0, strict=True)]
UnitInterval = Annotated[float, Field(ge=0.0, le=1.0, strict=True, allow_inf_nan=False)]

ScalarValue = str | int | float | bool | None
Metadata = dict[str, ScalarValue]
