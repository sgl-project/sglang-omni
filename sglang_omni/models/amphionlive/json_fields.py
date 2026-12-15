# SPDX-License-Identifier: Apache-2.0
"""JSON field validation for AmphionLive session and audio payloads."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import StrictBool, StrictFloat, StrictInt, TypeAdapter, ValidationError

from sglang_omni.utils.json import JsonValue

JsonObject = dict[str, JsonValue]
INTEGER_FIELD = TypeAdapter(StrictInt)
FLOAT_FIELD = TypeAdapter(StrictFloat)
BOOLEAN_FIELD = TypeAdapter(StrictBool)


def read_int(
    mapping: Mapping[str, object], field_name: str, default: int | None = None
) -> int:
    field_value = mapping.get(field_name)
    if field_value is None and default is not None:
        return default
    elif type(field_value) is int:
        return field_value
    else:
        try:
            return INTEGER_FIELD.validate_python(field_value)
        except ValidationError as error:
            raise ValueError(
                f"Expected integer for {field_name!r}, got {field_value!r}"
            ) from error


def read_float(
    mapping: Mapping[str, object], field_name: str, default: float | None = None
) -> float:
    field_value = mapping.get(field_name)
    if field_value is None and default is not None:
        return default
    elif isinstance(field_value, float):
        return field_value
    else:
        try:
            return FLOAT_FIELD.validate_python(field_value)
        except ValidationError as error:
            raise ValueError(
                f"Expected float for {field_name!r}, got {field_value!r}"
            ) from error


def read_bool(mapping: Mapping[str, object], field_name: str, default: bool) -> bool:
    field_value = mapping.get(field_name)
    if field_value is None:
        return default
    elif isinstance(field_value, bool):
        return field_value
    else:
        try:
            return BOOLEAN_FIELD.validate_python(field_value)
        except ValidationError as error:
            raise ValueError(
                f"Expected boolean for {field_name!r}, got {field_value!r}"
            ) from error
