# SPDX-License-Identifier: Apache-2.0
"""JSON field validation for AmphionLive session and audio payloads."""

from __future__ import annotations

from collections.abc import Mapping

from sglang_omni.utils.json import JsonValue

JsonObject = dict[str, JsonValue]


def require_int(mapping: Mapping[str, object], field_name: str) -> int:
    field_value = mapping.get(field_name)
    if isinstance(field_value, bool) or not isinstance(field_value, int):
        raise ValueError(f"Expected integer for {field_name!r}, got {field_value!r}")
    else:
        return field_value


def require_float(mapping: Mapping[str, object], field_name: str) -> float:
    field_value = mapping.get(field_name)
    if isinstance(field_value, bool) or not isinstance(field_value, (int, float)):
        raise ValueError(f"Expected float for {field_name!r}, got {field_value!r}")
    else:
        return float(field_value)


def require_bool(mapping: Mapping[str, object], field_name: str) -> bool:
    field_value = mapping.get(field_name)
    if not isinstance(field_value, bool):
        raise ValueError(f"Expected boolean for {field_name!r}, got {field_value!r}")
    else:
        return field_value


def optional_int(mapping: Mapping[str, object], field_name: str, default: int) -> int:
    if mapping.get(field_name) is None:
        return default
    else:
        return require_int(mapping, field_name)


def optional_float(
    mapping: Mapping[str, object], field_name: str, default: float
) -> float:
    if mapping.get(field_name) is None:
        return default
    else:
        return require_float(mapping, field_name)


def optional_bool(
    mapping: Mapping[str, object], field_name: str, default: bool
) -> bool:
    if mapping.get(field_name) is None:
        return default
    else:
        return require_bool(mapping, field_name)
