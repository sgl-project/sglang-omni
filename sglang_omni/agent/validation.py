# SPDX-License-Identifier: Apache-2.0
"""Deterministic JSON-schema checks for candidate tool arguments."""

from __future__ import annotations

from collections.abc import Mapping

MAX_SCHEMA_DEPTH = 12


def is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class ToolSchemaCatalog:
    """Holds tool parameter schemas and validates parsed JSON objects against them."""

    def __init__(
        self, schemas: Mapping[str, Mapping[str, object]] | None = None
    ) -> None:
        self.schemas: dict[str, Mapping[str, object]] = dict(schemas or {})

    def register_tools(self, tools: list[Mapping[str, object]]) -> None:
        for tool in tools:
            name = tool.get("name")
            parameters = tool.get("parameters")
            if isinstance(name, str) and isinstance(parameters, Mapping):
                self.schemas[name] = dict(parameters)
            else:
                raise ValueError(
                    "Each tool entry needs a string name and object parameters"
                )

    def error_for(self, tool_name: str, arguments: Mapping[str, object]) -> str | None:
        schema = self.schemas.get(tool_name)
        if schema is None:
            return f"unknown tool {tool_name}"
        else:
            return validate_json_value(arguments, schema, "$", 0)


def validate_json_value(
    value: object,
    schema: Mapping[str, object],
    path: str,
    depth: int,
) -> str | None:
    if depth > MAX_SCHEMA_DEPTH:
        return f"{path}: schema nesting exceeds {MAX_SCHEMA_DEPTH}"
    else:
        pass

    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(value, Mapping):
            return f"{path}: expected object"
        else:
            pass
        required = schema.get("required")
        if isinstance(required, list):
            for name in required:
                if isinstance(name, str) and name not in value:
                    return f"{path}: missing required field {name}"
                else:
                    pass
        else:
            pass
        properties = schema.get("properties")
        props_map = properties if isinstance(properties, Mapping) else {}
        additional = schema.get("additionalProperties", True)
        for field_name, field_value in value.items():
            child_schema = props_map.get(field_name)
            if isinstance(child_schema, Mapping):
                child_error = validate_json_value(
                    field_value, child_schema, f"{path}.{field_name}", depth + 1
                )
                if child_error is not None:
                    return child_error
                else:
                    pass
            elif additional is False:
                return f"{path}: additional property {field_name} is not allowed"
            else:
                pass
        return None
    elif expected_type == "string":
        if not isinstance(value, str):
            return f"{path}: expected string"
        else:
            min_len = schema.get("minLength")
            max_len = schema.get("maxLength")
            if (
                isinstance(min_len, int)
                and not isinstance(min_len, bool)
                and len(value) < min_len
            ):
                return f"{path}: string shorter than minLength {min_len}"
            else:
                pass
            if (
                isinstance(max_len, int)
                and not isinstance(max_len, bool)
                and len(value) > max_len
            ):
                return f"{path}: string longer than maxLength {max_len}"
            else:
                pass
            return check_schema_enum(value, schema, path)
    elif expected_type == "integer":
        if not is_strict_int(value):
            return f"{path}: expected integer"
        else:
            return check_schema_bounds(value, schema, path)
    elif expected_type == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return f"{path}: expected number"
        else:
            return check_schema_bounds(value, schema, path)
    elif expected_type == "boolean":
        if not isinstance(value, bool):
            return f"{path}: expected boolean"
        else:
            return check_schema_enum(value, schema, path)
    elif expected_type == "array":
        if not isinstance(value, list):
            return f"{path}: expected array"
        else:
            pass
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if (
            isinstance(min_items, int)
            and not isinstance(min_items, bool)
            and len(value) < min_items
        ):
            return f"{path}: array shorter than minItems {min_items}"
        else:
            pass
        if (
            isinstance(max_items, int)
            and not isinstance(max_items, bool)
            and len(value) > max_items
        ):
            return f"{path}: array longer than maxItems {max_items}"
        else:
            pass
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for index, element in enumerate(value):
                item_error = validate_json_value(
                    element, item_schema, f"{path}[{index}]", depth + 1
                )
                if item_error is not None:
                    return item_error
                else:
                    pass
        else:
            pass
        return None
    else:
        return check_schema_enum(value, schema, path)


def check_schema_enum(
    value: object, schema: Mapping[str, object], path: str
) -> str | None:
    allowed = schema.get("enum")
    if isinstance(allowed, list) and value not in allowed:
        return f"{path}: value not in enum"
    else:
        return None


def check_schema_bounds(
    value: int | float, schema: Mapping[str, object], path: str
) -> str | None:
    minimum = schema.get("minimum")
    maximum = schema.get("maximum")
    if isinstance(minimum, (int, float)) and not isinstance(minimum, bool):
        if value < minimum:
            return f"{path}: value below minimum"
        else:
            pass
    else:
        pass
    if isinstance(maximum, (int, float)) and not isinstance(maximum, bool):
        if value > maximum:
            return f"{path}: value above maximum"
        else:
            pass
    else:
        pass
    return check_schema_enum(value, schema, path)
