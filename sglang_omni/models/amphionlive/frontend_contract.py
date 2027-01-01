# SPDX-License-Identifier: Apache-2.0
"""Frontend contract validation and tool rendering."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal, TypedDict

from pydantic import BaseModel, JsonValue


class ToolFunction(TypedDict):
    name: str
    description: str
    parameters: dict[str, JsonValue]


class ToolDefinition(TypedDict):
    type: Literal["function"]
    function: ToolFunction


class ToolSchemaSpec(BaseModel, frozen=True):
    """Single function tool definition rendered into the chat template."""

    name: str
    description: str
    parameters: dict[str, JsonValue]


class DelegateToolOverride(BaseModel, frozen=True):
    """Context-time override for the delegate tool description and required fields."""

    description: str
    required: tuple[str, ...]


class FrontendContract(BaseModel, frozen=True):
    """Verified training frontend contract loaded from frontend_contract.json."""

    protocol: str
    system_prompt: str
    qa_system_prompt: str
    tool_schemas: tuple[ToolSchemaSpec, ...]
    sha256: str
    qa_sha256: str
    qa_unified_system_prompt: str = ""
    delegate_tool_override: DelegateToolOverride | None = None
    tool_text_rewrites: tuple[tuple[str, str], ...] = ()

    def frontend_tools(self, *, for_context: bool = True) -> list[ToolDefinition]:
        override = self.delegate_tool_override if for_context else None
        rendered_tools: list[ToolDefinition] = []
        for schema in self.tool_schemas:
            function: ToolFunction = schema.model_dump()
            if override is not None and schema.name == "delegate":
                function["description"] = override.description
                function["parameters"]["required"] = list(override.required)
            else:
                pass
            rendered_tools.append({"type": "function", "function": function})
        return rendered_tools

    @classmethod
    def from_file(
        cls,
        contract_path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> FrontendContract:
        resolved_path = Path(contract_path)
        raw_contract = json.loads(resolved_path.read_text(encoding="utf-8"))
        if not isinstance(raw_contract, dict):
            raise ValueError(f"Expected JSON object in {resolved_path}")
        else:
            pass

        if raw_contract.get("protocol") is None:
            raw_contract["protocol"] = "duplex_v5"
        else:
            pass
        if raw_contract.get("qa_unified_system_prompt") is None:
            raw_contract["qa_unified_system_prompt"] = raw_contract.get(
                "qa_system_prompt"
            )
        else:
            pass
        contract = cls.model_validate(raw_contract)
        serialized_tools = json.dumps(
            contract.frontend_tools(for_context=False),
            separators=(",", ":"),
            ensure_ascii=False,
        )
        computed_sha256 = hashlib.sha256(
            f"{contract.system_prompt}\n{serialized_tools}".encode("utf-8")
        ).hexdigest()
        if computed_sha256 != contract.sha256:
            raise ValueError(
                f"{resolved_path}: prompt and tools hash to {computed_sha256}, "
                f"expected {contract.sha256}"
            )
        else:
            pass
        computed_qa_sha256 = hashlib.sha256(
            contract.qa_system_prompt.encode("utf-8")
        ).hexdigest()
        if computed_qa_sha256 != contract.qa_sha256:
            raise ValueError(
                f"{resolved_path}: qa_system_prompt hashes to {computed_qa_sha256}, "
                f"expected {contract.qa_sha256}"
            )
        else:
            pass
        if expected_sha256 is not None and contract.sha256 != expected_sha256:
            raise ValueError(
                f"{resolved_path}: contract hash {contract.sha256} does not match "
                f"manifest hash {expected_sha256}"
            )
        else:
            pass
        return contract
