# SPDX-License-Identifier: Apache-2.0
"""Session prompt construction and chat template tokenization."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Literal, Protocol

from sglang_omni.models.amphionlive.frontend_contract import FrontendContract
from sglang_omni.models.amphionlive.json_fields import JsonObject
from sglang_omni.models.amphionlive.prompt_profiles import (
    CHECKPOINT_PROMPT_PROFILES,
    CHINESE_PROMPTS_FILENAME,
    DEFAULT_CHINESE_SYSTEM_PROMPTS,
    DEFAULT_V5_1_DELEGATION_PROMPTS,
    DELEGATION_PROMPTS_V5_1_FILENAME,
    SUPPORTED_PROMPT_LANGUAGES,
    V5_1_CONTRACT_SHA256,
    PromptLanguage,
    PromptProfile,
    load_optional_string_mapping,
)
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec

MAX_SESSION_INSTRUCTIONS_CHARS = 12000

SessionMode = Literal["qa", "delegation"]
SUPPORTED_SESSION_MODES: tuple[SessionMode, ...] = ("qa", "delegation")


class TokenEncoding(Protocol):
    input_ids: list[int]


class ChatTemplateTokenizer(Protocol):
    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tools: list[JsonObject] | None = None,
        tokenize: bool = False,
        enable_thinking: bool = False,
    ) -> str: ...

    def __call__(
        self, text: str, *, add_special_tokens: bool = False
    ) -> TokenEncoding: ...

    def convert_tokens_to_ids(self, token: str) -> int: ...


class SessionPromptLayout:
    """Chat-template prompt builder shared across Qwen3.5 9B and Qwen3 4B/1.7B."""

    def __init__(
        self,
        tokenizer: ChatTemplateTokenizer,
        contract: FrontendContract,
        *,
        prompt_profile: PromptProfile = "9b_reproduction",
        chinese_system_prompts: Mapping[str, str] | None = None,
        delegation_prompts_v5_1: Mapping[PromptLanguage, str] | None = None,
    ) -> None:
        self.tokenizer: ChatTemplateTokenizer = tokenizer
        self.contract: FrontendContract = contract
        self.prompt_profile: PromptProfile = prompt_profile
        training = prompt_profile == "training"
        self.suppress_memory_calls: bool = training
        self.frontend_tools: list[JsonObject] = contract.frontend_tools(
            for_context=not training
        )
        self.tools_without_memory: list[JsonObject] = [
            tool
            for tool in self.frontend_tools
            if isinstance(tool["function"], dict)
            and tool["function"].get("name") != "memory"
        ]
        self.delegate_mode: str | None = (
            "steer"
            if not training and contract.delegate_tool_override is not None
            else None
        )
        self.chinese_system_prompts: dict[str, str] = {
            **DEFAULT_CHINESE_SYSTEM_PROMPTS,
            **(dict(chinese_system_prompts) if chinese_system_prompts else {}),
        }
        self.delegation_prompts_v5_1: dict[PromptLanguage, str] = {
            **DEFAULT_V5_1_DELEGATION_PROMPTS,
            **(dict(delegation_prompts_v5_1) if delegation_prompts_v5_1 else {}),
        }

        rendered_probe = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": "U"},
                {"role": "assistant", "content": "A"},
            ],
            tokenize=False,
            enable_thinking=False,
        )
        assistant_section = rendered_probe.split("<|im_end|>", 1)[1]
        reply_header, reply_tail = assistant_section.split("A", 1)
        if not reply_header.startswith(
            "<|im_start|>assistant"
        ) or not reply_tail.startswith("<|im_end|>"):
            raise ValueError(f"Unexpected chat template layout: {rendered_probe!r}")
        else:
            pass
        self.header_ids: list[int] = self.encode_text(reply_header)
        self.im_end_token_id: int = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))

    @classmethod
    def from_spec(
        cls,
        tokenizer: ChatTemplateTokenizer,
        spec: AmphionLiveSpec,
    ) -> SessionPromptLayout:
        contract = FrontendContract.from_file(
            spec.frontend_contract_path,
            expected_sha256=spec.frontend_contract_sha256,
        )
        backbone_config_path = spec.model_dir / "config.json"
        if contract.sha256 == V5_1_CONTRACT_SHA256 and backbone_config_path.is_file():
            backbone_config = json.loads(
                backbone_config_path.read_text(encoding="utf-8")
            )
            checkpoint = (
                backbone_config.get("model_type"),
                backbone_config.get("vocab_size"),
                backbone_config.get("hidden_size"),
                backbone_config.get("num_hidden_layers"),
                backbone_config.get("intermediate_size"),
            )
            prompt_profile = CHECKPOINT_PROMPT_PROFILES.get(
                checkpoint, "9b_reproduction"
            )
        else:
            prompt_profile = "9b_reproduction"
        chinese_prompts = load_optional_string_mapping(
            spec.model_dir / CHINESE_PROMPTS_FILENAME
        )
        raw_delegation = load_optional_string_mapping(
            spec.model_dir / DELEGATION_PROMPTS_V5_1_FILENAME
        )
        delegation_overrides: dict[PromptLanguage, str] = {}
        if "en" in raw_delegation:
            delegation_overrides["en"] = raw_delegation["en"]
        else:
            pass
        if "zh" in raw_delegation:
            delegation_overrides["zh"] = raw_delegation["zh"]
        else:
            pass
        return cls(
            tokenizer=tokenizer,
            contract=contract,
            prompt_profile=prompt_profile,
            chinese_system_prompts=chinese_prompts,
            delegation_prompts_v5_1=delegation_overrides,
        )

    def encode_text(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False).input_ids)

    def system_text(
        self,
        mode: SessionMode,
        *,
        language: PromptLanguage = "en",
        instructions: str = "",
    ) -> str:
        if language not in SUPPORTED_PROMPT_LANGUAGES:
            raise ValueError(
                f"prompt_language must be one of {SUPPORTED_PROMPT_LANGUAGES}"
            )
        else:
            pass

        if mode == "qa":
            base_text = self.contract.qa_system_prompt
        elif instructions:
            return f"{self.contract.system_prompt}\n\n{instructions}"
        elif (
            self.prompt_profile == "9b_reproduction"
            and self.contract.protocol == "duplex_v5_1"
        ):
            base_text = self.delegation_prompts_v5_1[language]
        else:
            base_text = self.contract.system_prompt

        if self.prompt_profile == "training" and language == "zh":
            base_text = self.chinese_system_prompts.get(base_text, base_text)
        else:
            pass
        if instructions:
            return f"{base_text}\n\n{instructions}" if base_text else instructions
        else:
            return base_text

    def tool_block(
        self, mode: SessionMode, instructions: str
    ) -> list[JsonObject] | None:
        if mode == "qa":
            return None
        elif self.prompt_profile == "training" and not instructions:
            return self.frontend_tools
        else:
            return self.tools_without_memory

    def system_token_ids(
        self, mode: SessionMode, language: PromptLanguage, raw_instructions: object
    ) -> list[int]:
        if raw_instructions is None:
            instructions = ""
        elif (
            isinstance(raw_instructions, str)
            and len(raw_instructions) <= MAX_SESSION_INSTRUCTIONS_CHARS
        ):
            instructions = raw_instructions.strip()
        else:
            raise ValueError(
                f"instructions must be text of at most {MAX_SESSION_INSTRUCTIONS_CHARS} characters"
            )

        text = self.system_text(mode, language=language, instructions=instructions)
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": text}],
            tools=self.tool_block(mode, instructions),
            tokenize=False,
            enable_thinking=False,
        )
        return self.encode_text(rendered)

    def message_token_ids(self, role: str, text: str) -> list[int]:
        return self.encode_text(f"<|im_start|>{role}\n{text}<|im_end|>")
