# SPDX-License-Identifier: Apache-2.0
"""Deterministic chat tokenizer for AmphionLive prompt and Thinker tests."""

import json
from dataclasses import dataclass

from sglang_omni.models.amphionlive.spec import JsonObject


@dataclass(frozen=True, kw_only=True)
class FakeTokenEncoding:
    input_ids: list[int]


class MinimalChatTokenizer:
    """Deterministic tokenizer double satisfying ChatTemplateTokenizer for CPU tests."""

    def __init__(self, *, bos_token_id: int | None = 0) -> None:
        self.bos_token_id: int | None = bos_token_id
        self.pad_token_id: int = 0
        self.token_to_id: dict[str, int] = {
            "<|im_start|>": 10,
            "<|im_end|>": 11,
            "<tool_call>": 12,
            "</tool_call>": 13,
        }

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tools: list[JsonObject] | None = None,
        tokenize: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        if tokenize or enable_thinking:
            raise ValueError("MinimalChatTokenizer only renders untokenized prompts")
        else:
            pass
        parts: list[str] = []
        for message in conversation:
            role = message["role"]
            content = message["content"]
            if role == "assistant":
                parts.append(
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>"
                )
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        if tools is not None:
            parts.append(json.dumps(tools, separators=(",", ":"), ensure_ascii=False))
        else:
            pass
        return "".join(parts)

    def __call__(
        self, text: str, *, add_special_tokens: bool = False
    ) -> FakeTokenEncoding:
        if add_special_tokens:
            raise ValueError("MinimalChatTokenizer expects add_special_tokens=False")
        else:
            pass
        if text in self.token_to_id:
            token_ids = [self.token_to_id[text]]
        else:
            token_ids = [20 + ord(character) % 108 for character in text]
        return FakeTokenEncoding(input_ids=token_ids)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.token_to_id[token]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            visible = [token_id for token_id in token_ids if token_id >= 20]
        else:
            visible = list(token_ids)
        return " ".join(f"t{token_id}" for token_id in visible)
