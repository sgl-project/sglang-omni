# SPDX-License-Identifier: Apache-2.0
"""Checkpoint prompt profiles and localized defaults."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from sglang_omni.models.amphionlive.spec import ModelArchitectureType

CHINESE_PROMPTS_FILENAME = "system_prompts_zh.json"
DELEGATION_PROMPTS_V5_1_FILENAME = "serving_delegation_prompts_v5_1.json"

PromptLanguage = Literal["en", "zh"]
PromptProfile = Literal["training", "9b_reproduction"]

V5_1_CONTRACT_SHA256 = (
    "2d66759e17302a24a1e2e49dd340a1fed9862adac5d4de259932c68c8ecd57ab"
)
CHECKPOINT_PROMPT_PROFILES: dict[
    tuple[ModelArchitectureType, int, int, int, int], PromptProfile
] = {
    ("qwen3", 151936, 1024, 28, 3072): "training",
    ("qwen3", 151936, 2048, 28, 6144): "training",
    ("qwen3", 151936, 2560, 36, 9728): "training",
    ("qwen3_5_text", 248320, 4096, 32, 12288): "9b_reproduction",
}
SUPPORTED_PROMPT_LANGUAGES: tuple[PromptLanguage, ...] = ("en", "zh")

DEFAULT_V5_1_DELEGATION_PROMPTS: dict[PromptLanguage, str] = {
    "en": (
        "You are a voice agent. You talk with the user; a background coding agent "
        "does the work in their workspace.\n"
        "Use an available frontend tool when it directly and fully satisfies the "
        "user's request. Use delegate for workspace tasks, and for looking things "
        "up (the web, live or recent information, specific facts, or anything the "
        "user asks to search), when the available frontend tools cannot fully "
        "handle them. Follow each tool's description and input schema."
    ),
    "zh": (
        "\u4f60\u662f\u4e00\u4e2a\u8bed\u97f3\u667a\u80fd\u4f53\u3002"
        "\u4f60\u8d1f\u8d23\u548c\u7528\u6237\u5bf9\u8bdd\uff0c"
        "\u540e\u53f0\u7684\u7f16\u7a0b\u667a\u80fd\u4f53\u5728"
        "\u7528\u6237\u7684\u5de5\u4f5c\u533a\u91cc\u5b8c\u6210"
        "\u5b9e\u9645\u5de5\u4f5c\u3002\n"
        "\u5f53\u67d0\u4e2a\u53ef\u7528\u7684\u524d\u7aef\u5de5\u5177"
        "\u80fd\u76f4\u63a5\u3001\u5b8c\u6574\u5730\u6ee1\u8db3\u7528\u6237"
        "\u7684\u8bf7\u6c42\u65f6\uff0c\u4f7f\u7528\u8be5\u5de5\u5177\u3002"
        "\u53ef\u7528\u7684\u524d\u7aef\u5de5\u5177\u65e0\u6cd5\u5b8c\u6574"
        "\u5904\u7406\u7684\u5de5\u4f5c\u533a\u4efb\u52a1\uff0c\u4ee5\u53ca"
        "\u9700\u8981\u67e5\u627e\u7684\u4fe1\u606f\uff08\u7f51\u4e0a\u3001"
        "\u5b9e\u65f6\u6216\u6700\u65b0\u7684\u4fe1\u606f\u3001\u5177\u4f53"
        "\u4e8b\u5b9e\uff0c\u6216\u7528\u6237\u8981\u6c42\u641c\u7d22\u7684"
        "\u5185\u5bb9\uff09\uff0c\u4f7f\u7528 delegate\u3002"
        "\u6309\u7167\u6bcf\u4e2a\u5de5\u5177\u7684\u63cf\u8ff0\u548c"
        "\u8f93\u5165 schema \u8c03\u7528\u3002"
    ),
}
DEFAULT_CHINESE_SYSTEM_PROMPTS: dict[str, str] = {
    (
        "You are a voice assistant. You talk with the user and answer their questions directly.\n"
        "Inputs: the user's voice; [USER TEXT #n] for typed or pasted text and [USER TEXT #n SUMMARY] "
        "for a long paste; [USER IMAGE #n] for images; and [USER TYPING].\n"
        "Use an available tool when it directly and fully satisfies the user's request. "
        "Follow each tool's description and input schema."
    ): (
        "用户通过语音和你交谈，你直接回答他们的问题。\n"
        "输入：用户语音；[USER TEXT #n] 为输入或粘贴的文本，长粘贴为 [USER TEXT #n SUMMARY]；"
        "[USER IMAGE #n] 为图片；[USER TYPING]。\n"
        "当某个可用的工具能直接、完整地满足用户的请求时，使用该工具。按照每个工具的描述和输入 schema 调用。"
    ),
    (
        "You are a helpful voice assistant. You talk with the user by voice "
        "and answer their questions directly."
    ): (
        "\u4f60\u662f\u4e00\u540d\u4e50\u4e8e\u52a9\u4eba\u7684\u8bed\u97f3"
        "\u52a9\u624b\u3002\u4f60\u901a\u8fc7\u8bed\u97f3\u4e0e\u7528\u6237"
        "\u4ea4\u8c08\uff0c\u76f4\u63a5\u56de\u7b54\u7528\u6237\u7684"
        "\u95ee\u9898\u3002"
    ),
    (
        "You are the voice of a coding assistant. You talk with the user; a "
        "background coding agent does the work in their workspace.\n"
        "Inputs: the user's voice; [USER TEXT #n] for typed or pasted text "
        "and [USER TEXT #n SUMMARY] for a long paste; [USER IMAGE #n] for "
        "images; [USER TYPING]; and <tool_response> events from the agent: "
        "progress, or result with done, failed or stopped.\n"
        "Use an available frontend tool when it directly and fully satisfies "
        "the user's request. Use delegate for workspace tasks, and for looking "
        "things up (the web, live or recent information, specific facts, or "
        "anything the user asks to search), when the available frontend tools "
        "cannot fully handle them. Follow each tool's description and input "
        "schema."
    ): (
        "\u4f60\u662f\u4e00\u4e2a\u7f16\u7a0b\u52a9\u624b\u7684\u8bed\u97f3"
        "\u3002\u4f60\u8d1f\u8d23\u548c\u7528\u6237\u5bf9\u8bdd\uff0c"
        "\u540e\u53f0\u7684\u7f16\u7a0b\u667a\u80fd\u4f53\u5728\u7528\u6237"
        "\u7684\u5de5\u4f5c\u533a\u91cc\u5b8c\u6210\u5b9e\u9645\u5de5\u4f5c"
        "\u3002\n"
        "\u8f93\u5165\u5305\u62ec\uff1a\u7528\u6237\u7684\u8bed\u97f3\uff1b"
        "[USER TEXT #n] \u8868\u793a\u7528\u6237\u8f93\u5165\u6216\u7c98\u8d34"
        "\u7684\u6587\u5b57\uff0c[USER TEXT #n SUMMARY] \u8868\u793a\u957f"
        "\u7c98\u8d34\u7684\u6458\u8981\uff1b[USER IMAGE #n] \u8868\u793a"
        "\u56fe\u7247\uff1b[USER TYPING]\uff1b\u4ee5\u53ca\u667a\u80fd\u4f53"
        "\u53d1\u6765\u7684 <tool_response> \u4e8b\u4ef6\uff1a\u8fdb\u5ea6"
        "\uff0c\u6216\u7ed3\u679c\uff08done\u3001failed \u6216 stopped"
        "\uff09\u3002\n"
        "\u5f53\u67d0\u4e2a\u53ef\u7528\u7684\u524d\u7aef\u5de5\u5177\u80fd"
        "\u76f4\u63a5\u3001\u5b8c\u6574\u5730\u6ee1\u8db3\u7528\u6237\u7684"
        "\u8bf7\u6c42\u65f6\uff0c\u4f7f\u7528\u8be5\u5de5\u5177\u3002"
        "\u53ef\u7528\u7684\u524d\u7aef\u5de5\u5177\u65e0\u6cd5\u5b8c\u6574"
        "\u5904\u7406\u7684\u5de5\u4f5c\u533a\u4efb\u52a1\uff0c\u4ee5\u53ca"
        "\u9700\u8981\u67e5\u627e\u7684\u4fe1\u606f\uff08\u7f51\u4e0a\u3001"
        "\u5b9e\u65f6\u6216\u6700\u65b0\u7684\u4fe1\u606f\u3001\u5177\u4f53"
        "\u4e8b\u5b9e\uff0c\u6216\u7528\u6237\u8981\u6c42\u641c\u7d22\u7684"
        "\u5185\u5bb9\uff09\uff0c\u4f7f\u7528 delegate\u3002"
        "\u6309\u7167\u6bcf\u4e2a\u5de5\u5177\u7684\u63cf\u8ff0\u548c"
        "\u8f93\u5165 schema \u8c03\u7528\u3002"
    ),
}


def load_optional_string_mapping(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    else:
        raw_mapping = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw_mapping, dict) or not all(
            isinstance(field_key, str) and isinstance(field_value, str)
            for field_key, field_value in raw_mapping.items()
        ):
            raise ValueError(f"{path}: expected JSON object mapping strings to strings")
        else:
            return dict(raw_mapping)
