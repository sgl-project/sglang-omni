# SPDX-License-Identifier: Apache-2.0
"""Split completed Qwen4 turns before handing visible text to SherryTalker."""

import json
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from uuid import uuid4

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector


def render_turn(
    tokenizer, messages, tools, *, tool_choice="auto", reasoning_effort="low"
):
    """Convert OpenAI argument strings to template objects without mutating history."""
    if tool_choice not in ("auto", "none"):
        raise ValueError(
            "Invalid SherryOmni request: Expected auto or none for tool_choice"
        )
    else:
        pass
    history = deepcopy(messages)
    for message in history:
        for call in message.get("tool_calls") or []:
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"])
            else:
                pass
    return tokenizer.apply_chat_template(
        history,
        tools=tools,
        tool_choice=tool_choice,
        reasoning_effort=reasoning_effort,
        tokenize=False,
        add_generation_prompt=True,
    )


@dataclass
class Decision:
    reasoning: str
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)

    def speech_ids(self, encode: Callable[[str], list[int]]) -> list[int]:
        if self.tool_calls or not self.content:
            return []
        else:
            pass
        return encode(self.content)


def finish_turn(raw: str, tools: list[dict], *, thinking: bool = True) -> Decision:
    """Decode with special tokens retained. The template supplies the opening think tag."""
    raw = raw.split("<|im_end|>", 1)[0].split("<|endoftext|>", 1)[0]
    reasoning = ""
    if thinking or raw.lstrip().startswith("<think>"):
        reasoning, delimiter, raw = raw.partition("</think>")
        reasoning = reasoning.strip().removeprefix("<think>").strip()
        if not delimiter:
            return Decision(reasoning)
        else:
            pass
    else:
        pass

    text = raw.strip()
    last = text.rfind("<")
    if last >= 0 and "<tool_call>".startswith(text[last:]):
        return Decision(reasoning)
    else:
        pass
    if not re.search(r"</?(?:think|tool|function|parameter)|<\|", text):
        return Decision(reasoning, text)
    else:
        pass

    # The upstream detector deliberately recovers unfinished XML. A scheduled
    # tool turn must instead contain exactly one complete call, even at length limit.
    prefix, opening, body = text.partition("<tool_call>")
    if not opening or re.search(r"</?(?:think|tool|function|parameter)|<\|", prefix):
        return Decision(reasoning)
    else:
        pass
    if not re.fullmatch(
        r"\s*<function=[^<>]+>\s*(?:<parameter=[^<>]+>(?:(?!</?parameter|</?function|</?tool_call).)*</parameter>\s*)*"
        r"</function>\s*</tool_call>",
        body,
        re.DOTALL,
    ):
        return Decision(reasoning)
    else:
        pass
    if body.count("<parameter=") != body.count("</parameter>") or any(
        marker in body for marker in ("<tool_call>", "<think>", "</think>", "<|")
    ):
        return Decision(reasoning)
    else:
        pass
    available = [Tool.model_validate(tool) for tool in tools]
    parsed = Qwen3CoderDetector().detect_and_parse(text, available)
    if len(parsed.calls) != 1:
        return Decision(reasoning)
    else:
        pass
    call = parsed.calls[0]
    if not any(tool.function.name == call.name for tool in available):
        return Decision(reasoning)
    else:
        pass
    return Decision(
        reasoning,
        prefix.strip(),
        [
            {
                "id": f"call_{uuid4().hex}",
                "type": "function",
                "function": {"name": call.name, "arguments": call.parameters},
            }
        ],
    )
