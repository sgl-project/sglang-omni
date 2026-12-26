# SPDX-License-Identifier: Apache-2.0
"""Client tools in a Sophon-Realtime v2 reply.

The thinker decides on calls: it thinks with the session's tools, a call goes to the client and its result comes back into the thought, for at most TOOL_ROUNDS rounds. The speaker never says a tool call, and until the thought is complete it holds a clause that claims a result or says it cannot look one up.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

TOOL_ROUNDS = 4
# Seconds a call may take before the thinker goes on without its result
TOOL_WAIT_S = 90.0
# Tools whose result is already the answer: the speaker says it, the thinker does not think again
DIRECT_TOOLS = frozenset({"delegate"})
MAX_CALLS_PER_ROUND = 2
MAX_RESULT_CHARACTERS = 1500
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
FUNCTION_OPEN_PREFIX = "<function="
FUNCTION_CLOSE = "</function>"
PARAMETER_OPEN_PREFIX = "<parameter="
PARAMETER_CLOSE = "</parameter>"
WHITESPACE_PATTERN = re.compile(r"\s")
# Where instructions split into pieces: after a sentence or clause end
INSTRUCTION_PIECE = re.compile(r"(?<=[。！？；;])|(?<=[.!?])(?=\s)")
# A clause that claims a result, or says the assistant cannot look it up: held until the thought (and its calls) are complete
RESULT_CLAIM = re.compile(
    r"(已经?|都)(帮你|帮您|为您|给你|给您|为你)?(关|开|打开|关闭|关掉|调|设置|设好|切换|播放|发送|发出|完成|办好|搞定|订好|预约)"
    r"|(关|开|调|设置|办|弄|搞)好了|搞定了|\b(done|turned (on|off)|switched (on|off)|all set)\b"
    r"|没有实时|无法(获取|查|联网|访问)|查不到|没法查|不能查|没有联网|不知道(现在|今天|明天)"
    r"|(don.t|do not|cannot|can.t) (have|access|check|get|look)|no (real.time|live) (data|information|access)"
    r"|real-time (data|information|access)",
    re.I,
)
TOOL_MARKUP = re.compile(r"<(?:\s*/\s*|\s*)(tool_call|function\b|function=|parameter)")
# The second half of a call split over two clauses: "(approve=True)"
TOOL_ARGUMENTS = re.compile(r"^\s*\(\s*\w+\s*=")
TOOL_CALLED = re.compile(r"\[\s*called\b")
# A tool name that cannot be an ordinary word
TOOL_NAME_LIKE = re.compile(r"[_.]|[a-z][A-Z]")


GUIDES = {
    "zh": (
        "\n\n【本次运行方式】开场的那句过渡语（“好嘞”“我查一下”之类）由语音模块替你说，你不用写、也不用考虑要不要先说。"
        "你只需判断：用户要的事需要后端或设备（查实时信息、控制设备、调用功能）就立刻调用工具，参数用用户原话；闲聊、常识直接回答。不要反复斟酌规则。"
    ),
    "en": (
        '\n\n[How this runs] The short spoken lead-in ("Sure", "Let me check") is said for you by the voice module; do not write it or weigh whether to say it first. '
        "Only decide: if the request needs the backend or a device (live information, device control, a function), call the tool right away with the user's own words; "
        "answer chit-chat and general knowledge yourself. Do not deliberate over the rules."
    ),
}


def tool_name(tool: Mapping[str, object]) -> str:
    function = tool.get("function")
    if isinstance(function, Mapping):
        return str(function.get("name") or "")
    else:
        return str(tool.get("name") or "")


def chat_tools(tools: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Realtime session tools ({type, name, description, parameters}) in the chat template's form."""
    out: list[dict[str, object]] = []
    for tool in tools:
        if isinstance(tool.get("function"), Mapping):
            out.append({"type": "function", "function": dict(tool["function"])})
        elif tool.get("name"):
            function = {name: value for name, value in tool.items() if name != "type"}
            out.append({"type": "function", "function": function})
        else:
            pass
    return out


def fit_arguments(
    arguments: dict[str, object], tools: Sequence[Mapping[str, object]], name: str
) -> dict[str, object]:
    """Arguments follow the declared JSON schema types: <parameter=zip>19122</parameter> parses as a number, but a string parameter gets "19122"."""
    function = next(
        (
            tool.get("function") or {}
            for tool in chat_tools(tools)
            if tool_name(tool) == name
        ),
        {},
    )
    parameters = function.get("parameters") if isinstance(function, Mapping) else None
    properties = (
        parameters.get("properties") if isinstance(parameters, Mapping) else None
    )
    if not isinstance(properties, Mapping):
        return arguments
    else:
        return {
            key: fit_value(value, properties.get(key))
            for key, value in arguments.items()
        }


def fit_value(value: object, schema: object) -> object:
    kind = schema.get("type") if isinstance(schema, Mapping) else None
    if (
        kind == "string"
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    ):
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        else:
            return str(value)
    elif (
        kind == "boolean"
        and isinstance(value, str)
        and value.strip().lower() in ("true", "false")
    ):
        return value.strip().lower() == "true"
    elif kind == "array" and isinstance(value, list):
        items = schema.get("items") if isinstance(schema, Mapping) else None
        return [fit_value(item, items) for item in value]
    else:
        return value


def find_open_tag(text: str, prefix: str, start: int = 0) -> tuple[str, int] | None:
    """Find the first <prefix NAME> tag with non-empty, whitespace-free NAME in linear time."""
    cursor = start
    text_length = len(text)
    prefix_length = len(prefix)
    next_gt = -1
    next_whitespace = -1
    while cursor < text_length:
        open_index = text.find(prefix, cursor)
        if open_index == -1:
            return None
        else:
            pass
        name_start = open_index + prefix_length
        if next_gt < name_start:
            next_gt = text.find(">", name_start)
            if next_gt == -1:
                return None
            else:
                pass
        else:
            pass
        if next_gt == name_start:
            cursor = name_start + 1
            continue
        else:
            pass
        if next_whitespace < name_start:
            whitespace_match = WHITESPACE_PATTERN.search(text, name_start, next_gt)
            next_whitespace = (
                whitespace_match.start() if whitespace_match is not None else next_gt
            )
        else:
            pass
        if next_whitespace < next_gt:
            cursor = next_whitespace + 1
        else:
            return text[name_start:next_gt], next_gt + 1
    return None


def extract_tool_call_blocks(text: str) -> list[str]:
    """Extract non-overlapping <tool_call>...</tool_call> payloads in linear time."""
    blocks: list[str] = []
    cursor = 0
    open_length = len(TOOL_CALL_OPEN)
    close_length = len(TOOL_CALL_CLOSE)
    while True:
        open_index = text.find(TOOL_CALL_OPEN, cursor)
        if open_index == -1:
            break
        else:
            pass
        body_start = open_index + open_length
        close_index = text.find(TOOL_CALL_CLOSE, body_start)
        if close_index == -1:
            break
        else:
            pass
        blocks.append(text[body_start:close_index])
        cursor = close_index + close_length
    return blocks


def parse_function_block(block: str) -> tuple[str, str] | None:
    """Return (function_name, inner_body) for the first <function=...>...</function> in linear time."""
    opened = find_open_tag(block, FUNCTION_OPEN_PREFIX)
    if opened is None:
        return None
    else:
        pass
    name, body_start = opened
    close_index = block.find(FUNCTION_CLOSE, body_start)
    if close_index == -1:
        return None
    else:
        return name, block[body_start:close_index]


def extract_parameters(text: str) -> list[tuple[str, str]]:
    """Extract non-overlapping <parameter=...>...</parameter> pairs in linear time."""
    parameters: list[tuple[str, str]] = []
    cursor = 0
    close_length = len(PARAMETER_CLOSE)
    while True:
        opened = find_open_tag(text, PARAMETER_OPEN_PREFIX, cursor)
        if opened is None:
            break
        else:
            pass
        key, value_start = opened
        close_index = text.find(PARAMETER_CLOSE, value_start)
        if close_index == -1:
            break
        else:
            pass
        parameters.append((key, text[value_start:close_index]))
        cursor = close_index + close_length
    return parameters


def parse_calls(text: str) -> list[dict[str, object]]:
    """The tool calls in the thinker's text, in its XML form or as JSON inside <tool_call>."""
    calls: list[dict[str, object]] = []
    for block in extract_tool_call_blocks(text):
        parsed_function = parse_function_block(block)
        if parsed_function is not None:
            function_name, function_body = parsed_function
            arguments: dict[str, object] = {}
            for key, raw in extract_parameters(function_body):
                raw = raw.strip()
                try:
                    arguments[key] = json.loads(raw)
                except ValueError:
                    arguments[key] = raw
            calls.append({"name": function_name.strip(), "arguments": arguments})
            continue
        else:
            pass
        try:
            parsed = json.loads(block.strip())
        except ValueError:
            continue
        if isinstance(parsed, dict) and parsed.get("name"):
            calls.append(
                {
                    "name": str(parsed["name"]),
                    "arguments": parsed.get("arguments") or {},
                }
            )
        else:
            pass
    return calls


def tool_mark(text: str, tools: Sequence[Mapping[str, object]]) -> int | None:
    """Where the speaker started writing a tool call in text, or None: as markup, as plain text ("answer_confirmation(approve=True)") or as the bracket of the thought."""
    if not tools:
        return None
    else:
        pass
    hits = [
        match.start()
        for match in (
            TOOL_MARKUP.search(text),
            TOOL_ARGUMENTS.search(text),
            TOOL_CALLED.search(text),
        )
        if match
    ]
    for tool in chat_tools(tools):
        name = tool_name(tool)
        if not name:
            continue
        else:
            pass
        match = re.search(r"(?<![\w.])" + re.escape(name) + r"\s*\(", text)
        if match is None and TOOL_NAME_LIKE.search(name):
            match = re.search(r"(?<![\w.])" + re.escape(name) + r"(?![\w.])", text)
        else:
            pass
        if match is not None:
            hits.append(match.start())
        else:
            pass
    return min(hits) if hits else None


def call_note(name: str, arguments: Mapping[str, object], result: str) -> str:
    """How a call and its result read in the speaker's view of the thought."""
    return f"[called {name}({json.dumps(arguments, ensure_ascii=False)}) -> {result[:MAX_RESULT_CHARACTERS]}]"


def declared_parameters(tools: Sequence[Mapping[str, object]], name: str) -> set[str]:
    """The parameter names the tool called name declares."""
    for tool in chat_tools(tools):
        if tool_name(tool) == name:
            function = tool.get("function")
            parameters = (
                function.get("parameters") if isinstance(function, Mapping) else None
            )
            properties = (
                parameters.get("properties")
                if isinstance(parameters, Mapping)
                else None
            )
            return set(properties) if isinstance(properties, Mapping) else set()
        else:
            pass
    return set()


def is_command(tools: Sequence[Mapping[str, object]], name: str) -> bool:
    """The tool called name is declared and takes no arguments: a bare command, such as one that stops a task."""
    is_declared = any(tool_name(tool) == name for tool in chat_tools(tools))
    return is_declared and not declared_parameters(tools, name)


def finished_call(text: str, tools: Sequence[Mapping[str, object]]) -> str | None:
    """The thinker's text with its last tool call closed, once that call names a declared tool and has written every parameter the tool declares; None while it has not."""
    head, separator, body = text.rpartition("<tool_call>")
    if not separator or "</tool_call>" in body:
        return None
    else:
        pass
    opened = find_open_tag(body, FUNCTION_OPEN_PREFIX)
    if opened is None:
        return None
    else:
        pass
    declared = declared_parameters(tools, opened[0])
    written = {key for key, _ in extract_parameters(body)}
    if "</function>" in body:
        return text + "\n</tool_call>"
    elif declared and declared <= written:
        return text + "\n</function>\n</tool_call>"
    else:
        return None


def spoken_instructions(
    instructions: str, tools: Sequence[Mapping[str, object]]
) -> str:
    """The session's instructions for the speaker: without the sentences that name a tool or one of its parameters, which the speaker would otherwise read out as a call."""
    names = set()
    for tool in chat_tools(tools):
        name = tool_name(tool)
        if name:
            names.add(name)
            names.update(declared_parameters(tools, name))
        else:
            pass
    if not names:
        return instructions
    else:
        pass
    pattern = re.compile(
        r"(?<![\w.])("
        + "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
        + r")(?![\w])"
    )
    return "".join(
        piece
        for piece in INSTRUCTION_PIECE.split(instructions)
        if not pattern.search(piece)
    )
