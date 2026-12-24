"""Reads the model's replies into actions."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

from gateway.executor.browser import BROWSER_KEYS, CLICK_KEYS
from gateway.executor.options import DESKTOP, MACOS, NOTES
from gateway.executor.prompts import TOOLS
from gateway.executor.screen import MOUSE_HOLD_LINE
from gateway.tool_calls import tool_parameters, validate_tool_call

# After these the screenshot the remaining calls were planned on no longer shows the screen.
ENDS_STEP = (
    "goto",
    "tab",
    "enter",
    "scroll",
    "drag",
    "hold",
    "draw",
    "long_press",
    "open_app",
    "wait",
    "done",
    "ignore",
)
TOOL_CALL = re.compile(r"<function=(\w+)>(.*?)</function>", re.DOTALL)
TOOL_PARAMETER = re.compile(r"<parameter=(\w+)>\n?(.*?)\n?</parameter>", re.DOTALL)
XML_POINT = re.compile(
    r"\s*[\[(]?\s*(-?\d+(?:\.\d+)?)\s*(?:,\s*|\s+)(-?\d+(?:\.\d+)?)\s*[\])]?\s*"
)
KIMI_TOOLS_PREFIX = "<|open|>tools"
KIMI_TOOLS_CLOSE = "<|close|>tools"
KIMI_TOOLS_BLOCK = re.compile(
    r"^<\|open\|>tools\s*<\|sep\|>(.*)<\|close\|>tools(?:\s|<\|sep\|>)*$",
    re.DOTALL,
)
KIMI_CALL_BLOCK = re.compile(
    r"(?:\s|<\|sep\|>)*<\|open\|>call\s+([^<]+?)<\|sep\|>(.*?)<\|close\|>call(?:\s|<\|sep\|>)*",
    re.DOTALL,
)
KIMI_SINGLE_ARGUMENT = re.compile(
    r"^(?:\s|<\|sep\|>)*<\|open\|>argument\s+([^<]+?)<\|sep\|>(.*?)<\|close\|>argument(?:\s|<\|sep\|>)*$",
    re.DOTALL,
)
KIMI_ATTRIBUTE = re.compile(r'([A-Za-z_]\w*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')')
KIMI_MARKERS = ("<|open|>", "<|close|>", "<|sep|>")
EXECUTOR_PARAMETERS = tool_parameters(TOOLS)


@dataclass(kw_only=True)
class ActionText:
    """Skip leading think blocks before a line or XML call can be dispatched."""

    state: Literal["prefix", "thinking", "actions"] = "prefix"
    tail: str = ""

    def feed(self, delta: str) -> str:
        if self.state == "actions":
            return delta
        else:
            text = self.tail + delta
        while True:
            if self.state == "thinking":
                before, closing, text = text.partition("</think>")
                if not closing:
                    # Only a split closing tag can matter in the next delta.
                    self.tail = before[-(len("</think>") - 1) :]
                    return ""
                else:
                    self.state = "prefix"
            else:
                prefix = text.lstrip()
                if prefix.startswith("<think>"):
                    self.state = "thinking"
                    text = prefix.removeprefix("<think>")
                elif "<think>".startswith(prefix):
                    self.tail = prefix
                    return ""
                else:
                    self.state = "actions"
                    self.tail = ""
                    return text


def parse_tool_call(
    content: str, parameters: dict[str, dict[str, str]]
) -> dict[str, str | int]:
    match = TOOL_CALL.search(content.split("</think>")[-1])
    if match is None:
        raise ValueError("No tool call in content")
    else:
        name, body = match.groups()
    arguments = {key: value for key, value in TOOL_PARAMETER.findall(body)}
    if "x" in arguments:
        point_match = XML_POINT.fullmatch(arguments["x"])
        if point_match is not None:
            # Qwen sometimes writes the point as one list in x, with or without y.
            arguments["x"], arguments["y"] = point_match.groups()
        else:
            pass
    else:
        pass
    return validate_tool_call(name, arguments, parameters)


LINE_COMMANDS = (
    "goto",
    "click",
    "double",
    "drag",
    "draw",
    "open",
    "type",
    "append",
    "type_json",
    "append_json",
    "enter",
    "select",
    "scroll",
    "tab",
    "key",
    "hold",
    "wait",
    "done",
    "ignore",
    "progress",
    "question",
)
# The model sometimes copies the word NAME out of the action forms, alone or in front of the real label.
COPIED_NAME = re.compile(
    r"^((?:click|double|drag|hold)(?:[\s,]+-?\d+)+)\s+NAME(?=\s|$)"
)
# The model sometimes copies the placeholder DY in front of the scroll offset ("scroll DY -1000" or "scroll dy=500").
SCROLL_DY_PREFIX = re.compile(r"^dy(?:\s*=\s*|\s+)(?=[+-]?\d)", re.IGNORECASE)
# "1,000" may be one number with a thousands comma, so a drag never reads it as two.
DRAG_NUMBER = r"(?!-?\d,\d{3}(?!\d))(-?\d+)"
DRAG_POINT = rf"{DRAG_NUMBER}(?:\s*,\s*|\s+){DRAG_NUMBER}"
DRAG_CONTROL_LINE = re.compile(
    rf"^#(\d+)\s+(?:to\s+)?{DRAG_POINT}(?:\s+.*)?$", re.IGNORECASE
)
DRAG_COORDINATES_LINE = re.compile(
    rf"^{DRAG_POINT}(?:\s*,\s*|\s+)(?:to\s+)?{DRAG_POINT}(?:\s+(.*))?$",
    re.IGNORECASE,
)
DRAW_LINE = re.compile(r"^(\d+)[\s,]+(\d+)\s+(\S.*)$")
SCROLL_AT_LINE = re.compile(rf"^{DRAG_POINT}(?:\s*,\s*|\s+)([+-]?\d+)(?:\s+.*)?$")
HOLD_KEY = rf"(?:[A-Z]\w+|(?i:{'|'.join(BROWSER_KEYS)})|\S)"
HOLD_LINE = re.compile(rf"^({HOLD_KEY}(?:\+{HOLD_KEY})*)\s+(\d+)(?:\s*ms)?[.。]?$")
CLICK_KEY = "|".join(CLICK_KEYS)
HELD_CLICK_LINE = re.compile(
    rf"^click\s+((?:{CLICK_KEY})(?:\+(?:{CLICK_KEY}))*)\s+(?=#?-?\d)", re.IGNORECASE
)


def is_command(line: str, in_text: bool = False) -> bool:
    # A prose line ("I'll play a few moves") is skipped instead of failing the step.
    cleaned = line.strip().strip("`").strip()
    kind, _, rest = cleaned.partition(" ")
    if not rest and kind.endswith((".", "。")):
        kind = kind[:-1]
    else:
        pass
    if kind == "note":
        # "note that ..." is ordinary prose, so inside a typed text or a question it stays text.
        return NOTES and not in_text
    elif kind == "drag":
        arguments = rest.strip()
        return bool(
            DRAG_CONTROL_LINE.match(arguments) or DRAG_COORDINATES_LINE.match(arguments)
        )
    elif kind == "draw":
        return not DESKTOP and bool(DRAW_LINE.match(rest.strip()))
    elif kind == "hold":
        arguments = rest.strip()
        if not DESKTOP and MOUSE_HOLD_LINE.match(arguments):
            return True
        return (MACOS or not DESKTOP) and bool(HOLD_LINE.match(arguments))
    else:
        return kind in LINE_COMMANDS


# Two coordinates with spaces or one comma between them, then the name. Models write "300, 324" and "309,180".
POINT_LINE = re.compile(r"(\d+)(\s*,\s*|\s+)(\d+)(?:\s+(.*))?$", re.DOTALL)
# "1,000" and "1,280" may be one number with a thousands comma.
THOUSANDS = re.compile(r"\d,\d{3}")


def split_point(rest: str) -> tuple[str, str, str]:
    """The x, y and name of a click or a select. A line that can be read two ways is refused, so the model rewrites it."""
    found = POINT_LINE.match(rest)
    if not found or THOUSANDS.fullmatch(found[1] + found[2] + found[3]):
        raise ValueError(f"no two coordinates: {rest!r}")
    else:
        return found[1], found[3], (found[4] or "").strip()


def parse_action(line: str) -> dict:
    cleaned = line.strip().strip("`").strip()
    kind, _, payload = cleaned.partition(" ")
    if kind in ("type_json", "append_json"):
        # Note (Jinyan): splitlines also splits valid JSON string characters U+2028 and U+2029.
        text = json.loads(payload)
        if not isinstance(text, str):
            raise ValueError("encoded text must be a JSON string")
        else:
            return {"action": kind.removesuffix("_json"), "text": text}
    else:
        pass
    lines = cleaned.splitlines()
    line = next(part for part in lines if part.strip()).strip()
    if held := HELD_CLICK_LINE.match(line):
        return {
            **parse_action("click " + line[held.end() :]),
            "modifiers": held.group(1),
        }
    line = COPIED_NAME.sub(r"\1", line)
    kind, _, rest = line.partition(" ")
    rest = rest.strip()
    if not rest and kind.endswith((".", "。")):
        kind = kind[:-1]
    else:
        pass
    if kind in ("click", "double") and rest.startswith("#"):
        return {
            "action": {"click": "click", "double": "double_click"}[kind],
            "id": int(re.match(r"#(\d+)", rest).group(1)),
        }
    elif kind in ("click", "double"):
        x, y, name = split_point(rest)
        return {
            "action": {"click": "click", "double": "double_click"}[kind],
            "x": int(x),
            "y": int(y),
            "element": name,
        }
    elif kind == "drag" and (control_match := DRAG_CONTROL_LINE.match(rest)):
        return {
            "action": "drag",
            "id": int(control_match.group(1)),
            "to_x": int(control_match.group(2)),
            "to_y": int(control_match.group(3)),
        }
    elif kind == "drag" and (coordinates_match := DRAG_COORDINATES_LINE.match(rest)):
        return {
            "action": "drag",
            "x": int(coordinates_match.group(1)),
            "y": int(coordinates_match.group(2)),
            "to_x": int(coordinates_match.group(3)),
            "to_y": int(coordinates_match.group(4)),
            "element": (coordinates_match.group(5) or "").strip(),
        }
    elif kind == "draw" and (drawing := DRAW_LINE.match(rest)):
        return {
            "action": "draw",
            "x": int(drawing[1]),
            "y": int(drawing[2]),
            "element": drawing[3],
        }
    elif kind == "hold" and (held := MOUSE_HOLD_LINE.match(rest)):
        return {
            "action": "long_press",
            "x": int(held[1]),
            "y": int(held[2]),
            "ms": int(held[3]),
            "element": (held[4] or "").strip(),
        }
    elif kind == "open":
        return {"action": "open_app", "name": rest}
    elif kind == "select":
        x, y, option = split_point(rest)
        if not option:
            raise ValueError(f"no option: {line!r}")
        else:
            return {"action": "select", "x": int(x), "y": int(y), "option": option}
    elif kind == "scroll" and DESKTOP and (scroll_match := SCROLL_AT_LINE.match(rest)):
        # Note (Jiaxin Deng): a name after it is dropped. A scroll presses nothing, so "Buy" must not ask to confirm it.
        x, y, dy = map(int, scroll_match.groups())
        return {"action": "scroll", "x": x, "y": y, "dy": dy}
    elif kind == "scroll":
        rest = SCROLL_DY_PREFIX.sub("", rest)
        return {"action": "scroll", "dy": int(re.sub(r"(?<=\w)[.。]$", "", rest))}
    elif kind == "tab":
        return {"action": "tab", "index": int(re.sub(r"(?<=\w)[.。]$", "", rest))}
    elif kind == "key":
        # The model ends the line like a sentence ("key ArrowUp."); "." and "Control+." are keys of their own.
        return {"action": "key", "key": re.sub(r"(?<=\w)[.。]$", "", rest)}
    elif kind == "hold" and (hold_match := HOLD_LINE.match(rest)):
        return {
            "action": "hold",
            "key": hold_match.group(1),
            "ms": int(hold_match.group(2)),
        }
    elif kind in ("progress", "question"):
        if kind == "question":
            rest = "\n".join([rest, *lines[1:]]).strip()
        else:
            pass
        if not rest:
            raise ValueError(f"Missing text for {kind}")
        else:
            return {"action": kind, "text": rest}
    elif kind in ("goto", "type", "append", "note", "done"):
        return {
            "action": kind,
            {
                "goto": "url",
                "type": "text",
                "append": "text",
                "note": "text",
                "done": "answer",
            }[kind]: rest,
        }
    elif kind in ("enter", "ignore", "wait"):
        return {"action": kind}
    else:
        raise ValueError(f"unparseable action line: {line!r}")


def parse_kimi_attributes(attribute_text: str) -> dict[str, str] | None:
    """Parse key=value attributes on a Kimi call or argument header."""
    if KIMI_ATTRIBUTE.sub("", attribute_text).strip():
        return None
    else:
        attributes: dict[str, str] = {}
        for name, double_quoted, single_quoted in KIMI_ATTRIBUTE.findall(
            attribute_text
        ):
            if name in attributes:
                return None
            else:
                attributes[name] = double_quoted or single_quoted
        return attributes


def extract_kimi_action_lines(tools_text: str) -> list[str] | None:
    """Extract one single-line action string per call from a closed Kimi tools block."""
    block_match = KIMI_TOOLS_BLOCK.fullmatch(tools_text)
    if block_match is None:
        return None
    else:
        body = block_match.group(1)
        lines: list[str] = []
        position = 0
    while position < len(body):
        call_match = KIMI_CALL_BLOCK.match(body, position)
        if call_match is None:
            return None
        else:
            call_attributes = parse_kimi_attributes(call_match.group(1))
            argument_match = KIMI_SINGLE_ARGUMENT.fullmatch(call_match.group(2))
        if (
            call_attributes is None
            or call_attributes.get("tool") != "computer"
            or argument_match is None
        ):
            return None
        else:
            argument_attributes = parse_kimi_attributes(argument_match.group(1))
            action_value = argument_match.group(2)
        if (
            argument_attributes is None
            or argument_attributes.get("key") != "action"
            or argument_attributes.get("type", "string") != "string"
            or any(marker in action_value for marker in KIMI_MARKERS)
        ):
            return None
        else:
            # Strip only ASCII CR/LF and spaces so JSON U+2028/U+2029 stay intact.
            line = action_value.strip(" \t\r\n")
        if not line or "\n" in line or "\r" in line:
            return None
        else:
            kind = line.strip("`").strip().partition(" ")[0]
        if kind not in ("type_json", "append_json") and line.splitlines() != [line]:
            return None
        else:
            lines.append(line)
            position = call_match.end()
    if not lines:
        return None
    else:
        return lines


# Clicks on a control whose label reads like one of these pause for user confirmation.
RISKY = re.compile(
    r"send|submit|delete|remove|pay|purchase|buy|checkout|confirm order|\bplace (?:your |the )?order|uninstall|(?<!in)format|shut ?down|发送|提交|删除|支付|付款|购买|下单|转账|卸载|关机|close window|退出应用"
    # Note (Jiaxin Deng): these only as the whole label, or links such as "Blog posts" and "发布时间" would ask too.
    r"|^\W*(?:the )?(?:post|publish|tweet)(?: all| now| comment| reply| changes)?(?: button)?\W*$|^\W*(?:立即|确认)?\s*发\s*(?:布|帖|表)\s*(?:文章|评论|动态)?\s*(?:按钮)?\W*$",
    re.IGNORECASE,
)


def split_shortcut(combo: str) -> tuple[list[str], str]:
    """Split a shortcut into lowercase modifiers and its final key, keeping a trailing literal +."""
    stripped = combo.strip()
    if stripped == "+":
        return [], "+"
    elif stripped.endswith("+") and stripped[:-1].rstrip().endswith("+"):
        prefix = stripped[:-1].rstrip()[:-1]
        return [part.strip().lower() for part in prefix.split("+")], "+"
    else:
        *modifiers, key = [part.strip().lower() for part in combo.split("+")]
        return modifiers, "+" if key == "plus" else key


def is_line_delete_key(combo: str) -> bool:
    """Whether combo is plain Command+Backspace, which deletes a line inside a macOS text field."""
    modifiers, key = split_shortcut(combo)
    return (
        bool(modifiers)
        and key == "backspace"
        and set(modifiers) <= {"cmd", "command", "meta"}
    )


def is_risky_key(combo: str) -> bool:
    """Whether a key shortcut deletes, closes, force-quits or submits with a modifier."""
    modifiers, key = split_shortcut(combo)
    tokens = [*modifiers, key]
    token_set = set(tokens)
    modifier_set = set(modifiers)
    has_command = bool(modifier_set & {"cmd", "command", "meta"})
    has_platform_command = has_command or (
        sys.platform == "darwin" and "controlormeta" in modifier_set
    )
    has_close_modifier = has_command or "controlormeta" in modifier_set
    has_option = bool(modifier_set & {"option", "alt"})
    if any("delete" in token for token in tokens):
        return True
    elif modifiers and bool(token_set & {"enter", "return", "numpadenter"}):
        return True
    elif "alt" in modifier_set and "f4" in token_set:
        return True
    elif has_close_modifier and bool(token_set & {"w", "q"}):
        return True
    elif has_platform_command and "backspace" in token_set:
        return True
    elif has_platform_command and has_option and bool(token_set & {"esc", "escape"}):
        return True
    else:
        return False


# A host label or a path segment of a page where a button buys something, whatever the button says.
CHECKOUT = re.compile(
    r"(?:(?:secure|guest|express)-?)?check-?outs?(?:-?now|-(?:step|external).*)?|payments?|pay(?:-?now)?|place-?order",
    re.IGNORECASE,
)
CHECKOUT_HOST = re.compile(r"(?:buy|donate|book)\.stripe\.com|cashier\..+")
# Note (Jiaxin Deng): pages about a checkout, not of one: docs.stripe.com/payments, github.com/actions/checkout.
REFERENCE = re.compile(
    r"docs?|documentation|developers?|help|questions|wiki|github|gitlab|gitee|npmjs",
    re.IGNORECASE,
)
# The whole label of a button that leaves a page.
LEAVES = re.compile(
    r"^\W*(?:(?:go )?back(?: to .*)?|cancel|close|返回.*|取消|关闭)\W*$",
    re.IGNORECASE,
)
# Keys that press the focused control, so Enter or Space on a focused Send button sends like a click.
ACTIVATE_KEY = re.compile(r"enter|return|numpadenter|space| ", re.IGNORECASE)


def is_checkout(url: str) -> bool:
    """Whether a page is a checkout or payment page, by its address alone."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        return False
    # A shop that is one script keeps its route after the #; a plain #payments is a place in the page.
    route = parts.fragment if parts.fragment.startswith(("/", "!/")) else ""
    host = parts.hostname or ""
    # Only as a host: a charity takes payments at /support/payment.
    if host.startswith("support."):
        return False
    elif CHECKOUT_HOST.fullmatch(host):
        return True
    segments = f"{parts.path}/{route.partition('?')[0]}".replace("_", "-").split("/")
    # A segment without its ;jsessionid=… and its .html.
    paths = (re.sub(r"(?:\.\w+)?(?:;.*)?$", "", segment) for segment in segments)
    names = [*host.split("."), *paths]
    return any(map(CHECKOUT.fullmatch, names)) and not any(
        map(REFERENCE.fullmatch, names)
    )


def presses_focused(action: dict) -> bool:
    if action["action"] == "hold":
        return any(
            ACTIVATE_KEY.fullmatch(part.strip() or " ")
            for part in action["key"].split("+")
        )
    return action["action"] == "enter" or bool(
        action["action"] in ("key", "press_key")
        and ACTIVATE_KEY.fullmatch(str(action.get("key", "")).strip() or " ")
    )


def presses_enter(action: dict) -> bool:
    """Whether an action that presses the focused control does so with Enter, which a text field also takes."""
    key = str(action.get("key", "enter")).lower()
    return presses_focused(action) and ("enter" in key or "return" in key)


# Actions that land on a point of the screenshot they were planned on.
AIMED = ("click", "double_click", "drag", "draw", "long_press", "select")


def same_action(a: dict, b: dict) -> bool:
    """Whether two planned actions are the same input: equal text, option, key or distance, at the same point."""
    names = ("x", "y", "element")
    if {k: v for k, v in a.items() if k not in names} != {
        k: v for k, v in b.items() if k not in names
    }:
        return False
    return all(abs(a.get(axis, 0) - b.get(axis, 0)) <= 5 for axis in ("x", "y"))
