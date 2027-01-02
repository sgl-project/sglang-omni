"""Reads the model's replies into actions."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

from gateway.executor.browser import BROWSER_KEYS, CLICK_KEYS, shortcut_key_names
from gateway.executor.options import ANNOTATE, CLIENT, DESKTOP, NOTES, SELECT_TEXT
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
    "annotate",
    "long_press",
    "open_app",
    "wait",
    "done",
    "ignore",
    "cannot",
)
TOOL_CALL = re.compile(r"<function=(\w+)>(.*?)</function>", re.DOTALL)
TOOL_PARAMETER = re.compile(r"<parameter=(\w+)>\n?(.*?)\n?</parameter>", re.DOTALL)
XML_POINT = re.compile(
    r"\s*[\[(]?\s*(-?\d+(?:\.\d+)?)\s*(?:,\s*|\s+)(-?\d+(?:\.\d+)?)\s*[\])]?\s*"
)
EXECUTOR_PARAMETERS = tool_parameters(TOOLS)
THINK_OPENINGS = ("<think>", "<|open|>think<|sep|>")
THINK_CLOSINGS = ("</think>", "<|close|>think<|sep|>")
MAX_THINK_CLOSE_LEN = max(len(tag) for tag in THINK_CLOSINGS)
KIMI_TOOLS_OPEN = "<|open|>tools<|sep|>"
KIMI_TOOLS_CLOSE = "<|close|>tools"
KIMI_TOOL_CALL = re.compile(
    r"<\|open\|>call(?:\s+[^<]*)?<\|sep\|>(.*?)<\|close\|>call",
    re.DOTALL,
)
KIMI_TOOL_ARGUMENT = re.compile(
    r'<\|open\|>argument\s+[^<]*?\bkey="([^"]+)"[^<]*<\|sep\|>(.*?)<\|close\|>argument',
    re.DOTALL,
)


def first_tag(text: str, tags: tuple[str, ...]) -> tuple[int, str]:
    found = [(text.find(tag), tag) for tag in tags if tag in text]
    return min(found) if found else (-1, "")


def after_thinking(text: str, *, stop_at: str = "") -> str:
    while True:
        index, closing = first_tag(text, THINK_CLOSINGS)
        if index < 0 or (stop_at and 0 <= text.find(stop_at) < index):
            return text
        else:
            text = text[index + len(closing) :]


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
                index, closing = first_tag(text, THINK_CLOSINGS)
                if index < 0:
                    # Only a split closing tag can matter in the next delta.
                    self.tail = text[-(MAX_THINK_CLOSE_LEN - 1) :]
                    return ""
                else:
                    text = text[index + len(closing) :]
                    self.state = "prefix"
            else:
                prefix = text.lstrip()
                matched_open = next(
                    (tag for tag in THINK_OPENINGS if prefix.startswith(tag)),
                    "",
                )
                if matched_open:
                    self.state = "thinking"
                    text = prefix.removeprefix(matched_open)
                elif any(tag.startswith(prefix) for tag in THINK_OPENINGS):
                    self.tail = prefix
                    return ""
                else:
                    self.state = "actions"
                    self.tail = ""
                    return text


def parse_tool_call(
    content: str, parameters: dict[str, dict[str, str]]
) -> dict[str, str | int]:
    match = TOOL_CALL.search(after_thinking(content, stop_at="<function="))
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
    "annotate",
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
    "cannot",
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
ANNOTATE_SHAPES = ("highlight", "circle", "ring", "arrow")
DESKTOP_ANNOTATE_SHAPES = ("highlight", "circle", "arrow")
ANNOTATE_REGION_COORDS = re.compile(
    rf"^{DRAG_POINT}(?:\s*,\s*|\s+)(?:to\s+)?{DRAG_POINT}$", re.IGNORECASE
)
ANNOTATE_POINT_COORDS = re.compile(rf"^{DRAG_POINT}$")
SCROLL_AT_LINE = re.compile(rf"^{DRAG_POINT}(?:\s*,\s*|\s+)([+-]?\d+)(?:\s+.*)?$")
HOLD_KEY = rf"(?:[A-Z]\w+|(?i:{'|'.join(BROWSER_KEYS)})|\S)"
HOLD_LINE = re.compile(rf"^({HOLD_KEY}(?:\+{HOLD_KEY})*)\s+(\d+)(?:\s*ms)?[.。]?$")
CLICK_KEY = "|".join(CLICK_KEYS)
HELD_CLICK_LINE = re.compile(
    rf"^click\s+((?:{CLICK_KEY})(?:\+(?:{CLICK_KEY}))*)\s+(?=#?-?\d)", re.IGNORECASE
)

# Actions the model can mark with "ask" in front, so the user confirms them first.
ASKABLE = (
    "click",
    "double_click",
    "drag",
    "long_press",
    "select",
    "enter",
    "key",
    "hold",
)
# Stricter inside a typed text, where "ask key customers" is a line of the text.
ASK_IN_TEXT = re.compile(
    r"ask\s+(?:enter[.。]?|key\s+\S+|(?:click|double|drag|hold|select)\s.*\d.*)"
)


# A closing quote and another opening one: Bob" in "Guests. Quotes inside one text do not look like this.
SECOND_TEXT = re.compile(r'"\s*(?:,|and|in|&)\s*"')


# The commands that end in free text, which is kept as it is written.
FREE_TEXT = ("type", "append", "question", "done", "cannot", "progress", "note")


def unwrapped(line: str) -> str:
    """A reply line without the code marks around its command."""
    cleaned = line.strip()
    opened = len(cleaned) - len(cleaned.lstrip("`"))
    cleaned = cleaned[opened:].lstrip()
    closing = len(cleaned) - len(cleaned.rstrip("`"))
    words = cleaned.split(maxsplit=1)
    if (
        len(words) < 2
        or words[0] not in FREE_TEXT
        or (words[0] not in ("type", "append") and not words[1].strip(" `"))
    ):
        # No other command ends in a mark, so there it is a closing fence glued to the line.
        pass
    elif opened:
        # A wrapped line closes with as many marks as opened it. Any other mark is the text.
        closing = min(closing, opened)
    elif closing >= 3:
        # A fence that closes the reply, glued to the text.
        closing = 3
    else:
        closing = 0
    return cleaned[: len(cleaned) - closing].rstrip()


def is_command(line: str, in_text: bool = False) -> bool:
    # A prose line ("I'll play a few moves") is skipped instead of failing the step.
    cleaned = unwrapped(line)
    kind, _, rest = cleaned.partition(" ")
    if not rest and kind.endswith((".", "。")):
        kind = kind[:-1]
    else:
        pass
    if kind == "ask":
        return bool(ASK_IN_TEXT.fullmatch(cleaned)) if in_text else is_command(rest)
    elif kind == "note":
        # "note that ..." is ordinary prose, so inside a typed text or a question it stays text.
        return NOTES and not in_text
    elif kind == "cannot":
        return not in_text
    elif kind == "drag":
        arguments = rest.strip()
        return bool(
            DRAG_CONTROL_LINE.match(arguments) or DRAG_COORDINATES_LINE.match(arguments)
        )
    elif kind == "annotate":
        return (ANNOTATE if DESKTOP else True) and not in_text
    elif kind == "draw":
        return not DESKTOP and bool(DRAW_LINE.match(rest.strip()))
    elif kind == "hold":
        arguments = rest.strip()
        if not DESKTOP and MOUSE_HOLD_LINE.match(arguments):
            return True
        return not CLIENT and bool(HOLD_LINE.match(arguments))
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
    cleaned = unwrapped(line)
    kind, _, payload = cleaned.partition(" ")
    if kind == "ask":
        action = parse_action(payload)
        if action["action"] not in ASKABLE:
            raise ValueError(f"nothing to confirm: {line!r}")
        else:
            return {**action, "ask": True}
    elif kind in ("type_json", "append_json"):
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
        control = re.fullmatch(r"#(\d+)(?:[.。]|\s+.*)?", rest)
        if control is None:
            raise ValueError(f"invalid control number: {rest!r}")
        else:
            return {
                "action": {"click": "click", "double": "double_click"}[kind],
                "id": int(control[1]),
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
    elif kind == "annotate" and not DESKTOP:
        if rest == "clear":
            return {"action": kind, "kind": "clear"}
        shape, _, target = rest.partition(" ")
        text, _, note = target.partition(" | ")
        if shape not in ANNOTATE_SHAPES or not text.strip():
            raise ValueError(
                "Expected annotate highlight/circle/ring/arrow TEXT or annotate clear"
            )
        if len(text) > 512 or len(note) > 80:
            raise ValueError(
                "Use up to 512 characters of page text and 80 characters for the label"
            )
        return {
            "action": kind,
            "kind": shape,
            "text": text.strip(),
            "note": note.strip(),
        }
    elif kind == "annotate" and ANNOTATE:
        if rest == "clear":
            return {"action": kind, "kind": "clear"}
        shape, _, target = rest.partition(" ")
        if shape not in DESKTOP_ANNOTATE_SHAPES or not target.strip():
            raise ValueError(
                "Expected annotate highlight/circle/arrow X1 Y1 X2 Y2 [| LABEL] or annotate clear"
            )
        coords_raw, _, note_raw = target.partition("|")
        coords = coords_raw.strip()
        note = note_raw.strip()
        if len(note) > 120:
            raise ValueError("Use up to 120 characters for the annotation label")
        if region := ANNOTATE_REGION_COORDS.match(coords):
            return {
                "action": kind,
                "kind": shape,
                "x": int(region.group(1)),
                "y": int(region.group(2)),
                "to_x": int(region.group(3)),
                "to_y": int(region.group(4)),
                "note": note,
            }
        elif shape == "arrow" and (point := ANNOTATE_POINT_COORDS.match(coords)):
            return {
                "action": kind,
                "kind": shape,
                "x": int(point.group(1)),
                "y": int(point.group(2)),
                "note": note,
            }
        else:
            raise ValueError(
                "Expected annotate highlight/circle X1 Y1 X2 Y2 [| LABEL], "
                "annotate arrow X1 Y1 [X2 Y2] [| LABEL], or annotate clear"
            )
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
    elif kind == "select" and SELECT_TEXT and rest.startswith('"'):
        quoted = re.fullmatch(r'"(.+)"[.。]?', rest)
        if quoted is None:
            raise ValueError(f"no quoted text: {line!r}")
        elif SECOND_TEXT.search(quoted[1]):
            return {
                "action": "unreadable",
                "message": 'select "TEXT" takes one text. This action did not run. Write one line for each text.',
            }
        else:
            return {"action": "select_text", "text": quoted[1]}
    elif kind == "select":
        x, y, option = split_point(rest)
        if not option:
            raise ValueError(f"no option: {line!r}")
        else:
            return {"action": "select", "x": int(x), "y": int(y), "option": option}
    elif kind == "scroll" and (scroll_match := SCROLL_AT_LINE.match(rest)):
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
        key = re.sub(r"(?<=\w)[.。]$", "", rest)
        if key.lower() in ("enter", "return", "numpadenter"):
            # The tools format reads key(Enter) as enter too, so the step ends and settles after it as after enter.
            return {"action": "enter"}
        else:
            return {"action": "key", "key": key}
    elif kind == "hold" and (hold_match := HOLD_LINE.match(rest)):
        return {
            "action": "hold",
            "key": hold_match.group(1),
            "ms": int(hold_match.group(2)),
        }
    elif kind in ("progress", "question", "note", "cannot"):
        if kind == "question":
            rest = "\n".join([rest, *lines[1:]]).strip()
        else:
            pass
        if not rest:
            raise ValueError(f"Missing text for {kind}")
        else:
            return {"action": kind, "text": rest}
    elif kind in ("goto", "type", "append", "done"):
        return {
            "action": kind,
            {
                "goto": "url",
                "type": "text",
                "append": "text",
                "done": "answer",
            }[kind]: rest,
        }
    elif kind in ("enter", "ignore", "wait"):
        return {"action": kind}
    else:
        raise ValueError(f"unparseable action line: {line!r}")


def extract_kimi_tool_lines(reply: str) -> list[str]:
    """Extract complete line commands wrapped in Kimi's native tool-call markup."""
    visible = ActionText().feed(after_thinking(reply))
    tools_start = visible.find(KIMI_TOOLS_OPEN)
    if tools_start < 0:
        return []
    else:
        tools_section = visible[tools_start + len(KIMI_TOOLS_OPEN) :]
    tools_end = tools_section.find(KIMI_TOOLS_CLOSE)
    if tools_end >= 0:
        tools_section = tools_section[:tools_end]
    else:
        pass
    extracted: list[str] = []
    for call_match in KIMI_TOOL_CALL.finditer(tools_section):
        call_body = call_match.group(1)
        arguments = KIMI_TOOL_ARGUMENT.findall(call_body)
        # Only accept a single action argument with no separate coordinate or other arguments whose scale is unchecked.
        if (
            len(arguments) != 1
            or call_body.count("<|open|>argument") != 1
            or arguments[0][0] != "action"
        ):
            break
        else:
            candidate = arguments[0][1].strip()
        if not candidate or not is_command(candidate):
            break
        else:
            try:
                parse_action(candidate)
            except ValueError:
                break
            else:
                extracted.append(candidate)
    return extracted


# Clicks on a control whose label reads like one of these pause for user confirmation.
RISKY = re.compile(
    r"send|submit|delete|remove|pay|purchase|buy|checkout|confirm order|\bplace (?:your |the )?order|uninstall|(?<!in)format|shut ?down|发送|提交|删除|支付|付款|购买|下单|转账|卸载|关机|close window|退出应用"
    # Note (if212): in Traditional Chinese, where Taiwan and Hong Kong have their own words for some of these: 傳送, 送出, 轉帳, 解除安裝, 結束應用, and 張貼 below.
    r"|發送|傳送|送出|刪除|購買|下單|轉賬|轉帳|卸載|解除安裝|關機|退出應用|結束應用"
    # Note (Jiaxin Deng): these only as the whole label, or links such as "Blog posts" and "发布时间" would ask too.
    r"|^\W*(?:立即|確認)?\s*(?:發\s*(?:布|佈|帖|表)|張貼)\s*(?:文章|評論|留言|動態)?\s*(?:按鈕)?\W*$"
    r"|^\W*(?:the )?(?:post|publish|tweet)(?: all| now| comment| reply| changes)?(?: button)?\W*$|^\W*(?:立即|确认)?\s*发\s*(?:布|帖|表)\s*(?:文章|评论|动态)?\s*(?:按钮)?\W*$",
    re.IGNORECASE,
)


# The label of a button that sends, with what a page adds to it ("Send (⌘Enter)", "发送邮件"). A subject such as
# "Send me the file" is none, and neither is Reply, which only opens a draft.
SENDS = re.compile(
    # Twice, as a page can show one language and announce another ("Send 发送消息").
    # Note (Jiaxin Deng): ?> stops a label that repeats "Send (⌘Enter)" from taking exponential time.
    r"(?>\W*(?:(?:re)?send|submit)(?:\W+(?:(?:re)?send|submit|it|now|all|this|the|a|your|e-?mail|mail|message|reply|review|"
    r"comment|feedback|form|request|button|ctrl|control|command|cmd|enter|return)|\W*⌘\W*enter)*\W*|"
    r"\W*(?:立即|确认|確認)?(?:(?:发送|提交|發送|傳送|送出)(?:邮件|郵件|消息|訊息|信息|回复|回覆|评论|評論|审核|表单|全部|按钮|按鈕)*\W*)+){1,2}",
    re.I,
)
# Note (cosekii): A subject describes a message, not what opening it does. Keep the accessible names of a button separate.
TRANSACTION = re.compile(
    r"\b(?:pay|buy|sell|trade|transfer|purchase|checkout|(?:place|submit|confirm|complete) (?:the |your )?order|submit (?:the |your |a )?payment|order now|"
    r"book now|reserve|confirm (?:booking|reservation)|place (?:a )?bid|donate|top[ -]up|withdraw|renew|"
    r"send (?:money|funds)|(?:delete|erase|remove) (?:.* )?(?:forever|permanently)|permanently (?:delete|erase|remove)|"
    r"(?:delete|erase|wipe) (?:all (?:files|data)|everything)|empty (?:the )?(?:trash|recycle bin)|delete (?:a |the |my |your )?repositor(?:y|ies)|(?:close|delete|remove) (?:my |your |the )?account)\b|"
    r"(?:complete|confirm|make) (?:your |a )?payment|payment now|^(?:payment|order|book)$|"
    r"支付|付款|转账|轉帳|轉賬|下单|下單|(?:提交|确认|確認)(?:订单|訂單)|购买|購買|买入|買入|卖出|賣出|出售|交易|"
    r"充值|续费|續費|预订|預訂|预定|转出|轉出|提现|提現|打赏|捐款|出价|竞拍|(?:永久|彻底|徹底)(?:删除|刪除)|"
    r"(?:删除|清除)(?:全部|所有)(?:文件|数据)|(?:注销|註銷|删除|刪除)(?:账号|账户|帳號|帳戶)|清空(?:废纸篓|垃圾箱|回收站)",
    re.I,
)
# Note (if212): The range holds €, ₩ and most other currency signs. Many pages write the sign after the amount.
PRICE = re.compile(
    r"[$£¥￥￦฿\u20a0-\u20cf]\s*\d|\b(?:USD|EUR|GBP|CNY|RMB|BTC|ETH)\s*\d"
    r"|\d[,.]*\s*(?:[\u20a0-\u20cf]|(?:USD|EUR|GBP|CNY|RMB|BTC|ETH|USDT|dollars?|元|美元|人民币|円|원)\b)"
    # Note (if212): A word can follow at once, as in 9元起 (from 9 yuan), but 元 also begins tuple, element, metadata and New Year's Day. 円 and 원 also mean circle, so they need three digits.
    r"|\d ?美?元(?![组組素件数數类類编編旦])|\d{3}[円원]"
    # Note (if212): In code a name or a command follows $, as in kill -9 $PID.
    r"|\d[ \xa0]\$(?=US\b|/|$)",
    re.I | re.M,
)
PLAN = re.compile(
    r"^(?:subscribe\b|upgrade\b|start (?:a )?(?:free )?trial\b|(?:立即)?(?:订阅|訂閱|升级|升級|免费试用))",
    re.I,
)
DELETE = re.compile(r"^(?:delete|remove|erase)\b|^(?:删除|刪除)", re.I)


def contextual_risk(name: str, context: str) -> bool:
    if PLAN.match(name):
        return bool(
            PRICE.search(context)
            or re.search(
                r"\b(?:checkout|billing|credit card|renews?|auto[ -]?renew\w*)\b|结账|結帳|付款方式|续费|續費|续订|續訂",
                context,
                re.I,
            )
        )
    return bool(
        DELETE.match(name)
        and re.search(
            r"(?:^|\n)\s*(?:trash|recycle bin|bin|废纸篓|回收站|垃圾箱)\s*(?:$|\n)|permanent(?:ly)?|cannot be undone|永久|彻底|无法撤销",
            context,
            re.I,
        )
    )


COSTS = re.compile(
    r"\b(?:checkout|billing|credit card|payment|price|total|renews?|auto[ -]?renew\w*|permanent(?:ly)?|cannot be undone|irreversibl[ey])\b"
    r"|结账|結帳|付款|支付|价格|價格|合计|合計|续费|續費|续订|續訂|永久|彻底|徹底|无法撤销|無法復原"
    r"|\b(?:be|been|is|are) charged\b|\bwe(?:'ll| will)? charge\b|扣款|扣费|扣費|从你的卡|從你的卡"
    r"|\b(?:delete|close|remove|erase) (?:your |my |this |the )?account\b|(?:注销|註銷|删除|刪除)(?:你的|您的|此|该|該)?(?:账号|账户|帳號|帳戶)"
    r"|\b(?:data|files|messages|history|everything)\b[^.\n]{0,40}\b(?:be|been) (?:deleted|removed|erased|lost)\b"
    r"|(?:数据|數據|資料|文件|檔案|内容|內容|记录|記錄)[^。\n]{0,12}(?:被|将|將|会|會)[^。\n]{0,6}(?:删除|刪除|清除|清空|丢失|遺失)",
    re.I,
)
# Note (Jiaxin Deng): Such a button says nothing about what it does, so a mark on it counts beside any word of a loss.
ANSWERS = re.compile(
    r"^\W*(?:yes|ok|okay|confirm|continue|proceed|(?:i )?agree)\b"
    r"|^\W*(?:是的?\W*$|是的?[,，]|确认|確認|确定|確定|继续|繼續|同意)",
    re.I,
)
# The same on a window whose text may not all be readable, where an amount can be drawn.
STEPS = re.compile(r"^\W*(?:next|done|finish|下一步|完成)\b", re.I)
LOSSES = re.compile(
    r"\b(?:delet|remov|eras|wip|transfer|reset)\w*|\bcancel (?:your|the|this)\b|\bare you sure\b"
    r"|重置|取消(?:你的|您的|订阅|訂閱)|删除|刪除|移除|清除|清空|转让|轉讓|确定要|確定要",
    re.I,
)
CHARGES = re.compile(r"^\W*(?:charge\b|扣款)", re.I)
# Names that say a button only opens, moves around, searches or starts a reply. One that names a second act is none, and
# a place counts only as the whole name: "Home" opens a page, "Home delivery order" may not.
OPENS = re.compile(
    r"^\W*(?:(?:menu|details|settings|help|home|菜单|選單|详情|詳情|设置|設定|帮助|說明|首页|首頁)\W*$"
    r"|(?:(?:reply|search|find|open|view|show|preview|edit|compose|next|previous|prev|(?:go )?back(?!\W*up\b)|"
    r"expand|collapse|more|filter|sort)\b"
    r"|回复|回覆|搜索|搜尋|查找|查看|打开|打開|显示|顯示|预览|預覽|编辑|編輯|写信|寫信|写邮件|寫郵件|下一|上一|返回"
    r"|展开|展開|收起|更多|筛选|篩選|排序)"
    r"(?!.*(?:\b(?:and|then|or|without)\b|[&+/,:;，、：；→不并並且后後再为為])))",
    re.I,
)


def one_word(name: str) -> str:
    """The name, but 支付 (Pay) for 支 付: Ant Design draws a space inside a button of two Chinese characters."""
    return re.sub(r"^\s*([\u4e00-\u9fff])\s+([\u4e00-\u9fff])\s*$", r"\1\2", name)


def is_generic(name: str) -> bool:
    name = one_word(name)
    return bool(not name or ANSWERS.match(name) or STEPS.match(name))


def opens_only(name: str, shown: str) -> bool:
    """Whether a press the model marked is an ordinary one: nothing in its name acts, and the screen shows no cost or loss."""
    name = one_word(name)
    # Note (if212): the text shows the other buttons as they are drawn, such as 编 辑删 除 (Edit, Delete). A word joined by mistake only lets the mark count.
    shown = re.sub(r"(?<=[\u4e00-\u9fff]) (?=[\u4e00-\u9fff])", "", shown)
    return bool(LEAVES.search(name)) or not (
        CHARGES.match(name)
        or (ANSWERS.match(name) and LOSSES.search(f"{name}\n{shown}"))
        # A longer name is a title, such as "Remove the old browser client #103".
        or (len(name.split()) <= 4 and (PLAN.match(name) or DELETE.match(name)))
        or TRANSACTION.search(name)
        or PRICE.search(shown)
        or COSTS.search(shown)
    )


# In an editor the same verb only changes how text or cells look ("Format cells", "Reformat code").
FORMATS_STORAGE = re.compile(
    r"(?:re)?format(?:\W*$|\b.*\b(?:(?:disk|drive|volume|partition|card|device)s?|usb|storage|[a-z]:(?!\w)))",
    re.I,
)


def is_harmless_button(labels: Iterable[str], said: str) -> bool:
    """Whether every label of a button says that it only opens, moves around, searches or starts a reply, and neither
    they nor the model's words for it say that it sends, pays or loses something."""
    names = [one_word(" ".join(name.split())) for name in labels]
    names = [name for name in names if re.search(r"\w", name)]
    risks = (ANSWERS, RISKY, LOSSES, PLAN, COSTS, TRANSACTION, PRICE, CHARGES)
    return (
        bool(names)
        and all(map(OPENS.search, names))
        and not any(
            rule.search(name) for name in (*names, one_word(said)) for rule in risks
        )
    )


def risky_control(name: str, *, content: bool = False) -> bool:
    """Ordinary writes rely on the model's full conversation, not a guess at the user's wording."""
    name = one_word(" ".join(name.split()).strip(" .!。！"))
    if re.fullmatch(r"transfer ownership", name, re.I):
        return False
    # Only the noun is harmless: "永久删除交易记录" still deletes for good.
    name = re.sub(r"(?:交易|付款)(?:记录|历史|通知)", "", name)
    if PRICE.search(name) and re.match(
        r"^(?:send|give|pledge|发送|转给|付款)\b", name, re.I
    ):
        return True
    if PLAN.match(name):
        return bool(PRICE.search(name))
    if content:
        return bool(
            TRANSACTION.fullmatch(name)
            or re.match(
                r"(?:pay now|buy now|place order|complete (?:your )?payment|delete forever|立即付款|永久删除|(?:press|click|confirm|continue)\b.*\b(?:pay|buy|transfer|sell|trade|complete (?:your )?payment)\b|(?:请|点击|确认|立即|马上)+.*?(?:支付|付款|永久删除))",
                name,
                re.I,
            )
        )
    # note (Songyi Li): Closing a window or an app needs no question, as with Command+W. The app itself asks about unsaved work.
    if RISKY.fullmatch(name) and not re.fullmatch(
        r"send|submit|delete|remove|publish|发送|傳送|送出|發送|提交|删除|刪除|post comment|发表评论|發表評論|张贴评论|張貼評論"
        r"|close window|退出应用|退出應用|結束應用",
        name,
        re.I,
    ):
        return True
    return bool(
        TRANSACTION.search(name)
        or FORMATS_STORAGE.match(name)
        or re.match(
            r"^(?:uninstall|shut ?down|卸载|关机|解除安裝|關機)",
            name,
            re.I,
        )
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


def shortcut_tokens(shortcut: str) -> list[str]:
    """Split a key or shortcut into lowercase tokens matching browser and desktop dispatch."""
    normalized = "+".join(shortcut_key_names(shortcut))
    tokens: list[str] = []
    current = ""
    for character in normalized:
        if character == "+" and current:
            tokens.append(current)
            current = ""
        else:
            current += character
    tokens.append(current)
    return [
        "+" if token.lower() == "plus" else token.lower() for token in tokens if token
    ]


ENTER_KEYS = frozenset(("enter", "return", "numpadenter", "\n", "\r"))
FORWARD_DELETE_KEYS = frozenset(("delete", "forwarddelete", "numpaddecimal"))
DELETION_KEYS = frozenset(("backspace", *FORWARD_DELETE_KEYS))
COMMAND_MODIFIERS = frozenset(
    ("cmd", "command", "meta", "metaleft", "metaright", "controlormeta")
)
SHIFT_MODIFIERS = frozenset(("shift", "shiftleft", "shiftright"))
OPTION_MODIFIERS = frozenset(("option", "alt", "altleft", "altright"))


def is_deletion_key(combo: str) -> bool:
    return bool(DELETION_KEYS & set(shortcut_tokens(combo)))


def is_risky_key(combo: str) -> bool:
    """Whether a shortcut deletes for good: Shift+Delete on Windows, or past or out of the Trash in the Finder."""
    # Note (Jiaxin Deng): Delete alone goes to the Trash, and an app asks itself before it closes with unsaved work.
    tokens = set(shortcut_tokens(combo))
    has_command = bool(tokens & COMMAND_MODIFIERS)
    has_shift = bool(tokens & SHIFT_MODIFIERS)
    has_option = bool(tokens & OPTION_MODIFIERS)
    has_forward_delete = bool(tokens & FORWARD_DELETE_KEYS)
    return bool(tokens & DELETION_KEYS) and (
        (has_shift and (has_command or has_forward_delete))
        or (has_command and has_option)
    )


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
    r"^\W*(?:(?:go )?back(?: to .*)?|cancel|close|返\s*回.*|取\s*消|关\s*闭)\W*$",
    re.IGNORECASE,
)
# Keys that press the focused control, so Enter or Space on a focused Send button sends like a click.
ACTIVATE_KEY = re.compile(r"enter|return|numpadenter|space| |\n|\r", re.IGNORECASE)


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


def presses_focused(action: dict[str, object]) -> bool:
    if action["action"] == "enter":
        return True
    elif action["action"] in ("key", "press_key", "hold"):
        return any(
            ACTIVATE_KEY.fullmatch(token)
            for token in shortcut_tokens(str(action.get("key", "")))
        )
    else:
        return False


def presses_enter(action: dict[str, object]) -> bool:
    """Whether an action that presses the focused control does so with Enter, which a text field also takes."""
    if action["action"] == "enter":
        return True
    elif action["action"] in ("key", "press_key", "hold"):
        return any(
            token in ENTER_KEYS for token in shortcut_tokens(str(action.get("key", "")))
        )
    else:
        return False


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
