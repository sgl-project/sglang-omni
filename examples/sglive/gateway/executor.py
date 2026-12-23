"""Run screenshot-based actions in an isolated browser or on the desktop."""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import hashlib
import io
import itertools
import json
import os
import re
import sys
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Awaitable, Callable, Protocol

import anthropic
import httpx
from gateway.browser_input import BrowserCommand, browser_key, has_edits
from gateway.click_review import ClickReview, HasExpectedClicks, basic_round
from gateway.config import settings
from gateway.tool_calls import (
    ToolCall,
    ToolCallDelta,
    ToolDefinition,
    parse_tool_integer,
    tool_action,
    tool_parameters,
)
from PIL import Image, ImageChops, ImageStat
from playwright.async_api import BrowserContext, ElementHandle
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import JSHandle, Page, Request, Response
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright

DESKTOP = settings.desktop
MACOS = DESKTOP and sys.platform == "darwin"
COMPUTER = "Mac" if MACOS else "Windows computer"
SHORTCUTS = "Command+s, Command+w" if MACOS else "Control+s, Alt+F4"
BROWSER_ARROWS: dict[str, str] = {
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "up": "ArrowUp",
    "down": "ArrowDown",
}
VIEWPORT = {"width": 1280, "height": 800}
MAX_STEPS = settings.max_steps
# How many steps in a row may be skipped because the screen changed under them, before the request is given up.
SKIPS_IN_A_ROW = 3
# Debugging aid: every screenshot and the actions taken on it are written here.
DUMP_DIR = settings.dump_dir
if DUMP_DIR:
    Path(DUMP_DIR).mkdir(parents=True, exist_ok=True)
DUMP_COUNTER = itertools.count(1)
# Browser mode: CLICK_MARK=1 leaves a ring where the last click landed, for the user and the next screenshot.
CLICK_MARK = os.environ.get("CLICK_MARK") == "1" and not DESKTOP
# Note (Jiaxin Deng): static on purpose; an animated mark changes the frame during settle, so frame prefill would miss.
MARK_JS = """([x,y])=>{document.getElementById('__sglive_mark')?.remove();if(x===null)return;
const m=document.createElement('div');m.id='__sglive_mark';
m.style.cssText=`position:fixed;left:${x-14}px;top:${y-14}px;width:28px;height:28px;border:3px solid #ff3b30;
border-radius:50%;box-sizing:border-box;pointer-events:none;z-index:2147483647`;document.documentElement.appendChild(m)}"""
# One short line per action: decoding dominates a step (about 13 ms a token), so the format is as terse as possible.
# Coordinates are on a 0-1000 grid so the prompt does not depend on the screenshot size.
# Note (Jiaxin Deng): naming the corners matters; without them DeepSeek scaled about half its y values twice (7 targets:
# y on target 6/16 without, 13/16 with).
GRID_COORDS = "X and Y are integers 0-1000 relative to the screenshot (0,0 top left, 1000,1000 bottom right)."
COMMUNICATION_RULES = (
    "Use progress for a short, important update, not routine clicks or private reasoning. "
    "Use question when the task needs a missing detail or a user choice; ask one concise question instead of guessing. "
    "A question ends the turn. Do not plan more actions until the user replies. "
    "Clarification answers do not authorize sensitive actions; those still need the normal confirmation. "
)
# Note (Jiaxin Deng): the browser prompt has no dialogue rules in here. Next to the typing rules they made Qwen choose a
# dropdown's placeholder and submit the form, or type a name with the sentence's period.
LINE_RULES = """Each turn you get the request, your previous actions and a screenshot.
Reply with action lines only, one action per line, nothing else. When an action moves what you would click next (a card leaves a hand and the others slide, a list reorders, a
dialog opens), stop after it and look again; a card is played with two clicks, the card and then its target.
Write done only when the screenshot shows the request finished; never claim what you cannot see. Never repeat a click or typed text that
already did what was asked: when those cover the request, write done. Keys in a game are the exception, they repeat. Each line runs the moment you finish writing it.
Write up to {calls} lines when the later ones do not need to see the result of the earlier ones (click a field, type
into it, click the next field, type into it); stop after anything that changes the screen a lot. You get a fresh
screenshot afterwards. {coords} NAME is the control's label in a
few words."""
# Note (Jiaxin Deng): the desktop prompt keeps them. Without them, Qwen and DeepSeek guess a missing fact more often.
DESKTOP_RULES = f"{LINE_RULES} {COMMUNICATION_RULES}A progress or question command ends the preceding type/append text. "
BROWSER_LINES = """You control a web browser for a user who talks to you by voice.
{rules}
goto URL
click X Y NAME
drag X1 Y1 X2 Y2 NAME
type TEXT            replaces the content of the focused field; click the field first. TEXT may take several lines
append TEXT          adds TEXT at the end of the focused field, keeping what is there
enter
select X Y OPTION    for a dropdown; never click its options
scroll DY
tab N                switch to browser tab N
key KEY              a key press, for example key ArrowLeft or key Escape; games such as 2048 are played with the arrow keys, never by clicking tiles
progress TEXT        a short, important update for the user, not routine clicks; then continue
question TEXT        ask one short question when a detail or a choice is missing, then stop until the reply; it never replaces the confirmation of a sensitive action
done ANSWER          the request is finished; ANSWER is what to tell the user (the full text when asked to read something)
ignore               the user's words are not a request for the browser
A request with no natural end, such as playing a game, is never done: keep acting, {calls} lines a turn.
In a game where a character runs while a key is down, write hold KEY MS (milliseconds, at most 3000): hold ArrowRight 800, or hold ArrowRight+d 800 for two characters at once."""
DESKTOP_LINES = """You control a {computer} for a user who talks to you by voice.
{rules}
open NAME            open or switch to an application, for example open {editor}
click #N             click control N of the Controls list; use it whenever the target is listed, it never misses
click X Y NAME       click by position, only for things the list does not have
double #N | double X Y NAME      double-click
drag #N X2 Y2 | drag X1 Y1 X2 Y2 NAME   drag to X2 Y2
type TEXT            types at the cursor of the focused window. TEXT may take several lines
enter
key KEY              a key or a combination, for example {shortcuts}, ArrowLeft
scroll DY
wait                 the screen is busy (the opponent's turn, an animation); you look again in a moment
progress TEXT        give the user an important update, then continue
question TEXT        ask for missing information, then wait for the reply
done ANSWER          the request is finished; ANSWER is one short sentence for the user
ignore               the user's words are not a request for the computer
Prefer keyboard shortcuts to clicking menus. Games such as 2048 are played with the arrow keys, never by clicking tiles.
Asked to play, you play: opening the game is not the end. Playing has no natural end, so it is never done: every turn
write {calls} key lines chosen from the board in the screenshot, until the user says otherwise. Asked to play
until something ends (a fight, a level), write done only once the screenshot shows it over; on the opponent's turn, wait.
Card games that show a number key above each card in hand (Slay the Spire) are the exception to looking after each card:
plan the whole turn in one reply. Play cards by number, highest number first, so the lower numbers stay where they
are: key N, then click its target (an enemy, or your own character for a skill or power). After the last card you
can afford, key e ends the turn; then wait."""
IGNORED = "ignored"
NO_ACTION_NOTE = "\nYour last reply had no action line, so nothing was done. Reply with action lines only."

# "tools" drives a Holo-style GUI model: function calling, <observation> screenshots, a multi-turn history.
STYLE = settings.executor_style
REVIEW_REPEAT = os.environ.get("SGLIVE_REVIEW_REPEAT") == "1"
# Let the model write down what it reads on a page, or in a window on the desktop, before it leaves it; line style.
NOTES = settings.executor_notes and STYLE == "line"
NOTE_PLACE, NOTE_LEAVING = (
    ("window", "an open, or a click or key")
    if DESKTOP
    else ("page", "a tab, goto or any other action")
)
NOTE_LINES = f"""
note TEXT            keeps TEXT and shows it to you at every later step, under Notes. You only ever see the current
                     screenshot: once you leave a {NOTE_PLACE}, what it said is gone. So before {NOTE_LEAVING}
                     that leaves a {NOTE_PLACE}, in the same reply, note the exact facts on it (names, numbers, rules) that the
                     request needs later. Do not note what is already under Notes. A note is one line: put all its facts
                     on that line, or write several note lines. Write notes above any type or append
                     line: right after one, a note line is part of its text."""
# On the desktop, with only the line above, the model often left a window and noted nothing.
NOTE_RULE = (
    "A window you leave without a note is lost: note its facts first. "
    if DESKTOP and NOTES
    else ""
)
# The notes on a dense page and the switch after them do not fit in 300.
LINE_MAX_TOKENS = 600 if NOTES else 300
SETTLE_S = 0.4
CLICK_SEQUENCE_HINT = os.environ.get("SGLIVE_CLICK_SEQUENCE_HINT") == "1"
REPEATED_BATCHES = 3
REASONING_TOKENS = 2000
# Note (Jiaxin Deng): Holo recommends 3, but evicting a screenshot rewrites the prompt and defeats prefix caching, so each
# step would prefill all of them again (about 1.1 s a step against 0.5 s with one).
KEPT_SCREENSHOTS = 1
KEPT_TURNS = 8
# Note (Jiaxin Deng): after Freefall's planner. One screenshot step costs about 0.5 s before its first token, so a form
# of six fields filled one call per step spends 3 s only on looking.
CALLS_PER_STEP = 4
# Prefill a screenshot taken while a step settles, so the next step only decodes when its screenshot is the same.
PREFILL = os.environ.get("EXECUTOR_PREFILL", "0") == "1"
# Note (Jiaxin Deng): one early frame a settle. A second one is still prefilling when the step starts and slows it
# down whenever the screen has changed again.
PREFILL_AT_S = 0.125
LOADS_TIMEOUT_S = 0.2
# Note (Jiaxin Deng): a request between two chunks of its prefill is in none of the request counts, only in the tokens.
LOAD_COUNTS = (
    "num_running_reqs",
    "num_waiting_reqs",
    "num_unreceived_reqs",
    "num_total_tokens",
)
# Note (Jiaxin Deng): with EXECUTOR_PREFILL, the prefill writes its whole reply and a step sending the same request
# uses it. Only a reply that ended with "stop" counts: the server also sends [DONE] after an error or an abort.
DRAFT = os.environ.get("EXECUTOR_DRAFT", "0") == "1"
MAX_HOLD_MS = 3000
# A whole card-game turn (five cards, a target each, end turn) fits in one reply.
MAX_LINES = 12
BATCH_RULE = (
    f"Each call runs the moment you finish writing it. Make up to {CALLS_PER_STEP} calls in one step when the later "
    "ones do not need to see the result of the earlier ones (click a field then type into it, several fields of one "
    "form), and end the step after anything that changes the screen a lot. "
)
SYSTEM_PROMPT = (
    (DESKTOP_LINES if DESKTOP else BROWSER_LINES)
    .format(
        rules=(DESKTOP_RULES if DESKTOP else LINE_RULES).replace(
            "{coords}", GRID_COORDS
        )
        + NOTE_RULE,
        calls=CALLS_PER_STEP,
        computer=COMPUTER,
        editor="TextEdit" if MACOS else "notepad",
        shortcuts=SHORTCUTS,
    )
    .format(calls=CALLS_PER_STEP)
    .replace("\ndone ANSWER", (NOTE_LINES if NOTES else "") + "\ndone ANSWER", 1)
)
# After these the screenshot the remaining calls were planned on no longer shows the screen.
ENDS_STEP = (
    "goto",
    "tab",
    "enter",
    "scroll",
    "drag",
    "hold",
    "open_app",
    "wait",
    "done",
    "ignore",
)
TOOLS_PROMPT = (
    "You control a web browser for a user who talks to you by voice. Act on the browser with the tools. "
    + BATCH_RULE
    + "Typing replaces the content of the focused field, so click the field first. Call answer when the request is "
    "finished, with what to tell the user (the full text when asked to read something). A request with no natural end, "
    "such as playing a game, is never finished: keep acting. Call ignore when the user's words are not a request for "
    "the browser: a remark, thanks, agreement such as OK or good, or speech to someone else. "
    + COMMUNICATION_RULES
)
DESKTOP_PROMPT = (
    f"You control a {COMPUTER} for a user who talks to you by voice. Act with the tools. "
    + BATCH_RULE
    + (
        "Use open_app to launch applications. Use Command for Mac shortcuts. "
        if MACOS
        else "To open an application press the Win key, type its name and press Enter. "
    )
    + "Typing goes to the focused window. Call answer "
    "when the request is finished, with one short sentence for the user. A request with no natural end, such as playing "
    "a game, is never finished: keep acting. Call ignore when the user's words are not a request for the computer: a "
    "remark, thanks, agreement such as OK or good, or speech to someone else. "
    + COMMUNICATION_RULES
)
XY = {
    "x": {"type": "integer", "description": "X coordinate as integer in [0, 1000]"},
    "y": {"type": "integer", "description": "Y coordinate as integer in [0, 1000]"},
}
DRAG_END_XY = {
    "to_x": {
        "type": "integer",
        "description": "Destination X coordinate as integer in [0, 1000]",
    },
    "to_y": {
        "type": "integer",
        "description": "Destination Y coordinate as integer in [0, 1000]",
    },
}


def executor_headers(key_variable: str = "EXECUTOR_API_KEY") -> dict[str, str]:
    """Attach credentials per request because the router also uses its client for ASR."""
    key = os.environ.get(key_variable, "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def with_reasoning(body: dict, reasoning: str | None) -> dict:
    """Replace the thinking switch with an effort level; any thinking shares max_tokens, so that grows."""
    if reasoning:
        body.pop("chat_template_kwargs", None)
        # A server without a reasoning parser sends the thinking as text, and the action comes after this tag.
        body.pop("stop", None)
        body["reasoning_effort"] = reasoning
        if reasoning != "none":
            body["max_tokens"] += REASONING_TOKENS
    return body


def tool(
    name: str, description: str, properties: dict[str, dict[str, str]]
) -> ToolDefinition:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
            },
        },
    }


TOOLS = [
    tool("click", "Click at (x, y) coordinates", XY),
    tool("drag", "Drag from (x, y) to (to_x, to_y) coordinates", {**XY, **DRAG_END_XY}),
    tool(
        "type",
        "Type text into the focused field, replacing its content",
        {"text": {"type": "string"}},
    ),
    tool(
        "key",
        f"Press a key or a combination, for example Enter, Escape, ArrowLeft, {SHORTCUTS}",
        {"key": {"type": "string"}},
    ),
    tool(
        "hold",
        "Keep a key down, or several joined with + (ArrowRight+d), for example to run in a game",
        {
            "key": {"type": "string"},
            "ms": {
                "type": "integer",
                "description": f"Milliseconds to hold, at most {MAX_HOLD_MS}",
            },
        },
    ),
    tool(
        "select",
        "Choose an option of the dropdown at (x, y) by its label",
        {**XY, "option": {"type": "string"}},
    ),
    tool(
        "scroll", "Scroll the page vertically by dy pixels", {"dy": {"type": "integer"}}
    ),
    tool("goto", "Open a URL", {"url": {"type": "string"}}),
    tool(
        "tab",
        "Switch to another browser tab; the open tabs are listed above each screenshot",
        {"index": {"type": "integer", "description": "Tab number"}},
    ),
    tool(
        "answer",
        "Provide a final answer",
        {"content": {"type": "string", "description": "The answer content"}},
    ),
    tool("ignore", "The user's words are not a request for the browser", {}),
]
if DESKTOP:
    ELEMENT = {
        "element": {
            "type": "string",
            "description": "Short description of the target UI element",
        }
    }
    TOOLS = [
        tool("click", "Click at (x, y) coordinates", {**ELEMENT, **XY}),
        tool("double_click", "Double-click at (x, y) coordinates", {**ELEMENT, **XY}),
        tool(
            "drag",
            "Drag from (x, y) to (to_x, to_y) coordinates",
            {**ELEMENT, **XY, **DRAG_END_XY},
        ),
        *[
            entry
            for entry in TOOLS
            if entry["function"]["name"]
            in ("type", "key", "scroll", "answer", "ignore")
        ],
    ]
    if MACOS:
        TOOLS.append(
            tool(
                "open_app",
                "Open a Mac application by name",
                {"name": {"type": "string"}},
            )
        )
    TOOLS_PROMPT = DESKTOP_PROMPT
TOOLS.extend(
    tool(name, description, {"text": {"type": "string"}})
    for name, description in (
        ("progress", "Give the user an important progress update"),
        ("question", "Ask the user for missing information and wait for the answer"),
    )
)
TOOL_CALL = re.compile(r"<function=(\w+)>(.*?)</function>", re.DOTALL)
TOOL_PARAMETER = re.compile(r"<parameter=(\w+)>\n?(.*?)\n?</parameter>", re.DOTALL)
EXECUTOR_PARAMETERS = tool_parameters(TOOLS)


def uses_pixel_coordinates(model: str) -> bool:
    """Claude and DeepSeek place clicks more accurately in screenshot pixels than on a 0-1000 grid."""
    name = model.strip().lower().rsplit("/", 1)[-1]
    return name.startswith(("claude-", "deepseek"))


def pixel_coords_sentence(image_size: tuple[int, int]) -> str:
    width, height = image_size
    return (
        "X and Y are absolute screenshot pixel coordinates with origin at the top left "
        f"(x in [0, {width - 1}], y in [0, {height - 1}] for this {width}x{height} screenshot)."
    )


def tools_prompt(image_size: tuple[int, int], pixel_coords: bool) -> str:
    if not pixel_coords:
        return TOOLS_PROMPT
    return f"{TOOLS_PROMPT} {pixel_coords_sentence(image_size)}"


def tools_definitions(
    image_size: tuple[int, int], pixel_coords: bool
) -> list[ToolDefinition]:
    if not pixel_coords:
        return TOOLS
    width, height = image_size
    replacements = {
        "x": {
            "type": "integer",
            "description": (
                f"X coordinate in absolute screenshot pixels (origin top left), "
                f"integer in [0, {width - 1}]"
            ),
        },
        "y": {
            "type": "integer",
            "description": (
                f"Y coordinate in absolute screenshot pixels (origin top left), "
                f"integer in [0, {height - 1}]"
            ),
        },
        "to_x": {
            "type": "integer",
            "description": (
                f"Destination X coordinate in absolute screenshot pixels (origin top left), "
                f"integer in [0, {width - 1}]"
            ),
        },
        "to_y": {
            "type": "integer",
            "description": (
                f"Destination Y coordinate in absolute screenshot pixels (origin top left), "
                f"integer in [0, {height - 1}]"
            ),
        },
    }
    updated: list[ToolDefinition] = []
    for entry in TOOLS:
        function = entry["function"]
        properties = function["parameters"]["properties"]
        if any(axis in properties for axis in replacements):
            updated.append(
                tool(
                    function["name"],
                    function["description"],
                    {
                        key: replacements.get(key, spec)
                        for key, spec in properties.items()
                    },
                )
            )
        else:
            updated.append(entry)
    return updated


def pixel_to_grid(value: int, span: int) -> int:
    """Convert one screenshot pixel coordinate into the internal 0-1000 grid."""
    if value < 0:
        return min(-1, round(value * 1000 / span))
    elif value > span:
        return max(1001, round(value * 1000 / span))
    else:
        return round(value * 1000 / span)


def parse_tool_call(content: str) -> dict:
    name, body = TOOL_CALL.search(content.split("</think>")[-1]).groups()
    arguments = {key: value for key, value in TOOL_PARAMETER.findall(body)}
    numbers = re.findall(r"-?\d+", arguments.get("x", ""))
    if len(numbers) == 2:
        # Qwen sometimes writes the point as one list in x.
        arguments["x"], arguments["y"] = numbers
    for key in ("x", "y", "to_x", "to_y", "dy", "index", "ms"):
        if key in arguments:
            arguments[key] = parse_tool_integer(name, key, arguments[key])
    return tool_action(name, arguments)


LineImages = str | tuple[str, str, str]


def line_body(
    model: str, image: LineImages, text: str, system: str = SYSTEM_PROMPT
) -> dict:
    """The request of one line-style step."""
    images = [image] if isinstance(image, str) else image
    return {
        "model": model,
        "temperature": 0,
        "max_tokens": LINE_MAX_TOKENS,
        # Note (Jiaxin Deng): with thinking off, Qwen sometimes writes this after its action and then a done for work it has not finished.
        "stop": ["</think>"],
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    *[
                        {"type": "image_url", "image_url": {"url": url}}
                        for url in images
                    ],
                    {"type": "text", "text": text},
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }


def data_url(shot: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(shot).decode()


def request_key(body: dict) -> bytes:
    return hashlib.sha1(json.dumps(body["messages"]).encode()).digest()


def sse_payload(line: str) -> str:
    return line[5:].strip() if line.startswith("data:") else ""


def finished(lines: list[str]) -> bool:
    payloads = [sse_payload(line) for line in lines]
    if "[DONE]" not in payloads:
        return False
    else:
        try:
            chunks = [
                json.loads(payload) for payload in payloads if payload.startswith("{")
            ]
        except json.JSONDecodeError:
            return False
    reasons = [
        choice.get("finish_reason")
        for data in chunks
        for choice in data.get("choices", [])
    ]
    return reasons[-1:] == ["stop"] and not any(data.get("error") for data in chunks)


@dataclass
class FramePrefill:
    """Sends a screenshot ahead of the step that will read it, when the server has nothing else to do."""

    base_url: str
    client: httpx.AsyncClient
    key_variable: str = "EXECUTOR_API_KEY"
    inflight: dict[bytes, asyncio.Task] = field(default_factory=dict)
    warmed: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=4)
    )
    sent: int = 0
    replies: dict[bytes, list[str]] = field(default_factory=dict)

    def warm(self, body: dict) -> None:
        key = request_key(body)
        if key in self.inflight or key in self.warmed:
            return
        self.inflight[key] = asyncio.create_task(self.send(key, body))

    async def busy(self) -> bool:
        """Whether an SGLang server has other requests; a server that does not report its load counts as idle."""
        reply = await self.client.get(
            f"{self.base_url}/loads",
            headers=executor_headers(self.key_variable),
            timeout=LOADS_TIMEOUT_S,
        )
        try:
            loads = reply.json()["loads"] if reply.is_success else []
            return any(load.get(count) for load in loads for count in LOAD_COUNTS)
        except (ValueError, KeyError, TypeError, AttributeError):
            return False

    async def send(self, key: bytes, body: dict) -> None:
        lines = []
        try:
            # Note (Jiaxin Deng): on a shared server a prefill delays the steps of every session more than it saves.
            if await self.busy():
                return
            self.sent += 1
            # Streamed, so closing the connection aborts a cancelled prefill on the server.
            async with self.client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=body if DRAFT else {**body, "max_tokens": 1},
                headers=executor_headers(self.key_variable),
            ) as reply:
                reply.raise_for_status()
                async for raw in reply.aiter_lines():
                    lines.append(raw)
            self.warmed.append(key)
            if DRAFT and finished(lines):
                self.replies[key] = lines
        except httpx.HTTPError:
            pass
        finally:
            if self.inflight.get(key) is asyncio.current_task():
                del self.inflight[key]

    async def claim(self, body: dict) -> bool:
        """Called before a step sends body: waits for its own prefill and cancels the rest, which nobody will read."""
        key = request_key(body)
        own = self.inflight.pop(key, None)
        for task in self.inflight.values():
            task.cancel()
        self.inflight.clear()
        if own:
            try:
                await asyncio.shield(own)
            except asyncio.CancelledError:
                own.cancel()
                raise
        return key in self.warmed

    def take(self, body: dict) -> list[str]:
        """The finished reply to exactly this request, or nothing; the others are dropped."""
        replies, self.replies = self.replies, {}
        return replies.get(request_key(body), [])

    def close(self) -> None:
        for task in self.inflight.values():
            task.cancel()
        self.inflight.clear()


LINE_COMMANDS = (
    "goto",
    "click",
    "double",
    "drag",
    "open",
    "type",
    "append",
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
COPIED_NAME = re.compile(r"^((?:click|double|drag)(?:[\s,]+-?\d+)+)\s+NAME(?=\s|$)")
DRAG_CONTROL_LINE = re.compile(
    r"^#(\d+)\s+(?:to\s+)?(-?\d+)\s+(-?\d+)(?:\s+.*)?$", re.IGNORECASE
)
DRAG_COORDINATES_LINE = re.compile(
    r"^(-?\d+)\s+(-?\d+)\s+(?:to\s+)?(-?\d+)\s+(-?\d+)(?:\s+(.*))?$", re.IGNORECASE
)

# Playwright knows these names only in this case, and the model writes them in lower case too.
HOLD_NAMES = {
    name.lower(): name for name in ("Space", "Enter", "Shift", "Control", "Alt", "Tab")
} | {"ctrl": "Control"}
HOLD_KEY = rf"(?:[A-Z]\w+|(?i:{'|'.join([*BROWSER_ARROWS, *HOLD_NAMES])})|\S)"
HOLD_LINE = re.compile(rf"^({HOLD_KEY}(?:\+{HOLD_KEY})*)\s+(\d+)(?:\s*ms)?[.。]?$")


@dataclass
class ScreenSample:
    """Keep the comparison image only while this screenshot is in use."""

    data: bytes

    def next_sample(self, data: bytes) -> ScreenSample:
        return self if self.data == data else ScreenSample(data)

    @cached_property
    def thumbnail(self) -> Image.Image:
        return Image.open(io.BytesIO(self.data)).convert("L").resize((128, 80))


# On real 1280 px screenshots a counter's digit changed 22 pixels or more by this much, a fading menu bar dot at most 18.
CHANGED_LEVELS = 20
CHANGED_PIXELS = 20
# A clock or a spinner also makes a small change after a click that does nothing, but a counter may need many clicks.
SMALL_CHANGE_REPEATS = 10


def looks_same(a: ScreenSample, b: ScreenSample, limit: float = 0.5) -> bool:
    # Note (Jiaxin Deng): games animate their background, so equal bytes never happen; a still game screen
    # differs from the last one by under 0.25 grey levels on average, a real change by 5 or more.
    difference = ImageChops.difference(a.thumbnail, b.thumbnail)
    return ImageStat.Stat(difference).mean[0] < limit


def small_change(a: ScreenSample, b: ScreenSample, *, pixels: bool = False) -> str:
    """Where a few pixels changed, in the model's coordinate space. A counter's digit moves the thumbnails' mean by only 0.003."""
    first, second = (
        Image.open(io.BytesIO(sample.data)).convert("L") for sample in (a, b)
    )
    if first.size != second.size:
        return ""
    changed = ImageChops.difference(first, second).point(
        lambda level: 255 if level >= CHANGED_LEVELS else 0
    )
    if changed.histogram()[255] < CHANGED_PIXELS:
        return ""
    left, top, right, bottom = changed.getbbox()
    if pixels:
        return f"{left} {top} to {right} {bottom}"
    width, height = changed.size
    return (
        f"{left * 1000 // width} {top * 1000 // height} to "
        f"{right * 1000 // width} {bottom * 1000 // height}"
    )


def sequence_feedback(
    previous: ScreenSample | None,
    current: ScreenSample,
    batch: Sequence[tuple[int, int]],
    repetitions: int,
) -> str:
    """Report observed repetitions without deciding whether the user requested them."""
    finish = "the answer tool" if STYLE == "tools" else "done"
    if current is previous:
        return (
            f"REPEATED CLICKS. BATCH COUNT: {repetitions} rounds of {len(batch)} clicks already executed. "
            "The screen is identical. Only repeat for an explicit input count that has not been reached. "
            "A target value is not an input count. If the requested state is still missing, "
            f"use {finish} now, without more clicks, to report the actual state and the blocker."
        )
    # A counter or page number can advance far from the clicks.
    return f"BATCH COUNT: {repetitions} consecutive rounds of {len(batch)} clicks already executed."


def no_effect(
    sample: ScreenSample,
    previous: ScreenSample | None,
    history: list[str],
    *,
    pixels: bool = False,
) -> str:
    """The note the last action gets when the screen did not change after it, or an empty string."""
    if not (
        previous is not None
        and previous.data
        and history
        and "   " not in history[-1]
        and not history[-1].startswith("SKIPPED")
        and looks_same(sample, previous)
    ):
        return ""
    elif history[-1] == "wait":
        return "NOTHING HAPPENED: it is your move"
    elif sample is not previous and (
        area := small_change(sample, previous, pixels=pixels)
    ):
        # Worded for the DeepSeek vision model: told only to look there, it clicked a counter button up to 15 times.
        # Told that the change may not be from its action, it clicked 9 to 23 times.
        return (
            f"SMALL CHANGE: this changed only the area from {area}. "
            "Look there: if the request is finished, write done. "
            "If that area has nothing to do with your action, the action had no effect"
        )
    else:
        return "NO EFFECT: the screen did not change"


def is_command(line: str, in_text: bool = False) -> bool:
    # A prose line ("I'll play a few moves") is skipped instead of failing the step.
    cleaned = line.strip().strip("`").strip()
    kind, _, rest = cleaned.partition(" ")
    if kind == "note":
        # "note that ..." is ordinary prose, so inside a typed text or a question it stays text.
        return NOTES and not in_text
    elif kind == "drag":
        arguments = rest.strip()
        return bool(
            DRAG_CONTROL_LINE.match(arguments) or DRAG_COORDINATES_LINE.match(arguments)
        )
    elif kind == "hold":
        return not DESKTOP and bool(HOLD_LINE.match(rest.strip()))
    else:
        return kind in LINE_COMMANDS


# Words a model uses for a control's kind rather than its label, and tags that contain every label on a page.
GENERIC = set(
    "the field input box button link text area textarea checkbox radio dropdown menu first result and".split()
)
# Note (Jiaxin Deng): a role word in a name says which kind of control is meant. Dropped as filler, "Call mom checkbox"
# left "call mom", and a click on the box, which has no text of its own, was moved onto the link "Call mom" beside it.
BOXES = "input[type=checkbox],input[type=radio],[role=checkbox],[role=radio]"
KINDS = {
    "checkbox": "input[type=checkbox],[role=checkbox]",
    "radio": "input[type=radio],[role=radio]",
    "link": "a,[role=link]",
    "button": "button,[role=button],input[type=submit],input[type=button]",
    "dropdown": "select,[role=combobox],[role=listbox]",
}
CONTAINERS = set("html body main form div ul ol li section nav table tbody tr".split())
NAME_WORD = re.compile(r"[a-z0-9]{3,}|[\u4e00-\u9fff]+")
CONTROLS = "a,button,input,select,textarea,label,[role=button]"
# A checkbox or radio without a label of its own is named by the row it stands in.
ROW_TEXT = (
    f"(c.matches('{BOXES}')&&!(c.labels&&c.labels.length)&&!c.getAttribute('aria-label')?"
    "((c.closest('li,tr,[role=row],[role=listitem]')||c.parentElement||{}).innerText||''):'')"
)
CONTROL_TEXT = (
    "[c.innerText,c.value,c.placeholder,c.getAttribute('aria-label'),c.name,c.id,c.title,"
    f"c.labels?[...c.labels].map(l=>l.innerText).join(' '):'',{ROW_TEXT}].filter(Boolean).join(' ')"
)
DESCRIBE_JS = (
    f"([x,y,kind])=>{{const e=document.elementFromPoint(x,y);if(!e)return null;const c=e.closest('{CONTROLS}')||e;"
    f"return {{tag:c.tagName.toLowerCase(),control:c!==e||e.matches('{CONTROLS}'),kind:!kind||!!e.closest(kind),"
    f"text:{CONTROL_TEXT}.slice(0,300)}}}}"
)
SNAP_JS = (
    f"([x,y,words,radius,kind])=>{{let best=null,bs=1e9;for(const c of document.querySelectorAll(kind||'{CONTROLS}')){{"
    "const r=c.getBoundingClientRect();if(!r.width||!r.height)continue;"
    f"const t={CONTROL_TEXT}.toLowerCase();const k=t.match(/[a-z0-9]+/g)||[];"
    "if(!words.every(w=>/^[a-z0-9]+$/.test(w)?k.includes(w):t.includes(w)))continue;"
    "const d=Math.hypot(Math.max(r.left-x,0,x-r.right),Math.max(r.top-y,0,y-r.bottom));"
    "const h=document.elementFromPoint(r.x+r.width/2,r.y+r.height/2);if(!h||!(c===h||c.contains(h)))continue;"
    # A control with no words beyond the name ("Save", not "Save as template") wins over a nearer one.
    "const sc=d+(k.filter(w=>w.length>2).every(w=>words.includes(w))?0:radius);"
    "if(d<=radius&&sc<bs){bs=sc;best=[r.x+r.width/2,r.y+r.height/2];}}return best}"
)
SNAP_RADIUS_PX = 80
# What each control was on the screenshot: its place, its text with its row's, and whether a click reached its middle.
CONTROL_JS = (
    "const ROWS='li,tr,[role=row],[role=listitem]',row=new Map(),lists=new Map(),own=e=>e.tagName+e.textContent;"
    # Outside a marked row, the parent stands for the row, unless it is the page itself or holds controls of one name,
    # as a list of rows does: text that changes anywhere in those says nothing about this control.
    f"const list=p=>{{if(!lists.has(p)){{const names=[...p.querySelectorAll('{CONTROLS}')].map(own);"
    "lists.set(p,p===document.body||new Set(names).size<names.length)}return lists.get(p)};"
    "const around=e=>e.closest(ROWS)||(e.parentElement&&!list(e.parentElement)?e.parentElement:null);"
    "const text=e=>{const r=around(e);if(r&&!row.has(r))row.set(r,r.textContent);return own(e)+'|'+(r?row.get(r):'')};"
    "const open=(e,r,p)=>e.contains(document.elementFromPoint(...(p||[r.x+r.width/2,r.y+r.height/2])));"
    # A video or a canvas is a control too: it is known by its place, as its picture changes all the time.
    # It is one only where the click lands on it, not on something drawn over it.
    f"const all=()=>[...document.querySelectorAll('{CONTROLS},[contenteditable],video,canvas')];"
    # An element that holds others is known by its row alone: its text is all of theirs. A dialog that was hidden and
    # has opened is not what was there.
    "const mark=e=>{const r=e.closest(ROWS);if(r&&!row.has(r))row.set(r,r.textContent);"
    "return (e.childElementCount?'':own(e)+(e.currentSrc||e.src||''))+'|'+(r?row.get(r):'')+'|'"
    "+e.checkVisibility({opacityProperty:true,visibilityProperty:true})};"
)
# seen: every element that was drawn, with its place and its text with its row's. What lies over a control, or is none
# that is listed, is known by these.
LAYOUT_JS = (
    f"()=>{{{CONTROL_JS}const layout=all().map(c=>{{const r=c.getBoundingClientRect();"
    "return [c,r,text(c),open(c,r),own(c)]});"
    "layout.seen=new Map([...document.querySelectorAll('body,body *')].filter(e=>e.getClientRects().length)"
    ".map(e=>[e,[e.getBoundingClientRect(),mark(e)]]));return layout}"
)
# Whether the control under each point is still there and can be clicked where the click lands: false if not, null if
# there is no control to tell by. A point is where the model aimed and where the snap put it. A control drawn anew, or a
# row reused for other text, is where its text appeared since. If it is gone for good, a click may land only where no
# other control of the screenshot has taken its place. A control that stayed while its own text or its row's changed
# is another row of a list updated in place. Once eased, right after a skip or after the reply's own actions, a change
# of digits alone is a clock or a count. A parent that only stands for a row is taken less strictly: digits may always
# change in it, and once eased any of its text.
# A control a click could reach goes before one that only lies there, such as a row its list has cut off.
# What is drawn over a control, such as an icon over the end of a field, or where there is no control, is in place if the
# click lands on the element that was there, with the same text but for digits.
IN_PLACE_JS = (
    f"([layout,points,eased])=>{{{CONTROL_JS}const on=(r,x,y)=>x>=r.left&&x<r.right&&y>=r.top&&y<r.bottom;"
    "const bare=t=>t.replace(/\\d+/g,'0');"
    "const found=points.map(([aim,land])=>{const cover=document.elementFromPoint(...land),before=layout.seen.get(cover);"
    # A frame or a shadow root is known by its place, as a video is: what it shows cannot be read from here.
    "const still=!!before&&on(before[0],...land)&&bare(mark(cover))===bare(before[1]);"
    "const [c,,old,opened,name]=layout.filter(([e,r])=>on(r,...aim)&&"
    "(!e.matches('video,canvas')||e===document.elementFromPoint(...land)))"
    ".sort(([,a,,p],[,b,,q])=>q-p||a.width*a.height-b.width*b.height)[0]||[];if(!c)return still||null;"
    "const rect=e=>e.getBoundingClientRect();const was=new Map(layout.map(([e,,t])=>[e,t]));"
    "const drawn=new Map(all().filter(e=>!was.has(e)).map(e=>[text(e),e]));"
    "const same=c.isConnected&&text(c)===old?[c]:all().filter(e=>was.get(e)!==old&&text(e)===old);"
    "const digits=()=>bare(text(c))===bare(old),named=()=>own(c)===name||(eased&&bare(own(c))===bare(name));"
    "const kept=()=>named()&&(c.closest(ROWS)?eased&&digits():eased||digits());"
    "const now=same.length||!c.isConnected||!kept()?same:[c];"
    "if(!now.length)return (c.isConnected&&[aim,land].some(p=>on(rect(c),...p)))||layout.some(([e,r,t])=>!on(r,...aim)&&"
    "(e.isConnected||drawn.has(t))&&[aim,land].some(p=>on(rect(e.isConnected?e:drawn.get(t)),...p)))?false:null;"
    "const there=now.filter(e=>[aim,land].some(p=>on(rect(e),...p)));"
    "if(there.some(e=>!opened||open(e,rect(e),on(rect(e),...land)?land:null)))return true;"
    "return still&&there.some(e=>on(rect(e),...land))});"
    "return found.includes(false)?false:found.includes(null)?null:true}"
)
# The element at a point of a document, or the one with the focus, through its open shadow roots.
INNERMOST_JS = (
    "([x,y])=>{const find=root=>x===undefined?root.activeElement:root.elementFromPoint(x,y);let e=find(document);"
    "for(let h;e?.shadowRoot&&(h=find(e.shadowRoot))&&h!==e;)e=h;return e}"
)
# Note (Jiaxin Deng): a text field is never read as a label: its value is what the user typed (a password, a query).
BUTTONS = "button,a,input[type=submit],input[type=button],input[type=image],input[type=reset],[role=button]"
# Roles that scripts give to rows of a list too, so a long text in one is content, not a label.
ROLES = "summary,[role=menuitem],[role=link],[role=tab],[role=switch],[role=option]"
# up() is closest() through shadow roots: from an icon component to the button around it. The label of a button component
# is in the page and only shown in its slot.
PRESSED_JS = (
    "const up=(e,s)=>{for(;e;e=e.assignedSlot||e.parentElement||e.getRootNode().host)if(e.matches(s))return e;return null};"
    # An icon button says what it does only to a screen reader: aria-label, aria-labelledby, title, alt, the svg's title.
    # A button inside the element has a name of its own.
    f"const own=(e,n)=>{{const b=n.closest('{BUTTONS},{ROLES}');return !b||b===e||!e.contains(b)}};"
    "const said=e=>[e,...e.querySelectorAll('[aria-label],[aria-labelledby],[title],[alt],title')]"
    ".filter(n=>own(e,n)).flatMap(n=>["
    "n.getAttribute('aria-label'),n.getAttribute('title'),n.getAttribute('alt'),n.localName==='title'?n.textContent:'',"
    "...(n.getAttribute('aria-labelledby')||'').split(/\\s+/).filter(Boolean).map(i=>n.getRootNode().getElementById(i)?.textContent)]);"
    # innerText leaves out what a slot shows.
    "const shown=e=>[e.innerText,...[...e.querySelectorAll('slot')].filter(n=>own(e,n))"
    ".flatMap(s=>s.assignedNodes({flatten:true})).map(n=>n.textContent)].map(s=>(s||'').trim()).filter(Boolean).join(' ');"
    "const t=e=>e?[...new Set([shown(e)||e.value,...said(e)]"
    ".map(s=>String(s||'').trim()).filter(Boolean))].join(' '):'';"
    # A div made into a button by a script shows it by onclick, by taking the focus or by a pointer cursor. Its text
    # counts as a label only while it is as short as one; a field holds what the user typed. An icon inside inherits the
    # cursor, so the search goes on until something has a name.
    "const made=e=>{if(!e||e.matches('input,textarea,select')||e.isContentEditable)return null;"
    "for(;e&&e.localName!=='body';e=e.assignedSlot||e.parentElement||e.getRootNode().host)"
    f"if(e.matches('{ROLES},[onclick],[tabindex]:not([tabindex^=\"-\"])')||getComputedStyle(e).cursor==='pointer'){{"
    "if(shown(e).length>30)return null;if(/\\p{L}/u.test(t(e)))return e}return null};"
)
# A label around its dropdown contains the text of every option too.
OWN_NAMES_JS = (
    "e=>[e.getAttribute('aria-label')||'',...[...e.labels].map(l=>{const c=l.cloneNode(true);"
    "c.querySelectorAll('select').forEach(s=>s.remove());return c.textContent})]"
    ".map(s=>s.replace(/\\s+/g,' ').replace(/^ | ?[:：*]* ?$/g,'')).filter(Boolean)"
)
FOCUSED_FIELD_JS = (
    "([x,y])=>{const e=document.elementFromPoint(x,y);return !!e&&e===document.activeElement&&"
    "e.matches('textarea,input:not([type=button],[type=submit],[type=checkbox],[type=radio])')}"
)
# Note (Jiaxin Deng): Qwen kept clicking a search box that already held the query and never submitted it (c_change_wiki
# 0/5 in text mode); "screen did not change" alone did not tell it why.
FIELD_NOTE = (
    "; that is the focused text field: to submit it, write enter or click its button"
)

OPENING_NOTE = ": a new tab is still opening. Do not open it again: write wait"
STOPPED_NOTE = (
    "LOADING STOPPED: the site took too long to answer, so its page did not open. It may have received the request: "
    "do not submit again before you have checked"
)

# With notes on, the model repeated a click that missed an icon in the Dock until the request ended as stuck.
OPEN_NOTE = (
    "; to switch to another application, write open NAME instead of clicking its icon"
)


def name_words(name: str) -> list[str]:
    return [word for word in NAME_WORD.findall(name.lower()) if word not in GENERIC]


def name_kind(name: str) -> str:
    """The selector of the kind of control a name asks for, from its last role word; empty when it names none."""
    words = NAME_WORD.findall(name.lower().replace("radio button", "radio"))
    kinds = [KINDS[word] for word in words if word in KINDS]
    return kinds[-1] if kinds else ""


def hits_named(words: list[str], target: dict | None) -> bool:
    if not words or target is None or not target["text"].strip():
        # Nothing to compare: a canvas, an image or an unnamed click.
        return True
    text = target["text"].lower()
    # Note (Jiaxin Deng): a click on a list or the page body "contains" every label on it; only a control or a short
    # piece of text counts as hitting the named target.
    if not target["control"] and (len(text) > 40 or target["tag"] in CONTAINERS):
        return False
    else:
        return all(has_word(text, word) for word in words)


def has_word(text: str, word: str) -> bool:
    # Note (Jiaxin Deng): whole words, or "save" would match the id delete-unsaved-draft. Chinese has no spaces to split on.
    return word in re.findall(r"[a-z0-9]+", text) if word.isascii() else word in text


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
    lines = line.strip().strip("`").strip().splitlines()
    line = next(part for part in lines if part.strip()).strip()
    line = COPIED_NAME.sub(r"\1", line)
    kind, _, rest = line.partition(" ")
    rest = rest.strip()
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
    elif kind == "open":
        return {"action": "open_app", "name": rest}
    elif kind == "select":
        x, y, option = split_point(rest)
        if not option:
            raise ValueError(f"no option: {line!r}")
        else:
            return {"action": "select", "x": int(x), "y": int(y), "option": option}
    elif kind == "scroll":
        return {"action": "scroll", "dy": int(rest)}
    elif kind == "tab":
        return {"action": "tab", "index": int(rest)}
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


# Clicks on a control whose label reads like one of these pause for user confirmation.
RISKY = re.compile(
    r"send|submit|delete|remove|pay|purchase|buy|checkout|confirm order|\bplace (?:your |the )?order|uninstall|(?<!in)format|shut ?down|发送|提交|删除|支付|付款|购买|下单|转账|卸载|关机|close window|退出应用"
    # Note (Jiaxin Deng): these only as the whole label, or links such as "Blog posts" and "发布时间" would ask too.
    r"|^\W*(?:the )?(?:post|publish|tweet)(?: all| now| comment| reply| changes)?(?: button)?\W*$|^\W*(?:立即|确认)?\s*发\s*(?:布|帖|表)\s*(?:文章|评论|动态)?\s*(?:按钮)?\W*$",
    re.IGNORECASE,
)
RISKY_KEY = re.compile(
    r"delete|\+(?:enter|return)|alt\+f4|(?:cmd|command|meta)\+(?:\w+\+)*[wq]$",
    re.IGNORECASE,
)
# Keys that press the focused control, so Enter or Space on a focused Send button sends like a click.
ACTIVATE_KEY = re.compile(r"enter|return|numpadenter|space| ", re.IGNORECASE)


def presses_focused(action: dict) -> bool:
    if action["action"] == "hold":
        return any(map(ACTIVATE_KEY.fullmatch, action["key"].split("+")))
    return action["action"] == "enter" or bool(
        action["action"] in ("key", "press_key")
        and ACTIVATE_KEY.fullmatch(str(action.get("key", "")).strip(" ") or " ")
    )


# Note (Jiaxin Deng): no "never repeat it": deleting three mails with one toolbar button is three real presses.
SUBMITS = "button:not([type=button]):not([type=reset]),input[type=submit]"
TEXT_INPUTS = (
    "input:not([type=checkbox]):not([type=radio]):not([type=reset]):not([type=button])"
)
# Actions that land on a point of the screenshot they were planned on.
AIMED = ("click", "double_click", "drag", "select")
SENT_NOTE = "   (it happened and cannot be undone)"


def changed_under(
    before: bytes, after: bytes, point: tuple[float, float], box_px: float = 96
) -> bool:
    """Whether 1% of a box around point differs: in 96 px, a relabelled button in small type changes 4%, a caret 0.4%."""
    old, new = (Image.open(io.BytesIO(shot)).convert("L") for shot in (before, after))
    if old.size != new.size:
        return True
    scale = old.width / VIEWPORT["width"]
    x, y = point[0] * scale, point[1] * scale
    half = box_px / 2
    box = tuple(round(v) for v in (x - half, y - half, x + half, y + half))
    diff = ImageChops.difference(old.crop(box), new.crop(box)).tobytes()
    return sum(value > 24 for value in diff) >= 0.01 * len(diff)


def same_target(a: dict, b: dict) -> bool:
    """Whether two actions press the same control: the same name, or clicks within 30 of each other on the 0-1000 grid."""
    names = [
        str(x.get("target") or x.get("element") or "").strip().lower() for x in (a, b)
    ]
    if all(names):
        return names[0] == names[1]
    elif "x" in a and "x" in b:
        return abs(a["x"] - b["x"]) <= 30 and abs(a["y"] - b["y"]) <= 30
    else:
        return not any(names) and (a["action"], a.get("key")) == (
            b["action"],
            b.get("key"),
        )


class Unanswered(PlaywrightError):
    """The app did not answer in time, so the action may have been done."""


def same_action(a: dict, b: dict) -> bool:
    """Whether two planned actions are the same input: equal text, option, key or distance, at the same point."""
    names = ("x", "y", "element")
    if {k: v for k, v in a.items() if k not in names} != {
        k: v for k, v in b.items() if k not in names
    }:
        return False
    return all(abs(a.get(axis, 0) - b.get(axis, 0)) <= 5 for axis in ("x", "y"))


def browser_command(action: dict) -> BrowserCommand | None:
    """What a key does to the browser itself; on the desktop every key goes to the window in front."""
    if DESKTOP or action["action"] != "key":
        return None
    else:
        return browser_key(action["key"])


# Note (Jiaxin Deng): the next screenshot waits until the new page can be used, so its first bytes are enough here.
COMMITTED = {"wait_until": "commit", "timeout": 15000}


@dataclass
class Tabs:
    """The tabs of the isolated browser and which one is in front; shared by the gateway and every executor."""

    pages: list[Page]
    index: int = 0
    # Windows that pages opened since the last look.
    opened: list[Page] = field(default_factory=list, init=False)
    # Windows that have not loaded yet, so they cannot be shown.
    opening: set[Page | Request] = field(default_factory=set, init=False)
    # The page each of the windows came from, which is in front again once the window closes.
    openers: dict[Page, Page] = field(default_factory=dict, init=False)
    # The addresses of the tabs that close() closed, the last one at the end.
    closed: list[str] = field(default_factory=list, init=False)
    # The tabs that show the result of a submitted form, which a reload would submit again.
    submitted: set[Page] = field(default_factory=set, init=False)

    @property
    def page(self) -> Page:
        return self.pages[self.index]

    @property
    def others(self) -> list[Page]:
        """The open tabs behind the one in front; a window that closed itself stays in pages until the next look."""
        return [
            page
            for page in self.pages
            if page is not self.page and not page.is_closed()
        ]

    def watch(self, context: BrowserContext) -> None:
        context.on("page", self.add)
        context.on("request", self.expect)
        context.on("requestfinished", self.opening.discard)
        context.on("requestfinished", self.track_form)
        context.on("requestfailed", self.opening.discard)

    def expect(self, request: Request) -> None:
        """Remembers a window from its first request on: Playwright reports the page only once the site answers."""
        if not request.is_navigation_request():
            return
        try:
            request.frame
        except PlaywrightError:
            self.opening.add(request)
        if request.method == "POST":
            # Note (Jiaxin Deng): not only once it is loaded, as going back to a result that was not cached fails, and
            # a reload of that error page submits the form.
            self.track_form(request)
        else:
            pass

    def track_form(self, request: Request) -> None:
        try:
            is_page = request.is_navigation_request() and not request.frame.parent_frame
        except PlaywrightError:
            # Note (Jiaxin Deng): a window that is not shown yet, or that closed before it was, has no frame to ask for.
            return
        if is_page and request.method == "POST":
            self.submitted.add(request.frame.page)
        elif is_page:
            self.submitted.discard(request.frame.page)
        else:
            pass

    async def add(self, page: Page) -> None:
        # A window whose link downloaded a file has no address and never loads.
        if page.url:
            self.opening.add(page)
        else:
            pass
        try:
            # A window opened with a size of its own; clicks are scaled by VIEWPORT.
            await page.set_viewport_size(VIEWPORT)
            # Playwright cannot capture a new window before it has loaded; until then the opener stays in front.
            await page.wait_for_load_state(timeout=0)
            opener = await page.opener()
        except PlaywrightError:
            return
        finally:
            self.opening.discard(page)
        if opener in self.pages or opener in self.openers:
            self.openers[page] = opener
        else:
            pass
        # Note (Jiaxin Deng): open_blank() adds its tab itself, before or after the browser reports it.
        if page not in self.pages and page not in self.opened:
            self.opened.append(page)
        else:
            pass

    def follow(self) -> None:
        """Brings a newly opened window to the front and drops the closed ones. Called before the look that the next action is based on, so an action goes to the page that the model saw."""
        front = self.page
        while self.opened:
            page = self.opened.pop(0)
            # A window with no opener to go back to, as from a link with rel=noopener, goes back to the page in front.
            self.openers.setdefault(page, front)
            self.pages.append(page)
            front = page
        while front in self.openers and front.is_closed():
            front = self.openers[front]
        if front.is_closed():
            index = self.pages.index(front)
            nearest = self.pages[index + 1 :] + self.pages[:index][::-1]
            front = next((page for page in nearest if not page.is_closed()), front)
        else:
            pass
        for page in [page for page in self.pages if page.is_closed()]:
            opener = self.openers.pop(page, None)
            # A window that the closed one opened goes back to where the closed one would have.
            for child, parent in list(self.openers.items()):
                if parent is page and opener:
                    self.openers[child] = opener
                elif parent is page:
                    self.openers.pop(child)
                else:
                    pass
        self.pages = [
            page for page in self.pages if page is front or not page.is_closed()
        ]
        self.index = self.pages.index(front)

    async def travel(self, going: Awaitable[Response | None]) -> None:
        """Awaits going back or forward. Playwright waits for the tab itself to move, but the step may be one of a frame in it."""
        moved = self.page.wait_for_event(
            "framenavigated", lambda frame: frame.parent_frame is not None, timeout=0
        )
        waits = [asyncio.ensure_future(wait) for wait in (moved, going)]
        try:
            done, _ = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            for wait in done:
                wait.result()
        finally:
            for wait in waits:
                wait.cancel()

    async def back(self) -> None:
        await self.travel(self.page.go_back(**COMMITTED))

    async def forward(self) -> None:
        await self.travel(self.page.go_forward(**COMMITTED))

    async def reload(self) -> None:
        await self.page.reload(**COMMITTED)

    async def open_blank(self) -> None:
        await self.add(await self.page.context.new_page())
        self.follow()

    async def close(self) -> None:
        """Closes the tab in front. The one it was opened from comes to the front, or else the one next to it."""
        if not self.others:
            raise PlaywrightError("this is the only tab, so it was not closed")
        else:
            pass
        self.closed.append(self.page.url)
        await self.page.close()
        self.follow()
        await self.page.bring_to_front()

    async def reopen(self) -> None:
        """Opens the address of the tab closed last. Its history and what was typed into it are gone."""
        if not self.closed:
            raise PlaywrightError("no tab was closed")
        else:
            await self.open_blank()
        await self.page.goto(self.closed.pop(), **COMMITTED)

    async def next(self, step: int = 1) -> None:
        self.index = (self.index + step) % len(self.pages)
        await self.page.bring_to_front()

    async def previous(self) -> None:
        await self.next(-1)

    async def titles(self) -> list[str]:
        return [await page.title() or page.url for page in self.pages]

    async def describe(self) -> str:
        if DESKTOP:
            return f"Active window: {await self.page.title()}"
        elif len(self.pages) == 1:
            return ""
        return "Tabs: " + "  ".join(
            f"[{i + 1}] {title}{' (active)' if i == self.index else ''}"
            for i, title in enumerate(await self.titles())
        )


Emit = Callable[[dict], Awaitable[None]]
Confirm = Callable[[dict], Awaitable[bool]]


class Ask(Protocol):
    async def __call__(self, text: str) -> str:
        pass


@dataclass
class StepMetric:
    step: int
    model_ms: float
    exec_ms: float
    prompt_tokens: int | None
    cached_tokens: int | None
    action: dict
    # Whether this step's screenshot had been prefilled; None when prefill is off.
    prefilled: bool | None = None
    # Whether this step used a drafted reply; None, and not emitted, when drafting is off.
    drafted: bool | None = None


def normalize_shortcut(shortcut: str, *, desktop: bool) -> str:
    if desktop:
        return shortcut
    else:
        modifiers, separator, key_name = shortcut.rpartition("+")
        return modifiers + separator + BROWSER_ARROWS.get(key_name.lower(), key_name)


async def press_shortcut(page: Page, shortcut: str) -> None:
    """Release keys Playwright pressed before it rejected an unknown key."""
    try:
        await page.keyboard.press(normalize_shortcut(shortcut, desktop=DESKTOP))
    except PlaywrightError:
        # Note (BreezyB1n): a leading + is a literal key. Key-up rejects the same unknown name, so stop there.
        while not DESKTOP and (separator_index := shortcut.find("+", 1)) != -1:
            try:
                await page.keyboard.up(shortcut[:separator_index])
            except PlaywrightError:
                break
            shortcut = shortcut[separator_index + 1 :]
        raise


@asynccontextmanager
async def released_on_cancel(page: Page) -> AsyncIterator[None]:
    """Playwright drops a cancelled press("Control+a") between its key events, so Control stays down for the next input."""
    try:
        yield
    except asyncio.CancelledError:
        if not DESKTOP:
            keys = ("Control", "Shift", "Alt", "Meta")
            releases = asyncio.gather(
                *(page.keyboard.up(key) for key in keys), return_exceptions=True
            )
            # A page busy in a script must not hold up the stop; the keys are released when it answers.
            await asyncio.wait([releases], timeout=0.25)
        raise


def control_key(entry: dict) -> tuple:
    """A table index or a live label can change after every press."""
    handle = entry.get("element")
    return entry["role"], handle, entry["rect"] if handle is None else None


@dataclass
class Executor:
    base_url: str
    model: str
    tabs: Tabs
    emit: Emit
    confirm: Confirm
    ask: Ask | None = field(default=None, kw_only=True)
    clarifications: list[tuple[str, str]] = field(default_factory=list, init=False)
    stopped: asyncio.Event = field(default_factory=asyncio.Event)
    # Cleared while the user is speaking: user input has priority, so no action starts until it is routed.
    may_act: asyncio.Event = field(default_factory=asyncio.Event)
    metrics: list[StepMetric] = field(default_factory=list)
    # The controls of the window in front at the last screenshot; "click #N" refers to this list.
    table: list[dict] = field(default_factory=list)
    # What the steps have read from the page and the page still keeps for them.
    handles: list[JSHandle] = field(default_factory=list)
    focus_read: asyncio.Task | None = None
    messages: list[dict] = field(default_factory=list)
    image_size: tuple[int, int] = field(
        default_factory=lambda: (VIEWPORT["width"], VIEWPORT["height"])
    )
    claude: anthropic.AsyncAnthropic | None = None
    http: httpx.AsyncClient | None = None
    # Confirmed actions; a confirmation for the same target again says so.
    irreversible: list[dict] = field(default_factory=list)
    approved_desktop_hits: tuple | None = None
    # The latest usage of the current step's request; streamed on every chunk, so an early stop still has it.
    usage: dict = field(default_factory=dict)
    prefill: FramePrefill | None = None
    # What the model wrote down, each with its page's label; the history shows only its newest lines, every step all of these.
    notes: list[tuple[str, str]] = field(default_factory=list)
    # The tab and URL of each page, or the window and its title on the desktop, that has a note or that the model was told
    # it is leaving without one.
    noted: set[tuple[Page | int, str]] = field(default_factory=set)
    # The titles of the desktop windows that were left without a note, by the same key; a later note removes its window.
    unnoted: dict[tuple[int, str], str] = field(default_factory=dict)
    # The last screenshot was possible only after the page's loading was stopped.
    load_stopped: bool = False
    # Resolves to the action a listen-ahead draft performed for this request, or None if it performed none.
    drafted: asyncio.Future[dict | None] | None = None
    key_variable: str = "EXECUTOR_API_KEY"
    # A reasoning model's effort level; its thinking comes out of the same max_tokens budget.
    reasoning: str | None = None
    # The thinking behind the current step's tool calls.
    thinking: str = ""
    # Whether the current step used the reply its prefill drafted; None when drafting is off.
    used_draft: bool | None = None
    # Total rounds and clicks per round, set before may_act opens, even on speculative runs.
    click_count: tuple[int, int] | None = None
    # Empty unless another complete group is requested and its first round has been observed.
    expected_clicks: tuple[tuple[int, int, str], ...] = field(default=(), init=False)

    def expected_round(
        self, pattern: list[tuple[int, int, str | tuple]], fence
    ) -> tuple[tuple[int, int, str], ...]:
        """Give review the current center and name of each expected control."""
        expected = []
        for x, y, target in pattern:
            if isinstance(target, str):
                expected.append((x, y, target))
            else:
                matches = [
                    entry for entry in self.table if control_key(entry) == target
                ]
                if len(matches) != 1:
                    return ()
                click = {}
                self.resolve_control(click, matches[0], fence)
                expected.append((click["x"], click["y"], click["element"]))
        return tuple(expected)

    def __post_init__(self) -> None:
        if self.model.startswith("claude-"):
            self.claude = anthropic.AsyncAnthropic()

    def clarified_task(self, task: str) -> str:
        if not self.clarifications:
            return task
        else:
            answers = "\n".join(
                json.dumps({"question": question, "answer": answer}, ensure_ascii=False)
                for question, answer in self.clarifications
            )
            return f"{task}\nUser clarifications for this task:\n{answers}"

    def request(self, body: dict) -> dict:
        if self.reasoning == "none":
            # Note (Jiaxuan Huang): a step can type a long text, which the plain limit cut while the step still succeeded.
            body["max_tokens"] += REASONING_TOKENS
        return with_reasoning(body, self.reasoning)

    @property
    def page(self) -> Page:
        return self.tabs.page

    async def stop_loading(self) -> bool:
        """The browser's own stop button; whether it was pressed. While a site does not answer, screenshots and page.evaluate wait for it."""
        page = self.page
        try:
            await asyncio.wait_for(page.evaluate("1"), timeout=0.25)
            # The page can be used, and stopping would cancel its own requests, such as a save.
            return False
        except asyncio.TimeoutError:
            pass
        except PlaywrightError:
            return False

        late = sent = False

        async def send() -> None:
            nonlocal sent
            session = await page.context.new_cdp_session(page)
            try:
                # By now the next request may be opening a page, and the stop would cancel that.
                if not late:
                    # The reply may come after the wait below has ended.
                    sent = True
                    await session.send("Page.stopLoading")
                else:
                    pass
            finally:
                await session.detach()

        sending = asyncio.ensure_future(send())
        sending.add_done_callback(lambda done: done.cancelled() or done.exception())
        await asyncio.wait([sending], timeout=0.25)
        late = True
        return sent

    async def screenshot(self) -> bytes:
        if MACOS:
            return await self.page.screenshot()
        # A capture that lands in the middle of a navigation fails; the page is capturable again shortly after.
        for _ in range(10):
            try:
                await self.page.wait_for_load_state("domcontentloaded", timeout=5000)
                return await self.page.screenshot(type="jpeg", quality=70, timeout=2000)
            except PlaywrightError:
                if self.page.is_closed():
                    self.tabs.follow()
                else:
                    await asyncio.sleep(0.2)
        if await self.stop_loading():
            self.load_stopped = True
        else:
            pass
        return await self.page.screenshot(type="jpeg", quality=70)

    @property
    def pixel_coordinates(self) -> bool:
        return uses_pixel_coordinates(self.model)

    def line_system_prompt(self) -> str:
        if not self.pixel_coordinates:
            return SYSTEM_PROMPT
        elif self.model.startswith("claude-"):
            # Note (Jiaxin Deng): Claude places clicks far better in pixels than on a normalized grid.
            return SYSTEM_PROMPT.replace(
                GRID_COORDS,
                f"X and Y are pixel coordinates in the {self.image_size[0]}x{self.image_size[1]} screenshot.",
            )
        else:
            return SYSTEM_PROMPT.replace(
                GRID_COORDS, pixel_coords_sentence(self.image_size)
            )

    def tool_line(self, action: dict, call: dict | str) -> str:
        """Format a tool action for history in the same coordinate space the model emitted."""
        if not self.pixel_coordinates:
            return " ".join(str(value) for value in action.values())
        shown = action.copy()
        if isinstance(call, dict):
            raw = json.loads(call["function"]["arguments"])
            for axis in ("x", "y", "to_x", "to_y"):
                if axis in shown and axis in raw:
                    shown[axis] = int(float(raw[axis]))
        else:
            raw = parse_tool_call(call)
            for axis in ("x", "y", "to_x", "to_y"):
                if axis in shown and axis in raw:
                    shown[axis] = raw[axis]
        return " ".join(str(value) for value in shown.values())

    async def ask_tools_model(
        self, client: httpx.AsyncClient, task: str, outcome: str, image: str
    ):
        """Stream Qwen XML calls or assemble interleaved Chat Completions calls by index."""
        task = self.clarified_task(task)
        prompt = tools_prompt(self.image_size, self.pixel_coordinates)
        tools = tools_definitions(self.image_size, self.pixel_coordinates)
        if not self.messages:
            self.messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": task},
            ]
        else:
            self.messages[0]["content"] = prompt
            if self.messages[-1]["role"] == "assistant":
                # The outcome of the previous calls, so a failed action is visible to the model.
                self.messages.append({"role": "tool", "content": outcome or "done"})
        self.messages[1]["content"] = task
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"<observation>\n{await self.tabs.describe()}\n",
                    },
                    {"type": "image_url", "image_url": {"url": image}},
                    {"type": "text", "text": "\n</observation>"},
                ],
            }
        )
        # Note (Jiaxin Deng): image requests get no partial prefix-cache hit on this model, so every step prefills the whole
        # prompt; capping the history keeps the step time flat (it grew from 0.6 s to 0.8 s over 40 steps).
        while sum(isinstance(m["content"], list) for m in self.messages) > KEPT_TURNS:
            next_turn = next(
                i
                for i, message in enumerate(self.messages)
                if i > 2 and message["role"] == "user"
            )
            del self.messages[2:next_turn]
        seen = 0
        for message in reversed(self.messages):
            for chunk in (
                message["content"] if isinstance(message["content"], list) else []
            ):
                if chunk["type"] == "image_url":
                    seen += 1
                    if seen > KEPT_SCREENSHOTS:
                        chunk.clear()
                        chunk.update({"type": "text", "text": "[screenshot evicted]"})
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 400,
            "chat_template_kwargs": {"enable_thinking": False},
            "tools": tools,
            "tool_choice": "auto",
            "messages": self.messages,
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        }
        content, yielded, self.thinking = "", 0, ""
        pending: dict[int, ToolCall] = {}
        async with client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=self.request(body),
            headers=executor_headers(self.key_variable),
        ) as reply:
            reply.raise_for_status()
            async for raw in reply.aiter_lines():
                payload = sse_payload(raw)
                if not payload:
                    continue
                elif payload == "[DONE]":
                    break
                else:
                    data = json.loads(payload)
                    self.usage = data.get("usage") or self.usage
                    choices = data.get("choices", [])
                if not choices or choices[0].get("index", 0) != 0:
                    continue
                else:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    self.thinking += delta.get("reasoning_content") or ""
                if not yielded and (pending or delta.get("tool_calls")):
                    for fragment in delta.get("tool_calls") or []:
                        part = ToolCallDelta.model_validate(fragment)
                        part.merge_into(pending)
                    if choice.get("finish_reason") in ("stop", "tool_calls"):
                        break
                    elif choice.get("finish_reason"):
                        raise ValueError("Incomplete tool call stream")
                    else:
                        continue
                else:
                    content += delta.get("content") or ""
                calls = TOOL_CALL.findall(content.split("</think>")[-1])
                while yielded < min(len(calls), CALLS_PER_STEP):
                    call = "<function={}>{}</function>".format(*calls[yielded])
                    yielded += 1
                    yield self.from_pixels(parse_tool_call(call)), call
                if yielded == CALLS_PER_STEP:
                    break
            else:
                if pending:
                    raise ValueError("Tool call stream ended without a finish marker")
        if pending:
            indices = sorted(pending)[:CALLS_PER_STEP]
            batch = [pending[i] for i in indices]
            identifiers = {call.id for call in batch}
            if indices != list(range(len(indices))):
                raise ValueError("Missing tool call index")
            elif "" in identifiers or len(identifiers) != len(batch):
                raise ValueError("Missing or duplicate tool call ID")
            else:
                actions = [
                    self.from_pixels(call.action(EXECUTOR_PARAMETERS)) for call in batch
                ]
            for action, call in zip(actions, batch):
                yield action, call.model_dump()
        elif not yielded:
            raise ValueError(f"no tool call in the reply: {content[:200]!r}")

    async def ask_model(
        self,
        client: httpx.AsyncClient,
        task: str,
        history: list[str],
        outcome: str,
        shot: bytes,
        review: ClickReview | None = None,
        note: str = "",
    ):
        image = data_url(shot)
        if STYLE == "tools":
            async with aclosing(
                self.ask_tools_model(client, task, outcome, image)
            ) as stream:
                async for action, call in stream:
                    yield action, call
            return
        text = await self.step_text(task, history) + note
        pending, yielded, done = "", 0, None
        # A type or append line and the lines of its text after it, until the next command.
        held: list[str] = []
        question: list[str] = []
        fenced = False
        try:
            if review is not None:
                proposed = (
                    [
                        (
                            round(x * self.image_size[0] / 1000),
                            round(y * self.image_size[1] / 1000),
                        )
                        for x, y in review.proposal
                    ]
                    if self.pixel_coordinates
                    else review.proposal
                )
                text += (
                    f"\nProposed clicks {proposed} have NOT been executed. Reconsider them. "
                    "Image 1 is the latest full screen. Images 2 and 3 show the last click location "
                    "before and after the previous step. Use only image 1 for coordinates. "
                    "Respect explicit repetitions. If the requested result is already visible, finish. "
                    "Otherwise correct the action. A visual change alone does not prove success."
                )
                image = (
                    image,
                    data_url(review.crop(review.before)),
                    data_url(review.crop(shot)),
                )
            else:
                pass
            async with aclosing(self.deltas(client, image, text)) as deltas:
                async for delta in deltas:
                    pending += delta
                    while (
                        done is None
                        and "\n" in pending
                        and (held or question or yielded < MAX_LINES)
                    ):
                        line, _, pending = pending.partition("\n")
                        fence = line.strip().startswith("```")
                        if question:
                            if is_command(line, in_text=True) or fence:
                                message = "\n".join(question).rstrip()
                                yield self.read_action(message), message.strip()
                                return
                            else:
                                question.append(line.rstrip())
                                continue
                        if (
                            held
                            and not is_command(line, in_text=True)
                            and not (fenced and fence)
                        ):
                            held.append(line.rstrip())
                            continue
                        elif held:
                            yield self.read_text(held)
                            held = []
                            if yielded == MAX_LINES:
                                return
                        fenced = fenced or fence
                        if (
                            is_command(line)
                            and line.strip().strip("`").split(" ", 1)[0] == "done"
                        ):
                            # Note (Jiaxin Deng): done ends the step, so every later line belongs to its answer (a read-out
                            # paragraph); acting on the first line alone cut such answers short.
                            done = line
                        elif line.strip(" `").split(" ", 1)[0] == "question":
                            yielded += 1
                            question = [line]
                        elif line.strip(" `").split(" ", 1)[0] in ("type", "append"):
                            yielded += 1
                            held = [line]
                        elif is_command(line):
                            yielded += 1
                            yield self.read_action(line), line.strip()
                    if yielded == MAX_LINES and not held and not question:
                        return
        except (httpx.HTTPError, anthropic.APIError):
            # A reply cut off after its done line still has that answer.
            if done is None:
                raise
        if question:
            if not is_command(pending, in_text=True) and not pending.strip().startswith(
                "```"
            ):
                question.append(pending)
            else:
                pass
            message = "\n".join(question).rstrip()
            yield self.read_action(message), message.strip()
            return
        if held:
            if not is_command(pending, in_text=True):
                held.append(pending)
                pending = ""
            yield self.read_text(held)
        if done is not None:
            answer = (
                (parse_action(done)["answer"] + "\n" + pending)
                .strip()
                .removesuffix("```")
                .strip()
            )
            yield {"action": "done", "answer": answer}, (
                done.strip() + "\n" + pending
            ).strip()
        elif is_command(pending) and yielded < MAX_LINES:
            yield self.read_action(pending), pending.strip()

    async def ask_for_action(
        self,
        client: httpx.AsyncClient,
        task: str,
        history: list[str],
        outcome: str,
        shot: bytes,
        review: ClickReview | None = None,
    ):
        """ask_model, asked once more when the reply has no action."""
        # Note (Jiaxin Deng): at temperature 0 the same request likely gets the same empty reply, so the second one
        # adds a note. It is not in the history, so later steps never see it.
        for note in ("", NO_ACTION_NOTE):
            answered = False
            reply = self.ask_model(client, task, history, outcome, shot, review, note)
            async with aclosing(reply) as stream:
                async for action, call in stream:
                    answered = True
                    yield action, call
            if answered or self.stopped.is_set():
                return

    async def step_text(self, task: str, history: list[str]) -> str:
        controls = "".join(
            f"#{number} {entry['role']} {entry['name']}{entry.get('state', '')}\n"
            for number, entry in enumerate(self.table, 1)
        )
        notes = "".join(f"[{label}] {text}\n" for label, text in self.notes)
        if self.unnoted:
            # Not in the history: a title that changes after every click would fill it.
            titles = ", ".join(
                f"[{title}]" for title in list(self.unnoted.values())[-3:]
            )
            notes += (
                f"NOT NOTED: you left {titles} without a note. If the request needs facts from there, go back and note them "
                "in the same reply as the action that leaves it again\n"
            )
        return (
            f"Request: {self.clarified_task(task)}\n{await self.tabs.describe()}\n{controls and 'Controls:' + chr(10) + controls}"
            f"{'Notes:' + chr(10) + (notes or 'none' + chr(10)) if NOTES else ''}Actions already done for what the user now says:\n"
            + ("\n".join(history[-12:]) or "none")
        )

    async def step_request(self, task: str, history: list[str], shot: bytes) -> dict:
        """The body a line-style step sends; prefill and claim use it, so they follow any change of layout."""
        text = await self.step_text(task, history)
        return self.request(
            line_body(self.model, data_url(shot), text, self.line_system_prompt())
        )

    async def deltas(
        self,
        client: httpx.AsyncClient,
        image: LineImages,
        text: str,
    ):
        """Streams the reply text of either an OpenAI-compatible server or Claude."""
        if self.model.startswith("claude-"):
            assert isinstance(image, str)
            system = self.line_system_prompt()
            params = dict(
                model=self.model,
                max_tokens=LINE_MAX_TOKENS,
                system=system,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": image.split(",", 1)[1],
                                },
                            },
                            {"type": "text", "text": text},
                        ],
                    }
                ],
            )
            if self.model.startswith("claude-sonnet"):
                params.update(
                    thinking={"type": "between_tools"}, output_config={"effort": "low"}
                )
            elif self.model.startswith("claude-haiku"):
                params["thinking"] = {"type": "disabled"}
            else:
                params.update(max_tokens=4000, output_config={"effort": "low"})
            for attempt in range(3):
                started = False
                try:
                    async with self.claude.messages.stream(**params) as stream:
                        async for delta in stream.text_stream:
                            started = True
                            yield delta
                    return
                except (anthropic.APIConnectionError, anthropic.InternalServerError):
                    # A dropped connection mid-reply cannot be resumed; one that dropped before any text is retried.
                    if started or attempt == 2:
                        raise
                    await asyncio.sleep(0.5)
        body = self.request(
            line_body(self.model, image, text, self.line_system_prompt())
        )
        if DRAFT and self.prefill:
            draft = self.prefill.take(body)
            self.used_draft = bool(draft)
            for raw in draft:
                for content in self.read_chunk(raw):
                    yield content
            if draft:
                return
        async with client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=body,
            headers=executor_headers(self.key_variable),
        ) as reply:
            reply.raise_for_status()
            async for raw in reply.aiter_lines():
                for content in self.read_chunk(raw):
                    yield content

    def read_chunk(self, raw: str) -> list[str]:
        payload = sse_payload(raw)
        if not payload.startswith("{"):
            return []
        else:
            data = json.loads(payload)
        self.usage = data.get("usage") or self.usage
        return [
            choice["delta"].get("content") or "" for choice in data.get("choices", [])
        ]

    def read_text(self, lines: list[str]) -> tuple[dict, str]:
        while len(lines) > 1 and not lines[-1].strip(" `"):
            lines.pop()
        action = self.read_action(lines[0])
        text = "\n".join([action["text"], *lines[1:]])
        action["text"] = text.lstrip("\n") if action["action"] == "type" else text
        # no_effect takes three spaces in the history for the start of a note.
        return action, "\n".join(" ".join(line.split()) for line in lines).strip()

    def read_action(self, line: str) -> dict:
        try:
            return self.from_pixels(parse_action(line))
        except (ValueError, IndexError, AttributeError):
            # Note (Jiaxin Deng): a malformed line ("scroll DY", "click the Send button") used to raise and end the whole
            # task; as a failed step the model sees it and rewrites the line.
            return {"action": "unreadable"}

    def from_pixels(self, action: dict) -> dict:
        if self.pixel_coordinates:
            if "x" in action:
                action.update(
                    x=pixel_to_grid(action["x"], self.image_size[0]),
                    y=pixel_to_grid(action["y"], self.image_size[1]),
                )
            else:
                pass
            if "to_x" in action:
                action.update(
                    to_x=pixel_to_grid(action["to_x"], self.image_size[0]),
                    to_y=pixel_to_grid(action["to_y"], self.image_size[1]),
                )
            else:
                pass
        else:
            pass
        return action

    def resolve_control(self, action: dict, entry: dict, fence) -> None:
        left, top, right, bottom = entry["rect"]
        width, height = fence.size if MACOS else self.page.mouse.size
        action.update(
            element=entry["name"],
            x=round((left + right) / 2 / width * 1000),
            y=round((top + bottom) / 2 / height * 1000),
        )

    async def snap(self, action: dict) -> None:
        """Moves a click that misses its named control onto the nearest control with that name, within SNAP_RADIUS_PX."""
        words = name_words(action.get("element", ""))
        if not words:
            return
        kind = name_kind(action["element"])
        x, y = self.pixel(action)
        try:
            target = await self.page.evaluate(DESCRIBE_JS, [x, y, kind])
            named = hits_named(words, target)
            if named and (target is None or target["kind"]):
                return
            centre = await self.page.evaluate(
                SNAP_JS, [x, y, words, SNAP_RADIUS_PX, kind]
            )
            # A control drawn as one kind and written as another (a link styled as a button) answers to no kind.
            # Note (Jiaxin Deng): never across kinds off a control already hit; a wrong snap opens a link, a miss costs a retry.
            if (
                centre is None
                and kind
                and not named
                and not (target and target["control"])
            ):
                centre = await self.page.evaluate(
                    SNAP_JS, [x, y, words, SNAP_RADIUS_PX, ""]
                )
        except PlaywrightError:
            return
        if centre:
            action.update(
                x=round(centre[0] / self.image_size[0] * 1000),
                y=round(centre[1] / self.image_size[1] * 1000),
            )

    async def is_risky(self, action: dict) -> bool:
        command = browser_command(action)
        if command in ("close", "reload"):
            # Note (Jiaxin Deng): without a target, closing a second tab would be asked about as a repeat of the first.
            action["target"] = self.page.url
        else:
            pass
        if command == "reload":
            return self.page in self.tabs.submitted
        elif command == "close":
            try:
                # Note (Jiaxin Deng): the only tab is not closed anyway, so there is nothing to ask.
                return bool(self.tabs.others) and await self.answered(
                    has_edits(self.page)
                )
            except PlaywrightError:
                return True
        else:
            pass
        named = bool(
            RISKY.search(str(action.get("element", "")))
            or RISKY_KEY.search(str(action.get("key", "")).replace(" ", ""))
        )
        activates = presses_focused(action)
        # Note (Jiaxin Deng): the model reaches Send with Tab then Enter, which sent mail unconfirmed in the browser;
        # on Windows the focused control's name is all there is to judge by.
        if DESKTOP and (MACOS or not activates):
            return named
        elif (
            action["action"] not in ("click", "double_click", "drag") and not activates
        ):
            return named
        try:
            label, posts, disabled = await self.read_target(action, activates)
        except PlaywrightError:
            # A page in the middle of a navigation cannot be read; asking is the safe answer.
            return True
        if label.strip():
            action["target"] = " ".join(label.split())[:60]
        if disabled:
            # Note (Jiaxin Deng): pressing a disabled Send does nothing, so it must not count as sent; a pixel check
            # cannot tell, as a real send that only adds one line of text looked unchanged and was sent again.
            action["disabled"] = True
        return named or posts or bool(RISKY.search(label))

    async def innermost(self, *point: float) -> ElementHandle | None:
        """The element at a point, or with the focus, inside shadow roots and frames, which may be another site's."""
        try:
            async with asyncio.timeout(None) as limit:
                frame = self.page
                while True:
                    handle = await frame.evaluate_handle(INNERMOST_JS, list(point))
                    element = handle.as_element()
                    inner = element and await element.content_frame()
                    if not inner:
                        return element
                    if point:
                        left, top = await element.evaluate(
                            "f=>{const r=f.getBoundingClientRect();return [r.x+f.clientLeft,r.y+f.clientTop]}"
                        )
                        point = (point[0] - left, point[1] - top)
                    frame = inner
                    # A frame whose site has not answered yet can be read only once it has.
                    limit.reschedule(asyncio.get_running_loop().time() + 1)
        except TimeoutError:
            raise PlaywrightError("The frame did not answer") from None

    async def read_pressed(self, script: str, *point: float) -> list:
        """What script reads from the element at a point, or the one with the focus."""
        found = await self.page.evaluate(
            f"([x,y])=>{{const e=({INNERMOST_JS})([x,y]);return e?.matches('iframe,frame')?null:({script})(e)}}",
            list(point),
        )
        if found is None:
            element = await self.innermost(*point)
            found = await element.evaluate(script) if element else ["", False, False]
        return found

    async def read_target(
        self, action: dict, activates: bool
    ) -> tuple[str, bool, bool]:
        """The label of the control the action presses, whether it submits a POST form, and whether it is disabled."""
        if DESKTOP:
            return await self.page.focused_label(), False, False
        elif not activates:
            points = [list(self.pixel(action))]
            if action["action"] == "drag":
                points.append(
                    [
                        action["to_x"] / 1000 * self.image_size[0],
                        action["to_y"] / 1000 * self.image_size[1],
                    ]
                )
            else:
                pass
            targets = [
                await self.read_pressed(
                    f"e=>{{{PRESSED_JS}const b=up(e,'{BUTTONS}')||made(e);return [t(b),false,!!b&&b.matches(':disabled')]}}",
                    *point,
                )
                for point in points
            ]
            return next(
                (entry for entry in targets if RISKY.search(entry[0])),
                next((entry for entry in targets if entry[0].strip()), targets[0]),
            )
        else:
            # Enter or Space presses a focused button; Enter in a text input also submits its form, through its submit button.
            key = str(action.get("key", "enter")).lower()
            enter = "enter" in key or "return" in key
            return await self.read_pressed(
                f"a=>{{{PRESSED_JS}const enter={json.dumps(enter)};const b=up(a,'{BUTTONS}')||made(a);"
                f"const submits=a?.form&&(a.matches('{SUBMITS}')||enter&&a.matches('{TEXT_INPUTS}'));"
                f"const f=submits&&a.form;const s=f&&!a.matches('{SUBMITS}')&&f.querySelector('{SUBMITS}');"
                "return [t(s)||t(b),!!f&&f.method.toLowerCase()==='post',!!(s||b)&&(s||b).matches(':disabled')]}",
            )

    async def allowed(self, action: dict, target, focus=None) -> bool:
        """Gate both routed actions and streamed actions, including after a confirmation."""
        await self.may_act.wait()
        if self.stopped.is_set():
            return False
        hits = await self.page.action_hits(target, action) if MACOS else ()
        risky_hit = next(
            (entry for entry in hits if entry and RISKY.search(entry[1])), None
        )
        hit = risky_hit or next((entry for entry in hits if entry), None)
        sensitive = await self.is_risky(action) or risky_hit is not None
        if sensitive:
            prompt = {**action, "target": hit[1]} if hit and hit[1] else action
            if any(same_target(done, action) for done in self.irreversible):
                prompt = {**prompt, "again": True}
            if not await self.confirm(prompt):
                await self.emit({"type": "declined", "action": action})
                return False
        await self.may_act.wait()
        if self.stopped.is_set():
            return False
        if (
            MACOS
            and sensitive
            and not self.page.same_hits(
                target, hits, await self.page.action_hits(target, action)
            )
        ):
            raise PlaywrightError("The confirmation target changed")
        if DESKTOP and self.page.foreground() != target:
            raise PlaywrightError("Foreground window changed; action cancelled")
        if (
            MACOS
            and (
                sensitive
                or action["action"]
                in ("type", "type_text", "key", "press_key", "enter")
            )
            and self.page.focus(target) != focus
        ):
            raise PlaywrightError("Keyboard focus changed; action cancelled")
        self.approved_desktop_hits = hits if MACOS else None
        if sensitive and not action.get("disabled"):
            self.irreversible.append(action)
        return True

    async def answered(self, reading: Awaitable):
        """A read of the page, given up after a second: a page that is opening a site that does not answer never returns."""
        try:
            return await asyncio.wait_for(reading, timeout=1)
        except asyncio.TimeoutError:
            raise PlaywrightError("The page did not answer") from None

    async def held(self, script: str) -> JSHandle | None:
        """What a script reads from the page, kept in the page until release; None while the page cannot be read."""
        try:
            handle = await self.answered(self.page.evaluate_handle(script))
        except PlaywrightError:
            return None
        self.handles.append(handle)
        return handle

    async def release(self) -> None:
        if self.focus_read is not None:
            self.focus_read.cancel()
        handles, self.handles = self.handles, []
        for handle in handles:
            try:
                await self.answered(handle.dispose())
            except PlaywrightError:
                pass

    @asynccontextmanager
    async def reading(self):
        try:
            yield
        finally:
            await self.release()

    async def focused(self) -> JSHandle | None:
        """The page's focused element, or None while the page cannot be read."""
        return await self.held("document.activeElement")

    def read_focus(self) -> asyncio.Task | None:
        """Starts reading the focused element. Only typing waits for it: a page that a click is leaving answers late."""
        if DESKTOP:
            return None
        if self.focus_read is not None:
            self.focus_read.cancel()
        self.focus_read = asyncio.create_task(self.focused())
        return self.focus_read

    async def left_field(self, focus_read: asyncio.Task | None) -> bool:
        """Whether the text field that had the focus has lost it; focus moving into a first field is no harm."""
        focused = await focus_read if focus_read is not None else None
        if focused is None:
            return False
        try:
            return not await self.answered(
                self.page.evaluate(
                    "e=>e===document.activeElement||!(e.isContentEditable||e.matches('input,textarea'))",
                    focused,
                )
            )
        except PlaywrightError:
            # The element went away with its page.
            return True

    async def laid_out(self) -> JSHandle | None:
        """The page's controls and their places, or None while the page cannot be read."""
        return await self.held(LAYOUT_JS)

    async def place(
        self, layout: JSHandle | None, points: list, eased: bool
    ) -> bool | None:
        """Whether the controls the model aimed at are in place: False if one is elsewhere or another one by now, as a row
        of a list looks the same when the rows move up; None if there is nothing to tell by, and the pixels decide.
        """
        if layout is None:
            return None
        try:
            return await self.answered(
                self.page.evaluate(IN_PLACE_JS, [layout, points, eased])
            )
        except PlaywrightError:
            # The layout went away with its page.
            return None

    def listed_place(self, action: dict, target) -> bool | None:
        """Whether the listed control a macOS action was aimed at by coordinates is in place; None if it aimed at none."""
        x, y = (action[k] / 1000 * size for k, size in zip("xy", target.size))
        under = [
            control
            for control in self.table
            for left, top, right, bottom in [control["rect"]]
            if left <= x < right and top <= y < bottom
        ]
        if not under:
            return None
        control = min(
            under,
            key=lambda c: (c["rect"][2] - c["rect"][0]) * (c["rect"][3] - c["rect"][1]),
        )
        return bool(self.page.in_place(target, control, action))

    async def moved_on(
        self, shot: bytes, action: dict, target, focused, layout, aim, again, acted
    ) -> bool:
        """Whether the page has changed where the action lands since shot, or since focused had the focus.
        again: the step before was skipped. acted: the reply has done actions before this one.
        """
        points = [self.pixel(action)] if "x" in action else []
        if action["action"] == "drag":
            points.append(self.pixel({"x": action["to_x"], "y": action["to_y"]}))
        # 96 points of the display: its screenshot is 1280 px wide whatever its size, so text on a large one is tiny.
        box_px = 96 * self.image_size[0] / target.size[0] if MACOS else 96
        while True:
            if not points:
                moved = await self.left_field(focused)
            else:
                fresh = await (
                    self.page.screenshot(target=target) if MACOS else self.screenshot()
                )
                changed = any(changed_under(shot, fresh, p, box_px) for p in points)
                if MACOS:
                    place = self.listed_place(action, target)
                else:
                    place = await self.place(
                        layout, list(zip([aim, *points[1:]], points)), again or acted
                    )
                # A control that never stops moving would be skipped at every look. On the look after a skip, pixels
                # that change around a control that is itself in place are its animation.
                moved = place is False or (changed and not (again and place))
            if self.may_act.is_set():
                return moved
            # The user began to speak during the check: hold the action, then look at the page as it is by now.
            await self.may_act.wait()

    def pixel(self, action: dict) -> tuple[float, float]:
        return (
            action["x"] / 1000 * self.image_size[0],
            action["y"] / 1000 * self.image_size[1],
        )

    async def enter_text(self, text: str) -> None:
        if DESKTOP or "\n" not in text.rstrip():
            await self.page.keyboard.type(text)
        else:
            # Note (Jiaxin Deng): typing a line break presses Enter, which sends a chat message without a confirmation.
            await self.page.keyboard.insert_text(text)

    async def mark(self, point: tuple[float, float] | None) -> None:
        try:
            await self.page.evaluate(MARK_JS, list(point) if point else [None, None])
        except PlaywrightError:
            # The click may have started a navigation; the new page has no mark to clear or place.
            pass

    async def execute(self, action: dict) -> None:
        kind = action["action"]
        if CLICK_MARK:
            await self.mark(None)
        if kind == "goto":
            before = self.page.url
            try:
                await self.page.goto(
                    action["url"], wait_until="domcontentloaded", timeout=15000
                )
            except PlaywrightError:
                if self.page.url == before:
                    await self.stop_loading()
                else:
                    pass
                raise
        elif kind == "click":
            await self.page.mouse.click(*self.pixel(action))
            if CLICK_MARK:
                await self.mark(self.pixel(action))
        elif kind == "double_click":
            await self.page.mouse.dblclick(*self.pixel(action))
            if CLICK_MARK:
                await self.mark(self.pixel(action))
        elif kind == "drag":
            start_x, start_y = self.pixel(action)
            end_x = action["to_x"] / 1000 * self.image_size[0]
            end_y = action["to_y"] / 1000 * self.image_size[1]
            if DESKTOP:
                await self.page.mouse.drag(start_x, start_y, end_x, end_y)
            else:
                step_x = 4 if end_x >= start_x else -4
                step_y = 4 if end_y >= start_y else -4
                await self.page.mouse.move(start_x, start_y)
                try:
                    await self.page.mouse.down()
                    await self.page.mouse.move(
                        start_x + step_x, start_y + step_y, steps=2
                    )
                    await self.page.mouse.move(end_x, end_y, steps=16)
                except asyncio.CancelledError:
                    # Sent but not waited for, as a page busy in a script must not hold up the stop.
                    asyncio.gather(self.page.mouse.up(), return_exceptions=True)
                    raise
                except PlaywrightError:
                    await self.page.mouse.up()
                    raise
                await self.page.mouse.up()
        elif kind == "type":
            if not DESKTOP:
                await self.page.keyboard.press("ControlOrMeta+a")
            await self.enter_text(action["text"])
        elif kind == "append":
            if DESKTOP:
                await self.page.keyboard.press("Control+End")
            else:
                # Control+End does not move the caret on a Mac; ArrowRight leaves a selection at its end.
                await self.page.keyboard.press("ControlOrMeta+a")
                await self.page.keyboard.press("ArrowRight")
            await self.enter_text(action["text"])
        elif kind == "enter":
            await self.page.keyboard.press("Enter")
        elif kind == "select":
            # Native dropdown popups are not part of a page screenshot, so the model cannot click an option.
            x, y = self.pixel(action)
            element = await self.innermost(x, y)
            select = (
                element
                and (
                    await element.evaluate_handle("e=>e.closest('select')")
                ).as_element()
            )
            if select is None:
                shown_x, shown_y = (
                    (round(x), round(y))
                    if self.pixel_coordinates
                    else (action["x"], action["y"])
                )
                raise PlaywrightError(
                    f"no dropdown at ({shown_x}, {shown_y}); use the position of the dropdown itself"
                )
            labels = await select.evaluate("e=>[...e.options].map(o=>o.label)")
            wanted = action["option"].lower()
            match = next((label for label in labels if label.lower() == wanted), None)
            if match is None:
                # Note (Jiaxin Deng): the transcript "赛道选Training。" made Qwen write "Training.", and it repeated
                # that failed select until the run timed out.
                bare = wanted.rstrip(".。")
                # Note (Jiaxin Deng): Qwen also wrote the dropdown's label before the option ("Track Training") and repeated that failed select nine times.
                names = await select.evaluate(OWN_NAMES_JS)
                named = [
                    bare.removeprefix(name.lower()).lstrip(" :：") for name in names
                ]
                match = next(
                    (
                        label
                        for option in [bare, *filter(None, named)]
                        for label in labels
                        if label.lower().rstrip(".。") == option
                    ),
                    None,
                )
            if match is None:
                raise PlaywrightError(
                    f"no option {action['option']!r}; the options are {labels}"
                )
            await select.select_option(label=match)
        elif kind == "scroll":
            await self.page.mouse.wheel(0, action["dy"])
        elif kind == "key" and (command := browser_command(action)):
            try:
                await getattr(self.tabs, command)()
            except PlaywrightTimeoutError:
                await self.stop_loading()
                raise
        elif kind == "key":
            await press_shortcut(self.page, action["key"])
        elif kind == "hold":
            keys = [
                HOLD_NAMES.get(key.lower()) or normalize_shortcut(key, desktop=DESKTOP)
                for key in action["key"].split("+")
            ]
            await self.hold(keys, action["ms"])
        elif kind == "wait":
            await self.wait_still()
        elif kind == "open_app":
            await self.page.open_app(action["name"])
        elif kind == "tab":
            if not 1 <= action["index"] <= len(self.tabs.pages):
                raise PlaywrightError(
                    f"no tab {action['index']}; {await self.tabs.describe()}"
                )
            self.tabs.index = action["index"] - 1
            await self.page.bring_to_front()
        else:
            raise ValueError(f"unknown action {kind}")

    async def hold(self, keys: list[str], ms: int) -> None:
        if not 0 < ms <= MAX_HOLD_MS:
            raise PlaywrightError(f"hold takes 1 to {MAX_HOLD_MS} milliseconds")
        keyboard, down = self.page.keyboard, []
        try:
            for key in keys:
                down.append(key)
                await keyboard.down(key)
            await asyncio.sleep(ms / 1000)
        finally:
            # Sent but not waited for on a stop, as a page busy in a script must not hold it up.
            releases = asyncio.gather(
                *(keyboard.up(key) for key in down), return_exceptions=True
            )
        await asyncio.shield(releases)

    async def wait_still(self) -> None:
        """Waits until the screen stops moving (the opponent's turn is over), between 0.5 s and 3 s."""
        if not DESKTOP:
            await asyncio.sleep(1.5)
            return
        await asyncio.sleep(0.5)
        last = ScreenSample(await self.screenshot())
        for _ in range(10):
            await asyncio.sleep(0.25)
            shot = last.next_sample(await self.screenshot())
            # Note (Jiaxin Deng): a fight's particles alone move 0.4-0.5 between two shots; an attack moves 2 or more.
            if looks_same(shot, last, 1.5):
                return
            last = shot

    @asynccontextmanager
    async def prefilling(self, client: httpx.AsyncClient):
        if PREFILL and STYLE == "line" and not DESKTOP and not self.claude:
            self.prefill = FramePrefill(self.base_url, client, self.key_variable)
        try:
            yield
        finally:
            if self.prefill:
                self.prefill.close()

    async def screen_note(
        self,
        sample: ScreenSample,
        previous: ScreenSample | None,
        history: list[str],
        clicked_at: tuple[int, int] | None,
        last_batch: Sequence[tuple[int, int]],
        repetitions: int,
    ) -> str:
        """no_effect's note, naming the focused text field when the no-effect click landed on it."""
        if self.load_stopped and history:
            return STOPPED_NOTE
        note = no_effect(sample, previous, history, pixels=self.pixel_coordinates)
        if note and not DESKTOP and self.tabs.opening:
            return note.split(":")[0] + OPENING_NOTE
        if (
            note
            and clicked_at
            and await self.page.evaluate(FOCUSED_FIELD_JS, list(clicked_at))
        ):
            note += FIELD_NOTE
        elif (
            note
            and DESKTOP
            and NOTES
            and self.metrics
            and self.metrics[-1].action["action"] == "click"
        ):
            note += OPEN_NOTE
        if history and repetitions >= REPEATED_BATCHES:
            count = sequence_feedback(previous, sample, last_batch, repetitions)
            return f"{note} {count}" if note else count
        return note

    async def settle(
        self,
        task: str,
        history: list[str],
        previous_shot: ScreenSample | None,
        clicked_at: tuple[int, int] | None,
        last_batch: Sequence[tuple[int, int]] = (),
        repetitions: int = 0,
    ) -> None:
        """Waits SETTLE_S after a pointer action or browser submission, prefilling an early frame meanwhile."""
        deadline = time.perf_counter() + SETTLE_S
        if self.prefill:
            await asyncio.sleep(PREFILL_AT_S)
            shot = await self.screenshot()
            sample = (
                previous_shot.next_sample(shot)
                if previous_shot is not None
                else ScreenSample(shot)
            )
            note = await self.screen_note(
                sample, previous_shot, history, clicked_at, last_batch, repetitions
            )
            seen = history[:-1] + [f"{history[-1]}   {note}"] if note else history
            self.prefill.warm(await self.step_request(task, seen, shot))
        await asyncio.sleep(max(0, deadline - time.perf_counter()))

    async def run(self, task: str) -> str | None:
        """Runs until done, the step cap, or cancellation. The caller cancels this coroutine to interrupt."""
        dispatched = 0
        pattern: list[tuple[int, int, str | tuple]] = []
        click_context = None
        self.expected_clicks = ()
        history: list[str] = []
        screen_action_history_indices: list[int] = []
        communication_history_count = 0
        previous_shot = None
        review = None
        review_context = None
        unconfirmed_done = False
        review_enabled = (
            REVIEW_REPEAT and STYLE == "line" and not self.claude and MAX_STEPS >= 3
        )
        clicked_at = None
        outcome = ""
        guessed = ""
        noted_page, label, looked_at_metric = None, "", 0
        last_batch: list[tuple[int, int]] = []
        repetitions = 0
        last_fence = None
        action_id = 0
        last_screen_action_id = None
        last_screen_history_index: int | None = None
        last_screen_tool_id: str | None = None
        if self.http is not None:
            client_context = nullcontext(self.http)
        else:
            client_context = httpx.AsyncClient(timeout=60)
        async with client_context as client, self.prefilling(client), self.reading():
            needs_settle = False
            skipped_step, skips = None, 0
            for step in range(MAX_STEPS):
                if step and self.may_act.is_set():
                    await self.emit(
                        {
                            "type": "phase",
                            "phase": "verifying" if self.metrics else "observing",
                        }
                    )
                else:
                    pass
                screen_history = (
                    history[: last_screen_history_index + 1]
                    if last_screen_history_index is not None
                    else []
                )
                if needs_settle:
                    await self.settle(
                        task,
                        screen_history,
                        previous_shot,
                        clicked_at,
                        last_batch,
                        repetitions,
                    )
                if not DESKTOP:
                    self.tabs.follow()
                else:
                    pass
                fence = self.page.foreground() if DESKTOP else None
                for _ in range(10):
                    if not MACOS or fence.display_id:
                        break
                    # display 0: the window is still sliding onto a display
                    await asyncio.sleep(0.1)
                    fence = self.page.foreground()
                if MACOS and not fence.display_id:
                    raise PlaywrightError(
                        "The front window is on no display; action cancelled"
                    )
                if MACOS:
                    await self.page.page_ready(fence)
                focus = self.page.focus(fence) if MACOS else None
                # A changed control table invalidates NO EFFECT, but review still needs the before image.
                review_before = (
                    previous_shot.data
                    if review_enabled and step == 1 and previous_shot is not None
                    else None
                )
                if MACOS:
                    self.image_size = fence.image_size
                    screenshot_task = asyncio.create_task(
                        self.page.screenshot(target=fence)
                    )
                    elements_task = asyncio.create_task(self.page.elements(fence))
                    try:
                        shot = await screenshot_task
                        controls = await elements_task
                    finally:
                        for capture_task in (screenshot_task, elements_task):
                            if not capture_task.done():
                                capture_task.cancel()
                            else:
                                pass
                        await asyncio.gather(
                            screenshot_task, elements_task, return_exceptions=True
                        )
                    if self.page.foreground() != fence:
                        repetitions = 0
                        continue
                    else:
                        pass
                    if controls != self.table:
                        previous_shot = None
                    else:
                        pass
                    self.table = controls
                elif DESKTOP and STYLE != "tools":
                    screenshot_task = asyncio.create_task(self.screenshot())
                    elements_task = asyncio.create_task(self.page.elements())
                    try:
                        shot = await screenshot_task
                        controls = await elements_task
                    finally:
                        for capture_task in (screenshot_task, elements_task):
                            if not capture_task.done():
                                capture_task.cancel()
                            else:
                                pass
                        await asyncio.gather(
                            screenshot_task, elements_task, return_exceptions=True
                        )
                    if self.page.foreground() != fence:
                        repetitions = 0
                        continue
                    else:
                        self.table = controls
                else:
                    shot = await self.screenshot()
                if (
                    self.click_count
                    and dispatched
                    and dispatched % self.click_count[1] == 0
                    and click_context == (self.page, fence)
                ):
                    self.expected_clicks = self.expected_round(pattern, fence)
                else:
                    self.expected_clicks = ()
                if review_enabled and step <= 2:
                    context = (self.page, fence if DESKTOP else self.page.url)
                    if step == 0:
                        review_context = context
                    elif context != review_context:
                        review_enabled = False
                        review = None
                    else:
                        pass
                else:
                    pass
                await self.release()
                focused = self.read_focus()
                layout = None if DESKTOP else await self.laid_out()
                if DUMP_DIR:
                    self.dump_index = next(DUMP_COUNTER)
                    Path(DUMP_DIR, f"{self.dump_index:04d}.jpg").write_bytes(shot)
                sample = (
                    previous_shot.next_sample(shot)
                    if previous_shot is not None
                    else ScreenSample(shot)
                )
                # A refreshed accessibility table invalidates the screenshot, not the clicks already issued.
                if fence != last_fence:
                    repetitions = 0
                last_fence = fence
                if note := await self.screen_note(
                    sample,
                    previous_shot,
                    screen_history,
                    clicked_at,
                    last_batch,
                    # A held proposal adds no action. The last round already has its count.
                    0 if review and review.proposal else repetitions,
                ):
                    assert last_screen_history_index is not None
                    screen_action = history[last_screen_history_index]
                    history[last_screen_history_index] += "   " + note
                    result_message = next(
                        (
                            message
                            for message in reversed(self.messages)
                            if last_screen_tool_id is not None
                            and message.get("role") == "tool"
                            and message.get("tool_call_id") == last_screen_tool_id
                        ),
                        None,
                    )
                    if result_message is not None:
                        result_message["content"] += "\n" + note
                    else:
                        outcome += f"\nScreen feedback for {screen_action}: {note}"
                    # Only a step with one successful action can attribute a screen comparison to that action.
                    if last_screen_action_id is not None and note.startswith(
                        "NO EFFECT:"
                    ):
                        await self.emit(
                            {
                                "type": "action_feedback",
                                "action_id": last_screen_action_id,
                                "status": "no_effect",
                                "message": "The screen did not visibly change.",
                            }
                        )
                    else:
                        pass
                self.load_stopped = False
                if (
                    review_enabled
                    and review_before is not None
                    and not self.irreversible
                    # Note (Jinyan): a same-turn done and user messages add history without dispatching actions.
                    and len(self.metrics)
                    + int(unconfirmed_done)
                    + communication_history_count
                    == len(history)
                ):
                    previous = [metric.action for metric in self.metrics]
                    if previous and previous[-1]["action"] == "wait":
                        previous.pop()
                    else:
                        pass
                    if (
                        previous
                        and all(
                            action["action"] == "click"
                            and not action.get("disabled")
                            and 0 <= action["x"] <= 1000
                            and 0 <= action["y"] <= 1000
                            for action in previous
                        )
                        and all(
                            "   FAILED:" not in line and "   UNSURE:" not in line
                            for line in history
                        )
                    ):
                        review = ClickReview(
                            review_before,
                            [(action["x"], action["y"]) for action in previous],
                            expected=(
                                self.expected_clicks
                                if isinstance(self, HasExpectedClicks)
                                else ()
                            ),
                        )
                    else:
                        pass
                else:
                    pass
                previous_shot = sample
                repeats = [
                    history[index]
                    for index in screen_action_history_indices[-SMALL_CHANGE_REPEATS:]
                ]
                recent_screen_actions = repeats[-3:]
                only_small = (
                    len(repeats) == SMALL_CHANGE_REPEATS
                    and len({line.split("   ")[0] for line in repeats}) == 1
                    and all(
                        "   SMALL CHANGE:" in line or "   NO EFFECT:" in line
                        for line in repeats
                    )
                )
                if only_small or (
                    len(recent_screen_actions) == 3
                    and len(set(recent_screen_actions)) == 1
                    and (
                        STOPPED_NOTE in recent_screen_actions[-1]
                        or (
                            "NO EFFECT" in recent_screen_actions[-1]
                            and not (
                                len(self.expected_clicks) == 1
                                and self.metrics[-1].action["action"] == "click"
                            )
                        )
                    )
                ):
                    # Note (Jiaxin Deng): this model does not recover from a no-op by itself; it repeated one click 20 times.
                    await self.emit(
                        {
                            "type": "done",
                            "status": "stuck",
                            "answer": f"Stuck: '{recent_screen_actions[-1].split('   ')[0]}' "
                            + (
                                "opens a page that does not answer."
                                if STOPPED_NOTE in recent_screen_actions[-1]
                                else (
                                    f"was done {SMALL_CHANGE_REPEATS} times and changed little on the screen."
                                    if only_small
                                    else "has no effect."
                                )
                            ),
                        }
                    )
                    return None
                # Read with the screenshot: a click earlier in the reply may have replaced the page the note is about.
                if NOTES:
                    left_page, left_label = noted_page, label
                    title = await self.page.title() or self.page.url
                    # Two pages or windows often share a title, so it only labels the note.
                    if DESKTOP:
                        window = fence.window if MACOS else fence
                        clicked_since = any(
                            metric.action["action"] in ("click", "double_click")
                            for metric in self.metrics[looked_at_metric:]
                        )
                        looked_at_metric = len(self.metrics)
                        # Typing, a timer or a spinner also changes the title, so a new one means another document only
                        # after a click.
                        if (
                            left_page is None
                            or left_page[0] != window
                            or (clicked_since and title != left_label)
                        ):
                            noted_page = (window, title)
                        label = title
                    else:
                        # A link to a section only changes the fragment.
                        noted_page = (self.page, self.page.url.partition("#")[0])
                        label = f"tab {self.tabs.index + 1}: {title}"
                    if (
                        DESKTOP
                        and left_page not in (None, noted_page)
                        and left_page not in self.noted
                    ):
                        # A click or a shortcut that switches windows is only seen afterwards, too late to hold it.
                        self.noted.add(left_page)
                        self.unnoted[left_page] = left_label
                started = time.perf_counter()
                prefilled = (
                    await self.prefill.claim(
                        await self.step_request(task, history, shot)
                    )
                    if self.prefill and not (review and review.proposal)
                    else None
                )
                calls, results = [], []
                batch: list[tuple[int, int]] = []
                communication_results = 0
                last_screen_result = ""
                pending_question = None
                self.usage = {}
                if review is not None and review.proposal:
                    response = self.ask_for_action(
                        client, task, history, outcome, shot, review=review
                    )
                    review = None
                else:
                    response = self.ask_for_action(client, task, history, outcome, shot)
                    if review is not None:

                        async def resolve(click: dict) -> None:
                            if "id" in click:
                                if 1 <= click["id"] <= len(self.table):
                                    self.resolve_control(
                                        click, self.table[click["id"] - 1], fence
                                    )
                                else:
                                    return
                            if not DESKTOP and "x" in click:
                                await self.snap(click)

                        response = review.filter_proposal(response, resolve)
                    else:
                        pass
                async with aclosing(response) as stream:
                    async for action, call in stream:
                        model_ms = (time.perf_counter() - started) * 1000
                        line = (
                            self.tool_line(action, call) if STYLE == "tools" else call
                        )
                        calls.append(call)
                        if step == 0 and len(calls) == 1 and self.drafted:
                            done = await self.drafted
                            if done is not None:
                                # Note (Jiaxin Deng): this frame may already show the draft's action, and would then
                                # call it "NO EFFECT" in the next step.
                                previous_shot = None
                                if action["action"] == "click":
                                    await self.snap(action)
                                needs_settle = done["action"] == "click"
                                clicked_at = self.pixel(done) if needs_settle else None
                                if same_action(action, done):
                                    history.append(line)
                                    results.append(f"{line}   ok")
                                    last_screen_result = results[-1]
                                    last_screen_history_index = len(history) - 1
                                    screen_action_history_indices.append(
                                        last_screen_history_index
                                    )
                                    last_screen_tool_id = (
                                        call["id"] if isinstance(call, dict) else None
                                    )
                                    if action["action"] in ENDS_STEP:
                                        break
                                    started = time.perf_counter()
                                    continue
                                # Note (Jiaxin Deng): this step was planned without the draft's action, so nothing
                                # of it runs and the next one looks at the screen the draft left.
                                history.append(
                                    " ".join(str(value) for value in done.values())
                                )
                                last_screen_history_index = len(history) - 1
                                screen_action_history_indices.append(
                                    last_screen_history_index
                                )
                                last_screen_tool_id = None
                                results.append(
                                    f"{line}   SKIPPED: {history[-1]} was done first, look again"
                                )
                                break
                        if action["action"] in ("progress", "question"):
                            text = action.get("text", "").strip()
                            if not text:
                                raise ValueError(
                                    "The model produced an empty user message"
                                )
                            elif action["action"] == "question":
                                pending_question = text
                                break
                            else:
                                await self.may_act.wait()
                                if self.stopped.is_set():
                                    return None
                                else:
                                    await self.emit(
                                        {
                                            "type": "assistant_message",
                                            "kind": "progress",
                                            "text": text,
                                        }
                                    )
                                history.append(line)
                                communication_history_count += 1
                                results.append("Progress update displayed")
                                communication_results += 1
                                continue
                        entry = None
                        if "id" in action:
                            if not 1 <= action["id"] <= len(self.table):
                                history.append(
                                    f"{line}   FAILED: there is no control #{action['id']}"
                                )
                                results.append(history[-1])
                                action_id += 1
                                await self.emit(
                                    {
                                        "type": "action_feedback",
                                        "action_id": action_id,
                                        "step": step,
                                        "action": action,
                                        "status": "failed",
                                        "message": f"No control #{action['id']} exists on the screen.",
                                    }
                                )
                                break
                            # The control's own name and centre replace anything the model would have guessed.
                            entry = self.table[action.pop("id") - 1]
                            self.resolve_control(action, entry, fence)
                            # Note (Jiaxin Deng): the history names the control. A bare "#3" means another control once the
                            # window changes, and the model then clicked "Add New Tab" a second time.
                            line = f'{entry["role"]} "{entry["name"]}" ({action["action"]})'
                        if action["action"] == "unreadable":
                            history.append(
                                f"{line}   FAILED: not a valid command, write it exactly in one of the forms above"
                            )
                            results.append(history[-1])
                            action_id += 1
                            await self.emit(
                                {
                                    "type": "action_feedback",
                                    "action_id": action_id,
                                    "step": step,
                                    "action": action,
                                    "status": "failed",
                                    "message": "The model produced an invalid action.",
                                }
                            )
                            break
                        if action["action"] == "note":
                            self.noted.add(noted_page)
                            self.unnoted.pop(noted_page, None)
                            if (label, action["text"]) not in self.notes:
                                self.notes.append((label, action["text"]))
                            else:
                                # Without this line the next prompt could be the same, and so could the reply.
                                history.append("note   already under Notes")
                                communication_history_count += 1
                            results.append("note   saved under Notes")
                            communication_results += 1
                            continue
                        # A goto or an open that starts the request leaves nothing worth a note.
                        if (
                            NOTES
                            and (
                                action["action"] == "tab"
                                or (
                                    action["action"] in ("goto", "open_app")
                                    and step > 0
                                )
                            )
                            and noted_page not in self.noted
                        ):
                            self.noted.add(noted_page)
                            history.append(
                                f"{line}   HELD ONCE: you have no note from this {NOTE_PLACE}. Note what the request needs from it, "
                                "then repeat the action; if it has nothing you need, just repeat the action"
                            )
                            results.append(history[-1])
                            break
                        if (
                            step == 0
                            and len(calls) == communication_results + 1
                            and action["action"] == "ignore"
                        ):
                            return IGNORED
                        if (
                            action["action"] == "done"
                            and len(results) > communication_results
                        ):
                            # Note (Jiaxin Deng): a done right after this turn's actions guesses at an unseen screen, so it looks
                            # again first; without this history line the model restarted the request.
                            history.append(
                                "done   NOT CONFIRMED YET: go through every part of the request. If one is not done yet, "
                                "do it now. If this screenshot shows them all done, write done again"
                            )
                            unconfirmed_done = True
                            guessed = action.get("answer") or guessed
                            last_screen_history_index = len(history) - 1
                            break
                        if action["action"] == "done" and not action.get("answer"):
                            # Note (Jiaxin Deng): the answer often comes with the unconfirmed done and the confirming one is bare.
                            action["answer"] = guessed
                        if action["action"] in ("done", "ignore"):
                            event = {
                                "type": "done",
                                "status": (
                                    "completed"
                                    if action["action"] == "done"
                                    else "failed"
                                ),
                                "answer": (
                                    action.get("answer", "")
                                    if action["action"] == "done"
                                    else "The model stopped without completing the task."
                                ),
                            }
                            if self.used_draft is not None:
                                event["drafted"] = self.used_draft
                            await self.emit(event)
                            return action.get("answer")
                        # For the notes about a skipped action: without its coordinates, which a small model copies instead of
                        # aiming on the new screenshot.
                        planned = (
                            f"{action['action']} {action.get('element', '')}".strip()
                        )
                        changed = (
                            f"changed before {planned}, so it was not done; aim again on this screenshot, "
                            "or write done and say so if it is not there any more"
                        )
                        if DESKTOP and self.page.foreground() != fence:
                            history.append(f"SKIPPED: the active window {changed}")
                            results.append(history[-1])
                            action_id += 1
                            await self.emit(
                                {
                                    "type": "action_feedback",
                                    "action_id": action_id,
                                    "step": step,
                                    "action": action,
                                    "status": "skipped",
                                    "message": "The active window changed; the agent must look again.",
                                }
                            )
                            break
                        aim = self.pixel(action) if "x" in action else None
                        if (
                            not DESKTOP
                            and action["action"] in ("click", "double_click")
                            and "x" in action
                        ):
                            # Note (Jiaxin Deng): DeepSeek often lands just beside what it names (the li around a link, the
                            # message box above Send).
                            await self.snap(action)
                        action_id += 1
                        pixel = self.pixel(action) if "x" in action else None
                        desktop_point = (
                            fence.point(action["x"], action["y"])
                            if MACOS
                            and pixel is not None
                            and all(0 <= action[axis] <= 1000 for axis in ("x", "y"))
                            else None
                        )
                        pixel_end = None
                        desktop_end_point = None
                        if action["action"] == "drag":
                            pixel_end = self.pixel(
                                {"x": action["to_x"], "y": action["to_y"]}
                            )
                            if MACOS and all(
                                0 <= action[axis] <= 1000 for axis in ("to_x", "to_y")
                            ):
                                desktop_end_point = fence.point(
                                    action["to_x"], action["to_y"]
                                )
                                pixel_end = fence.image_point(desktop_end_point)
                            else:
                                pass
                        else:
                            pass
                        if MACOS:
                            if action["action"] == "scroll":
                                desktop_point = self.page.pointer_position(fence)
                            else:
                                pass
                            pixel = (
                                fence.image_point(desktop_point)
                                if desktop_point is not None
                                else None
                            )
                        else:
                            pass
                        # Emit before the final gate so notifying the UI cannot weaken the focus or confirmation checks.
                        await self.emit(
                            {
                                "type": "action_started",
                                "action_id": action_id,
                                "step": step,
                                "action": action.copy(),
                                "px": pixel,
                                "px_end": pixel_end,
                                "desktop_point": desktop_point,
                                "desktop_end_point": desktop_end_point,
                            }
                        )
                        # On a Mac, a listed control is checked as it is pressed, and a capture is too slow (60-120 ms) to
                        # take before every later action of a reply.
                        aimed = action["action"] in AIMED and "x" in action
                        if MACOS:
                            pressed = entry is not None and action["action"] != "drag"
                            recheck = (
                                aimed
                                and not pressed
                                and len(results) == communication_results
                            )
                        else:
                            typed = action["action"] in (
                                "type",
                                "append",
                            ) or presses_focused(action)
                            recheck = not DESKTOP and (aimed or typed)
                        fresh_look = skipped_step == step - 1
                        if recheck and aimed and len(results) > communication_results:
                            # This reply's earlier actions have redrawn the page themselves.
                            shot = await self.screenshot()
                        try:
                            if not await self.allowed(action, fence, focus):
                                return None
                        except PlaywrightError:
                            # Nothing was done yet, so look once more before giving the request up.
                            if skipped_step == step - 1:
                                raise
                            skipped_step = step
                            history.append(
                                f"SKIPPED: the window or the keyboard focus {changed}"
                            )
                            results.append(history[-1])
                            await self.emit(
                                {
                                    "type": "action_feedback",
                                    "action_id": action_id,
                                    "action": action,
                                    "status": "skipped",
                                    "message": history[-1],
                                }
                            )
                            break
                        moved = recheck and await self.moved_on(
                            shot,
                            action,
                            fence,
                            focused,
                            layout,
                            aim,
                            fresh_look,
                            len(results) > communication_results,
                        )
                        if MACOS and aimed and not pressed and not recheck:
                            moved = self.listed_place(action, fence) is False
                        else:
                            pass
                        if self.stopped.is_set():
                            return None
                        if moved:
                            # The step was planned on a screenshot the page no longer matches where it would click.
                            if self.irreversible and self.irreversible[-1] is action:
                                self.irreversible.pop()
                            skips = skips + 1 if skipped_step == step - 1 else 1
                            skipped_step = step
                            if skips == SKIPS_IN_A_ROW:
                                # Each new look was out of date in its turn, as on a list that keeps loading. Acting on
                                # one of them anyway would press whatever is there by then.
                                raise PlaywrightError(
                                    f"The screen keeps changing where {planned} would land; it was not done"
                                )
                            history.append(f"SKIPPED: the screen {changed}")
                            results.append(history[-1])
                            await self.emit(
                                {
                                    "type": "action_feedback",
                                    "action_id": action_id,
                                    "action": action,
                                    "status": "skipped",
                                    "message": history[-1],
                                }
                            )
                            break
                        started = time.perf_counter()
                        command = browser_command(action)
                        front = self.page
                        clicked_at = None
                        status = "succeeded"
                        message = ""
                        execution_method = None
                        try:
                            clicked = action["action"] in (
                                "click",
                                "double_click",
                                "drag",
                            )
                            needs_settle = clicked
                            if MACOS and action["action"] != "wait":
                                if self.stopped.is_set() or not self.may_act.is_set():
                                    raise PlaywrightError(
                                        "Action interrupted by user input"
                                    )
                                observation = await self.page.act(
                                    fence,
                                    action,
                                    entry,
                                    may_act=self.may_act,
                                    stopped=self.stopped,
                                    expected_hits=self.approved_desktop_hits,
                                )
                                if isinstance(observation, dict):
                                    execution_method = observation.get(
                                        "execution_method"
                                    )
                                    if "desktop_point" in observation:
                                        desktop_point = observation.get("desktop_point")
                                        pixel = (
                                            fence.image_point(desktop_point)
                                            if desktop_point is not None
                                            else None
                                        )
                                    else:
                                        pass
                                else:
                                    pass
                                if clicked:
                                    await asyncio.sleep(0.08)
                                # Command+l or Tab moves the focus as a click does; the next line types into the new field.
                                focus = self.page.focus(fence)
                            else:
                                async with released_on_cancel(self.page):
                                    await self.execute(action)
                            if any(done is action for done in self.irreversible):
                                # Note (Jiaxin Deng): one mail went out five times, as nothing told the model the first send
                                # had worked. Worded without "done", which made it confirm with a bare done.
                                line += SENT_NOTE
                            if CLICK_SEQUENCE_HINT and action["action"] == "click":
                                batch.append((action["x"], action["y"]))
                            if clicked and not DESKTOP:
                                clicked_at = self.pixel(action)
                            elif not DESKTOP and action["action"] == "enter":
                                needs_settle = True
                            elif command in ("back", "forward", "reload", "reopen"):
                                needs_settle = True
                            else:
                                pass
                            if command == "reload" or (
                                command and self.page is not front
                            ):
                                # Note (Jiaxin Deng): the new screen may look like the old one, and NO EFFECT would have the
                                # model press the key again, which closes one more tab.
                                previous_shot = None
                            else:
                                pass
                            history.append(line)
                            results.append(f"{line}   ok")
                        except Unanswered:
                            status = "uncertain"
                            message = "The app did not answer in time."
                            history.append(
                                f"{line}   UNSURE: the app did not answer in time, so this may have been done; "
                                "check this screenshot before doing it again"
                            )
                            results.append(history[-1])
                        except PlaywrightError as exc:
                            if self.irreversible and self.irreversible[-1] is action:
                                self.irreversible.pop()
                            # The model sees its failed action next turn and can correct it (for example a misheard option name).
                            status = "failed"
                            message = str(exc).splitlines()[0][:200]
                            history.append(f"{line}   FAILED: {message}")
                            results.append(history[-1])
                        last_screen_result = results[-1]
                        last_screen_history_index = len(history) - 1
                        screen_action_history_indices.append(last_screen_history_index)
                        last_screen_tool_id = (
                            call["id"] if isinstance(call, dict) else None
                        )
                        exec_ms = (time.perf_counter() - started) * 1000
                        focused = self.read_focus()
                        metric = StepMetric(
                            step,
                            model_ms,
                            exec_ms,
                            self.usage.get("prompt_tokens"),
                            (self.usage.get("prompt_tokens_details") or {}).get(
                                "cached_tokens"
                            ),
                            action,
                            prefilled,
                            self.used_draft,
                        )
                        self.metrics.append(metric)
                        await self.emit(
                            {
                                "type": "action",
                                "t": time.time(),
                                "px": pixel,
                                "px_end": pixel_end,
                                "desktop_point": desktop_point,
                                "desktop_end_point": desktop_end_point,
                                "execution_method": execution_method,
                                "action_id": action_id,
                                "status": status,
                                "message": message,
                                "failed": "FAILED" in history[-1],
                                **{
                                    key: value
                                    for key, value in metric.__dict__.items()
                                    if key != "drafted" or value is not None
                                },
                            }
                        )
                        if self.click_count is not None:
                            rounds, width = self.click_count
                            # A page can navigate or change its button text after each press.
                            # Count dispatches in that tab or window, independently of model history.
                            context = (self.page, fence)
                            if click_context is None:
                                click_context = context
                            else:
                                pass
                            if (
                                context != click_context
                                or self.irreversible
                                or action.get("disabled")
                                or status != "succeeded"
                                or action["action"] not in ("click", "wait")
                            ):
                                self.click_count = None
                            elif action["action"] == "click":
                                point = (
                                    action["x"],
                                    action["y"],
                                    (
                                        control_key(entry)
                                        if entry is not None
                                        else action.get("element", "")
                                    ),
                                )
                                if dispatched < width:
                                    pattern.append(point)
                                    if (
                                        len(pattern) == width
                                        and width > 1
                                        and len({point[:2] for point in pattern}) == 1
                                    ):
                                        self.click_count = None
                                    else:
                                        pass
                                else:
                                    prior = pattern[dispatched % width]
                                    # A listed control can resize and move its center as its label changes.
                                    if entry is not None:
                                        matches = point[2] == prior[2]
                                    else:
                                        matches = point == prior
                                    if not matches:
                                        self.click_count = None
                                dispatched += 1
                            else:
                                pass
                            self.expected_clicks = ()
                            if self.click_count and dispatched == rounds * width:
                                answer = f"Dispatched {dispatched} clicks."
                                await self.emit({"type": "done", "answer": answer})
                                return answer
                            else:
                                pass
                        else:
                            pass
                        started = time.perf_counter()
                        # A failed call ends the step too: the calls after it were planned on its success.
                        # Note (Jiaxin Deng): a new blank tab does not, as the goto written after it needs no look.
                        if (
                            action["action"] in ENDS_STEP
                            or command not in (None, "open_blank")
                            or any(word in history[-1] for word in ("FAILED", "UNSURE"))
                        ):
                            break
                if pending_question is not None:
                    # Note (Jinyan): release the model stream before a human may take minutes to answer.
                    await self.may_act.wait()
                    if self.stopped.is_set():
                        return None
                    elif self.ask is None:
                        raise ValueError(
                            "This session cannot ask clarification questions"
                        )
                    else:
                        if self.prefill is not None:
                            self.prefill.close()
                        answer = await self.ask(pending_question)
                    if self.stopped.is_set():
                        return None
                    elif not isinstance(answer, str) or not answer.strip():
                        raise ValueError("The clarification answer is empty")
                    else:
                        self.clarifications.append((pending_question, answer))
                        result = json.dumps(
                            {"question": pending_question, "answer": answer},
                            ensure_ascii=False,
                        )
                        history.append(f"User clarification: {result}")
                        communication_history_count += 1
                        results.append(result)
                        communication_results += 1
                        previous_shot, clicked_at, needs_settle = None, None, False
                elif len(results) == communication_results:
                    previous_shot = None
                elif not last_screen_result:
                    last_screen_history_index = len(history) - 1
                    last_screen_tool_id = None
                last_screen_action_id = (
                    action_id
                    if len(results) - communication_results == 1
                    and last_screen_result.endswith("   ok")
                    else None
                )
                if review is not None and review.proposal:
                    # The next step captures a fresh full frame and controls. The discarded plan never enters history.
                    await self.may_act.wait()
                    if self.stopped.is_set():
                        return None
                    else:
                        needs_settle = False
                        previous_shot = None
                        continue
                else:
                    review = None
                if DUMP_DIR:
                    with open(Path(DUMP_DIR, "log.txt"), "a", encoding="utf-8") as log:
                        log.write(
                            f"{self.dump_index:04d} {task[:30]!r}\n  "
                            + "\n  ".join(results or calls or ["(no command)"])
                            + "\n"
                        )
                if not calls:
                    if self.stopped.is_set():
                        return None
                    # Note (Jiaxin Deng): a reply with no command line used to loop silently until the step cap.
                    await self.emit(
                        {
                            "type": "done",
                            "status": "failed",
                            "answer": "The model wrote no command for this request.",
                        }
                    )
                    return None
                if isinstance(calls[0], dict):
                    executed = calls[: len(results)]
                    reply = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": executed,
                    }
                    if self.reasoning:
                        # Note (Jiaxin Deng): DeepSeek's API answers 400 when the thinking behind a tool call is not sent back.
                        reply["reasoning_content"] = self.thinking
                    self.messages.append(reply)
                    self.messages.extend(
                        {"role": "tool", "tool_call_id": call["id"], "content": result}
                        for call, result in zip(executed, results)
                    )
                elif STYLE == "tools":
                    self.messages.append(
                        {
                            "role": "assistant",
                            "content": "\n".join(
                                f"<tool_call>\n{call}\n</tool_call>" for call in calls
                            ),
                        }
                    )
                if CLICK_SEQUENCE_HINT and len(results) > communication_results:
                    count = len(results) - communication_results
                    if (
                        results
                        and action["action"] == "wait"
                        and results[-1].endswith("   ok")
                    ):
                        count -= 1
                    if len(batch) == count and len(set(batch)) >= 2:
                        batch = basic_round(batch)
                        rounds = count // len(batch)
                        repetitions = (
                            repetitions + rounds if batch == last_batch else rounds
                        )
                    else:
                        repetitions = 0
                    last_batch = batch
                outcome = "\n".join(results)
        await self.emit(
            {
                "type": "done",
                "status": "stuck",
                "answer": "The action limit was reached before the task was completed.",
            }
        )
        return None


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument(
        "--base-url",
        default="http://localhost:30000/v1",
    )
    parser.add_argument("--model", default="default")
    parser.add_argument(
        "--start-url",
        default=(Path(__file__).parent.parent / "testpage" / "form.html").as_uri(),
    )
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--confirm", choices=["ask", "yes", "no"], default="ask")
    args = parser.parse_args()

    async def emit(event: dict) -> None:
        if event["type"] != "frame":
            print(json.dumps(event, ensure_ascii=False, default=str))

    async def confirm(action: dict) -> bool:
        if args.confirm == "ask":
            return (
                await asyncio.to_thread(input, f"Confirm {action}? [y/N] ")
            ).strip().lower() == "y"
        else:
            return args.confirm == "yes"

    async def ask(text: str) -> str:
        try:
            return await asyncio.to_thread(input, f"{text}\n> ")
        except EOFError as exc:
            raise ValueError("A clarification answer is required on stdin") from exc

    async with async_playwright() as playwright:
        # Fresh profile every launch: no cookies or logins from the user's own browser.
        browser = await playwright.chromium.launch(headless=not args.headed)
        page = await browser.new_page(viewport=VIEWPORT)
        await page.goto(args.start_url)
        tabs = Tabs([page])
        tabs.watch(page.context)
        runner = Executor(args.base_url, args.model, tabs, emit, confirm, ask=ask)
        runner.may_act.set()
        await runner.run(args.task)
        print(
            "FORM STATE:",
            await page.evaluate(
                "()=>JSON.stringify([...document.querySelectorAll('input,select')].map(e=>e.type==='checkbox'?e.checked:e.value))+' '+(document.getElementById('result')||{}).textContent"
            ),
        )
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
