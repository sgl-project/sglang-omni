"""Run screenshot-based actions in an isolated browser or on the desktop."""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import io
import itertools
import json
import os
import re
import sys
import time
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

import anthropic
import httpx
from gateway.tool_calls import (
    ToolCall,
    ToolCallDelta,
    ToolDefinition,
    tool_action,
    tool_parameters,
)
from PIL import Image, ImageChops, ImageStat
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright

DESKTOP = os.environ.get("DESKTOP") == "1"
MACOS = DESKTOP and sys.platform == "darwin"
COMPUTER = "Mac" if MACOS else "Windows computer"
SHORTCUTS = "Command+s, Command+w" if MACOS else "Control+s, Alt+F4"
VIEWPORT = {"width": 1280, "height": 800}
MAX_STEPS = int(os.environ.get("MAX_STEPS", "25"))
# Debugging aid: every screenshot and the actions taken on it are written here.
DUMP_DIR = os.environ.get("DUMP_DIR")
# Milliseconds since the epoch, so names from separate runs do not collide.
DUMP_COUNTER = itertools.count(time.time_ns() // 1_000_000)
# One short line per action: decoding dominates a step (about 13 ms a token), so the format is as terse as possible.
# Coordinates are on a 0-1000 grid so the prompt does not depend on the screenshot size.
LINE_RULES = """Each turn you get the request, your previous actions and a screenshot.
Reply with action lines only, one action per line, nothing else. When an action moves what you would click next (a card leaves a hand and the others slide, a list reorders, a
dialog opens), stop after it and look again; a card is played with two clicks, the card and then its target.
Write done only when the screenshot shows the request finished; never claim what you cannot see. Never repeat a click or typed text that
already did what was asked: when those cover the request, write done. Keys in a game are the exception, they repeat. Each line runs the moment you finish writing it.
Write up to {calls} lines when the later ones do not need to see the result of the earlier ones (click a field, type
into it, click the next field, type into it); stop after anything that changes the screen a lot. You get a fresh
screenshot afterwards. X and Y are integers 0-1000 relative to the screenshot. NAME is the control's label in a
few words."""
BROWSER_LINES = """You control a web browser for a user who talks to you by voice.
{rules}
goto URL
click X Y NAME
type TEXT            replaces the content of the focused field; click the field first
append TEXT          adds TEXT at the end of the focused field, keeping what is there
enter
select X Y OPTION    for a dropdown; never click its options
scroll DY
tab N                switch to browser tab N
key KEY              a key press, for example key ArrowLeft or key Escape; games such as 2048 are played with the arrow keys, never by clicking tiles
done ANSWER          the request is finished; ANSWER is what to tell the user (the full text when asked to read something)
ignore               the user's words are not a request for the browser
Do only what the user asked, then done. In a game make the move asked for, or one move when none was named, then done;
keep playing only when the user explicitly asks you to keep playing or to finish something."""
DESKTOP_LINES = """You control a {computer} for a user who talks to you by voice.
{rules}
open NAME            open or switch to an application, for example open {editor}
click #N             click control N of the Controls list; use it whenever the target is listed, it never misses
click X Y NAME       click by position, only for things the list does not have
double #N | double X Y NAME      double-click
type TEXT            types at the cursor of the focused window
enter
key KEY              a key or a combination, for example {shortcuts}, ArrowLeft
scroll DY
wait                 only while the screen is busy (the opponent's turn, a page loading); after a click you look again anyway
done ANSWER          the request is finished; ANSWER is one short sentence for the user
ignore               the user's words are not a request for the computer
When a click seems to change nothing, what it opened can lie outside the visible part: scroll there before clicking
it again. Prefer keyboard shortcuts to clicking menus. Games such as 2048 are played with the arrow keys, never by clicking tiles.
Work one step at a time: do what the user just asked, then done. Previous actions are what you already did for this
request: once they cover it (asked for two cards, two were played), write done. When the screen does not offer exactly
what was asked (a sort with no high-to-low choice), write done saying what is missing rather than picking something
else; never search on and on. Asked to open a game, opening it is the whole request.
Asked for a move (play a card, attack, go to the next level), make that move, then done. Never play on your own: only
when the user explicitly says to keep playing or to finish something (a fight, a level, the game) do you go on, and then
write done only once the screenshot shows it over; on the opponent's turn, wait.
In card games that show a number key above each card in hand (Slay the Spire), play the cards asked for in one reply;
when asked to play the turn, plan the whole turn. Play cards by number, highest number first, so the lower numbers stay where they
are: key N, then click its target (an enemy, or your own character for a skill or power). After the last card you
can afford, key e ends the turn; then wait."""
IGNORED = "ignored"

# "tools" drives a Holo-style GUI model: function calling, <observation> screenshots, a multi-turn history.
STYLE = os.environ.get("EXECUTOR_STYLE", "line")
THINKING = os.environ.get("EXECUTOR_THINKING", "0") == "1"
SETTLE_S = 0.4
REASONING_TOKENS = int(os.environ.get("REASONING_TOKENS", "2000"))
# Note (Jiaxin Deng): Holo recommends 3, but evicting a screenshot rewrites the prompt and defeats prefix caching, so each
# step would prefill all of them again (about 1.1 s a step against 0.5 s with one).
KEPT_SCREENSHOTS = int(os.environ.get("KEPT_SCREENSHOTS", "1"))
KEPT_TURNS = 8
# Note (Jiaxin Deng): after Freefall's planner. One screenshot step costs about 0.5 s before its first token, so a form
# of six fields filled one call per step spends 3 s only on looking.
CALLS_PER_STEP = int(os.environ.get("CALLS_PER_STEP", "4"))
# One target clicked this often in a request is a loop, not progress (four rows with an "Add" button stay under it).
MAX_SAME_CLICKS = 6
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
        rules=LINE_RULES,
        calls=CALLS_PER_STEP,
        computer=COMPUTER,
        editor="TextEdit" if MACOS else "notepad",
        shortcuts=SHORTCUTS,
    )
    .format(calls=CALLS_PER_STEP)
)
# After these the screenshot the remaining calls were planned on no longer shows the screen.
ENDS_STEP = ("goto", "tab", "enter", "scroll", "open_app", "wait", "done", "ignore")
TOOLS_PROMPT = (
    "You control a web browser for a user who talks to you by voice. Act on the browser with the tools. "
    + BATCH_RULE
    + "Typing replaces the content of the focused field, so click the field first. Call answer when the request is "
    "finished, with what to tell the user (the full text when asked to read something). A request "
    "such as playing a game, is done one move at a time: finish after the move asked for, and keep playing only when "
    "the user explicitly asks you to. Call ignore when the user's words are not a request for "
    "the browser: a remark, thanks, agreement such as OK or good, or speech to someone else. Never chat."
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
    "when the request is finished, with one short sentence for the user. A request such as playing "
    "a game, is done one move at a time: finish after the move asked for, and keep playing only when the user "
    "explicitly asks you to. Call ignore when the user's words are not a request for the computer: a "
    "remark, thanks, agreement such as OK or good, or speech to someone else. Never chat."
)
XY = {
    "x": {"type": "integer", "description": "X coordinate as integer in [0, 1000]"},
    "y": {"type": "integer", "description": "Y coordinate as integer in [0, 1000]"},
}


def executor_headers(key_variable: str = "EXECUTOR_API_KEY") -> dict[str, str]:
    """Attach credentials per request because the router also uses its client for ASR."""
    key = os.environ.get(key_variable, "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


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
TOOL_CALL = re.compile(r"<function=(\w+)>(.*?)</function>", re.DOTALL)
TOOL_PARAMETER = re.compile(r"<parameter=(\w+)>\n?(.*?)\n?</parameter>", re.DOTALL)
EXECUTOR_PARAMETERS = tool_parameters(TOOLS)


def parse_tool_call(content: str) -> dict:
    name, body = TOOL_CALL.search(content.split("</think>")[-1]).groups()
    arguments = {key: value for key, value in TOOL_PARAMETER.findall(body)}
    numbers = re.findall(r"-?\d+", arguments.get("x", ""))
    if len(numbers) == 2:
        # Qwen sometimes writes the point as one list in x.
        arguments["x"], arguments["y"] = numbers
    for key in ("x", "y", "dy", "index"):
        if key in arguments:
            arguments[key] = int(float(arguments[key]))
    return tool_action(name, arguments)


LINE_COMMANDS = (
    "goto",
    "click",
    "double",
    "open",
    "type",
    "append",
    "enter",
    "select",
    "scroll",
    "tab",
    "key",
    "wait",
    "done",
    "ignore",
)


def looks_same(a: bytes, b: bytes, limit: float = 0.5) -> bool:
    # Note (Jiaxin Deng): games animate their background, so equal bytes never happen; a still game screen
    # differs from the last one by under 0.25 grey levels on average, a real change by 5 or more.
    small = [
        Image.open(io.BytesIO(shot)).convert("L").resize((128, 80)) for shot in (a, b)
    ]
    return ImageStat.Stat(ImageChops.difference(*small)).mean[0] < limit


def is_command(line: str) -> bool:
    # A prose line ("I'll play a few moves") is skipped instead of failing the step.
    return line.strip().strip("`").split(" ", 1)[0] in LINE_COMMANDS


def parse_action(line: str) -> dict:
    line = next(
        part for part in line.strip().strip("`").splitlines() if part.strip()
    ).strip()
    kind, _, rest = line.partition(" ")
    rest = rest.strip()
    if kind in ("click", "double") and rest.startswith("#"):
        return {
            "action": {"click": "click", "double": "double_click"}[kind],
            "id": int(re.match(r"#(\d+)", rest).group(1)),
        }
    elif kind in ("click", "double"):
        x, y, *name = rest.split(maxsplit=2)
        return {
            "action": {"click": "click", "double": "double_click"}[kind],
            "x": int(x),
            "y": int(y),
            "element": "".join(name),
        }
    elif kind == "open":
        return {"action": "open_app", "name": rest}
    elif kind == "select":
        x, y, option = rest.split(" ", 2)
        return {"action": "select", "x": int(x), "y": int(y), "option": option.strip()}
    elif kind == "scroll":
        return {"action": "scroll", "dy": int(rest)}
    elif kind == "tab":
        return {"action": "tab", "index": int(rest)}
    elif kind in ("goto", "type", "append", "key", "done"):
        return {
            "action": kind,
            {
                "goto": "url",
                "type": "text",
                "append": "text",
                "key": "key",
                "done": "answer",
            }[kind]: rest,
        }
    elif kind in ("enter", "ignore", "wait"):
        return {"action": kind}
    else:
        raise ValueError(f"unparseable action line: {line!r}")


# Clicks on a control whose label reads like one of these pause for user confirmation.
RISKY = re.compile(
    r"send|submit|delete|remove|pay|purchase|buy|checkout|confirm order|uninstall|format|shut ?down|发送|提交|删除|支付|付款|购买|下单|卸载|关机|close window|退出应用",
    re.IGNORECASE,
)
RISKY_KEY = re.compile(
    r"delete|\+(?:enter|return)|alt\+f4|(?:cmd|command|meta)\+(?:\w+\+)*[wq]$",
    re.IGNORECASE,
)


@dataclass
class Tabs:
    """The tabs of the isolated browser and which one is in front; shared by the gateway and every executor."""

    pages: list[Page]
    index: int = 0

    @property
    def page(self) -> Page:
        return self.pages[self.index]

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


@dataclass
class StepMetric:
    step: int
    model_ms: float
    exec_ms: float
    prompt_tokens: int | None
    action: dict


def same_screen(a: bytes, b: bytes) -> bool:
    """The very screen seen before: under 30 pixels differ clearly. A changed digit already exceeds that, and an
    animated game never gets under it, so only a true return to an earlier state matches.
    """
    first, second = (Image.open(io.BytesIO(shot)).convert("L") for shot in (a, b))
    if first.size != second.size:
        return False
    changed = ImageChops.difference(first, second).point(lambda v: 255 if v > 48 else 0)
    return changed.histogram()[255] < 30


def click_key(action: dict) -> str:
    """A click's target: its name, or its spot on a 20-step grid when it has none."""
    return (
        action.get("element") or f"{round(action['x'] / 20)},{round(action['y'] / 20)}"
    )


def same_spot(action: dict, last: dict | None) -> bool:
    """A coordinate click within 1.5% of the previous one, which an animated screen hides from the change check."""
    return bool(
        last
        and action["action"] in ("click", "double_click")
        and "x" in action
        and abs(action["x"] - last["x"]) <= 15
        and abs(action["y"] - last["y"]) <= 15
    )


def clicked_kind(action: dict) -> bool:
    return action["action"] in ("click", "double_click")


# The allowed() refusals that a new look can resolve.
MOVED = re.compile(r"(?:Foreground window|Keyboard focus) changed")


@dataclass
class Executor:
    base_url: str
    model: str
    tabs: Tabs
    emit: Emit
    confirm: Confirm
    stopped: asyncio.Event = field(default_factory=asyncio.Event)
    # Cleared while the user is speaking: user input has priority, so no action starts until it is routed.
    may_act: asyncio.Event = field(default_factory=asyncio.Event)
    metrics: list[StepMetric] = field(default_factory=list)
    # The controls of the window in front at the last screenshot; "click #N" refers to this list.
    table: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    image_size: tuple[int, int] = field(
        default_factory=lambda: (VIEWPORT["width"], VIEWPORT["height"])
    )
    claude: anthropic.AsyncAnthropic | None = None
    key_variable: str = "EXECUTOR_API_KEY"
    # A reasoning model's effort level; its thinking comes out of the same max_tokens budget.
    reasoning: str | None = None

    def __post_init__(self) -> None:
        if self.model.startswith("claude-"):
            self.claude = anthropic.AsyncAnthropic()

    def request(self, body: dict) -> dict:
        if self.reasoning:
            body.pop("chat_template_kwargs", None)
            body.update(
                reasoning_effort=self.reasoning,
                max_tokens=body["max_tokens"] + REASONING_TOKENS,
            )
        return body

    @property
    def page(self) -> Page:
        return self.tabs.page

    async def screenshot(self) -> bytes:
        if MACOS:
            return await self.page.screenshot()
        # A capture that lands in the middle of a navigation fails; the page is capturable again shortly after.
        for _ in range(10):
            try:
                await self.page.wait_for_load_state("domcontentloaded", timeout=5000)
                return await self.page.screenshot(type="jpeg", quality=70, timeout=2000)
            except PlaywrightError:
                await asyncio.sleep(0.2)
        return await self.page.screenshot(type="jpeg", quality=70)

    async def ask_tools_model(
        self, client: httpx.AsyncClient, task: str, outcome: str, image: str
    ):
        """Stream Qwen XML calls or assemble interleaved Chat Completions calls by index."""
        if not self.messages:
            self.messages = [
                {"role": "system", "content": TOOLS_PROMPT},
                {"role": "user", "content": task},
            ]
        elif self.messages[-1]["role"] == "assistant":
            # The outcome of the previous calls, so a failed action is visible to the model.
            self.messages.append({"role": "tool", "content": outcome or "done"})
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
            "temperature": 0.8 if THINKING else 0,
            "max_tokens": 1500 if THINKING else 400,
            "chat_template_kwargs": {"enable_thinking": THINKING},
            "tools": TOOLS,
            "tool_choice": "auto",
            "messages": self.messages,
            "stream": True,
        }
        content, yielded = "", 0
        pending: dict[int, ToolCall] = {}
        async with client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=self.request(body),
            headers=executor_headers(self.key_variable),
        ) as reply:
            reply.raise_for_status()
            async for raw in reply.aiter_lines():
                if not raw.startswith("data:") or not raw[5:].strip():
                    continue
                elif raw[5:].strip() == "[DONE]":
                    break
                else:
                    choices = json.loads(raw[5:]).get("choices", [])
                if not choices or choices[0].get("index", 0) != 0:
                    continue
                else:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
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
                    yield parse_tool_call(call), call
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
                actions = [call.action(EXECUTOR_PARAMETERS) for call in batch]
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
    ):
        image = "data:image/jpeg;base64," + base64.b64encode(shot).decode()
        if STYLE == "tools":
            async for action, call in self.ask_tools_model(
                client, task, outcome, image
            ):
                yield action, call
            return
        controls = "".join(
            f"#{number} {entry['role']} {entry['name']}{entry.get('state', '')}\n"
            for number, entry in enumerate(self.table, 1)
        )
        text = (
            f"Request: {task}\n{await self.tabs.describe()}\n{controls and 'Controls:' + chr(10) + controls}Previous actions:\n"
            + ("\n".join(history[-12:]) or "none")
        )
        if DUMP_DIR:
            with open(Path(DUMP_DIR, "log.txt"), "a", encoding="utf-8") as log:
                log.write(f"---- request\n{text}\n----\n")
        pending, yielded = "", 0
        async with aclosing(self.deltas(client, image, text)) as deltas:
            async for delta in deltas:
                pending += delta
                while "\n" in pending and yielded < MAX_LINES:
                    line, _, pending = pending.partition("\n")
                    if is_command(line):
                        yielded += 1
                        yield self.from_pixels(parse_action(line)), line.strip()
                if yielded == MAX_LINES:
                    return
        if is_command(pending) and yielded < MAX_LINES:
            yield self.from_pixels(parse_action(pending)), pending.strip()

    async def deltas(self, client: httpx.AsyncClient, image: str, text: str):
        """Streams the reply text of either an OpenAI-compatible server or Claude."""
        if self.model.startswith("claude-"):
            # Note (Jiaxin Deng): Claude places clicks far better in pixels than on a normalized grid.
            system = SYSTEM_PROMPT.replace(
                "X and Y are integers 0-1000 relative to the screenshot.",
                f"X and Y are pixel coordinates in the {self.image_size[0]}x{self.image_size[1]} screenshot.",
            )
            params = dict(
                model=self.model,
                max_tokens=300,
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
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 300,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image}},
                        {"type": "text", "text": text},
                    ],
                },
            ],
            "stream": True,
        }
        async with client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=self.request(body),
            headers=executor_headers(self.key_variable),
        ) as reply:
            reply.raise_for_status()
            async for raw in reply.aiter_lines():
                if raw.startswith("data: {"):
                    for choice in json.loads(raw[6:]).get("choices", []):
                        yield choice["delta"].get("content") or ""

    def from_pixels(self, action: dict) -> dict:
        if self.model.startswith("claude-") and "x" in action:
            action.update(
                x=round(action["x"] * 1000 / self.image_size[0]),
                y=round(action["y"] * 1000 / self.image_size[1]),
            )
        return action

    async def is_risky(self, action: dict) -> bool:
        if RISKY.search(str(action.get("element", ""))) or RISKY_KEY.search(
            str(action.get("key", "")).replace(" ", "")
        ):
            return True
        if DESKTOP:
            return False
        if action["action"] == "click":
            x, y = self.pixel(action)
            label = await self.page.evaluate(
                "([x,y])=>{const e=document.elementFromPoint(x,y);const b=e&&e.closest('button,a,input,[role=button]');"
                "return b?(b.innerText||b.value||b.getAttribute('aria-label')||''):''}",
                [x, y],
            )
            return bool(RISKY.search(label))
        elif action["action"] == "enter":
            # Enter in a form field submits the form.
            return await self.page.evaluate(
                "()=>{const f=document.activeElement&&document.activeElement.form;return !!f&&f.method.toLowerCase()==='post'}"
            )
        else:
            return False

    async def allowed(self, action: dict, target, focus=None) -> bool:
        """Gate both routed actions and streamed actions, including after a confirmation."""
        await self.may_act.wait()
        if self.stopped.is_set():
            return False
        hit = self.page.hit(target, action) if MACOS else None
        sensitive = await self.is_risky(action) or (hit and RISKY.search(hit[1]))
        if sensitive:
            prompt = {**action, "target": hit[1]} if hit and hit[1] else action
            if not await self.confirm(prompt):
                await self.emit({"type": "declined", "action": action})
                return False
        await self.may_act.wait()
        if self.stopped.is_set():
            return False
        if MACOS and sensitive and self.page.hit(target, action) != hit:
            raise PlaywrightError("The confirmation target changed")
        # Opening an app on macOS goes through the workspace, not the window or field in front; on Windows it is typed.
        if MACOS and action["action"] == "open_app":
            return True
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
        return True

    def pixel(self, action: dict) -> tuple[float, float]:
        return (
            action["x"] / 1000 * self.image_size[0],
            action["y"] / 1000 * self.image_size[1],
        )

    async def execute(self, action: dict) -> None:
        kind = action["action"]
        if kind == "goto":
            await self.page.goto(
                action["url"], wait_until="domcontentloaded", timeout=15000
            )
        elif kind == "click":
            await self.page.mouse.click(*self.pixel(action))
        elif kind == "double_click":
            await self.page.mouse.dblclick(*self.pixel(action))
        elif kind == "type":
            if not DESKTOP:
                await self.page.keyboard.press("Control+a")
            await self.page.keyboard.type(action["text"])
        elif kind == "append":
            await self.page.keyboard.press("Control+End")
            await self.page.keyboard.type(action["text"])
        elif kind == "enter":
            await self.page.keyboard.press("Enter")
        elif kind == "select":
            # Native dropdown popups are not part of a page screenshot, so the model cannot click an option.
            x, y = self.pixel(action)
            handle = await self.page.evaluate_handle(
                "([x,y])=>document.elementFromPoint(x,y).closest('select')", [x, y]
            )
            select = handle.as_element()
            labels = await select.evaluate("e=>[...e.options].map(o=>o.label)")
            wanted = action["option"].lower()
            match = next((label for label in labels if label.lower() == wanted), None)
            if match is None:
                raise PlaywrightError(
                    f"no option {action['option']!r}; the options are {labels}"
                )
            await select.select_option(label=match)
        elif kind == "scroll":
            await self.page.mouse.wheel(0, action["dy"])
        elif kind == "key":
            await self.page.keyboard.press(action["key"])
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

    async def wait_still(self) -> None:
        """Waits until the screen stops moving (the opponent's turn is over), between 0.5 s and 3 s."""
        if not DESKTOP:
            await asyncio.sleep(1.5)
            return
        await asyncio.sleep(0.5)
        last = await self.screenshot()
        for _ in range(10):
            await asyncio.sleep(0.25)
            shot = await self.screenshot()
            # Note (Jiaxin Deng): a fight's particles alone move 0.4-0.5 between two shots; an attack moves 2 or more.
            if looks_same(shot, last, 1.5):
                return
            last = shot

    async def run(self, task: str) -> str | None:
        """Runs until done, the step cap, or cancellation. The caller cancels this coroutine to interrupt."""
        history: list[str] = []
        previous_shot = None
        outcome = ""
        async with httpx.AsyncClient(timeout=60) as client:
            clicked = False
            last_click: dict | None = None
            # The screen each first click of a step was made from, to catch a click that only leads back to it.
            clicked_from: list[tuple[str, bytes]] = []
            pressed: collections.Counter[str] = collections.Counter()
            cycles = 0
            for step in range(MAX_STEPS):
                if clicked:
                    await asyncio.sleep(SETTLE_S)
                fence = self.page.foreground() if DESKTOP else None
                focus = self.page.focus(fence) if MACOS else None
                if MACOS:
                    self.image_size = fence.image_size
                    shot = await self.page.screenshot(target=fence)
                    controls = await self.page.elements(fence)
                    if self.page.foreground() != fence:
                        continue
                    if controls != self.table:
                        previous_shot = None
                    self.table = controls
                else:
                    shot = await self.screenshot()
                if DUMP_DIR:
                    self.dump_index = next(DUMP_COUNTER)
                    Path(DUMP_DIR, f"{self.dump_index:04d}.jpg").write_bytes(shot)
                if (
                    previous_shot
                    and history
                    and "   " not in history[-1]
                    and looks_same(shot, previous_shot)
                ):
                    note = (
                        "NOTHING HAPPENED: it is your move"
                        if history[-1] == "wait"
                        else "NO EFFECT: the screen did not change"
                    )
                    history[-1] += "   " + note
                    if self.messages and self.messages[-1]["role"] == "tool":
                        self.messages[-1]["content"] += "\n" + note
                    else:
                        outcome += "\n" + note
                previous_shot = shot
                if (
                    len(history) >= 3
                    and len(set(history[-3:])) == 1
                    and "NO EFFECT" in history[-1]
                ):
                    # Note (Jiaxin Deng): this model does not recover from a no-op by itself; it repeated one click 20 times.
                    await self.emit(
                        {
                            "type": "done",
                            "answer": f"Stuck: '{history[-1].split('   ')[0]}' has no effect.",
                        }
                    )
                    return None
                if DESKTOP and not MACOS:
                    self.table = await self.page.elements()
                started = time.perf_counter()
                calls, results = [], []
                async with aclosing(
                    self.ask_model(client, task, history, outcome, shot)
                ) as stream:
                    async for action, call in stream:
                        model_ms = (time.perf_counter() - started) * 1000
                        line = (
                            " ".join(str(value) for value in action.values())
                            if STYLE == "tools"
                            else call
                        )
                        calls.append(call)
                        entry = None
                        if "id" in action:
                            if not 1 <= action["id"] <= len(self.table):
                                history.append(
                                    f"{line}   FAILED: there is no control #{action['id']}"
                                )
                                results.append(history[-1])
                                break
                            # The control's own name and centre replace anything the model would have guessed.
                            entry = self.table[action.pop("id") - 1]
                            left, top, right, bottom = entry["rect"]
                            width, height = (
                                fence.size if MACOS else self.page.mouse.size
                            )
                            # Note (Jiaxin Deng): the history names the control. A bare "#3" means another control once the
                            # window changes, and the model then clicked "Add New Tab" a second time.
                            line = f'{entry["role"]} "{entry["name"]}" ({action["action"]})'
                            action.update(
                                element=entry["name"],
                                x=round((left + right) / 2 / width * 1000),
                                y=round((top + bottom) / 2 / height * 1000),
                            )
                        if (
                            step == 0
                            and len(calls) == 1
                            and action["action"] == "ignore"
                        ):
                            return IGNORED
                        if action["action"] == "done" and results:
                            # Note (Jiaxin Deng): asked for the rightmost card, looking again before accepting this done
                            # made the model play the new rightmost card each time; a done after actions that went through
                            # and visibly changed the screen is accepted.
                            await asyncio.sleep(SETTLE_S)
                            after = (
                                await self.page.screenshot(target=fence)
                                if MACOS
                                else await self.screenshot()
                            )
                            changed = not looks_same(after, shot)
                        if (
                            action["action"] == "done"
                            and results
                            and not (
                                changed
                                and all(result.endswith("   ok") for result in results)
                            )
                        ):
                            # Note (Jiaxin Deng): a done right after this turn's actions guesses at an unseen screen, so it looks
                            # again first when one of them did not go through; without this history line the model restarted
                            # the request. When all went through, looking again only invited a repeat: asked for the
                            # rightmost card, it played the new rightmost card on every look.
                            history.append(
                                "done   NOT CONFIRMED YET: if this screenshot shows the request finished, write done again"
                            )
                            break
                        if action["action"] in ("done", "ignore"):
                            # Speech that started meanwhile may take this back; a stop ends the task without a report.
                            await self.may_act.wait()
                            if self.stopped.is_set():
                                return None
                            await self.emit(
                                {"type": "done", "answer": action.get("answer", "")}
                            )
                            return action.get("answer")
                        if DESKTOP and self.page.foreground() != fence:
                            history.append(
                                f"{line}   SKIPPED: the active window changed, look again"
                            )
                            results.append(history[-1])
                            break
                        try:
                            if not await self.allowed(action, fence, focus):
                                return None
                        except PlaywrightError as exc:
                            # Note (Jiaxin Deng): the window or focus moved while the model was thinking, for example an app
                            # still opening; that calls for a new look, not the end of the task. Other refusals still end it.
                            if not MOVED.search(str(exc)):
                                raise
                            history.append(
                                f"{line}   SKIPPED: {str(exc).splitlines()[0][:200]}, look again"
                            )
                            results.append(history[-1])
                            break
                        if (
                            STYLE == "line"
                            and clicked_kind(action)
                            and not action.get("element")
                            and action["x"] < 20
                            and action["y"] < 20
                        ):
                            # Note (Jiaxin Deng): asked for one ticket, the model wrote "click 1 1" for the button "1", which
                            # clicked the screen's top left corner. A click without a name there is that misreading.
                            history.append(
                                f"{line}   FAILED: that is the corner of the screen. To click a button labelled 1, write its "
                                "position and name: click X Y 1"
                            )
                            results.append(history[-1])
                            break
                        if clicked_kind(action) and not results:
                            key = click_key(action)
                            if any(
                                earlier == key and same_screen(shot, before)
                                for earlier, before in clicked_from
                            ):
                                cycles += 1
                                if cycles >= 2:
                                    # It went round once more after being told; ending here beats running to the cap.
                                    answer = f"Stopped: clicking '{key}' kept leading back to the same screen."
                                    await self.emit({"type": "done", "answer": answer})
                                    return answer
                                # Note (Jiaxin Deng): the model clicked a collapsible "Sort by" header open and shut a dozen
                                # times, and clicked Back and Forward in turn; each click came from a screen it had already
                                # clicked the same thing on.
                                history.append(
                                    f"{line}   REFUSED: '{key}' was already clicked on this very screen, and that led back "
                                    "here: it opens and shuts something or does nothing. Scroll to what it opened, use "
                                    "another control, or write done saying what is missing"
                                )
                                results.append(history[-1])
                                break
                        if (
                            clicked_kind(action)
                            and pressed[click_key(action)] >= MAX_SAME_CLICKS
                        ):
                            # A bound for a loop the screen comparison misses, for example one with a clock in view.
                            answer = f"Stopped: '{click_key(action)}' was clicked {MAX_SAME_CLICKS} times without finishing."
                            await self.emit({"type": "done", "answer": answer})
                            return answer
                        started = time.perf_counter()
                        try:
                            clicked = action["action"] in ("click", "double_click")
                            if MACOS and action["action"] != "wait":
                                await self.page.act(fence, action, entry)
                                if clicked:
                                    await asyncio.sleep(0.08)
                                    focus = self.page.focus(fence)
                            else:
                                await self.execute(action)
                            history.append(
                                f"{line}   ok, but the same spot as the click before: if that changed nothing, the target is not "
                                "there; aim at the center of its label"
                                if same_spot(action, last_click)
                                else line
                            )
                            if clicked and "x" in action:
                                if len(results) == 0:
                                    clicked_from.append((click_key(action), shot))
                                pressed[click_key(action)] += 1
                                last_click = action
                            results.append(f"{line}   ok")
                        except PlaywrightError as exc:
                            # The model sees its failed action next turn and can correct it (for example a misheard option name).
                            history.append(
                                f"{line}   FAILED: {str(exc).splitlines()[0][:200]}"
                            )
                            results.append(history[-1])
                        exec_ms = (time.perf_counter() - started) * 1000
                        metric = StepMetric(step, model_ms, exec_ms, None, action)
                        self.metrics.append(metric)
                        await self.emit(
                            {
                                "type": "action",
                                "t": time.time(),
                                "px": self.pixel(action) if "x" in action else None,
                                **metric.__dict__,
                            }
                        )
                        started = time.perf_counter()
                        # A failed call ends the step too: the calls after it were planned on its success.
                        if action["action"] in ENDS_STEP or "FAILED" in history[-1]:
                            break
                if DUMP_DIR:
                    with open(Path(DUMP_DIR, "log.txt"), "a", encoding="utf-8") as log:
                        log.write(
                            f"{self.dump_index:04d} {task[:30]!r}\n  "
                            + "\n  ".join(results or calls or ["(no command)"])
                            + "\n"
                        )
                if not calls:
                    # Note (Jiaxin Deng): a reply with no command line used to loop silently until the step cap.
                    await self.emit(
                        {
                            "type": "done",
                            "answer": "The model wrote no command for this request.",
                        }
                    )
                    return None
                if isinstance(calls[0], dict):
                    executed = calls[: len(results)]
                    self.messages.append(
                        {"role": "assistant", "content": None, "tool_calls": executed}
                    )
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
                outcome = "\n".join(results)
        return None


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("EXECUTOR_BASE_URL", "http://localhost:30000/v1"),
    )
    parser.add_argument("--model", default=os.environ.get("EXECUTOR_MODEL", "default"))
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

    async with async_playwright() as playwright:
        # Fresh profile every launch: no cookies or logins from the user's own browser.
        browser = await playwright.chromium.launch(headless=not args.headed)
        page = await browser.new_page(viewport=VIEWPORT)
        await page.goto(args.start_url)
        await Executor(args.base_url, args.model, Tabs([page]), emit, confirm).run(
            args.task
        )
        print(
            "FORM STATE:",
            await page.evaluate(
                "()=>JSON.stringify([...document.querySelectorAll('input,select')].map(e=>e.type==='checkbox'?e.checked:e.value))+' '+(document.getElementById('result')||{}).textContent"
            ),
        )
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
