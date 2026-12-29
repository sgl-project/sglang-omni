"""Run a streaming tick policy on a phone-sized page: every tick it sees the newest frames and waits, acts or stops.

The policy (gui-duplex-agent/gui-duplex-agent-tick-r3991-it120, a Qwen3-VL-4B fine-tune) watches the page as a
video. Every 0.2 s the newest screencast frame joins a window of the last 4 tick frames. When the previous request has
returned, or returns within the next 0.1 s, the policy gets the task, an event log of its earlier actions and memos with
their times, and the window; otherwise the tick is skipped. It answers <ANSWER>decision</ANSWER><MEMO>note</MEMO>. The
request is streamed, and the action runs the moment its decision is decoded, while the memo is still being written.

Without the rest of SGLive, from examples/sglive:

    python -m gateway.tick "Type the code from the message into the box and press Verify" \
        --start-url testpage/code.html --base-url http://127.0.0.1:30000/v1
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import math
import re
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Protocol

import httpx
from gateway.sse import event_lines
from gateway.tool_calls import action_choices
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Frame, Page, async_playwright


@dataclass(frozen=True)
class TickConfig:
    """What the policy was trained with: changing any of these changes what it sees or how it is sampled."""

    tick_s: float = 0.2
    frames: int = 4
    memo_chars: int = 24
    max_tokens: int = 96
    temperature: float = 0.1
    top_p: float = 0.8
    top_k: int = 20
    # note (luojiaxuan): the screencast fits frames into this box, so a 360 x 800 phone page arrives as 288 x 640.
    frame_box: tuple[int, int] = (288, 640)
    # note (luojiaxuan): the 0-1000 grid of the policy's points spans this physical screen; the page gets
    # its width over the viewport width as the device scale factor.
    screen: tuple[int, int] = (1080, 2400)
    # note (XXXXRT666): the loop's own setting, not one of the policy's: a request that is still running when a tick starts gets this long to return, and the tick then starts late instead of being skipped.
    late_start_s: float = 0.1


PHONE_VIEWPORT = (360, 800)
# note (XXXXRT666): measured in Chromium, which clicks when a finger lifts within 15 px of where it touched and scrolls from 16 px on.
TAP_SLOP_PX = 15
SWIPE_STEPS = 10
SWIPE_STEP_S = 0.016
# note (XXXXRT666): a finger that rests before it lifts scrolls the page as far as it moved; without the rest, 400 px became 660 px and the page kept moving for a second.
SWIPE_REST_S = 0.1
PHONE_USER_AGENT = (
    "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Mobile Safari/537.36"
)

# note (luojiaxuan): the prompt is the one the policy was trained on, word for word.
SYSTEM = """你是一个手机 GUI-Agent，看着实时的手机屏幕完成任务。屏幕每 {tick:g} 秒采样一帧。每次你会收到：任务、事件记录（你之前的动作和备忘，带时间）、最近 {frames} 帧（带时间，最后一帧就是现在）。屏幕不会等你：你回答的时候时间照走，有些内容只出现一两秒。

每次先给出一个决定，再可选地写一条备忘：
<ANSWER>决定</ANSWER>
<MEMO>可选，不超过 {memo} 个字：要记住的信息、等待的条件或下一步的计划，会记进事件记录</MEMO>

决定只能是以下三种之一：
- WAIT：这一刻什么都不做，继续看。
- 一个动作（JSON）：点击 {{"action": "CLICK", "point": [x, y]}}；双击 {{"action": "DOUBLE_TAP", "point": [x, y]}}；长按 {{"action": "LONGPRESS", "point": [x, y]}}；输入 {{"action": "TYPE", "value": "文本", "point": [x, y]}}（可选 "clear": true）；滑动 {{"action": "SWIPE", "point1": [x1, y1], "point2": [x2, y2]}}；返回 {{"action": "BACK"}}；回车 {{"action": "ENTER"}}；打开应用 {{"action": "AWAKE", "value": "应用名称"}}；提交答案 {{"action": "ANSWER", "value": "答案"}}。
- 任务完成：{{"action": "COMPLETE"}}。

决定一给出，动作就立即执行，备忘不会耽误它。坐标以左上角为原点，x 向右、y 向下，取值 0-1000（归一化）。该动手时立刻动手，没到时机就 WAIT。"""

# note (luojiaxuan): the decision ends at </ANSWER>, or at the memo tag after it when the policy leaves the closing tag
# out (about a tenth of its requests on long event logs); the end of a finished output ends it too (search text +
# "</ANSWER>"). A line break does not: the policy sometimes writes SWIPE on a line of its own above the action. A memo ends
# at its line.
ANSWER_RE = re.compile(r"<ANSWER>\s*(\S.*?)\s*(?:</ANSWER>|</?MEMO>)", re.S | re.I)
MEMO_RE = re.compile(r"<MEMO>(.*?)(?:</MEMO>|\n|$)", re.S | re.I)

# note (luojiaxuan): the policy's action names, aliases included, with the fields each one keeps in the order the event
# log writes them; a field lists the keys it is read from, first match wins.
POINT = ("point", ("point",))
TEXT = ("value", ("value", "text"))
ENDPOINTS = (("point1", ("point1", "start")), ("point2", ("point2", "end")))
ACTIONS = {
    "CLICK": ("CLICK", (POINT,)),
    "TAP": ("CLICK", (POINT,)),
    "DOUBLE_TAP": ("DOUBLE_TAP", (POINT,)),
    "DOUBLETAP": ("DOUBLE_TAP", (POINT,)),
    "LONGPRESS": ("LONGPRESS", (POINT,)),
    "LONG_PRESS": ("LONGPRESS", (POINT,)),
    "TYPE": ("TYPE", (POINT, TEXT, ("clear", ("clear",)))),
    "SWIPE": ("SWIPE", ENDPOINTS),
    "SLIDE": ("SWIPE", ENDPOINTS),
    "DRAG": ("DRAG", ENDPOINTS),
    "BACK": ("BACK", ()),
    "HOME": ("HOME", ()),
    "RECENT": ("RECENT", ()),
    "ENTER": ("ENTER", ()),
    "AWAKE": ("AWAKE", (("value", ("value", "app")),)),
    "LAUNCH": ("AWAKE", (("value", ("value", "app")),)),
    "ANSWER": ("ANSWER", (TEXT,)),
}
DONE = ("COMPLETE", "FINISH", "ABORT")
POINTS = ("point", "point1", "point2")


def system_prompt(config: TickConfig) -> str:
    return SYSTEM.format(
        tick=config.tick_s, frames=config.frames, memo=config.memo_chars
    )


def messages(
    system: str,
    task: str,
    log: list[str],
    window: list[tuple[float, str]],
    now: float,
) -> list[dict]:
    """One request: the system prompt, task and event log first, so the server's prefix cache covers them."""
    head = f"[任务]\n{task}\n\n[事件记录]\n" + ("\n".join(log) if log else "（无）")
    content = [{"type": "text", "text": head}]
    for t, url in window:
        content += [
            {"type": "text", "text": f"t={t:.1f}s"},
            {"type": "image_url", "image_url": {"url": url}},
        ]
    content.append({"type": "text", "text": f"现在 t={now:.1f}s。"})
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": content},
    ]


def first_json(text: str) -> str | None:
    """The first balanced {...} in text, strings respected."""
    start = text.find("{")
    if start < 0:
        return None
    in_string = escaped = False
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def valid_point(point) -> bool:
    if point is None:
        return True
    if not isinstance(point, (list, tuple)) or len(point) < 2:
        return False
    try:
        float(point[0]), float(point[1])
    except (TypeError, ValueError):
        return False
    return True


def steps(action: dict) -> list[dict]:
    """The inputs that make up an action, each of which the gate judges: the tap of a TYPE can land on a button, a newline presses Enter, which can send, and a finger that hardly moves taps."""
    if action["action"] == "SWIPE":
        start, end = (action.get(name, (500, 500)) for name in ("point1", "point2"))
        moved = [
            (float(end[axis]) - float(start[axis])) / 1000 * PHONE_VIEWPORT[axis]
            for axis in (0, 1)
        ]
        is_tap = math.hypot(*moved) <= TAP_SLOP_PX
        return [{"action": "CLICK", "point": start}] if is_tap else [action]
    elif action["action"] != "TYPE":
        return [action]
    else:
        first, *others = re.split(r"\r\n|\r|\n", str(action.get("value", "")))
    taps = [{"action": "CLICK", "point": action["point"]}] if "point" in action else []
    typed = {"action": "TYPE", "value": first, "clear": bool(action.get("clear"))}
    lines = [
        ({"action": "ENTER"}, {"action": "TYPE", "value": line}) for line in others
    ]
    return [*taps, typed, *itertools.chain.from_iterable(lines)]


def decision(answer: str) -> tuple[str, dict | None]:
    """(kind, action) for the text inside <ANSWER>: kind is wait, act, done or invalid."""
    answer = answer.strip()
    if answer.upper().startswith("WAIT"):
        return "wait", None
    try:
        parsed = json.loads(answer)
    except ValueError:
        extracted = first_json(answer)
        try:
            parsed = json.loads(extracted) if extracted else None
        except ValueError:
            parsed = None
    if not isinstance(parsed, dict):
        return "invalid", None
    name = str(parsed.get("action") or parsed.get("action_type") or "").strip().upper()
    if name == "WAIT":
        return "wait", None
    if name in DONE:
        return "done", {"action": "COMPLETE"}
    if name not in ACTIONS:
        return "invalid", None
    canonical, fields = ACTIONS[name]
    action = {"action": canonical}
    for key, sources in fields:
        source = next((k for k in sources if k in parsed), None)
        # note (luojiaxuan): a missing text is an empty one; a field that is null, false or 0 is left out.
        value = parsed[source] if source else ("" if key == "value" else None)
        if value not in (None, False):
            action[key] = value
    if not all(valid_point(action.get(key)) for key in POINTS):
        return "invalid", None
    return "act", action


def action_line(action: dict) -> str:
    """An action as the event log writes it."""
    return json.dumps(action, ensure_ascii=False)


def phone_context(
    viewport: tuple[int, int] = PHONE_VIEWPORT, config: TickConfig = TickConfig()
) -> dict:
    """Playwright context arguments for the phone screen the policy was trained on."""
    width, height = viewport
    return {
        "viewport": {"width": width, "height": height},
        "device_scale_factor": config.screen[0] / width,
        "is_mobile": True,
        "has_touch": True,
        "user_agent": PHONE_USER_AGENT,
    }


async def briefly(cleanup: Awaitable[None]) -> None:
    """Waits for a step of the clean-up, but not for long: a page busy in a script must not hold up a stop."""
    cleaning = asyncio.ensure_future(cleanup)
    cleaning.add_done_callback(lambda done: done.cancelled() or done.exception())
    await asyncio.wait([cleaning], timeout=0.1)


class Screencast:
    """The latest frame Chromium pushed (one arrives whenever the screen changes) as a JPEG data URL."""

    def __init__(self, page: Page, box: tuple[int, int]) -> None:
        self.page, self.box = page, box
        self.cdp = None
        self.latest: str | None = None
        self.latest_wall: float | None = None
        self.count = 0
        self.view = (1.0, 0.0, 0.0)
        self.revision = 0
        self.frame_revision = 0

    async def start(self) -> None:
        self.latest = None
        self.cdp = await self.page.context.new_cdp_session(self.page)
        self.page.on("framenavigated", self.navigated)
        self.cdp.on("Page.screencastFrame", self.on_frame)
        await self.cdp.send(
            "Page.startScreencast",
            {
                "format": "jpeg",
                "quality": 80,
                "maxWidth": self.box[0],
                "maxHeight": self.box[1],
                "everyNthFrame": 1,
            },
        )

    def navigated(self, frame: Frame) -> None:
        if frame == self.page.main_frame:
            self.revision += 1
        else:
            pass

    def on_frame(self, params: dict) -> None:
        asyncio.ensure_future(
            self.cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})
        )
        self.latest, self.count = (
            "data:image/jpeg;base64," + params["data"],
            self.count + 1,
        )
        metadata = params["metadata"]
        self.latest_wall = metadata.get("timestamp")
        view = (
            metadata["pageScaleFactor"],
            metadata["scrollOffsetX"],
            metadata["scrollOffsetY"],
        )
        if view != self.view:
            self.view = view
            self.revision += 1
        else:
            pass
        self.frame_revision = self.revision

    async def current_pan(self, revision: int) -> tuple[float, float] | None:
        """The pan for DOM hit testing if the decision still addresses the same viewport."""
        if revision != self.revision:
            return None
        else:
            old_scale, old_x, old_y = self.view
        try:
            scale, x, y, left, top = await self.page.evaluate(
                "() => {const v = visualViewport; return [v.scale, v.pageLeft, v.pageTop, v.offsetLeft, v.offsetTop]}"
            )
        except PlaywrightError:
            return None
        # note (XXXXRT666): a scroll can precede its screencast frame. The DOM rounds visual pan to CSS pixels.
        if (
            revision != self.revision
            or scale != old_scale
            or abs(x - old_x) >= 1
            or abs(y - old_y) >= 1
        ):
            return None
        else:
            return left, top

    async def first(self, timeout: float = 10.0) -> None:
        started = time.monotonic()
        while self.latest is None:
            if time.monotonic() - started > timeout:
                raise TimeoutError("no screencast frame")
            await asyncio.sleep(0.02)

    async def stop(self) -> None:
        if self.cdp is None:
            return
        self.page.remove_listener("framenavigated", self.navigated)
        await briefly(self.cdp.send("Page.stopScreencast"))
        await briefly(self.cdp.detach())


class TaskExpired(Exception):
    pass


class Phone:
    """Runs the policy's actions on a page with touch input: points are on a 0-1000 grid over the screen."""

    def __init__(self, page: Page, config: TickConfig = TickConfig()) -> None:
        self.page, self.screen = page, config.screen
        self.may_press: Callable[[], bool] = lambda: True
        self.pressed: Callable[[], None] = lambda: None
        self.first_tap: Callable[[], AbstractAsyncContextManager[None]] = nullcontext
        self.check_type_focus: Callable[[], Awaitable[None]] | None = None
        self.page_scale = 1.0
        self.last_tap_wall: float | None = None
        self.pan = (0.0, 0.0)
        self.expired: Callable[[], Awaitable[bool]] | None = None

    async def check_time(self) -> None:
        if self.expired is not None and await self.expired():
            raise TaskExpired

    def css(self, point) -> tuple[float, float]:
        # note (luojiaxuan): a missing point means the middle of the screen, as in the environment the
        # policy was trained in.
        x, y = (500.0, 500.0) if point is None else (float(point[0]), float(point[1]))
        width, height = self.screen
        viewport = self.page.viewport_size
        x = max(0.0, min(width - 1.0, x / 1000 * width))
        y = max(0.0, min(height - 1.0, y / 1000 * height))
        return (
            x / width * viewport["width"] / self.page_scale,
            y / height * viewport["height"] / self.page_scale,
        )

    async def tap(self, x: float, y: float) -> None:
        try:
            sent = time.time()
            await self.page.touchscreen.tap(x, y)
        except PlaywrightError:
            await self.check_time()
            sent = time.time()
            await self.page.mouse.click(x, y)
        self.last_tap_wall = sent

    @asynccontextmanager
    async def button_down(self, x: float, y: float) -> AsyncIterator[None]:
        await self.page.mouse.move(x, y)
        await self.check_time()
        if not self.may_press():
            raise PlaywrightError("Press interrupted while moving to the button")
        try:
            await self.page.mouse.down()
            self.pressed()
            yield
        except (asyncio.CancelledError, PlaywrightError, TaskExpired):
            await briefly(self.page.mouse.up())
            raise
        await self.page.mouse.up()

    async def long_press(self, x: float, y: float) -> None:
        async with self.button_down(x, y):
            await asyncio.sleep(0.8)

    async def swipe(self, start: tuple[float, float], end: tuple[float, float]) -> None:
        """Moves a finger, which scrolls the page; the mouse only selects text."""
        cdp = await self.page.context.new_cdp_session(self.page)

        async def touch(kind: str, *points: tuple[float, float]) -> None:
            await cdp.send(
                "Input.dispatchTouchEvent",
                {"type": kind, "touchPoints": [{"x": x, "y": y} for x, y in points]},
            )

        try:
            await self.check_time()
            await touch("touchStart", start)
            for step in range(1, SWIPE_STEPS + 1):
                await self.check_time()
                done = step / SWIPE_STEPS
                await touch(
                    "touchMove",
                    (
                        start[0] + (end[0] - start[0]) * done,
                        start[1] + (end[1] - start[1]) * done,
                    ),
                )
                await asyncio.sleep(SWIPE_STEP_S)
            await asyncio.sleep(SWIPE_REST_S)
            await touch("touchEnd")
        except (asyncio.CancelledError, PlaywrightError, TaskExpired):
            await briefly(touch("touchCancel"))
            raise
        finally:
            await briefly(cdp.detach())

    async def drag(self, start: tuple[float, float], end: tuple[float, float]) -> None:
        async with self.button_down(*start):
            await asyncio.sleep(0.5)
            await self.check_time()
            await self.page.mouse.move(*end, steps=10)

    async def back(self) -> None:
        cdp = await self.page.context.new_cdp_session(self.page)
        try:
            history = await cdp.send("Page.getNavigationHistory")
        finally:
            await briefly(cdp.detach())
        # note (XXXXRT666): a browser tab starts on a blank page, which the policy could never leave again.
        earlier = history["entries"][: history["currentIndex"]]
        if earlier and earlier[-1]["url"] != "about:blank":
            await self.check_time()
            await self.page.go_back(wait_until="commit")
        else:
            raise PlaywrightError("There is no page to go back to.")

    async def enter(self) -> None:
        await self.page.keyboard.press("Enter")

    async def type(self, text: str, clear: bool) -> None:
        if clear:
            await self.page.keyboard.press("ControlOrMeta+a")
            await self.check_time()
            await self.page.keyboard.press("Backspace")
        # note (XXXXRT666): Playwright finishes a call that is cancelled, so one call for the whole text would type on after a stop.
        for character in text:
            # A page can move focus to a button as we type. Space would press it.
            if character == " " and self.check_type_focus is not None:
                await self.check_type_focus()
            await self.check_time()
            await self.page.keyboard.type(character)

    async def run(self, action: dict) -> None:
        name = action["action"]
        if name == "CLICK":
            await self.tap(*self.css(action.get("point")))
        elif name == "DOUBLE_TAP":
            point = self.css(action.get("point"))
            async with self.first_tap():
                await self.check_time()
                await self.tap(*point)
                await asyncio.sleep(0.1)
            await self.check_time()
            await self.tap(*point)
        elif name == "LONGPRESS":
            await self.long_press(*self.css(action.get("point")))
        elif name == "TYPE":
            await self.type(str(action.get("value", "")), bool(action.get("clear")))
        elif name in ("SWIPE", "DRAG"):
            start, end = self.css(action.get("point1")), self.css(action.get("point2"))
            await (self.swipe if name == "SWIPE" else self.drag)(start, end)
        elif name == "BACK":
            await self.back()
        elif name == "ENTER":
            await self.enter()
        # note (luojiaxuan): HOME, RECENT and AWAKE are phone-level actions with nothing to do in one page; an
        # ANSWER is reported to the caller and changes nothing on the screen.


Clock = Callable[[], Awaitable[float]]
Gate = Callable[[dict], Awaitable[bool]]
OnAction = Callable[[dict, dict], Awaitable[None]]


class Permission(Protocol):
    generation: int

    def is_set(self) -> bool: ...


class TickPolicy:
    """The policy's server and sampling; episode() and run() play a task with it."""

    def __init__(
        self,
        base_url: str,
        model: str,
        config: TickConfig = TickConfig(),
        headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url, self.model, self.config = base_url.rstrip("/"), model, config
        self.headers = headers or {}
        self.system = system_prompt(config)

    def body(self, chat: list[dict]) -> dict:
        config = self.config
        return {
            "model": self.model,
            "messages": chat,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "stream": True,
            "stream_options": {"include_usage": True},
            # note (luojiaxuan): hybrid-thinking chat templates think unless told not to; others ignore it.
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def episode(self, page: Page, task: str, **options) -> TickEpisode:
        return TickEpisode(self, page, task, **options)

    async def run(self, page: Page, task: str, **options) -> dict:
        """Plays task on page (TickEpisode's options) and returns the episode's record."""
        episode = self.episode(page, task, **options)
        await episode.play()
        return episode.record()


class TickEpisode:
    """One task played on the tick loop: one request in flight at most, its action run as soon as its decision is
    decoded. It ends when the policy completes the task, the gate holds back an action, limit_s passes on the clock, or
    stopped is set.

    clock gives the task time (default: seconds since the start); gate, when given, is asked before each action, and
    False ends the episode without it; while may_act is cleared nothing is asked or done; on_action hears each action
    that ran, with its request's record. step_request lets the gateway name and time each streamed request.
    Between requests, follow returns the tab to watch or None while a popup loads. After a switch, the next
    decision and its inputs use only the new tab.
    """

    def __init__(
        self,
        policy: TickPolicy,
        page: Page,
        task: str,
        *,
        phone: Phone | None = None,
        clock: Clock | None = None,
        limit_s: float = math.inf,
        stopped: asyncio.Event | None = None,
        gate: Gate | None = None,
        follow: Callable[[], Awaitable[Page | None]] | None = None,
        may_act: Permission | None = None,
        on_action: OnAction | None = None,
        step_request: Callable[[dict], AbstractAsyncContextManager[dict]] = nullcontext,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.policy, self.page, self.task = policy, page, task
        self.phone = phone or Phone(page, policy.config)
        self.clock = clock or self.elapsed
        self.phone.expired = self.expired
        self.limit_s, self.stopped, self.gate, self.on_action = (
            limit_s,
            stopped,
            gate,
            on_action,
        )
        self.follow = follow
        self.may_act = may_act
        self.permission = self.current_permission()
        self.step_request = step_request
        self.client = client
        self.cast = Screencast(page, policy.config.frame_box)
        self.log: list[str] = []
        self.n_requests = 0
        self.requests: list[dict] = []
        self.answers: list[str] = []
        self.lags: list[float] = []
        self.ticks = self.skipped = self.late = 0
        self.completed = self.held = False
        self.acting: asyncio.Task[None] | None = None
        self.t0 = time.monotonic()
        self.revision: int | None = None
        self.refresh_view = False

    async def elapsed(self) -> float:
        return time.monotonic() - self.t0

    async def expired(self) -> bool:
        return self.limit_s < math.inf and await self.clock() >= self.limit_s

    def current_permission(self) -> int | None:
        if self.may_act is None:
            return 0
        else:
            return self.may_act.generation if self.may_act.is_set() else None

    def interrupted(self) -> bool:
        return self.permission is None or self.permission != self.current_permission()

    async def play(self) -> None:
        config = self.policy.config
        window: deque[tuple[float, str]] = deque(maxlen=config.frames)
        walls: deque[float | None] = deque(maxlen=config.frames)
        inflight: asyncio.Task | None = None
        own_client = self.client is None
        if own_client:
            self.client = httpx.AsyncClient(timeout=60)
        try:
            await self.cast.start()
            self.t0 = time.monotonic()
            await self.cast.first()
            while True:
                await asyncio.sleep(
                    max(0.0, self.t0 + self.ticks * config.tick_s - time.monotonic())
                )
                # note (luojiaxuan): how late the loop starts the tick, against its grid.
                self.lags.append(
                    time.monotonic() - (self.t0 + self.ticks * config.tick_s)
                )
                now = await self.clock()
                window.append((now, self.cast.latest))
                walls.append(self.cast.latest_wall)
                self.ticks += 1
                if inflight is not None and not inflight.done():
                    if now >= self.limit_s:
                        break
                    await asyncio.wait(
                        [inflight], timeout=min(config.late_start_s, self.limit_s - now)
                    )
                    now = await self.clock()
                    if inflight.done():
                        # note (XXXXRT666): the late request sees the screen of the moment it is sent.
                        window[-1] = (now, self.cast.latest)
                        walls[-1] = self.cast.latest_wall
                        self.late += 1
                    else:
                        pass
                else:
                    pass
                if inflight is not None and inflight.done():
                    self.completed = self.completed or inflight.result()
                    inflight = None
                if (
                    self.completed
                    or self.held
                    or now >= self.limit_s
                    or (self.stopped is not None and self.stopped.is_set())
                ):
                    break
                if inflight is not None:
                    self.skipped += 1
                elif (permission := self.current_permission()) is None:
                    pass
                else:
                    # Change tabs only after both the response and the input have finished.
                    page = await self.follow() if self.follow else self.page
                    if page is None:
                        self.skipped += 1
                        continue
                    if page is not self.page:
                        previous = self.cast
                        self.page = self.phone.page = page
                        self.cast = Screencast(page, config.frame_box)
                        self.cast.count = previous.count
                        self.phone.pan = (0.0, 0.0)
                        self.phone.last_tap_wall = None
                        self.refresh_view = True
                        await previous.stop()
                        try:
                            await self.cast.start()
                        except PlaywrightError:
                            if not page.is_closed():
                                raise
                        self.skipped += 1
                        continue
                    if self.cast.latest is None:
                        self.skipped += 1
                        continue
                    # A frame from before a tap on Send can make the policy tap its replacement.
                    # Give the page one tick to repaint. A static page may never send another frame.
                    tap = self.phone.last_tap_wall
                    self.phone.last_tap_wall = None
                    if tap is not None and walls[-1] is not None and walls[-1] < tap:
                        self.skipped += 1
                        continue
                    if self.refresh_view:
                        # note (XXXXRT666): after a stale press, the old screen can make the next decision aim at the same old position.
                        while len(window) > 1:
                            window.popleft()
                            walls.popleft()
                        self.refresh_view = False
                    else:
                        pass
                    self.phone.page_scale = self.cast.view[0]
                    self.revision = self.cast.frame_revision
                    self.permission = permission
                    inflight = asyncio.create_task(
                        self.decide(self.ticks - 1, list(window), list(walls), now)
                    )
        finally:
            # note (XXXXRT666): the action is a task of its own, which goes on when only its request is cancelled.
            running = [
                task
                for task in (inflight, self.acting)
                if task is not None and not task.done()
            ]
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)
            await self.cast.stop()
            if own_client:
                await self.client.aclose()

    async def decide(
        self, tick: int, frames: list, frame_walls: list, now: float
    ) -> bool:
        """One request, streamed: the action starts when its decision is complete, the memo is logged at the end."""
        policy = self.policy
        rec = {
            "tick": tick,
            "t_send": now,
            "frame_t": [t for t, _ in frames],
            "frame_wall": frame_walls,
        }
        chat = messages(policy.system, self.task, self.log, frames, now)
        sent = time.monotonic()
        text, kind = "", None
        self.acting = None

        def found(answer: str) -> str:
            rec["answer_s"] = time.monotonic() - sent
            rec["kind"], action = decision(answer)
            if rec["kind"] == "act" and not self.interrupted():
                rec["action"] = action_line(action)
                self.acting = asyncio.create_task(self.execute(action, rec))
            else:
                pass
            return rec["kind"]

        async with self.step_request(policy.body(chat)) as body:
            self.n_requests += 1
            async with self.client.stream(
                "POST",
                f"{policy.base_url}/chat/completions",
                json=body,
                headers=policy.headers,
            ) as reply:
                reply.raise_for_status()
                async for line in event_lines(reply.aiter_bytes()):
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                        rec["prompt_tokens"] = usage.get("prompt_tokens")
                        rec["completion_tokens"] = usage.get("completion_tokens")
                        rec["cached_tokens"] = (
                            usage.get("prompt_tokens_details") or {}
                        ).get("cached_tokens")
                    choices = action_choices(chunk.get("choices") or [])
                    if not choices:
                        continue
                    if not text:
                        rec["first_token"] = time.monotonic() - sent
                    text += choices[0].get("delta", {}).get("content") or ""
                    if kind is None and (match := ANSWER_RE.search(text)):
                        kind = found(match.group(1))
        if kind is None and (match := ANSWER_RE.search(text + "</ANSWER>")):
            kind = found(match.group(1))
        rec["latency"] = time.monotonic() - sent
        rec["output"] = text
        if kind is None:
            rec["kind"] = kind = "invalid"
        if self.acting is not None:
            await self.acting
        elif self.interrupted() or await self.expired():
            # A pause can begin and end while a completion or its memo is streaming.
            rec["kind"] = "dropped"
            self.refresh_view = True
        else:
            pass
        memo = MEMO_RE.search(text)
        if (
            rec["kind"] != "dropped"
            and not self.interrupted()
            and not rec.get("held")
            and not rec.get("error")
            and memo
            and memo.group(1).strip()
        ):
            t = rec["t_sent_action"] if "t_sent_action" in rec else await self.clock()
            self.log.append(f"t={t:.1f}s 备忘：{memo.group(1).strip()}")
        rec["t_done"] = await self.clock()
        self.requests.append(rec)
        return rec["kind"] == "done"

    async def drop_press(self, rec: dict) -> None:
        rec["kind"] = "dropped"
        del rec["action"]
        self.refresh_view = True
        if self.follow and self.page.is_closed():
            return
        if (
            self.cast.frame_revision == self.revision
            or self.cast.frame_revision != self.cast.revision
        ):
            # note (XXXXRT666): a navigation need not repaint. Start a new cast if no frame of the new view has arrived.
            await self.cast.stop()
            await self.cast.start()
            await self.cast.first()
        else:
            pass

    async def execute(self, action: dict, rec: dict) -> None:
        inputs = steps(action)
        press = inputs[0]["action"] in (
            "CLICK",
            "DOUBLE_TAP",
            "LONGPRESS",
            "DRAG",
            "SWIPE",
        )
        if self.revision is not None and press:
            pan = await self.cast.current_pan(self.revision)
            if pan is None:
                await self.drop_press(rec)
                return
            else:
                self.phone.pan = pan
        else:
            pass
        started = None

        def sent() -> None:
            rec["t_sent_action"] = now
            self.log.append(f"t={now:.1f}s 动作：{rec['action']}")

        try:
            for step in inputs:
                if self.gate is not None and await self.expired():
                    raise TaskExpired
                if self.gate is not None and not await self.gate(step):
                    rec["held"] = self.held = True
                    return
                if started is not None:
                    await asyncio.sleep(0.1)
                if (
                    step["action"] == "TYPE"
                    and (step.get("value") or step.get("clear"))
                    and self.phone.check_type_focus is not None
                ):
                    await self.phone.check_type_focus()
                now = await self.clock()
                if now >= self.limit_s:
                    raise TaskExpired
                if started is None:
                    started = time.monotonic()
                    if step["action"] in ("LONGPRESS", "DRAG"):
                        # Permission can change during the move. Record the press before waiting or dragging.
                        self.phone.pressed = sent
                    else:
                        # BACK can find no previous page. Only log it once navigation was possible.
                        if step["action"] == "BACK":
                            await self.phone.run(step)
                        sent()
                if step["action"] != "BACK":
                    await self.phone.run(step)
        except TaskExpired:
            if started is None:
                rec["kind"] = "dropped"
                return
            else:
                rec["error"] = "Task time limit reached during input."
        except PlaywrightError as exc:
            rec["error"] = str(exc).splitlines()[0][:200]
            if (press and "t_sent_action" not in rec) or (
                started is None and inputs[0]["action"] in ("BACK", "ENTER")
            ):
                # The gate failed before input. A memo about this press would tell the policy it succeeded.
                await self.drop_press(rec)
            else:
                pass
        rec["exec_s"] = 0.0 if started is None else time.monotonic() - started
        rec["action_done_wall"] = time.time()
        if action["action"] == "ANSWER" and "error" not in rec:
            self.answers.append(str(action.get("value", "")))
        if self.on_action is not None:
            await self.on_action(action, rec)

    def record(self) -> dict:
        error = None
        if (
            self.completed
            and not self.answers
            and not any("t_sent_action" in r for r in self.requests)
        ):
            error = next(
                (r["error"] for r in self.requests if "error" in r and "action" in r),
                None,
            )
        return {
            "completed": self.completed and not error,
            "error": error,
            "held": self.held,
            "answer": self.answers[-1] if self.answers else None,
            "ticks": self.ticks,
            "skipped": self.skipped,
            "late": self.late,
            "n_requests": self.n_requests,
            "screencast_frames": self.cast.count,
            "tick_lag_mean": sum(self.lags) / len(self.lags) if self.lags else None,
            "tick_lag_max": max(self.lags, default=None),
            "log": self.log,
            "requests": self.requests,
        }


def summary(
    requests: list[dict], ticks: int, skipped: int, n_requests: int | None
) -> dict:
    """Count client attempts, including interruptions. Only recorded decisions contribute timings and kinds."""

    def quantiles(values: list[float]) -> dict | None:
        if not values:
            return None
        values = sorted(values)
        pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]
        return {
            "n": len(values),
            "p50": pick(0.5),
            "p90": pick(0.9),
            "mean": sum(values) / len(values),
        }

    decode = [
        (r["latency"] - r["first_token"]) / (r["completion_tokens"] - 1) * 1000
        for r in requests
        if r.get("completion_tokens", 0) > 1 and "first_token" in r
    ]
    return {
        "requests": n_requests,
        "recorded_requests": len(requests),
        "ticks": ticks,
        "skipped_share": skipped / ticks if ticks else None,
        "first_token_s": quantiles(
            [r["first_token"] for r in requests if "first_token" in r]
        ),
        "decision_s": quantiles([r["answer_s"] for r in requests if "answer_s" in r]),
        "request_s": quantiles([r["latency"] for r in requests]),
        "decode_ms_per_token": quantiles(decode),
        "kinds": {
            k: sum(r["kind"] == k for r in requests)
            for k in ("wait", "act", "done", "dropped", "invalid")
        },
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task")
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="gui-duplex-agent-tick")
    parser.add_argument(
        "--start-url",
        default=str(Path(__file__).parent.parent / "testpage" / "code.html"),
    )
    parser.add_argument(
        "--limit",
        type=float,
        default=60.0,
        help="seconds after which the episode stops",
    )
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--video", help="record the page to this folder")
    parser.add_argument(
        "--out",
        help="write the episode record (requests, event log, summary) to this JSON file",
    )
    args = parser.parse_args()
    url = (
        args.start_url
        if "://" in args.start_url
        else Path(args.start_url).resolve().as_uri()
    )
    policy = TickPolicy(args.base_url, args.model)

    async def on_action(action: dict, rec: dict) -> None:
        if "error" in rec:
            print(rec["error"], flush=True)
            return
        print(
            f"t={rec['t_sent_action']:5.1f}s  {rec['action']}  (decision {rec['answer_s'] * 1000:.0f} ms)",
            flush=True,
        )

    context_args = phone_context()
    if args.video:
        context_args.update(
            record_video_dir=args.video, record_video_size=context_args["viewport"]
        )
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=not args.headed)
        context = await browser.new_context(**context_args)
        page = await context.new_page()
        await page.goto(url, wait_until="load")
        episode = await policy.run(
            page, args.task, limit_s=args.limit, on_action=on_action
        )
        await context.close()
        await browser.close()
    stats = summary(
        episode["requests"], episode["ticks"], episode["skipped"], episode["n_requests"]
    )
    print(
        json.dumps(
            {"completed": episode["completed"], "answer": episode["answer"], **stats},
            ensure_ascii=False,
            indent=1,
        )
    )
    if args.out:
        Path(args.out).write_text(
            json.dumps({**episode, "summary": stats}, ensure_ascii=False, indent=1)
        )


if __name__ == "__main__":
    asyncio.run(main())
