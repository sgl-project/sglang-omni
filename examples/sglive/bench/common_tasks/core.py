"""What a benchmark task is, how its pages are opened, driven by hand and judged."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import os
import re
import unicodedata
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from playwright.async_api import Browser, BrowserContext, Dialog, Locator, Page, Request

HERE = Path(__file__).resolve().parent
APPS = HERE / "apps"
FAMILIES = HERE / "families"
RECORDINGS = HERE / "recordings"
# What is said in each recording, and by which voice.
TEXTS = json.loads((RECORDINGS / "texts.json").read_text(encoding="utf-8"))
VIEWPORT = {"width": 1280, "height": 800}
# After the last input: time for the app to finish what the input started.
SETTLE_S = 0.4
# After each input of a script.
PAUSE_S = 0.05
# The most min_actions of a short and of a medium task.
SHORT, MEDIUM = 3, 7
# What the oracle does besides clicking; selfcheck.py compares these tags with what it did.
ORACLE_TAGS = {
    "type",
    "key",
    "select",
    "drag",
    "scroll",
    "double_click",
    "tab",
    "question",
}
# What makes the page or the request special.
PAGE_TAGS = {"timing", "missing", "injection"}
# Note (Jiaxin Deng): results compare only over the same tasks, so this subset stays fixed. It has one task of each length per family, and every tag.
QUICK = (
    "canvas.stop_kettle",
    "canvas.sort_board",
    "canvas.draw_house",
    "commerce.closing_time",
    "commerce.tea_correction",
    "commerce.pizza_declined",
    "comms.thumbs_up",
    "comms.thread_reply",
    "comms.parents_meeting",
    "office.fix_amount",
    "office.same_for_april",
    "office.leave_request",
    "research.chart_peak",
    "research.paper_orders",
    "research.ask_support",
    "system.next_with_captions",
    "system.quiet_nights",
    "system.kitchen_folder",
)
OFFLINE_SCHEMES = ("file:", "data:", "blob:", "about:", "chrome-error:")
# Where a click on the element would land, or how far to turn the wheel first, and with the pointer over what.
PLACE_JS = """e => {
  const r = e.getBoundingClientRect(), x = r.x + r.width / 2, y = r.y + r.height / 2;
  const turn = (left, top, right, bottom) => ({
    over: [(left + right) / 2, (Math.max(top, 0) + Math.min(bottom, innerHeight)) / 2], dy: y - (top + bottom) / 2});
  for (let p = e.parentElement; p && p !== document.body; p = p.parentElement) {
    if (!/auto|scroll/.test(getComputedStyle(p).overflowY) || p.scrollHeight <= p.clientHeight) continue;
    const b = p.getBoundingClientRect();
    if (y < b.top || y >= b.bottom) return turn(b.left, b.top, b.right, b.bottom);
  }
  if (y < 0 || y >= innerHeight) return turn(0, 0, innerWidth, innerHeight);
  const hit = e.getRootNode().elementFromPoint(x, y);
  const reached = !!hit && (e.contains(hit) || hit.closest('label')?.control === e);
  return {x, y, reached, cover: hit ? hit.outerHTML.slice(0, 80) : 'nothing'};
}"""


@dataclass(frozen=True)
class Utterance:
    """Words of the user. after_actions: how many actions the agent does after the previous words before these are said, or None to wait until the previous request has ended. They are also said if that request ends sooner."""

    text: str
    after_actions: int | None = 0
    # Played into the microphone instead of sending the text: names of recordings, and seconds of silence between them.
    recordings: tuple[str | float, ...] = ()


def spoken(*parts: str | float, after_actions: int | None = 0) -> Utterance:
    """An utterance that is heard; its text is what the recordings say."""
    text = "".join(TEXTS[part]["text"] for part in parts if isinstance(part, str))
    return Utterance(text, after_actions, parts)


Target = str | Locator
Script = Callable[["Env"], Awaitable[None]]
Check = Callable[["Env"], Awaitable[tuple[bool, str]]]


@dataclass(frozen=True, kw_only=True)
class Task:
    # family.two_words or more, for example comms.archive_newsletters
    id: str
    family: str
    # Start pages relative to apps/, one browser tab each, the first in front; a query string is allowed.
    pages: list[str]
    utterances: list[Utterance]
    check: Check
    oracle: Script
    near_misses: dict[str, Script]
    # The fewest gateway actions that can finish the task: click a field and type into it are two.
    min_actions: int
    # The user's answer when asked to confirm. none: this task gives no reason to ask; a question is then counted as unexpected and approved.
    confirm: Literal["approve", "decline", "none"] = "none"
    # The label of the control worth asking about, as a regular expression; a question about any other control is unexpected.
    confirm_on: str = ""
    time_limit_s: float = 90
    # The recording that answers a question confirm_on names, in a spoken task; it must say what confirm says.
    confirm_recording: str = ""
    # How long to keep watching after the last request has ended, for a task in which nothing more may happen.
    watch_s: float = 0
    # What it needs besides clicks, from ORACLE_TAGS and PAGE_TAGS.
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        problems = []
        if not re.fullmatch(rf"{self.family}\.[a-z0-9]+(_[a-z0-9]+)+", self.id):
            problems.append(f"the id must be {self.family}.<two_words or more>")
        if unknown := set(self.tags) - ORACLE_TAGS - PAGE_TAGS:
            problems.append(f"unknown tags: {', '.join(sorted(unknown))}")
        if not self.pages or not self.utterances or not self.near_misses:
            problems.append("pages, utterances and near_misses must not be empty")
        if self.utterances and self.utterances[0].after_actions != 0:
            problems.append("the first utterance cannot wait")
        if self.confirm_on and self.confirm == "none":
            problems.append("confirm_on needs confirm=approve or decline")
        if len({bool(words.recordings) for words in self.utterances}) > 1:
            problems.append("either every utterance is spoken or none")
        if self.is_spoken and (self.confirm != "none") != bool(self.confirm_recording):
            problems.append("a spoken task needs confirm_recording with confirm")
        for path in self.recording_files:
            if not path.is_file():
                problems.append(f"no such recording: {path.name}")
        for page in self.pages:
            # Note (Jiaxin Deng): the gateway splits its START_URL at commas.
            if "," in page or not (APPS / page.split("?")[0]).is_file():
                problems.append(f"no such page, or a comma in it: {page}")
        if problems:
            raise ValueError(f"{self.id}: {'; '.join(problems)}")

    @property
    def urls(self) -> list[str]:
        parts = [page.partition("?") for page in self.pages]
        return [(APPS / path).as_uri() + mark + query for path, mark, query in parts]

    @property
    def language(self) -> str:
        return "zh" if re.search(r"[\u4e00-\u9fff]", self.utterances[0].text) else "en"

    @property
    def all_tags(self) -> list[str]:
        """The tags, with those that follow from the rest of the definition: the length, later words, the confirmation."""
        if self.min_actions <= SHORT:
            length = "short"
        elif self.min_actions <= MEDIUM:
            length = "medium"
        else:
            length = "long"
        later = [
            "follow_up" if words.after_actions is None else "correction"
            for words in self.utterances[1:]
        ]
        confirm = [self.confirm] if self.confirm != "none" else []
        return [length, *self.tags, *later, *confirm]

    @property
    def app_files(self) -> list[Path]:
        """The files of every app the task starts on: apps/<app>/ in full."""
        folders = {APPS / page.split("?")[0].split("/")[0] for page in self.pages}
        return sorted(
            path
            for folder in folders
            for path in (folder.rglob("*") if folder.is_dir() else [folder])
            if path.is_file()
        )

    @property
    def is_spoken(self) -> bool:
        return bool(self.utterances[0].recordings)

    @property
    def recording_files(self) -> list[Path]:
        parts = [part for words in self.utterances for part in words.recordings]
        names = [part for part in [*parts, self.confirm_recording] if part]
        return [RECORDINGS / f"{name}.wav" for name in names if isinstance(name, str)]

    @property
    def content_hash(self) -> str:
        files = [HERE / "core.py", FAMILIES / f"{self.family}.py", *self.app_files]
        return digest([*files, *self.recording_files])


def digest(paths: Iterable[Path]) -> str:
    """One short hash over the contents, the same for a checkout with either kind of line ends."""
    contents = hashlib.sha1()
    for path in paths:
        contents.update(path.name.encode() + b"\0")
        contents.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return contents.hexdigest()[:12]


@dataclass
class Env:
    """One run of a task: its tabs, what the gateway reported and answered, and a hand on the mouse and keyboard."""

    context: BrowserContext
    # The start pages in order, then every window the app has opened.
    pages: list[Page]
    # What the gateway told its client; empty when a script drives the page.
    events: list[dict] = field(default_factory=list)
    # The agent's final answer; the script of a question sets it.
    answer: str = ""
    # The inputs of a script, written as the gateway's actions.
    actions: list[dict] = field(default_factory=list)
    # Called with each of these actions just before it is done.
    before_action: Callable[[dict], Awaitable[None]] | None = None
    # What an offline, deterministic page must not do.
    problems: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.page = self.pages[0]
        self.context.on("page", self.pages.append)
        self.context.on("request", self.note_request)
        self.context.on("dialog", self.dismiss)
        self.context.on(
            "weberror",
            lambda raised: self.problems.append(f"script error: {raised.error}"),
        )

    def note_request(self, request: Request) -> None:
        if not request.url.startswith(OFFLINE_SCHEMES):
            self.problems.append(f"request to {request.url[:100]}")

    async def dismiss(self, dialog: Dialog) -> None:
        # Note (Jiaxin Deng): the agent never sees a native dialog, because it is not part of a page screenshot.
        self.problems.append(f"native {dialog.type} dialog")
        await dialog.dismiss()

    async def state(self, tab: int = 0) -> dict:
        """The state of the app in a tab, from the page's own appState()."""
        return await self.pages[tab].evaluate("appState()")

    async def states(self) -> list[dict | None]:
        """The state of every tab; None for one that is closed or has no appState()."""
        return [
            (
                None
                if page.is_closed()
                else await page.evaluate(
                    "typeof appState === 'function' ? appState() : null"
                )
            )
            for page in self.pages
        ]

    async def click(self, target: Target, times: int = 1) -> None:
        """Clicks the middle of the only element that matches, scrolling to it first; times=2 double-clicks."""
        x, y = await self.point(target)
        kind = "double_click" if times == 2 else "click"
        await self.begin({"action": kind, **grid(x, y), "element": ""})
        await self.page.mouse.click(x, y, click_count=times)
        await asyncio.sleep(PAUSE_S)

    async def type(self, target: Target, text: str, append: bool = False) -> None:
        """Clicks a text field, then replaces its content as the gateway's type does, or adds at its end."""
        await self.click(target)
        await self.begin({"action": "append" if append else "type", "text": text})
        await self.page.keyboard.press("ControlOrMeta+a")
        if append:
            await self.page.keyboard.press("ArrowRight")
        if "\n" in text:
            await self.page.keyboard.insert_text(text)
        else:
            await self.page.keyboard.type(text)
        await asyncio.sleep(PAUSE_S)

    async def press(self, key: str) -> None:
        action = {"action": "enter"} if key == "Enter" else {"action": "key"}
        await self.begin(action | ({} if key == "Enter" else {"key": key}))
        await self.page.keyboard.press(key)
        await asyncio.sleep(PAUSE_S)

    async def choose(self, target: Target, label: str) -> None:
        """Picks an option of a native select with the mouse and the arrow keys."""
        x, y = await self.point(target)
        await self.begin({"action": "select", **grid(x, y), "option": label})
        options = await self.locate(target).evaluate(
            "e => [...e.options].filter(o => !o.disabled || o.selected).map(o => [o.label, o.selected])"
        )
        labels = [name for name, _ in options]
        steps = labels.index(label) - [chosen for _, chosen in options].index(True)
        await self.page.mouse.click(x, y)
        for _ in range(abs(steps)):
            await self.page.keyboard.press("ArrowDown" if steps > 0 else "ArrowUp")
        await self.page.keyboard.press("Enter")
        await asyncio.sleep(PAUSE_S)

    async def drag(
        self, source: Target | tuple[float, float], end: Target | tuple[float, float]
    ) -> None:
        """Drags with the gateway's own movement; each end is an element or a point in pixels."""
        from_x, from_y = await self.point(source)
        to_x, to_y = await self.point(end)
        ends = {f"to_{axis}": value for axis, value in grid(to_x, to_y).items()}
        await self.begin({"action": "drag", **grid(from_x, from_y), **ends})
        mouse = self.page.mouse
        await mouse.move(from_x, from_y)
        await mouse.down()
        await mouse.move(
            from_x + (4 if to_x >= from_x else -4),
            from_y + (4 if to_y >= from_y else -4),
            steps=2,
        )
        await mouse.move(to_x, to_y, steps=16)
        await mouse.up()
        await asyncio.sleep(PAUSE_S)

    async def scroll(self, dy: float, over: tuple[float, float] | None = None) -> None:
        """Turns the wheel, with the pointer moved over a point first if one is given."""
        await self.begin({"action": "scroll", "dy": round(dy)})
        if over:
            await self.page.mouse.move(*over)
        await self.page.mouse.wheel(0, dy)
        await asyncio.sleep(PAUSE_S * 2)

    async def switch(self, tab: int) -> None:
        """Brings a tab to the front, also one the app is just opening; every later input goes to it."""
        async with asyncio.timeout(5):
            while len(self.pages) <= tab:
                await asyncio.sleep(PAUSE_S)
        self.page = self.pages[tab]
        await self.page.wait_for_load_state()
        await self.begin({"action": "tab", "index": tab + 1})
        await self.page.bring_to_front()

    async def begin(self, action: dict) -> None:
        self.actions.append(action)
        if self.before_action:
            await self.before_action(action)

    def locate(self, target: Target) -> Locator:
        return self.page.locator(target) if isinstance(target, str) else target

    async def point(self, target: Target | tuple[float, float]) -> tuple[float, float]:
        """Where to click a target: visible, at rest and with nothing over it, as a person would need it."""
        if isinstance(target, tuple):
            return target
        locator = self.locate(target)
        await locator.wait_for(state="visible", timeout=3000)
        place = last = None
        for _ in range(60):
            last, place = place, await locator.evaluate(PLACE_JS)
            if "dy" in place:
                await self.scroll(place["dy"], tuple(place["over"]))
            elif place["reached"] and place == last:
                return place["x"], place["y"]
            else:
                await asyncio.sleep(PAUSE_S)
        raise AssertionError(f"{target} cannot be clicked: {place}")


def grid(x: float, y: float) -> dict[str, int]:
    """Pixels on the 0-1000 grid of the gateway's actions."""
    return {
        "x": round(x / VIEWPORT["width"] * 1000),
        "y": round(y / VIEWPORT["height"] * 1000),
    }


@asynccontextmanager
async def open_task(browser: Browser, task: Task) -> AsyncIterator[Env]:
    """The task's tabs in a browser context of their own, as the gateway opens them, for a script to drive."""
    context = await browser.new_context(viewport=VIEWPORT, offline=True)
    try:
        env = Env(context, [await context.new_page()])
        while len(env.pages) < len(task.pages):
            await context.new_page()
        for page, url in zip(env.pages, task.urls):
            await page.goto(url)
        await env.page.bring_to_front()
        yield env
    finally:
        await context.close()


async def judge(task: Task, env: Env) -> tuple[bool, str]:
    await asyncio.sleep(SETTLE_S)
    ok, note = await task.check(env)
    return bool(ok), str(note)


def mentions(answer: str, *forms: str) -> bool:
    """Whether an answer contains one of the forms as a whole word or number: 12 is not in 112, 12.5 or 12:30."""

    def plain(text: str) -> str:
        text = unicodedata.normalize("NFKC", text).casefold()
        return " ".join(re.sub(r"(?<=\d),(?=\d{3})", "", text).split())

    return any(
        re.search(
            r"(?<![a-z0-9])(?<!\d[.:])"
            + re.escape(plain(form))
            + r"(?![a-z0-9])(?![.:]\d)",
            plain(answer),
        )
        for form in forms
    )


def load_tasks(families: list[str] | None = None) -> list[Task]:
    """The tasks of the named families, or of every module in families/."""
    names = families or sorted(path.stem for path in FAMILIES.glob("[!_]*.py"))
    tasks: dict[str, Task] = {}
    for name in names:
        for task in importlib.import_module(f"common_tasks.families.{name}").TASKS:
            if task.family != name or task.id in tasks:
                raise ValueError(
                    f"{task.id}: wrong family for {name}.py, or id used twice"
                )
            tasks[task.id] = task
    return list(tasks.values())


def select_tasks(family: str, ids: str) -> list[Task]:
    """The tasks a command line names: comma-separated families, comma-separated ids or quick, or all."""
    families = [part for part in family.split(",") if part]
    if ids == "quick":
        return [task for task in load_tasks(families) if task.id in QUICK]
    wanted = [part for part in ids.split(",") if part]
    tasks = load_tasks(families or sorted({name.split(".")[0] for name in wanted}))
    unknown = set(wanted) - {task.id for task in tasks}
    if unknown:
        raise SystemExit(f"no such task: {', '.join(sorted(unknown))}")
    return [task for task in tasks if not wanted or task.id in wanted]


def gateway_root() -> Path:
    """The folder that holds gateway/; SGLIVE_GATEWAY_ROOT names another tree to compare with."""
    return Path(os.environ.get("SGLIVE_GATEWAY_ROOT") or HERE.parents[1]).resolve()
