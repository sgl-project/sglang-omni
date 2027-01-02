"""Runs one request: screenshot, a few actions, look again."""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import logging
import os
import re
import time
from contextlib import AbstractContextManager, AsyncExitStack, aclosing, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic, monotonic_ns
from typing import Awaitable, Callable, Protocol

import anthropic
import httpx
from gateway.config import settings
from gateway.executor import browser
from gateway.executor.actions import (
    AIMED,
    ENDS_STEP,
    SENDS,
    ActionText,
    after_thinking,
    is_command,
    one_word,
    presses_enter,
    presses_focused,
    same_action,
    split_shortcut,
)
from gateway.executor.browser import (
    BrowserActions,
    NativeObservationInvalidated,
    TextTooLong,
    UserActed,
    WaitCapture,
    changed_line,
    page_change,
    released_on_cancel,
    repeat_key,
)
from gateway.executor.checks import (
    APPROVE_ALL,
    CAREFUL_WAIT_S,
    DropdownOpen,
    NeedlessMark,
    PageChecks,
    SpeechChanged,
    SpeechCheck,
    TaskPaused,
    Unanswered,
)
from gateway.executor.click_review import (
    ClickReview,
    HasExpectedClicks,
    LineStream,
    basic_round,
)
from gateway.executor.model import (
    CLICK_FORMAT,
    COMMAND_FORMAT,
    REQUEST,
    ModelCalls,
    RejectedLine,
    list_rows,
    missing_rows,
    newest_rows,
    progress_report,
    wait_after,
)
from gateway.executor.options import (
    CHECKS,
    CLIENT,
    DESKTOP,
    DUMP_DIR,
    MACOS,
    STYLE,
    VIEWPORT,
    WINDOWS,
    dump,
)
from gateway.executor.prefill import FramePrefill
from gateway.executor.prompts import (
    CHECK_DONE,
    NO_LIST_NOTE,
    NOTE_PLACE,
    OUT_OF_STEPS,
    UNSAVED_DONE,
    UNSEEN_DONE,
)
from gateway.executor.requests import DIRECT_LOOPBACK, data_url, line_body
from gateway.executor.screen import (
    SCROLL_WAIT_S,
    SMALL_CHANGE_REPEATS,
    STOPPED_NOTE,
    WAITED_NOTE,
    ScreenSample,
    VisualChange,
    classify_wait_change,
    comparable_previous,
    history_parts,
    looks_same,
    no_effect,
    reacted_to_send,
    screen_change,
)
from gateway.executor.tabs import DOWNLOAD_ENDS, DOWNLOAD_STARTED, Tabs
from gateway.executor.targets import changed_under, control_key
from gateway.executor.task_speech import (
    PlannedClick,
    TaskSpeech,
    can_continue,
    remaining_clicks,
)
from gateway.executor.wait import WaitPace, confirm_preview
from gateway.model_profiles import model_profile
from gateway.remote import ClientLook, TakenOver, client_click_target, client_result
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import JSHandle, Page
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright

MAX_STEPS = settings.max_steps
WAIT_ACTION_RADIUS_PX = 48
KEY_SETTLE_S = 0.12
SLOW_DESKTOP_KEYS = ("enter", "return", "numpadenter", "tab", "escape", "esc")


def settle_seconds(action: dict) -> float:
    kind = action["action"]
    if kind in ("type", "append", "hold"):
        return KEY_SETTLE_S
    elif kind in ("key", "press_key"):
        modifiers, name = split_shortcut(action["key"])
        return (
            KEY_SETTLE_S
            if not modifiers and name not in SLOW_DESKTOP_KEYS
            else browser.SETTLE_S
        )
    else:
        return browser.SETTLE_S


# How many steps in a row may be skipped because the screen changed under them, before the request is given up.
SKIPS_IN_A_ROW = 3
# How often one request is compared with the screen; the done after the last check counts as it is.
MAX_CHECKS = 2
PARTIAL_RESULT_TIMEOUT_S = 30
PARTIAL_RESULT_SHOT_TIMEOUT_S = 8
DUMP_COUNTER = itertools.count(1)
REVIEW_REPEAT = os.environ.get("SGLIVE_REVIEW_REPEAT") == "1"
CLICK_SEQUENCE_HINT = os.environ.get("SGLIVE_CLICK_SEQUENCE_HINT") == "1"

EVENT_DRIVEN = os.environ.get("EXECUTOR_EVENT_DRIVEN", "1") == "1"
WAIT_INSTRUCTION = (
    "wait                 the requested task is active but the page or opponent is not ready; "
    "wait for a new observation and decide again. Do not use ignore or done just because no action is available."
)
logger = logging.getLogger(__name__)


def action_region(pixel: tuple[int, int] | None, size: tuple[int, int]):
    width, height = size
    if pixel is None or not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
        return None
    x, y = pixel
    return (
        max(0, x - WAIT_ACTION_RADIUS_PX) / width,
        max(0, y - WAIT_ACTION_RADIUS_PX) / height,
        min(width, x + WAIT_ACTION_RADIUS_PX) / width,
        min(height, y + WAIT_ACTION_RADIUS_PX) / height,
    )


def wait_click_input(action: dict) -> dict | None:
    if (
        action["action"] not in ("click", "double_click")
        or "x" not in action
        or "y" not in action
    ):
        return None

    return {
        key: action[key].lower() if key == "modifiers" else action[key]
        for key in ("action", "x", "y", "modifiers")
        if key in action
    }


class Ignored:
    """A first-step ignore is distinct from a completed answer containing the word "ignored"."""


IGNORED = Ignored()


@dataclass
class ScreenPrefill(FramePrefill):
    """Prefills the screen and the head of the request's text while the user is still saying the request."""

    # Its request() gives the server settings step 0 will send.
    camera: Executor | None = None
    # Its requests end before the user's words, so a reply to them is never used.
    drafts = False
    # Note (Jiaxin Deng): the claim uses the head as last sent, not step 0's own: a superseded task adds a session line
    # in between, and the step then still shares what comes before that line.
    head: str = ""

    async def bodies(self, shot: bytes, task: str = "") -> list[dict]:
        # Note (Jiaxin Deng): with the help step 0 gets on this page; words that ask to hold come too late for a prefill.
        self.camera.draw_help, self.camera.hold_help, _ = await self.camera.offers(
            task or self.head
        )
        image = data_url(shot)
        system = self.camera.line_system_prompt()
        # Note (Jiaxin Deng): sglang may keep its state just past the shared text, where no other text can reuse it;
        # a second request with a different ending makes it keep one before that.
        return [
            self.camera.request(
                line_body(
                    self.camera.model,
                    image,
                    REQUEST + self.head + ending,
                    system,
                )
            )
            for ending in ("", "-")
        ]


SENT_NOTE = "   (it happened and cannot be undone)"
SAYS_SENT = re.compile(
    r"\b(?:sent|submitted|replied)\b|已经?(?:发送|发出|回复|提交|發送|回覆)|(?:发送|發送|提交)(?:了|成功)|[发發]送?[给給]",
    re.I,
)
SAYS_NOT_SENT = re.compile(
    r"(?:\b(?:not|never)|n['’]t)\s+(?:\w+\s+){0,2}(?:sent|submitted|replied)\b"
    # The object can stand between, as in "没有把报告发送给 Bob"; "未读邮件已发送" is a claim all the same.
    r"|(?:[没沒]|未(?![读讀])|[无無]法|不能)[^，。；！？、,;!?\n已]{0,40}?(?:发|發|回复|回覆|提交)[^，。；！？、,;!?\s已]{0,3}"
    # Only these words may follow 不 and 别: "不小心发给了 Bob" and "分别发给了两人" are claims.
    r"|(?:不|(?<![分特])[别別]|勿|取消)(?:[会會要能再想必用可需直接立即马馬上打算准备準備应應该該]){0,6}(?:[把将將给給向][^，。；！？、,;!?\n已]{0,40}?)?"
    r"(?:发|發|回复|回覆|提交)[^，。；！？、,;!?\s已]{0,3}",
    re.I,
)
# A bare done after this note confirms the answer before it.
SENT_DOUBT = "done   NOT CONFIRMED:"
# note (Yanchuan Tang): a refresh that shows nothing new is another look at what the task waits for, not a click that missed.
REFRESHES = re.compile(
    # Twice, as a button can show one name and announce another ("Reload Reload this page").
    r"(?:\W*(?:reload|refresh)(?:\W+(?:the|this|page|button))*|"
    r"\W*(?:重新(?:加载|加載|载入|載入|整理)|刷新)(?:此|本|这个|這個|网页|網頁|页面?|頁面?|按钮|按鈕)*){1,2}\W*",
    re.I,
)


SHIFT_KEY = re.compile(r"\bshift\b", re.I)


def may_have_sent(actions: list[dict]) -> bool:
    """False when no step is known to send. A control without a name may."""
    for action in actions:
        kind, name = action["action"], action.get("element") or ""
        if action.get("disabled"):
            # A Send that is greyed out does nothing.
            continue
        elif (
            # Space and Shift+Enter write in a text field. Where they did press Send, the question names them.
            (presses_enter(action) and not SHIFT_KEY.search(action.get("key", "")))
            or (kind in ("type", "append") and action["text"].endswith("\n"))
            or (
                kind in ("click", "double_click")
                and (not name or SENDS.fullmatch(one_word(name)))
            )
        ):
            return True
        else:
            pass
    return False


# The screenshot cannot show that a page is the one before, or that it was loaded again, and the model pressed the key once more.
PAGE_STEP_NOTES = {
    "go_back": "   (the browser went back one page)",
    "go_forward": "   (the browser went forward one page)",
    "reload": "   (the page was loaded again)",
}


Emit = Callable[[dict], Awaitable[None]]
Confirm = Callable[[dict], Awaitable[bool]]


class HearOut(Protocol):
    async def __call__(self, check: SpeechCheck) -> bool:
        pass


class HearsWords(Protocol):
    def __call__(self, check: SpeechCheck) -> bool:
        pass


class Ask(Protocol):
    async def __call__(self, text: str) -> str:
        pass


class AcceptRequest(Protocol):
    async def __call__(self) -> None:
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
    # Whether the action raised; not emitted, as the event has its own status.
    raised: bool = False


class ActionPermission(asyncio.Event):
    """Set while the executor may act. Sound alone never clears it: only a verdict on the words, or typing, does."""

    def __init__(self):
        super().__init__()
        self.generation = 0
        self.is_paused = False
        self.speech: TaskSpeech | None = None
        self.press: asyncio.Event | None = None
        self.is_careful = False
        # Whether anything but a careful step keeps the executor from acting.
        self.is_held = True
        # Cleared while the user has paused the task. A step that began before it went on was decided on an old screen.
        self.unpaused = asyncio.Event()
        self.unpaused.set()
        self.resumed = 0
        # Speech in flight can still change the answer at the end of the task.
        self.understood = asyncio.Event()
        self.understood.set()

    def stand_still(self) -> None:
        self.unpaused.clear()
        self.clear()

    def go_on(self, *, look_again: bool) -> None:
        """Ends the pause. Another reason to hold the task still does."""
        self.resumed += look_again
        self.unpaused.set()

    def user_speaks(self) -> None:
        if self.speech is not None:
            self.speech.waiting_for_words = True
        else:
            pass
        self.understood.clear()
        self.be_careful(self.is_careful)

    def be_careful(self, is_careful: bool = True) -> None:
        """Says whether the next step may lose something or needs an answer, so that it waits for words that may be a stop."""
        self.is_careful = is_careful
        if self.understood.is_set() or self.is_held or self.is_paused:
            pass
        elif is_careful or (self.speech is not None and self.speech.waiting_for_words):
            self.clear()
            self.is_held = False
        else:
            super().set()

    def pause(self) -> None:
        """Holds the executor until the next verdict on the same speech; a step that is already decided stays valid."""
        if self.press is not None:
            self.press.clear()
        else:
            pass
        # Note (Zihao Wang): a stop can arrive while the first partial already holds the press.
        self.is_paused = not self.is_held
        super().clear()

    def set(self) -> None:
        self.is_paused = False
        if self.speech is not None:
            self.speech.changed.set()
            self.speech.waiting_for_words = False
            self.speech.revised |= bool(self.speech.observed)
            self.speech.preview = self.speech.observed = ""
        else:
            pass
        self.is_held = False
        self.understood.set()
        super().set()

    def press_guard(self) -> asyncio.Event | None:
        # Note (Zihao Wang): a release during the last hit test cannot reauthorize this press.
        if self.speech is None:
            return None
        else:
            self.press = asyncio.Event()
            if self.is_set():
                self.press.set()
            else:
                pass
            return self.press

    def clear(self) -> None:
        if self.press is not None:
            self.press.clear()
            self.press = None
        else:
            pass
        self.is_held = True
        if self.is_set() or self.is_paused:
            self.generation += 1
        else:
            pass
        self.is_paused = False
        super().clear()


@dataclass
class Executor(ModelCalls, PageChecks, BrowserActions):
    base_url: str
    model: str
    tabs: Tabs
    emit: Emit
    confirm: Confirm
    ask: Ask | None = field(default=None, kw_only=True)
    # A follow-up can be planned while its predecessor is held, but must be adopted before it acts.
    accept_request: AcceptRequest | None = field(default=None, kw_only=True)
    clarifications: list[tuple[str, str]] = field(default_factory=list, init=False)
    stopped: asyncio.Event = field(default_factory=asyncio.Event)
    # Cleared by a stop or a change that the router found in the user's words, and while the user types.
    may_act: ActionPermission = field(default_factory=ActionPermission)
    # Waits for the verdict on words being spoken before a step that cannot be undone: for a bounded time, or until
    # the verdict when told that the step sends, deletes or pays.
    hear_out: HearOut | None = field(default=None, init=False)
    # A send, deletion, payment or POST can still be stopped during the final page read.
    hears_words: HearsWords | None = field(default=None, init=False)
    # Whether the request is in Chinese. The task also holds the session so far, so the session says it.
    chinese: bool = field(default=False, init=False)
    heard_out_at: SpeechCheck | None = field(default=None, init=False)
    untyped_dictation: tuple[tuple[int, int], list[dict]] | None = field(
        default=None, init=False
    )
    metrics: list[StepMetric] = field(default_factory=list)
    # The controls of the window in front at the last screenshot; "click #N" refers to this list.
    table: list[dict] = field(default_factory=list)
    # In browser mode with the floating bar: shows it where the pen is on the screen.
    show_pen: Callable[[tuple[float, float]], None] | None = field(
        default=None, init=False
    )
    page_top: float = field(default=0, init=False)
    # These buttons survive the next screenshot, until the task ends.
    send_buttons: list[tuple[dict, JSHandle, str]] = field(
        default_factory=list, init=False
    )
    # What the steps have read from the page and the page still keeps for them.
    handles: list[JSHandle] = field(default_factory=list)
    acted_at_s: float = 0.0
    # How many waits in this request ended without anything having happened.
    quiet_waits: int = 0
    # The screen of the newest step.
    seen: ScreenSample | None = field(default=None, init=False)
    user_waits: int = field(default=0, init=False)
    focus_read: asyncio.Task | None = None
    messages: list[dict] = field(default_factory=list)
    image_size: tuple[int, int] = field(
        default_factory=lambda: (VIEWPORT["width"], VIEWPORT["height"])
    )
    browser_zoom: float = field(default=1.0, init=False)
    claude: anthropic.AsyncAnthropic | None = None
    http: httpx.AsyncClient | None = None
    # Confirmed actions; a confirmation for the same target again says so.
    irreversible: list[dict] = field(default_factory=list)
    # Whether the user has confirmed an action; every request has its own executor.
    confirmed: bool = False
    declined: bool = False
    retry_candidate: dict | None = None
    # Whether only money and permanent losses ask; the user can also say so for one task.
    approves_all: bool = APPROVE_ALL
    # Marked sends that the model was told to decide on again.
    reminded: list[dict] = field(default_factory=list)
    # The action that is being done; it stays here if a new request cuts it off.
    cut_off_action: dict | None = field(default=None, init=False)
    approved_desktop_hits: tuple | None = None
    approved_desktop_text_focus: object | None = None
    approved_rebuilt_field: bool = False
    # Where the run is, so that one that broke off can go on from there (resume).
    task: str = field(default="", init=False)
    history: list[str] = field(default_factory=list, init=False)
    step: int = field(default=0, init=False)
    action_id: int = field(default=0, init=False)
    successful_actions: int = field(default=0, init=False)
    # The latest usage of the current step's request; streamed on every chunk, so an early stop still has it.
    usage: dict = field(default_factory=dict)
    screen: ScreenPrefill | None = None
    prefill: FramePrefill | None = None
    first_prefill: FramePrefill | None = None
    native_draft_target: str | None = None
    native_draft_permission: int | None = None
    # What the model wrote down, each with its page's label; the history shows only its newest lines, every step all of these.
    notes: list[tuple[str, str]] = field(default_factory=list)
    remind_before_leaving: bool = field(default=False, init=False)
    # The tab and URL of each page, or the window and its title on the desktop, that has a note or that the model was told
    # it is leaving without one.
    noted: set[tuple[Page | int, str]] = field(default_factory=set)
    # The titles of the desktop windows that were left without a note, by the same key; a later note removes its window.
    unnoted: dict[tuple[int, str], str] = field(default_factory=dict)
    # The last screenshot was possible only after the page's loading was stopped.
    load_stopped: bool = False
    is_superseded: bool = field(default=False, init=False)
    # Resolves to the action a listen-ahead draft performed for this request, or None if it performed none.
    drafted: asyncio.Future[dict | None] | None = None
    draft_resume_step: int = field(default=0, init=False)
    key_variable: str = "EXECUTOR_API_KEY"
    # A reasoning model's effort level; its thinking comes out of the same max_tokens budget.
    reasoning: str | None = None
    # The thinking behind the current step's tool calls.
    thinking: str = ""
    # Whether the current step used the reply its prefill drafted; None when drafting is off.
    used_draft: bool | None = None
    draw_help = hold_help = ""
    # Whether the last reply ended at its token limit.
    cut_off = False
    # The number of the last screenshot in --dump-dir; 0 outside a run, as in the warm-up.
    dump_index: int = field(default=0, init=False)
    # The text of the page at the last step.
    page_lines: list[str] | None = field(default=None, init=False)
    # Total rounds and clicks per round, set before may_act opens, even on speculative runs.
    click_count: tuple[int, int] | None = None
    # Empty unless another complete group is requested and its first round has been observed.
    expected_clicks: tuple[tuple[int, int, str], ...] = field(default=(), init=False)

    def __post_init__(self) -> None:
        if model_profile(self.model).anthropic_api:
            self.claude = anthropic.AsyncAnthropic(
                http_client=anthropic.DefaultAsyncHttpxClient(mounts=DIRECT_LOOPBACK)
            )

    @property
    def page(self) -> Page:
        return self.tabs.page

    def adaptive_wait_enabled(self) -> bool:
        return EVENT_DRIVEN and (not DESKTOP or MACOS) and STYLE == "line"

    def line_system_prompt(self) -> str:
        prompt = super().line_system_prompt()
        if not DESKTOP and STYLE == "line":
            return prompt.replace(
                "\ndone ANSWER", f"\n{WAIT_INSTRUCTION}\ndone ANSWER", 1
            )
        return prompt

    def beside_user(self, target: object, action: dict) -> AbstractContextManager:
        """Cuts a Windows action short once the user clicks, types or scrolls. The page of a Mac does it in act()."""
        if not WINDOWS or action["action"] == "wait":
            return nullcontext()
        elif action["action"] == "open_app":
            # An app opens over any window, also while the user drags.
            return self.page.acting_on(self.page.foreground(), beside_drag=True)
        else:
            return self.page.acting_on(target)

    async def waited_for_user(self, action: dict) -> bool:
        """Lets the user finish what both cannot do at once. False once they were in the way as often as a task has steps."""
        self.user_waits += 1
        if self.user_waits > MAX_STEPS:
            return False
        else:
            # Note (Jiaxin Deng): a user who clicks beside a task helps with it, and the task goes on without a pause.
            await self.page.wait_for_user(
                shares_keys=action["action"] not in (*AIMED, "scroll", "wait")
            )
            return True

    async def unchanged_target(
        self, fence: object, seen: ScreenSample
    ) -> tuple[object, bool]:
        """The target to check and whether the screen changed within the same window."""
        current = self.page.foreground()
        if not self.page.is_same_window(fence):
            return fence, False
        elif (
            classify_wait_change(seen, ScreenSample(await self.screenshot()))
            is VisualChange.UNCHANGED
        ):
            return current, False
        else:
            return fence, True

    async def look_at_client(self) -> ClientLook | None:
        """The client's screen once the user neither speaks nor writes; None if the user ended the task."""
        while True:
            await self.may_act.wait()
            if self.stopped.is_set():
                return None
            generation = self.may_act.generation
            try:
                if self.accept_request is not None:
                    await self.page.wait_idle()
                    if self.stopped.is_set():
                        return None
                    elif self.may_act.generation != generation:
                        continue
                    else:
                        pass
                else:
                    pass
                return await self.page.look()
            except TakenOver:
                return None
            except PlaywrightError:
                # The client cannot look past its own window, where the user may have begun to write.
                if self.may_act.generation == generation:
                    raise

    async def act_on_client(
        self, action: dict, number: int | None, look: ClientLook
    ) -> tuple[str, str]:
        output = await self.page.click(action, number, look)
        if output.get("result") == "done" and (
            output.get("confirmed") is True
            or SENDS.fullmatch(one_word(action.get("element") or ""))
        ):
            self.irreversible.append(action)
        return client_result(output)

    async def partial_result(
        self, client: httpx.AsyncClient, task: str, history: list[str]
    ) -> str | None:
        """What the model can tell once the steps are used up; None if the user ended the task."""
        result = ""
        try:
            await asyncio.sleep(browser.SETTLE_S)
            # Note (Jiaxin Deng): Outside the timeout, because this waits while the user speaks.
            look = await self.look_at_client() if CLIENT else None
            if CLIENT and look is None:
                return None
            async with asyncio.timeout(PARTIAL_RESULT_TIMEOUT_S):
                if look is None:
                    if not DESKTOP:
                        self.tabs.follow()
                    else:
                        pass
                    # Note (Jiaxin Deng): the last click may still be opening its page, which must not be stopped.
                    async with asyncio.timeout(PARTIAL_RESULT_SHOT_TIMEOUT_S):
                        shot = await self.screenshot(may_stop_loading=False)
                else:
                    shot = look.image
                self.remind_before_leaving = False
                text = await self.step_text(task, history, controls=())
                system = OUT_OF_STEPS
                if self.kept_screens:
                    # Note (Jiaxin Deng): what a step adds after this text is only how to act.
                    text = self.asked.text
                    system = system.replace("the screenshot;", "the screenshots;", 1)
                else:
                    pass
                if self.chinese:
                    text += "\nReply in Chinese."
                reply = self.deltas(client, data_url(shot), text, system)
                async with aclosing(reply) as deltas:
                    async for delta in deltas:
                        result += delta
        except (
            httpx.HTTPError,
            anthropic.APIError,
            PlaywrightError,
            TimeoutError,
            ValueError,
        ) as error:
            logger.warning(
                f"No partial result at the step limit: {type(error).__name__}"
            )
            return ""
        result = after_thinking(ActionText().feed(result)).strip()
        has_command = any(is_command(line) for line in result.splitlines())
        if self.has_refused or self.cut_off or has_command:
            return ""
        else:
            return result

    def can_resume(self) -> bool:
        """Whether a run that broke off can go on without doing anything twice.

        Not after a send, a deletion or a payment, and not when the error came in the middle of an action or a
        listen-ahead draft has acted: what that did is not in the history. A run that never began has no task.
        """
        return (
            STYLE == "line"
            and bool(self.task)
            and not self.stopped.is_set()
            and not self.irreversible
            and self.cut_off_action is None
            and not (self.drafted and self.drafted.done() and self.drafted.result())
        )

    async def resume(self) -> str | Ignored | None:
        """Goes on with the run that broke off: a new look at the screen, with the history and the steps left."""
        self.drafted = self.prefill = self.screen = None
        # The next run would count the clicks from the start.
        self.click_count = None
        self.history.append(
            "progress An internal error interrupted the task here. The lines above say what was done; "
            "do not repeat it. Look at the screen and go on from there"
        )
        return await self.run(self.task, resumed=True)

    async def tell_verdict(self, speech: TaskSpeech) -> None:
        """Whether the model took what was said during the task as a correction."""
        if speech.verdict is not None:
            accepted, dismissed = speech.verdict
            speech.verdict = None
            await self.emit(
                {
                    "type": "speech_verdict",
                    "accepted": accepted,
                    "dismissed": dismissed,
                }
            )
        else:
            pass

    async def run(self, task: str, *, resumed: bool = False) -> str | Ignored | None:
        """Runs until done, the step cap, or cancellation. The caller cancels this coroutine to interrupt."""
        speech = self.may_act.speech
        deferred_progress: list[str] = []

        def guard_pure_wait_capture(capture: WaitCapture) -> None:
            capture.guard = lambda: (
                self.page is capture.page
                and self.tabs.generation == capture.tab_generation
                and self.may_act.generation == capture.permission
                and self.may_act.is_set()
                and not self.stopped.is_set()
                and not self.page.is_closed()
            )

        async def accept() -> None:
            if self.accept_request is not None:
                await self.accept_request()
                self.accept_request = None
                for text in deferred_progress:
                    await self.emit(
                        {"type": "assistant_message", "kind": "progress", "text": text}
                    )
                deferred_progress.clear()
            else:
                pass

        async def resume_clicks(
            update: TaskSpeech, plan: list[PlannedClick], response: LineStream
        ) -> LineStream:
            # Note (Zihao Wang): the next reply can count planned clicks as completed ones.
            async with aclosing(response):
                if update.shown:
                    proposal = await anext(response, None)
                    if proposal is None:
                        return
                    else:
                        plan = update.resume(self.last_reply, proposal, plan)
                    if not plan:
                        yield proposal
                        async for item in response:
                            yield item
                        return
                    else:
                        pass
                else:
                    pass
                for item in plan:
                    yield item

        async def include_speech(update: TaskSpeech) -> bool:
            # Note (Zihao Wang): the phrase holding the press can correct words the model has not seen yet.
            if update.pending and update.waiting_for_words and not update.revised:
                await self.may_act.wait()
                if self.stopped.is_set():
                    return False
                else:
                    pass
            else:
                pass
            self.speech_context = update.observe(self.successful_actions)
            return True

        async def complete(
            answer: str, drafted: bool | None = None, *, ignored: bool = False
        ) -> bool:
            event: dict[str, str | bool] = {"type": "done"}
            if ignored:
                event.update(
                    status="failed",
                    reason="gave_up",
                    answer="The model stopped without completing the task.",
                )
            else:
                event.update(status="completed", answer=answer)
            if drafted is not None:
                event["drafted"] = drafted
            else:
                pass
            try:
                await self.emit(event)
            except SpeechChanged:
                return False
            if last_screen_history_index is None:
                # No action took these as its note, and the answer was given with them in view.
                del self.tabs.dialogs[:downloads_shown]
            else:
                pass
            return True

        wait_pace = WaitPace() if self.adaptive_wait_enabled() else None
        if (
            EVENT_DRIVEN
            and wait_pace is None
            and os.environ.get("EXECUTOR_EVENT_DRIVEN") == "1"
        ):
            logger.warning("Adaptive WAIT is unavailable outside browser line mode")
        pending_frame = None
        pending_pure_wait = False
        pending_wait_owner = None
        settle_origin: ScreenSample | None = None
        settle_region = None
        settle_surface = None
        observed_wait_index = None
        last_successful_click: dict[str, str | int | float] | None = None
        dispatched = 0
        remaining: list[PlannedClick] = []
        plan_surface = None
        plan_shot = b""
        last_failure = ""
        send_needs_check = False
        send_shot = None
        send_pixel = None
        unseen_send = ""
        questioned_unseen_send = False
        pattern: list[tuple[int, int, str | tuple]] = []
        click_context = None
        self.expected_clicks = ()
        self.annotated_in_run = False
        # A run that was cancelled between two looks leaves these.
        self.bad_replies, self.retry_note, self.has_more_room = 0, "", False
        self.retry_rows = ()
        self.seen_lines = {}
        if not resumed:
            self.task, self.history = task, []
            self.step = self.action_id = self.successful_actions = 0
            self.user_waits = 0
        else:
            pass
        history = self.history
        screen_action_history_indices: list[int] = []
        failures_since_change = 0
        # Actions after which the control list changed.
        relisted: set[int | None] = set()
        idle_waits = self.quiet_waits = 0
        give_up_retries = 0
        idle_scrolls_since: float | None = None
        communication_history_count = 0
        previous_shot = None
        review = None
        review_context = None
        unconfirmed_done = False
        checks = 0
        # The history line of the done that this step compares with the screen.
        checked_done: int | None = None
        # note (Yanchuan Tang): what a check found missing in replies that only wrote notes, or the next done would pass without it.
        noted_rows: list[str] = []
        # The lines of the last check that went on with actions; empty while no done was rejected.
        rows: list[str] = []
        list_asked_again = False
        questioned_sent = False
        questioned_unsaved = False
        questioned_idle = False
        clicked_at = None
        outcome = ""
        guessed = ""
        noted_page, label, looked_at_metric = None, "", 0
        held_for_note = None
        last_batch: list[tuple[int, int]] = []
        repetitions = 0
        last_fence = None
        last_screen_action_id = None
        last_context = None
        last_screen_history_index: int | None = None
        downloads_shown = 0
        last_screen_tool_id: str | None = None
        if self.http is not None:
            client_context = nullcontext(self.http)
        else:
            client_context = httpx.AsyncClient(timeout=60, mounts=DIRECT_LOOPBACK)
        async with (
            client_context as client,
            self.drawing(),
            self.conversation(client, resumed),
            self.prefilling(client),
            self.reading(),
            AsyncExitStack() as frame_scope,
        ):
            needs_settle = False
            settle_until: float | None = None
            skipped_step, skips = None, 0
            lost_replies = 0
            # A speculative run reconciles the draft in step zero. A new plan resumes at the first unused step.
            first_step = self.draft_resume_step if self.drafted is None else 0
            review_enabled = (
                REVIEW_REPEAT
                and STYLE == "line"
                and not self.claude
                and MAX_STEPS - first_step >= 3
            )
            terminal_eligible = first_step > 0 and not resumed
            retried_speech_step = -1
            start_step = self.step if resumed else first_step
            steps_left = list(range(MAX_STEPS, start_step - 1, -1))
            while steps_left:
                await self.drop_drawing()
                await self.may_act.unpaused.wait()
                pauses_over = self.may_act.resumed
                step = self.step = steps_left.pop()
                step_in_run = step - first_step
                if self.drafted and self.draft_resume_step and step:
                    self.draft_resume_step = step
                else:
                    pass
                terminal_only = step == MAX_STEPS
                if terminal_only:
                    if DESKTOP or CLIENT or STYLE != "line" or not terminal_eligible:
                        break
                    await self.may_act.wait()
                    if self.stopped.is_set():
                        return None
                    terminal_permission = self.may_act.generation
                    if self.prefill is not None:
                        self.prefill.close()
                        self.prefill = None
                        self.used_draft = False
                    pending_frame = None
                    review = None
                elif self.noted and not self.action_id:
                    # note (Yanchuan Tang): so far only notes or a held switch, and a run started ahead of the router may still be dropped.
                    await self.may_act.wait()
                    if self.stopped.is_set():
                        return None
                    else:
                        pass
                else:
                    pass
                terminal_eligible = False
                terminal_result_count: int | None = None
                if step and self.may_act.is_set():
                    await self.emit(
                        {
                            "type": "phase",
                            "phase": (
                                "verifying"
                                if self.metrics or self.draft_resume_step
                                else "observing"
                            ),
                        }
                    )
                else:
                    pass
                # Note (Zihao Wang): a correction can start just after a click, even if that reply had no second line.
                if (
                    speech is not None
                    and speech.clicks
                    and (remaining or speech.waiting_for_words)
                    and not self.may_act.understood.is_set()
                ):
                    try:
                        async with asyncio.timeout(CAREFUL_WAIT_S):
                            await self.may_act.understood.wait()
                    except TimeoutError:
                        remaining = []
                    if self.stopped.is_set():
                        return None
                    else:
                        pass
                else:
                    pass
                # Note (Zihao Wang): a draft and its claim must include the same speech, even if more arrives as the page settles.
                if (
                    speech is not None
                    and self.prefill is not None
                    and not await include_speech(speech)
                ):
                    return None
                else:
                    pass
                screen_history = (
                    history[: last_screen_history_index + 1]
                    if last_screen_history_index is not None
                    else []
                )
                settled_shot, settled_page = None, None if DESKTOP else self.page
                native_sample = None
                ordinary_deadline = None
                decision_capture = None
                decision_sample = None
                terminal_decision_surface = None
                if needs_settle:
                    trailing_history = history[len(screen_history) :]
                    if (
                        wait_pace is not None
                        and wait_pace.action_pending
                        and wait_pace.action_origin is not None
                        and wait_pace.action_surface
                        == (
                            self.page,
                            self.page.foreground() if MACOS else self.tabs.generation,
                        )
                        and settle_until is not None
                        and not terminal_only
                        and self.may_act.is_set()
                        and not self.stopped.is_set()
                        and not self.tabs.opened
                        and not self.tabs.opening
                    ):
                        deadline = monotonic() + browser.SETTLE_S
                        if MACOS:
                            permission = self.may_act.generation
                            capture = self.native_observation(
                                wait_pace.action_surface[1],
                                permission,
                                lambda: self.may_act.is_set()
                                and not self.stopped.is_set()
                                and self.may_act.generation == permission,
                            )
                        else:
                            capture = WaitCapture(
                                self.page, self.tabs.generation, self.may_act.generation
                            )
                            frame_scope.enter_context(capture.track())
                        if MACOS:
                            deadline = settle_until
                            released = await self.native_settle(
                                capture,
                                wait_pace.action_origin,
                                wait_pace.action_region,
                                settle_until - browser.SETTLE_S,
                                deadline,
                                task,
                                screen_history,
                                previous_shot,
                                clicked_at,
                                last_batch,
                                repetitions,
                                trailing_history,
                                self.table,
                                last_fence,
                                observed_wait_index is not None
                                and observed_wait_index == last_screen_history_index,
                                bool(review and review.proposal),
                            )
                        else:
                            preview_sample = None
                            if self.prefill:
                                preview_sample = await self.prefill_previews(
                                    task,
                                    screen_history,
                                    previous_shot,
                                    clicked_at,
                                    last_batch,
                                    repetitions,
                                    deadline - browser.SETTLE_S,
                                    trailing_history,
                                )
                            released = await self.observe_settle(
                                capture,
                                wait_pace.action_origin,
                                wait_pace.action_region,
                                settle_until - browser.SETTLE_S + browser.ANSWERED_AT_S,
                                deadline,
                                preview_sample=preview_sample,
                            )
                        if released is not None:
                            pending_frame = capture, released
                            ordinary_deadline = deadline
                        else:
                            await frame_scope.aclose()
                    elif MACOS and settle_until is not None:
                        if (
                            settle_surface is not None
                            and self.may_act.is_set()
                            and not self.stopped.is_set()
                            and self.page.foreground() == settle_surface[0]
                        ):
                            target, permission, started = settle_surface
                            capture = self.native_observation(
                                target,
                                permission,
                                lambda: self.may_act.is_set()
                                and not self.stopped.is_set()
                                and self.may_act.generation == permission,
                            )
                            released = await self.native_settle(
                                capture,
                                settle_origin,
                                settle_region,
                                started,
                                settle_until,
                                task,
                                screen_history,
                                previous_shot,
                                clicked_at,
                                last_batch,
                                repetitions,
                                trailing_history,
                                self.table,
                                last_fence,
                                observed_wait_index is not None
                                and observed_wait_index == last_screen_history_index,
                                bool(review and review.proposal),
                            )
                            if released is not None:
                                pending_frame = capture, released
                                ordinary_deadline = settle_until
                        else:
                            await asyncio.sleep(max(0, settle_until - monotonic()))
                    else:
                        settled_shot = await self.settle(
                            task,
                            screen_history,
                            previous_shot,
                            clicked_at,
                            last_batch,
                            repetitions,
                            trailing_history,
                        )
                    needs_settle = False
                    settle_until = None
                if not DESKTOP:
                    self.tabs.follow()
                else:
                    pass
                capture_timeouts = 0
                while True:
                    fence = self.page.foreground() if DESKTOP and not CLIENT else None
                    look: ClientLook | None = None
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
                    pending = None
                    if MACOS:
                        pending, pending_frame = pending_frame, None
                    observation_outcome = None
                    if MACOS and pending is not None:
                        capture, accepted = pending
                        observation_outcome = (
                            capture.reuse_outcome(fence, self.may_act.generation)
                            if self.may_act.is_set() and not self.stopped.is_set()
                            else "invalidated"
                        )
                        await self.emit(
                            {
                                "type": "observation_timing",
                                "outcome": observation_outcome,
                                "acquired_ns": int(capture.started_at * 1e9),
                                "published_ns": int(capture.published_at * 1e9),
                                "consumed_ns": monotonic_ns(),
                                "reused": observation_outcome == "reused",
                            }
                        )
                        if (
                            observation_outcome == "expired"
                            and ordinary_deadline is not None
                        ):
                            await asyncio.sleep(max(0, ordinary_deadline - monotonic()))
                    if MACOS and observation_outcome != "reused":
                        try:
                            await self.page.page_ready(fence)
                        except NativeObservationInvalidated:
                            if self.stopped.is_set():
                                return None
                            continue
                    focus = None
                    review_before = (
                        previous_shot.data
                        if review_enabled
                        and step_in_run == 1
                        and previous_shot is not None
                        else None
                    )
                    observed_at = None
                    if MACOS:
                        self.image_size = fence.image_size
                        if observation_outcome == "reused":
                            shot, controls = accepted.data, capture.controls
                            native_sample = accepted
                            observed_at = capture.started_at
                        else:
                            observed_at = monotonic() if wait_pace is not None else None
                            permission = self.may_act.generation
                            capture = self.native_observation(
                                fence,
                                permission,
                                lambda permission=permission: not self.stopped.is_set()
                                and self.may_act.generation == permission,
                            )
                            try:
                                native_sample = await capture.capture(
                                    monotonic() + 2, required=True
                                )
                            except (TimeoutError, PlaywrightTimeoutError):
                                if (
                                    self.stopped.is_set()
                                    or self.may_act.generation != permission
                                    or capture.session_generation
                                    != self.page.screen_stream.generation
                                ):
                                    native_sample = None
                                else:
                                    capture_timeouts += 1
                                    if capture_timeouts >= 3:
                                        raise
                                    native_sample = None
                            if native_sample is None or capture.controls is None:
                                if self.stopped.is_set():
                                    return None
                                if not self.may_act.is_set():
                                    await self.may_act.wait()
                                else:
                                    await asyncio.sleep(0)
                                continue
                            shot, controls = native_sample.data, capture.controls
                        focus = capture.focus
                        pending_frame = None
                        if self.page.foreground() != fence:
                            repetitions = 0
                            if self.stopped.is_set():
                                return None
                            continue
                        else:
                            pass
                    break
                if MACOS:
                    pass
                elif CLIENT:
                    look = await self.look_at_client()
                    if look is None:
                        return None
                    fence, shot, controls = look.window, look.image, look.controls
                    self.image_size = look.image_size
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
                    pending, pending_frame = pending_frame, None
                    from_pure_wait, pending_pure_wait = pending_pure_wait, False
                    wait_owner, pending_wait_owner = pending_wait_owner, None
                    if pending is not None and not (
                        self.may_act.is_set()
                        and not self.stopped.is_set()
                        and pending[0].reusable(
                            self.page, self.tabs.generation, self.may_act.generation
                        )
                    ):
                        pending = None
                    else:
                        pass
                    if (
                        from_pure_wait
                        and pending is not None
                        and not terminal_only
                        and not (
                            ordinary_deadline is not None
                            and (self.tabs.opening or self.tabs.opened)
                        )
                    ):
                        decision_capture, decision_sample = pending
                        terminal_decision_surface = (
                            self.page,
                            self.tabs.generation,
                            self.page.url,
                            self.may_act.generation,
                            decision_capture.capture_revision,
                        )
                    else:
                        await frame_scope.aclose()
                    if ordinary_deadline is not None and (
                        pending is None or self.tabs.opening or self.tabs.opened
                    ):
                        pending = None
                        await asyncio.sleep(max(0, ordinary_deadline - monotonic()))
                        self.tabs.follow()
                    else:
                        pass
                    decision_surface = (
                        (self.page, self.tabs.generation)
                        if wait_pace is not None
                        else None
                    )
                    if terminal_only:
                        terminal_capture = WaitCapture(
                            self.page, self.tabs.generation, terminal_permission
                        )
                        frame_scope.enter_context(terminal_capture.track())
                        terminal_surface = (
                            self.page,
                            self.tabs.generation,
                            self.page.url,
                            terminal_capture.revision,
                        )
                    if pending is not None:
                        shot = pending[1].data
                        self.browser_zoom = pending[0].browser_zoom
                        observed_at = pending[0].started_at
                    elif settled_shot is not None and self.page is settled_page:
                        shot = settled_shot
                    else:
                        if from_pure_wait and not terminal_only:
                            decision_capture = WaitCapture(
                                self.page, self.tabs.generation, self.may_act.generation
                            )
                            frame_scope.enter_context(decision_capture.track())
                            terminal_decision_surface = (
                                self.page,
                                self.tabs.generation,
                                self.page.url,
                                self.may_act.generation,
                                decision_capture.revision,
                            )
                        observed_at = monotonic() if wait_pace is not None else None
                        shot = await self.screenshot()
                        if (
                            from_pure_wait
                            and decision_capture is not None
                            and wait_pace is not None
                            and wait_pace.last_wait_eligible
                            and wait_pace.last_wait_deadline
                            and wait_pace.baseline is not None
                            and wait_owner
                            == (
                                self.page,
                                self.tabs.generation,
                                self.may_act.generation,
                                0,
                            )
                            and decision_capture.revision == 0
                            and self.may_act.is_set()
                            and not self.stopped.is_set()
                            and classify_wait_change(
                                wait_pace.baseline,
                                (initial := ScreenSample(shot)),
                                strong_only=True,
                            )
                            is VisualChange.STRONG
                        ):
                            guard_pure_wait_capture(decision_capture)
                            decision_capture.started_at = observed_at
                            decision_capture.capture_revision = (
                                decision_capture.revision
                            )
                            decision_capture.browser_zoom = self.browser_zoom
                            confirmed = await confirm_preview(
                                initial,
                                decision_capture.capture,
                                reference=wait_pace.baseline,
                            )
                            if self.stopped.is_set():
                                return None
                            elif (
                                not self.may_act.is_set()
                                or self.may_act.generation
                                != decision_capture.permission
                            ):
                                pending_pure_wait = True
                                pending_wait_owner = None
                                await frame_scope.aclose()
                                steps_left.append(step)
                                await self.may_act.wait()
                                if self.stopped.is_set():
                                    return None
                                continue
                            else:
                                pass
                            if (
                                confirmed is not None
                                and decision_capture.revision == 0
                                and self.may_act.is_set()
                                and not self.stopped.is_set()
                                and decision_capture.reusable(
                                    self.page,
                                    self.tabs.generation,
                                    self.may_act.generation,
                                )
                            ):
                                shot = confirmed.data
                                observed_at = decision_capture.started_at
                                self.browser_zoom = decision_capture.browser_zoom
                            else:
                                observed_at = monotonic()
                                shot = await self.screenshot()
                # Drawing and later actions in the same reply can refresh the screenshot before dispatch.
                planned_zoom = self.browser_zoom
                # What judging this look changes, for a new look at the same step.
                dialogs = self.tabs.dialogs
                before_look = (
                    history.copy(),
                    outcome,
                    previous_shot,
                    self.table,
                    self.page_lines,
                    self.load_stopped,
                    dialogs,
                    idle_waits,
                    idle_scrolls_since,
                    held_for_note,
                    noted_page,
                    label,
                    looked_at_metric,
                    repetitions,
                    last_fence,
                    last_context,
                    review,
                    review_enabled,
                )
                noted_result = None
                if MACOS or CLIENT:
                    # A small change stays comparable: told nothing after a switch renamed itself, the model clicked it back.
                    previous_shot, was_relisted = comparable_previous(
                        previous_shot,
                        ScreenSample(shot),
                        self.table,
                        controls,
                        fence == last_fence,
                    )
                    if was_relisted:
                        relisted.add(last_screen_history_index)
                    self.table = controls
                if (
                    self.click_count
                    and dispatched
                    and dispatched % self.click_count[1] == 0
                    and click_context == (self.page, fence)
                ):
                    self.expected_clicks = self.expected_round(pattern, fence)
                else:
                    self.expected_clicks = ()
                if review_enabled and step_in_run <= 2:
                    context = (self.page, fence if DESKTOP else self.page.url)
                    if step_in_run == 0:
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
                planned_url = None if DESKTOP or CLIENT else self.page.url
                if DUMP_DIR:
                    self.dump_index = next(DUMP_COUNTER)
                    Path(DUMP_DIR, f"{self.dump_index:04d}.jpg").write_bytes(shot)
                if native_sample is not None:
                    sample = (
                        previous_shot
                        if previous_shot is not None
                        and native_sample.same_image(previous_shot)
                        else native_sample
                    )
                else:
                    sample = (
                        previous_shot.next_sample(shot)
                        if previous_shot is not None
                        else ScreenSample(shot)
                    )
                if decision_capture is not None and decision_sample is None:
                    decision_sample = sample
                if pending is not None:
                    sample.inherit_features_from(pending[1])
                if DUMP_DIR:
                    changed = (
                        f"screen changed by {screen_change(sample, previous_shot):.2f}, under 0.5 counts as unchanged"
                        if previous_shot is not None
                        else "nothing to compare the screen with"
                    )
                    dump(f"{self.dump_index:04d} {time.strftime('%H:%M:%S')} {changed}")
                # A refreshed accessibility table invalidates the screenshot, not the clicks already issued.
                if fence != last_fence:
                    repetitions = 0
                last_fence = fence
                page_lines = await self.read_page_lines()
                change = page_change(self.page_lines, page_lines)
                self.keep_seen(self.page_lines, page_lines)
                self.page_lines = page_lines
                note = await self.screen_note(
                    sample,
                    previous_shot,
                    screen_history,
                    clicked_at,
                    last_batch,
                    # A held proposal adds no action. The last round already has its count.
                    0 if review and review.proposal else repetitions,
                    observed_wait=(
                        observed_wait_index is not None
                        and observed_wait_index == last_screen_history_index
                    ),
                    has_changed=bool(change)
                    or (last_context is not None and last_context[0] is not self.page),
                )
                if last_screen_history_index is None:
                    # Before the first action, a dialog is from before this request and not about it. How a download ended is still news.
                    self.tabs.dialogs = [
                        dialog
                        for dialog in self.tabs.dialogs
                        if dialog[0] in DOWNLOAD_ENDS
                    ]
                    downloads_shown = len(self.tabs.dialogs)
                elif not DESKTOP:
                    note = "   ".join(filter(None, (note, self.tabs.dialog_note())))
                else:
                    pass
                feedback = "   ".join(filter(None, (note, change)))
                # An observed wait may suppress its user-facing note, but an
                # unchanged screen still counts toward a repeated click/wait round.
                empty_observed_wait = (
                    observed_wait_index is not None
                    and observed_wait_index == last_screen_history_index
                    and not note
                    and no_effect(
                        sample,
                        previous_shot,
                        screen_history,
                        pixels=self.pixel_coordinates,
                    )
                    == WAITED_NOTE
                )
                if (
                    feedback or empty_observed_wait
                ) and last_screen_history_index is not None:
                    screen_action = history[last_screen_history_index]
                    idle_waits = (
                        idle_waits + 1
                        if note.startswith("NOTHING HAPPENED") or empty_observed_wait
                        else 0
                    )
                    if note:
                        history[last_screen_history_index] += "   " + note
                    else:
                        pass
                    if change:
                        lines = history[: last_screen_history_index + 1]
                        history[len(lines) + changed_line(lines)] += "   " + change
                    else:
                        pass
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
                        noted_result = result_message, result_message["content"]
                        result_message["content"] += "\n" + feedback
                    else:
                        outcome += f"\nScreen feedback for {screen_action}: {feedback}"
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
                else:
                    idle_waits = 0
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
                            not history_parts(line)[1].startswith(
                                ("FAILED:", "UNSURE:")
                            )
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
                context = (self.page, fence if DESKTOP or CLIENT else planned_url)
                retry = (
                    self.metrics[-1].action
                    if last_screen_action_id is not None
                    and self.metrics
                    and self.metrics[-1].step == step - 1
                    and previous_shot is not None
                    and previous_shot.data == shot
                    and context == last_context
                    and not change
                    else None
                )
                # Note (Wilson Zheng): text that ticks out of view made every line differ, so a dead button was clicked ten times instead of three.
                repeats = [
                    repeat_key(history[index])
                    for index in screen_action_history_indices[-SMALL_CHANGE_REPEATS:]
                ]
                recent_screen_actions = repeats[-3:]
                last_line, last_note = (
                    history_parts(repeats[-1]) if repeats else ("", "")
                )
                if not (
                    last_line.startswith("scroll ")
                    and last_note.startswith("NO EFFECT:")
                ):
                    idle_scrolls_since = None
                elif idle_scrolls_since is None:
                    idle_scrolls_since = monotonic()
                else:
                    pass
                only_small = (
                    len(repeats) == SMALL_CHANGE_REPEATS
                    and len({history_parts(line)[0] for line in repeats}) == 1
                    and all(
                        history_parts(line)[1].startswith(
                            # A scroll without effect is ended by its time below: the tenth may show what it waited for.
                            ("SMALL CHANGE:",)
                            if last_line.startswith("scroll ")
                            else ("SMALL CHANGE:", "NO EFFECT:")
                        )
                        for line in repeats
                    )
                    # A count can show in another control's name, so such a click may still be working.
                    and relisted.isdisjoint(
                        screen_action_history_indices[-SMALL_CHANGE_REPEATS:]
                    )
                )
                # Note (Wilson Zheng): after a click and a wait the note goes to the wait, so the click never reads NO EFFECT; one click was repeated 22 times.
                rounds = [
                    history_parts(history[index])[0]
                    for index in screen_action_history_indices[-6:]
                ]
                waited_out = (
                    idle_waits >= 3
                    and rounds == rounds[-2:] * 3
                    and self.metrics[-2].action["action"] == "click"
                    and not REFRESHES.fullmatch(
                        one_word(
                            self.metrics[-2].action.get("target")
                            or self.metrics[-2].action.get("element")
                            or ""
                        )
                    )
                    and len(self.expected_clicks) != 1
                )
                if waited_out:
                    recent_screen_actions = [rounds[-2]]
                else:
                    pass
                if failures_since_change and (
                    previous_shot is None
                    or context != last_context
                    or change
                    or classify_wait_change(previous_shot, sample, strong_only=True)
                    is not VisualChange.UNCHANGED
                ):
                    failures_since_change = 0
                else:
                    pass
                last_context = context
                previous_shot = self.seen = sample
                repeated_failure = (
                    failures_since_change >= 3
                    and len(recent_screen_actions) == 3
                    and len(set(recent_screen_actions)) == 1
                )
                if (
                    idle_scrolls_since is not None
                    and monotonic() - idle_scrolls_since < SCROLL_WAIT_S
                ):
                    # It may be waiting for the page, and a scroll that does nothing presses nothing.
                    pass
                elif (
                    waited_out
                    or repeated_failure
                    or only_small
                    or (
                        len(recent_screen_actions) == 3
                        and len(set(recent_screen_actions)) == 1
                        and (
                            STOPPED_NOTE in history_parts(recent_screen_actions[-1])[1]
                            or browser.NOT_TYPED in recent_screen_actions[-1]
                            or (
                                history_parts(recent_screen_actions[-1])[1].startswith(
                                    ("NO EFFECT:", DOWNLOAD_STARTED)
                                )
                                and not (
                                    len(self.expected_clicks) == 1
                                    and self.metrics[-1].action["action"] == "click"
                                )
                            )
                        )
                    )
                ):
                    # Note (Jiaxin Deng): this model does not recover from a no-op by itself; it repeated one click 20 times.
                    is_download = history_parts(recent_screen_actions[-1])[
                        1
                    ].startswith(DOWNLOAD_STARTED)
                    first_download = next(
                        (name for kind, name in dialogs if kind == "download"), None
                    )
                    is_unsaved = (
                        is_download
                        and first_download is not None
                        and ("download failed", first_download) in dialogs
                    )
                    await self.emit(
                        {
                            "type": "done",
                            "status": "stuck",
                            "reason": (
                                "page_silent"
                                if STOPPED_NOTE
                                in history_parts(recent_screen_actions[-1])[1]
                                else (
                                    "step_failed"
                                    if repeated_failure or is_unsaved
                                    else (
                                        "same_download" if is_download else "no_effect"
                                    )
                                )
                            ),
                            "answer": f"Stuck: '{history_parts(recent_screen_actions[-1])[0]}' "
                            + (
                                "opens a page that does not answer."
                                if STOPPED_NOTE
                                in history_parts(recent_screen_actions[-1])[1]
                                else (
                                    f"was done {SMALL_CHANGE_REPEATS} times and changed little on the screen."
                                    if only_small
                                    else (
                                        f"failed three times: {last_failure}"
                                        if repeated_failure
                                        else (
                                            "started a download three times, and the last one was not saved."
                                            if is_unsaved
                                            else (
                                                "started the same download three times."
                                                if is_download
                                                else "has no effect."
                                            )
                                        )
                                    )
                                )
                            ),
                        }
                    )
                    return None
                # Read with the screenshot: a click earlier in the reply may have replaced the page the note is about.
                if self.takes_notes:
                    left_page, left_label = noted_page, label
                    if CLIENT:
                        title = look.title or self.page.url
                    elif DESKTOP:
                        title = await self.page.title() or self.page.url
                    else:
                        # note (Yanchuan Tang): page.title() never returns on a page that hangs, and a URL can hold private data.
                        title = await self.tabs.title(self.page, for_router=True)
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
                        label = f"tab {self.tabs.index + 1}: {title}".removesuffix(": ")
                    self.remind_before_leaving = held_for_note == noted_page
                    held_for_note = None
                    if (
                        DESKTOP
                        and left_page not in (None, noted_page)
                        and left_page not in self.noted
                    ):
                        # A click or a shortcut that switches windows is only seen afterwards, too late to hold it.
                        self.noted.add(left_page)
                        self.unnoted[left_page] = left_label
                started = time.perf_counter()
                if MACOS and self.native_draft_target is not None:
                    if (
                        self.native_draft_target != repr(fence)
                        or self.native_draft_permission != self.may_act.generation
                    ):
                        if self.first_prefill:
                            self.first_prefill.close()
                        self.first_prefill = None
                    self.native_draft_target = None
                    self.native_draft_permission = None
                else:
                    pass
                if (
                    MACOS
                    and step == 0
                    and self.screen
                    and not task.startswith(self.screen.head)
                ):
                    self.screen.close()
                    self.screen = None
                if self.first_prefill and step != 0:
                    self.first_prefill.close()
                    self.first_prefill = None
                self.claimed_list = None
                new_surface = (
                    speech is not None
                    and speech.clicks
                    and plan_surface != (self.page, fence)
                )
                if speech is not None and new_surface:
                    speech.reset_clicks()
                else:
                    pass
                if (
                    speech is not None
                    and (self.prefill is None or new_surface)
                    and not await include_speech(speech)
                ):
                    return None
                else:
                    pass
                plan, remaining = remaining, []
                if plan and (
                    speech is None
                    or speech.refused
                    or speech.preview
                    or speech.pending
                    or not self.may_act.understood.is_set()
                    or plan_surface != (self.page, fence)
                    or terminal_only
                    or review is not None
                    or any(
                        changed_under(plan_shot, shot, self.image_pixel(click))
                        for click, _ in plan
                    )
                ):
                    plan = []
                elif plan and speech is not None and speech.shown:
                    self.speech_context += (
                        "\nStill planned, NOT yet executed, in order: "
                        + json.dumps([line for _, line in plan], ensure_ascii=False)
                        + ". For a smaller total, count successful inputs and take the first remaining target if needed."
                    )
                else:
                    pass
                prefilled = (
                    await self.screen.claim((await self.screen.bodies(shot, task))[1])
                    if step == 0 and self.screen
                    else (
                        await self.first_prefill.claim(
                            await self.step_request(task, history, shot)
                        )
                        if self.first_prefill
                        else (
                            await self.prefill.claim(
                                await self.step_request(task, history, shot),
                                **({"wait_for_text": False} if MACOS else {}),
                            )
                            if self.prefill and not (review and review.proposal)
                            else None
                        )
                    )
                )
                if prefilled and not (step == 0 and self.screen):
                    # The page can change while the draft is awaited, and another list would discard it.
                    self.claimed_list = self.last_list
                if self.first_prefill and not prefilled:
                    self.first_prefill.close()
                    self.first_prefill = None
                if self.first_prefill or self.used_draft is not None:
                    self.used_draft = False
                calls, results = [], []
                typed_text, unfinished, last_typed = "", False, False
                batch: list[tuple[int, int]] = []
                communication_results = 0
                last_screen_result = ""
                pending_question = None
                self.usage = {}
                if terminal_only:
                    response = self.ask_model(
                        client,
                        task,
                        history,
                        outcome,
                        shot,
                        in_parts=not DESKTOP and self.drafted is None,
                    )
                elif review is not None and review.proposal:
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
                if wait_pace is not None and MACOS:
                    decision_surface = (self.page, fence)
                else:
                    pass
                if wait_pace is not None and not terminal_only:
                    wait_pace.decision(
                        decision_surface,
                        sample,
                        remaining_steps=MAX_STEPS - step - 1,
                        observed_at=observed_at,
                    )
                resumed_locally = bool(plan and speech is not None and not speech.shown)
                if plan and speech is not None:
                    response = resume_clicks(speech, plan, response)
                else:
                    pass
                refresh = False
                retry_without_speech = False
                more_words_at_reply = False
                prior_click = None
                async with aclosing(self.until_lost(response)) as stream:
                    async for action, call in stream:
                        if speech is not None:
                            active = self.accept_request is None and bool(
                                self.metrics
                                or speech.shown
                                or speech.preview
                                or speech.observed
                                or speech.pending
                                or not self.may_act.understood.is_set()
                            )
                            first_screen_action = len(calls) == communication_results
                            dismissed = (
                                not calls
                                and bool(speech.shown)
                                and action["action"] != "unreadable"
                                and speech.remember(self.last_reply)
                            )
                            await self.tell_verdict(speech)
                            if not first_screen_action and (
                                speech.pending or not self.may_act.understood.is_set()
                            ):
                                if prior_click is not None:
                                    remaining = await remaining_clicks(
                                        prior_click,
                                        stream,
                                        CAREFUL_WAIT_S,
                                        (action, call),
                                    )
                                else:
                                    pass
                                break
                            elif (
                                dismissed
                                and not plan
                                and action["action"] in ("click", "done")
                                and step != retried_speech_step
                            ):
                                # Note (Zihao Wang): a dismissed remark can still make the next click skip an item.
                                retried_speech_step = step
                                retry_without_speech = True
                                terminal_eligible = terminal_only
                                break
                            else:
                                pass
                            if speech.wrong_count(action):
                                await self.may_act.understood.wait()
                                if self.stopped.is_set():
                                    return None
                                elif speech.recheck and not speech.needs_update(False):
                                    await self.emit(
                                        {
                                            "type": "done",
                                            "status": "failed",
                                            "reason": "cannot",
                                            "answer": f"Dispatched {speech.clicks} of {speech.total} requested clicks.",
                                        }
                                    )
                                    return None
                                else:
                                    speech.recheck = refresh = True
                                    break
                            else:
                                pass
                            if await speech.reconsider(
                                action["action"], self.may_act.understood, active=active
                            ):
                                refresh = True
                                break
                            else:
                                more_words_at_reply = bool(
                                    self.speech_context and speech.pending
                                )
                            may_continue = first_screen_action and can_continue(action)
                            if not may_continue:
                                await self.may_act.understood.wait()
                            else:
                                pass
                            if self.stopped.is_set():
                                return None
                            elif speech.needs_update(may_continue):
                                refresh = True
                                break
                            else:
                                pass
                        else:
                            pass
                        dispatch_started_ns = dispatch_completed_ns = None
                        if (
                            MACOS
                            and settle_until is not None
                            and action["action"] != "wait"
                        ):
                            await asyncio.sleep(max(0, settle_until - monotonic()))
                            settle_until = None
                        action_origin = (
                            sample if len(results) == communication_results else None
                        )
                        if terminal_only and action["action"] != "note":
                            if self.stopped.is_set():
                                return None
                            self.tabs.follow()
                            if (
                                not self.may_act.is_set()
                                or self.may_act.generation != terminal_permission
                                or self.page.is_closed()
                                or terminal_surface
                                != (
                                    self.page,
                                    self.tabs.generation,
                                    self.page.url,
                                    terminal_capture.revision,
                                )
                                or action["action"] != "done"
                            ):
                                break
                        model_ms = (time.perf_counter() - started) * 1000
                        line = (
                            self.tool_line(action, call) if STYLE == "tools" else call
                        )
                        if action.get("typed"):
                            # note (Haoling Pu): the rest of a long text belongs to the action that typed its start, and must not land in another field.
                            typing_started = time.perf_counter()
                            failure = ""
                            try:
                                moved = await self.moved_on(
                                    shot,
                                    action,
                                    fence,
                                    focused,
                                    layout,
                                    None,
                                    False,
                                    True,
                                )
                                if self.stopped.is_set():
                                    return None
                                elif not moved:
                                    kept = await self.enter_part(action, kept)
                                else:
                                    pass
                            except (browser.GridCellLocked, TextTooLong) as error:
                                failure = f"FAILED: {error} The earlier part was already typed."
                            except PlaywrightError:
                                moved = True
                            metric.exec_ms += (
                                time.perf_counter() - typing_started
                            ) * 1000
                            if failure or moved:
                                history.append(
                                    failure
                                    or "SKIPPED: the text field lost the keyboard focus or did not answer, so the rest of the text "
                                    "was not typed; look at where it ends and continue from there"
                                )
                                results.append(history[-1])
                                await self.emit(
                                    {
                                        "type": "action_feedback",
                                        "action_id": self.action_id,
                                        "action": metric.action,
                                        "status": "failed" if failure else "skipped",
                                        "message": history[-1],
                                    }
                                )
                                break
                            else:
                                unfinished = not action["final"]
                                metric.action["text"] += action["text"]
                                calls[-1] = history[-1] = line
                                results[-1] = last_screen_result = f"{line}   ok"
                                await self.emit(
                                    {
                                        "type": "action_text",
                                        "action_id": self.action_id,
                                        "action": metric.action,
                                    }
                                )
                                started = time.perf_counter()
                                continue
                        elif (
                            action["action"] == "type"
                            and last_typed
                            and STYLE == "line"
                            and not DESKTOP
                        ):
                            # Note (Jiaxin Deng): type replaces the focused field, so this one would erase the text before it.
                            break
                        else:
                            calls.append(call)
                            # Only the first part of a long text says how it is entered.
                            kept, unfinished = True, "inserted" in action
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
                                if wait_pace is not None:
                                    wait_pace.action_succeeded(
                                        origin=None,
                                        surface=(self.page, self.tabs.generation),
                                    )
                                    last_successful_click = wait_click_input(done)
                                    if needs_settle:
                                        settle_until = monotonic() + browser.SETTLE_S
                                if same_action(action, done):
                                    history.append(line)
                                    results.append(f"{line}   ok")
                                    if done["action"] not in ("wait", "note"):
                                        terminal_result_count = len(results)
                                    last_typed = done["action"] in ("type", "append")
                                    last_screen_result = results[-1]
                                    last_screen_history_index = len(history) - 1
                                    screen_action_history_indices.append(
                                        last_screen_history_index
                                    )
                                    last_screen_tool_id = (
                                        call["id"] if isinstance(call, dict) else None
                                    )
                                    if action["action"] in ENDS_STEP and not (
                                        DESKTOP and action["action"] == "annotate"
                                    ):
                                        break
                                    started = time.perf_counter()
                                    continue
                                # Note (Jiaxin Deng): this step was planned without the draft's action, so nothing
                                # of it runs and the next one looks at the screen the draft left.
                                history.append(self.action_line(done))
                                last_screen_history_index = len(history) - 1
                                screen_action_history_indices.append(
                                    last_screen_history_index
                                )
                                last_screen_tool_id = None
                                results.append(
                                    f"{line}   SKIPPED: {history[-1]} was done first, look again"
                                )
                                terminal_result_count = len(results)
                                break
                        if (
                            action["action"] in ("progress", "question")
                            and not action.get("text", "").strip()
                        ):
                            action = {
                                "action": "unreadable",
                                "message": "it has no words for the user",
                            }
                        else:
                            pass
                        if action["action"] in ("progress", "question"):
                            text = action["text"].strip()
                            if action["action"] == "question":
                                await accept()
                                pending_question = text
                                break
                            elif self.accept_request is not None:
                                deferred_progress.append(text)
                            else:
                                await self.may_act.wait()
                                if self.stopped.is_set():
                                    return None
                                elif (
                                    self.may_act.resumed != pauses_over
                                    and speech is not None
                                    and speech.pending
                                ):
                                    refresh = True
                                    break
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
                        if decision_capture is not None and action["action"] != "note":
                            if (
                                action["action"] == "done"
                                and len(results) == communication_results
                            ):
                                if self.stopped.is_set():
                                    return None
                                self.tabs.follow()
                                valid = (
                                    self.may_act.is_set()
                                    and not self.tabs.opening
                                    and not self.page.is_closed()
                                    and terminal_decision_surface
                                    == (
                                        self.page,
                                        self.tabs.generation,
                                        self.page.url,
                                        self.may_act.generation,
                                        decision_capture.revision,
                                    )
                                )
                                fresh = None
                                if valid:
                                    deadline = monotonic() + browser.SETTLE_S
                                    try:
                                        async with asyncio.timeout_at(deadline):
                                            fresh = await decision_capture.capture(
                                                deadline
                                            )
                                    except TimeoutError:
                                        fresh = None
                                    self.tabs.follow()
                                    valid = (
                                        self.may_act.is_set()
                                        and not self.stopped.is_set()
                                        and not self.tabs.opening
                                        and fresh is not None
                                        and decision_capture.matches_surface(
                                            self.page,
                                            self.tabs.generation,
                                            self.may_act.generation,
                                        )
                                        and terminal_decision_surface
                                        == (
                                            self.page,
                                            self.tabs.generation,
                                            self.page.url,
                                            self.may_act.generation,
                                            decision_capture.capture_revision,
                                        )
                                    )
                                if self.stopped.is_set():
                                    return None
                                if (
                                    not valid
                                    or classify_wait_change(
                                        decision_sample, fresh, strong_only=True
                                    )
                                    is VisualChange.STRONG
                                ):
                                    guessed = ""
                                    pending_wait_owner = None
                                    if valid and decision_capture.reusable(
                                        self.page,
                                        self.tabs.generation,
                                        self.may_act.generation,
                                    ):
                                        pending_frame = decision_capture, fresh
                                    else:
                                        await frame_scope.aclose()
                                    break
                            await frame_scope.aclose()
                            decision_capture = None
                        if wait_pace is not None and action["action"] not in (
                            "wait",
                            "note",
                            "done",
                            "ignore",
                        ):
                            wait_pace.action_attempted()
                        else:
                            pass
                        if checked_done is not None and action["action"] != "note":
                            listed = list_rows(self.last_reply)
                            if action["action"] == "done":
                                listed = newest_rows(noted_rows, listed)
                            else:
                                pass
                            if action["action"] == "done" and (
                                action.get("answer")
                                or listed
                                or history[-1].startswith(SENT_DOUBT)
                            ):
                                # Only a new answer can tell the user that the page does not give a fact.
                                if missing_rows(
                                    listed, answering=bool(action.get("answer"))
                                ):
                                    await self.emit(
                                        {
                                            "type": "done",
                                            "status": "stuck",
                                            "answer": progress_report(listed),
                                        }
                                    )
                                    return None
                            elif listed:
                                rows = listed
                                # Without them the model put one part right and then wrote done for all of them.
                                missing = "; ".join(
                                    row.strip(" -") for row in missing_rows(rows)
                                )
                                history[checked_done] = "done   NOT YET" + (
                                    f", still missing: {missing}" if missing else ""
                                )
                                checked_done = None
                            elif list_asked_again:
                                await self.emit(
                                    {
                                        "type": "done",
                                        "status": "stuck",
                                        "answer": (
                                            f"Not confirmed: {guessed}"
                                            if guessed
                                            else "Not confirmed."
                                        ),
                                    }
                                )
                                return None
                            else:
                                # Without the list the model did again what was already done, such as a second booking.
                                history[checked_done] = CHECK_DONE + NO_LIST_NOTE
                                list_asked_again = True
                                break
                        else:
                            pass
                        entry, number = None, None
                        if "id" in action:
                            if not 1 <= action["id"] <= len(self.table):
                                history.append(
                                    f"{line}   FAILED: there is no control #{action['id']}"
                                )
                                results.append(history[-1])
                                self.action_id += 1
                                await self.emit(
                                    {
                                        "type": "action_feedback",
                                        "action_id": self.action_id,
                                        "step": step,
                                        "action": action,
                                        "status": "failed",
                                        "message": f"No control #{action['id']} exists on the screen.",
                                    }
                                )
                                break
                            # The control's own name and centre replace anything the model would have guessed.
                            number = action.pop("id")
                            entry = self.table[number - 1]
                            self.resolve_control(action, entry, fence)
                            # Note (Jiaxin Deng): the history names the control. A bare "#3" means another control once the
                            # window changes, and the model then clicked "Add New Tab" a second time.
                            keys = action.get("modifiers")
                            line = f'{entry["role"]} "{entry["name"]}" ({action["action"]}{f" with {keys}" if keys else ""})'
                        elif (
                            DESKTOP
                            and not (MACOS or CLIENT)
                            and action["action"] == "click"
                            and (taskbar_name := action.get("element", "")).startswith(
                                "Taskbar: "
                            )
                        ):
                            matches = [
                                control
                                for control in self.table
                                if control["name"] == taskbar_name
                            ]
                            if len(matches) == 1 and "taskbar_runtime_id" in matches[0]:
                                (entry,) = matches
                                self.resolve_control(action, entry, fence)
                            elif any(
                                "taskbar_runtime_id" in control
                                for control in self.table
                            ):
                                action = {
                                    "action": "unreadable",
                                    "message": "Use the number of the intended taskbar button",
                                }
                            else:
                                pass
                        if action["action"] == "unreadable":
                            explanation = action.get(
                                "message",
                                (
                                    CLICK_FORMAT
                                    if line.startswith("click ")
                                    else COMMAND_FORMAT
                                ),
                            )
                            failure = f"{line}   FAILED: {explanation}"
                            results.append(failure)
                            # Other specific errors can report a partially dispatched command.
                            off_grid = action.pop("off_grid", False)
                            if (
                                not DESKTOP
                                and STYLE == "line"
                                and (off_grid or "message" not in action)
                            ):
                                failure = RejectedLine(failure)
                                if not off_grid and line.startswith("click "):
                                    failure.malformed_click = line
                                else:
                                    pass
                            history.append(failure)
                            self.action_id += 1
                            await self.emit(
                                {
                                    "type": "action_feedback",
                                    "action_id": self.action_id,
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
                            if terminal_result_count == len(results):
                                # A note after the last action does not take away the final look.
                                terminal_result_count += 1
                            else:
                                pass
                            results.append("note   saved under Notes")
                            communication_results += 1
                            continue
                        # A goto or an open that starts the request leaves nothing worth a note.
                        if (
                            self.takes_notes
                            and (
                                (
                                    action["action"] == "tab"
                                    and 1 <= action["index"] <= len(self.tabs.pages)
                                    and action["index"] != self.tabs.index + 1
                                )
                                or (
                                    DESKTOP
                                    and action["action"] == "click"
                                    and not action.get("modifiers")
                                    and entry is not None
                                    and entry.get("inactive_tab")
                                )
                                or (
                                    action["action"] in ("goto", "open_app")
                                    and step > 0
                                )
                            )
                            and noted_page not in self.noted
                        ):
                            self.noted.add(noted_page)
                            if action["action"] == "click":
                                held_for_note = noted_page
                                held = f"SKIPPED: {line}   HELD ONCE: this action did not run. You have no note from this window."
                            else:
                                held = f"{line}   HELD ONCE: you have no note from this {NOTE_PLACE}."
                            history.append(
                                f"{held} Note what the request needs from it, then repeat the action; "
                                "if it has nothing you need, just repeat the action"
                            )
                            results.append(history[-1])
                            break
                        give_up_answer = (
                            action.get("answer") or action.get("text") or guessed
                        )
                        give_up = action["action"] == "cannot"
                        if (
                            give_up
                            and give_up_retries < 2
                            and not self.stopped.is_set()
                            and self.accept_request is None
                            and not self.declined
                            and not (speech is not None and speech.refused)
                            and not self.has_refused
                            and not self.irreversible
                            and step + 1 < MAX_STEPS
                        ):
                            # Re-read the screen and ask for a different approach, without
                            # repeating an irreversible action that already happened.
                            failure_note = give_up_answer or last_note
                            give_up_retries += 1
                            previous_shot = None
                            pending_frame = None
                            last_note = ""
                            last_screen_result = ""
                            retry_note = (
                                f"换个办法再试（{give_up_retries}/2）"
                                if self.chinese
                                else f"Trying a different approach ({give_up_retries}/2)"
                            )
                            history_note = (
                                f"progress 上一次失败：{failure_note}。请换办法重试（{give_up_retries}/2）。找不到就说找不到，不要拿相近的代替。"
                                if self.chinese
                                else f"progress The previous attempt failed: {failure_note}. Try a different approach ({give_up_retries}/2). If the target is not found, say so instead of substituting a similar target."
                            )
                            history.append(history_note)
                            results.append(history_note)
                            await self.emit(
                                {
                                    "type": "assistant_message",
                                    "kind": "progress",
                                    "text": retry_note,
                                }
                            )
                            break
                        if action["action"] == "ignore" and (
                            self.accept_request is not None
                            or (
                                step == first_step
                                and len(calls) == communication_results + 1
                                # What the reply that broke off did is no longer in calls.
                                and not (resumed and self.action_id)
                            )
                        ):
                            return IGNORED
                        if action["action"] == "cannot":
                            await accept()
                            answer = (
                                give_up_answer
                                or "The model could not complete the task."
                            )
                            await self.emit(
                                {
                                    "type": "done",
                                    "status": "failed",
                                    "answer": answer,
                                    "reason": "cannot",
                                }
                            )
                            return None
                        if (
                            self.accept_request is not None
                            and action["action"] == "wait"
                        ):
                            # Waiting to see a screen does not give the candidate control of it.
                            await self.wait_still()
                            history.append(line)
                            communication_history_count += 1
                            results.append(f"{line}   ok")
                            communication_results += 1
                            break
                        else:
                            pass
                        can_check = (
                            CHECKS and checks < MAX_CHECKS and step + 1 < MAX_STEPS
                        )
                        if action["action"] == "done" and (
                            len(results) > communication_results
                            or (can_check and checked_done is None)
                        ):
                            # Note (Jiaxin Deng): a done right after this turn's actions guesses at an unseen screen, so it looks
                            # again first; without this history line the model restarted the request.
                            history.append(CHECK_DONE if can_check else UNSEEN_DONE)
                            checked_done = len(history) - 1 if can_check else None
                            noted_rows = []
                            checks += can_check
                            list_asked_again = False
                            unconfirmed_done = True
                            guessed = action.get("answer") or guessed
                            last_screen_history_index = len(history) - 1
                            break
                        acted = [
                            metric.action
                            for metric in self.metrics
                            if metric.action["action"] != "wait"
                        ]
                        send_seen_late = (
                            action["action"] == "done"
                            and send_needs_check
                            and reacted_to_send(
                                ScreenSample(send_shot), ScreenSample(shot), send_pixel
                            )
                        )
                        if send_seen_late:
                            self.successful_actions = max(self.successful_actions, 1)
                        if (
                            action["action"] == "done"
                            and send_needs_check
                            and not send_seen_late
                            and SAYS_SENT.search(
                                SAYS_NOT_SENT.sub("", action.get("answer") or guessed)
                            )
                        ):
                            # Note (Jiaxin Deng): text typed before the send counts as a successful action, so the check
                            # below let this claim through.
                            if questioned_unseen_send:
                                await accept()
                                if await complete(unseen_send):
                                    return unseen_send
                                else:
                                    break
                            history.append(
                                f"done   NOT CONFIRMED: {unseen_send}. The page has not changed since you pressed Send. "
                                "Do not press it again; write done and say that you did not see it go out"
                            )
                            communication_history_count += 1
                            questioned_unseen_send = True
                            guessed = ""
                            last_screen_history_index = len(history) - 1
                            break
                        if (
                            action["action"] == "done"
                            and self.successful_actions == 0
                            and SAYS_SENT.search(
                                SAYS_NOT_SENT.sub("", action.get("answer") or guessed)
                            )
                        ):
                            # A previous request in this session may have sent
                            # the same reply. On this reset page, no action has
                            # run yet, so that claim is not evidence of success.
                            if questioned_idle:
                                answer = action.get("answer") or guessed
                                prefix = (
                                    "本次没有执行任何操作。"
                                    if self.chinese
                                    else "No action was performed for this request. "
                                )
                                if await complete(f"{prefix}{answer}"):
                                    return answer
                                else:
                                    break
                            failure_reason = (
                                f"最后一次失败原因：{last_failure}。"
                                if last_failure
                                else ""
                            )
                            history.append(
                                f"done   这次请求还没有动作成功。{failure_reason}"
                                "重新读取当前画面和控件编号：用户要你发就去发，"
                                "已经发过或用户只是在问就照实回答"
                            )
                            communication_history_count += 1
                            questioned_idle = True
                            guessed = ""
                            last_screen_history_index = len(history) - 1
                            break
                        if (
                            action["action"] == "done"
                            and not questioned_sent
                            and SAYS_SENT.search(
                                SAYS_NOT_SENT.sub("", action.get("answer") or guessed)
                            )
                            and acted
                            and (
                                not may_have_sent(
                                    [
                                        step.action
                                        for step in self.metrics
                                        if not step.raised
                                        and step.action["action"] != "wait"
                                    ]
                                )
                                or (
                                    acted[-1]["action"] in ("type", "append")
                                    and not acted[-1]["text"].endswith("\n")
                                )
                            )
                        ):
                            # Without the confirmation a 35B Qwen typed a reply and reported it as sent, and a 27B one
                            # did so after the last click of a list, with Send still to press.
                            if acted[-1]["action"] in ("type", "append"):
                                doubt = (
                                    "done   NOT SENT YET: the last thing you did was type. If the request asks to send it, press "
                                    "Send now. If not, write done and say only what you did"
                                )
                                guessed = ""
                            else:
                                # The name of a control does not always tell that it sends.
                                pressed = ", ".join(
                                    json.dumps(
                                        step.action.get("element")
                                        or step.action.get("key", ""),
                                        ensure_ascii=False,
                                    )
                                    + " (failed)" * step.raised
                                    + " (greyed out)"
                                    * bool(step.action.get("disabled"))
                                    for step in self.metrics
                                    if step.action["action"]
                                    in ("click", "double_click", "key", "hold")
                                )
                                doubt = (
                                    f"{SENT_DOUBT} you pressed only {pressed or 'nothing'}. If the user only asks whether it was "
                                    "sent or answered, or somebody else did it, answer from the screen. If none of these sends, nothing was sent in this request: press "
                                    "Send now if the request asks for it, or write done and say that it was not sent. If one of "
                                    "them sends, write done again. If one marked (failed) should have sent it, check the screen first"
                                )
                                # A bare done confirms this answer.
                                guessed = action.get("answer") or guessed
                            history.append(doubt)
                            communication_history_count += 1
                            questioned_sent = True
                            last_screen_history_index = len(history) - 1
                            break
                        if (
                            action["action"] == "done"
                            and MACOS
                            and STYLE == "line"
                            and not questioned_unsaved
                            and self.successful_actions
                            and step + 1 < MAX_STEPS
                            and self.page.has_open_edit(fence)
                        ):
                            history.append(UNSAVED_DONE)
                            communication_history_count += 1
                            questioned_unsaved = True
                            guessed = ""
                            last_screen_history_index = len(history) - 1
                            break
                        else:
                            pass
                        if action["action"] == "done" and not action.get("answer"):
                            # Note (Jiaxin Deng): the answer often comes with the unconfirmed done and the confirming one is bare.
                            action["answer"] = guessed
                        if action["action"] in ("done", "ignore"):
                            await accept()
                            if await complete(
                                action.get("answer", ""),
                                self.used_draft,
                                ignored=action["action"] == "ignore",
                            ):
                                return action.get("answer")
                            else:
                                break
                        # For the notes about a skipped action: without its coordinates, which a small model copies instead of
                        # aiming on the new screenshot.
                        planned = (
                            f"{action['action']} {action.get('element', '')}".strip()
                        )
                        skipped = (
                            f"before {planned}, so it was not done; aim again on this screenshot, "
                            "or write done and say so if it is not there any more"
                        )
                        changed = f"changed {skipped}"
                        is_user = False
                        screen_changed = False
                        if (
                            WINDOWS or MACOS and self.page.foreground() != fence
                        ) and self.page.has_user_acted(fence):
                            is_user = await self.waited_for_user(action)
                            await self.may_act.wait()
                            if self.stopped.is_set():
                                return None
                            elif len(results) == communication_results:
                                fence, screen_changed = await self.unchanged_target(
                                    fence, sample
                                )
                            else:
                                pass
                        else:
                            pass
                        if (
                            DESKTOP
                            and not CLIENT
                            and (
                                (current := self.page.foreground()) != fence
                                or WINDOWS
                                and self.page.has_user_acted(fence)
                            )
                        ):
                            if is_user:
                                steps_left.append(step)
                            else:
                                pass
                            # Small text is hard to read in the screenshot, and without this the model typed it again.
                            retype = (
                                f". {typed_text!r} was typed before that; if it is there, do not type it again"
                                if typed_text
                                else ""
                            )
                            same_window = (
                                current.window == fence.window
                                if MACOS
                                else current == fence
                            )
                            if not same_window or not self.page.has_user_acted(fence):
                                reason = "the active window changed"
                            elif screen_changed:
                                reason = "the screen changed"
                            else:
                                reason = "user input interrupted the action"
                            history.append(f"SKIPPED: {reason} {skipped}{retype}")
                            results.append(history[-1])
                            self.action_id += 1
                            await self.emit(
                                {
                                    "type": "action_feedback",
                                    "action_id": self.action_id,
                                    "step": step,
                                    "action": action,
                                    "status": "skipped",
                                    "message": f"{reason.capitalize()}; the agent must look again.",
                                }
                            )
                            break
                        if CLIENT and self.accept_request is not None:
                            _, message = client_click_target(action, number, look)
                            if message:
                                history.append(f"{line}   FAILED: {message}")
                                results.append(history[-1])
                                break
                            else:
                                pass
                        else:
                            pass
                        aim = self.pixel(action) if "x" in action else None
                        if (
                            not DESKTOP
                            and action["action"]
                            in ("click", "double_click", "long_press")
                            and "x" in action
                        ):
                            # Note (Jiaxin Deng): DeepSeek often lands just beside what it names (the li around a link, the
                            # message box above Send).
                            await self.snap(action)
                        if action["action"] == "draw":
                            action["path"] = await self.drawing_path(
                                client,
                                task,
                                action["element"],
                                self.image_pixel(action),
                            )
                        await accept()
                        self.action_id += 1
                        pixel = self.image_pixel(action) if "x" in action else None
                        if pixel is None or not all(
                            0 <= action[axis] <= 1000 for axis in ("x", "y")
                        ):
                            desktop_point = None
                        elif MACOS:
                            desktop_point = fence.point(action["x"], action["y"])
                        elif DESKTOP and not CLIENT:
                            desktop_point = self.page.mouse.point(*pixel)
                        else:
                            desktop_point = await self.on_screen(pixel)
                        pixel_end = None
                        desktop_end_point = None
                        if action["action"] == "drag":
                            pixel_end = self.image_pixel(
                                {"x": action["to_x"], "y": action["to_y"]}
                            )
                            if not all(
                                0 <= action[axis] <= 1000 for axis in ("to_x", "to_y")
                            ):
                                pass
                            elif MACOS:
                                desktop_end_point = fence.point(
                                    action["to_x"], action["to_y"]
                                )
                                pixel_end = fence.image_point(desktop_end_point)
                            elif DESKTOP and not CLIENT:
                                desktop_end_point = self.page.mouse.point(*pixel_end)
                            else:
                                desktop_end_point = await self.on_screen(pixel_end)
                        else:
                            pass
                        if MACOS:
                            if action["action"] == "scroll" and "x" not in action:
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
                                "action_id": self.action_id,
                                "step": step,
                                "action": action.copy(),
                                "px": pixel,
                                "px_end": pixel_end,
                                "desktop_point": desktop_point,
                                "desktop_end_point": desktop_end_point,
                            }
                        )
                        # On a Mac, a listed control is checked as it is pressed, and a capture is too slow (60-120 ms) to
                        # take before every later action of a reply: only one that lands on no listed control needs it.
                        aimed = action["action"] in AIMED and "x" in action
                        if MACOS:
                            pressed = (
                                entry is not None
                                and action["action"] != "drag"
                                and "modifiers" not in action
                            )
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
                        action_surface = (
                            (self.page, fence if MACOS else self.tabs.generation)
                            if wait_pace is not None
                            else None
                        )
                        origin_url = (
                            self.page.url
                            if wait_pace is not None and not MACOS
                            else None
                        )
                        dispatch_screenshots: list[bytes] | None = (
                            [] if wait_pace is not None else None
                        )
                        click_input = (
                            wait_click_input(action) if wait_pace is not None else None
                        )
                        if recheck and aimed and len(results) > communication_results:
                            # This reply's earlier actions have redrawn the page themselves.
                            shot = await self.screenshot()
                        try:
                            self.retry_candidate, retry = retry, None
                            read_only = bool(
                                rows and (self.confirmed or self.irreversible)
                            )
                            if not await self.allowed(
                                action,
                                fence,
                                focus,
                                entry,
                                read_only=read_only,
                                can_remind=not read_only,
                                resumed=pauses_over,
                            ):
                                if read_only and not self.stopped.is_set():
                                    held = action.get("target") or planned
                                    await self.emit(
                                        {
                                            "type": "done",
                                            "status": "stuck",
                                            "answer": progress_report(rows, held),
                                        }
                                    )
                                else:
                                    pass
                                return None
                        except (DropdownOpen, NeedlessMark, SpeechChanged) as exc:
                            if isinstance(exc, TaskPaused):
                                steps_left.append(step)
                            else:
                                pass
                            if not isinstance(exc, NeedlessMark):
                                self.forget_press(action)
                                history.append(f"SKIPPED: {planned}. {exc}")
                                message = str(exc)
                            else:
                                history.append(f"{line}   SKIPPED: {exc}")
                                message = ""
                            results.append(history[-1])
                            await self.emit(
                                {
                                    "type": "action_feedback",
                                    "action_id": self.action_id,
                                    "action": action,
                                    "status": "skipped",
                                    "message": message,
                                }
                            )
                            break
                        except PlaywrightError:
                            # Nothing was done yet, so look once more before giving the request up.
                            if (
                                (MACOS or WINDOWS)
                                and self.page.has_user_acted(fence)
                                and await self.waited_for_user(action)
                            ):
                                steps_left.append(step)
                            elif skipped_step == step - 1:
                                raise
                            else:
                                skipped_step = step
                            history.append(
                                f"SKIPPED: the window or the keyboard focus {changed}"
                            )
                            results.append(history[-1])
                            await self.emit(
                                {
                                    "type": "action_feedback",
                                    "action_id": self.action_id,
                                    "action": action,
                                    "status": "skipped",
                                    "message": history[-1],
                                }
                            )
                            break
                        skip_reasons: list[str] = []
                        moved = False
                        if MACOS and aimed and not pressed and not recheck:
                            # Note (Jiaxin Deng): compared with the shot that the model saw, as a later one already shows what
                            # this reply changed.
                            place = self.listed_place(action, fence)
                            moved, recheck = place is False, place is None
                            if moved:
                                skip_reasons.append("control_changed")
                            else:
                                pass
                        else:
                            pass
                        repeated_click = (
                            click_input is not None
                            and last_successful_click is not None
                            and len(results) == communication_results
                            and not fresh_look
                            and same_action(last_successful_click, click_input)
                        )
                        sends = action["action"] == "click" and SENDS.fullmatch(
                            one_word(action.get("element") or "")
                        )
                        while True:
                            if (
                                not moved
                                and aimed
                                and self.browser_zoom != planned_zoom
                            ):
                                skip_reasons.append("zoom_changed")
                                moved = True
                            else:
                                pass
                            moved = (
                                moved
                                or recheck
                                and await self.moved_on(
                                    shot,
                                    action,
                                    fence,
                                    focused,
                                    layout,
                                    aim,
                                    fresh_look,
                                    len(results) > communication_results,
                                    check_controls=repeated_click
                                    and pending is not None,
                                    check_context=(
                                        repeated_click
                                        and wait_pace is not None
                                        and observed_wait_index is not None
                                        and observed_wait_index
                                        == last_screen_history_index
                                        and self.metrics[-1].step == step - 1
                                        and wait_pace.last_wake_change
                                        is not VisualChange.STRONG
                                    ),
                                    dispatch_screenshots=dispatch_screenshots,
                                    skip_reasons=skip_reasons,
                                )
                            )
                            before_send = shot
                            if (
                                sends
                                and DESKTOP
                                and not CLIENT
                                and not moved
                                and len(results) > communication_results
                            ):
                                # Note (Jiaxin Deng): the step's screenshot can be older than the draft, which would then look
                                # like the page's answer to the press.
                                before_send = await self.screenshot()
                            # Note (Jiaxin Deng): "Stop there" began while the page was read after the check, and the Send
                            # went out 37 ms later. Nothing waits between this look and the press.
                            if moved or not await self.hear_late_words():
                                break
                            else:
                                pass
                        action_origin = (
                            sample
                            if MACOS and len(results) == communication_results
                            else (
                                ScreenSample(
                                    dispatch_screenshots[-1]
                                ).inherit_features_from(sample)
                                if dispatch_screenshots
                                else None
                            )
                        )
                        if self.stopped.is_set():
                            return None
                        started = time.perf_counter()
                        client_outcome, client_message = "", ""
                        if CLIENT and action["action"] != "wait":
                            client_outcome, client_message = await self.act_on_client(
                                action, number, look
                            )
                            if client_outcome == "declined":
                                await self.decline(action)
                                return None
                            elif client_outcome in ("stopped", "user_input"):
                                return None
                            else:
                                moved = client_outcome in ("view_changed", "user_spoke")
                        if speech is not None and speech.needs_update(
                            may_continue and not self.may_act.is_careful
                        ):
                            moved, client_outcome = True, "user_spoke"
                            client_message = "New speech arrived before this action."
                        else:
                            pass
                        if moved:
                            # The step was planned on a screenshot the page no longer matches where it would click.
                            self.forget_press(action)
                            if client_outcome == "user_spoke":
                                # The user's words are no sign of a screen that keeps changing.
                                skips = 0
                            elif (CLIENT or MACOS) and len(
                                results
                            ) > communication_results:
                                # An earlier action of this reply was done, and may have moved the rest.
                                skips = 1
                            else:
                                skips = skips + 1 if skipped_step == step - 1 else 1
                            skipped_step = step
                            if skips == SKIPS_IN_A_ROW:
                                # Each new look was out of date in its turn, as on a list that keeps loading. Acting on
                                # one of them anyway would press whatever is there by then.
                                raise PlaywrightError(
                                    f"{planned} was not done: {client_message}"
                                    if client_message
                                    else f"The screen keeps changing where {planned} would land; it was not done"
                                )
                            if (
                                len(results) == communication_results
                                and planned_url is not None
                                and self.page.url != planned_url
                            ):
                                changed = (
                                    f"changed before {planned}, so it was not done. You are on a different page. "
                                    "Check the request against this page before acting. If it is the wrong page, "
                                    "write done and explain. Do not repeat the old action."
                                )
                            else:
                                pass
                            history.append(
                                f"SKIPPED: {planned} was not done: {client_message} Look at this screenshot again"
                                if client_message
                                else f"SKIPPED: the screen {changed}"
                            )
                            results.append(history[-1])
                            await self.emit(
                                {
                                    "type": "action_feedback",
                                    "action_id": self.action_id,
                                    "action": action,
                                    "status": "skipped",
                                    "message": history[-1],
                                    **(
                                        {"skip_reasons": skip_reasons}
                                        if skip_reasons
                                        else {}
                                    ),
                                }
                            )
                            break
                        if not CLIENT:
                            started = time.perf_counter()
                        clicked_at = None
                        status, user_acted, raised = "succeeded", False, False
                        message = ""
                        execution_method = None
                        typed_in_rebuilt_field = False
                        observed_wait = False
                        self.cut_off_action = action
                        try:
                            if send_needs_check and not looks_same(
                                ScreenSample(shot), ScreenSample(send_shot)
                            ):
                                send_needs_check = False
                            if send_needs_check and (presses_focused(action) or sends):
                                raise PlaywrightError(
                                    "Send was not confirmed on the page; do not retry it"
                                )
                            clicked = action["action"] in (
                                "click",
                                "double_click",
                                "drag",
                                "draw",
                                "long_press",
                            )
                            needs_settle = clicked
                            if CLIENT and action["action"] == "wait":
                                await self.execute(action)
                            elif CLIENT:
                                if client_outcome == "unsure":
                                    raise Unanswered(client_message)
                                elif client_outcome == "unchanged":
                                    status, message = "uncertain", client_message
                                elif client_outcome != "done":
                                    raise PlaywrightError(client_message)
                            elif MACOS and action["action"] not in ("wait", "annotate"):
                                self.check_uninterrupted()
                                try:
                                    dispatch_started_ns = time.monotonic_ns()
                                    observation = await self.page.act(
                                        fence,
                                        action,
                                        entry,
                                        listed_controls=self.table,
                                        may_act=self.may_act.press_guard()
                                        or self.may_act,
                                        stopped=self.stopped,
                                        expected_hits=self.approved_desktop_hits,
                                        expected_text_focus=self.approved_desktop_text_focus,
                                        accept_rebuilt_field=self.approved_rebuilt_field,
                                    )
                                finally:
                                    dispatch_completed_ns = time.monotonic_ns()
                                if isinstance(observation, dict):
                                    typed_in_rebuilt_field = observation.get(
                                        "typed_in_rebuilt_field", False
                                    )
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
                            elif entry is not None and "taskbar_runtime_id" in entry:
                                if action["action"] != "click" or action.get(
                                    "modifiers"
                                ):
                                    raise PlaywrightError(
                                        "Use a single click on a listed taskbar button"
                                    )
                                else:
                                    allowed = self.may_act.press_guard() or self.may_act
                                    desktop_point = (
                                        await self.page.click_taskbar_button(
                                            entry,
                                            fence,
                                            lambda: allowed.is_set()
                                            and not self.stopped.is_set(),
                                        )
                                    )
                                    execution_method = "taskbar_button"
                            else:
                                async with released_on_cancel(self.page):
                                    if (
                                        wait_pace is not None
                                        and action["action"] == "wait"
                                        and (
                                            wait_pace.action_pending
                                            if len(results) > communication_results
                                            else decision_surface
                                            == (
                                                self.page,
                                                (
                                                    fence
                                                    if MACOS
                                                    else self.tabs.generation
                                                ),
                                            )
                                        )
                                    ):
                                        if MACOS:
                                            permission = self.may_act.generation
                                            capture = self.native_observation(
                                                fence,
                                                permission,
                                                lambda: self.may_act.is_set()
                                                and not self.stopped.is_set()
                                                and self.may_act.generation
                                                == permission,
                                            )
                                            surface = (self.page, fence)
                                            release_at = settle_until
                                        else:
                                            capture = WaitCapture(
                                                self.page,
                                                self.tabs.generation,
                                                self.may_act.generation,
                                            )
                                            frame_scope.enter_context(capture.track())
                                            surface = (
                                                capture.page,
                                                capture.tab_generation,
                                            )
                                            release_at = settle_until
                                        if len(results) > communication_results:
                                            if release_at is not None:
                                                released = await wait_pace.wait(
                                                    capture.capture,
                                                    post_action_surface=surface,
                                                    release_not_before=release_at,
                                                )
                                            else:
                                                released = await wait_pace.wait(
                                                    capture.capture,
                                                    post_action_surface=surface,
                                                )
                                            settle_until = None
                                        elif MACOS:
                                            released = await wait_pace.wait(
                                                capture.capture
                                            )
                                        else:
                                            guard_pure_wait_capture(capture)
                                            released = await wait_pace.wait(
                                                capture.capture
                                            )
                                        observed_wait = True
                                        pending_pure_wait = (
                                            len(results) == communication_results
                                            and not DESKTOP
                                            and not CLIENT
                                        )
                                        if pending_pure_wait and not MACOS:
                                            pending_wait_owner = (
                                                capture.page,
                                                capture.tab_generation,
                                                capture.permission,
                                                capture.revision,
                                            )
                                        else:
                                            pending_wait_owner = None
                                        if released is not None:
                                            pending_frame = capture, released
                                        else:
                                            await frame_scope.aclose()
                                    else:
                                        self.page_step = None
                                        self.check_uninterrupted()
                                        self.dispatch_permission = (
                                            self.may_act.press_guard()
                                        )
                                        try:
                                            with self.beside_user(fence, action):
                                                observation = await self.execute(action)
                                            if isinstance(observation, dict):
                                                execution_method = observation.get(
                                                    "execution_method"
                                                )
                                        except TextTooLong:
                                            # note (Songyi Li): A draft can be retried and a streamed command must stay in its original field.
                                            if (
                                                unfinished
                                                or not await self.type_across_fields(
                                                    action["text"],
                                                    append=action["action"] == "append",
                                                )
                                            ):
                                                raise
                                            else:
                                                pass
                                        finally:
                                            self.dispatch_permission = None
                                        line += PAGE_STEP_NOTES.get(self.page_step, "")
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
                            history.append(line)
                            results.append(f"{line}   ok")
                        except browser.SecondClickSkipped as exc:
                            status = "uncertain"
                            message = str(exc)
                            history.append(f"{line}   UNSURE: {message}")
                            results.append(history[-1])
                        except Unanswered:
                            status = "uncertain"
                            message = "The app did not answer in time."
                            history.append(
                                f"{line}   UNSURE: the app did not answer in time, so this may have been done; "
                                "check this screenshot before doing it again"
                            )
                            results.append(history[-1])
                        except PlaywrightError as exc:
                            self.forget_press(action)
                            raised = True
                            # The model sees its failed action next turn and can correct it (for example a misheard option name).
                            status = "failed"
                            message = str(exc).splitlines()[0][:200]
                            last_failure = message
                            history.append(f"{line}   FAILED: {message}")
                            results.append(history[-1])
                            user_acted = isinstance(
                                exc, UserActed
                            ) and await self.waited_for_user(action)
                            if user_acted:
                                steps_left.append(step)
                            else:
                                pass
                        if (
                            status == "succeeded"
                            and sends
                            and execution_method in ("accessibility", "pointer")
                        ):
                            # A press can report success without the
                            # page receiving it. Check before claiming anything about it.
                            deadline = monotonic() + 2.0
                            while True:
                                after = await self.screenshot()
                                reacted = reacted_to_send(
                                    ScreenSample(before_send),
                                    ScreenSample(after),
                                    pixel,
                                )
                                if reacted or monotonic() >= deadline:
                                    break
                                await asyncio.sleep(0.05)
                            if not reacted:
                                status = "failed"
                                message = (
                                    "没看到发出去，请核对"
                                    if not str(action.get("element", "")).isascii()
                                    else "Not confirmed as sent; please check"
                                )
                                send_needs_check = True
                                unseen_send = message
                                send_shot = before_send
                                send_pixel = pixel
                                last_failure = message
                                history[-1] = f"{line}   FAILED: {message}"
                                results[-1] = history[-1]
                        self.cut_off_action = None
                        if status == "succeeded" and action["action"] != "wait":
                            self.successful_actions += 1
                            terminal_result_count = len(results)
                        if (
                            status == "succeeded"
                            and DESKTOP
                            and action["action"] == "annotate"
                        ):
                            # Desktop overlays are excluded from screenshots, so a same-turn done needs no follow-up look.
                            communication_results += 1
                        if (
                            MACOS
                            and status == "succeeded"
                            and action["action"] not in ("wait", "annotate")
                        ):
                            settle_origin = action_origin
                            settle_region = action_region(pixel, self.image_size)
                            started = monotonic()
                            settle_surface = (fence, self.may_act.generation, started)
                            settle_until = started + settle_seconds(action)
                            needs_settle = True
                        elif status == "succeeded" and (
                            clicked or (not DESKTOP and action["action"] == "enter")
                        ):
                            settle_until = monotonic() + browser.SETTLE_S
                        else:
                            pass
                        last_screen_result = results[-1]
                        last_screen_history_index = len(history) - 1
                        observed_wait_index = (
                            last_screen_history_index
                            if observed_wait and status == "succeeded"
                            else None
                        )
                        if (
                            wait_pace is not None
                            and status == "succeeded"
                            and action["action"] != "wait"
                        ):
                            last_successful_click = click_input
                            region = action_region(pixel, self.image_size)
                            wait_pace.action_succeeded(
                                region,
                                origin=(
                                    action_origin
                                    if MACOS
                                    else (
                                        action_origin
                                        if action_surface
                                        == (self.page, self.tabs.generation)
                                        and origin_url == self.page.url
                                        else None
                                    )
                                ),
                                surface=action_surface,
                            )
                        else:
                            pass
                        screen_action_history_indices.append(last_screen_history_index)
                        if status != "failed":
                            failures_since_change = 0
                        elif not user_acted:
                            failures_since_change += 1
                        else:
                            pass
                        last_screen_tool_id = (
                            call["id"] if isinstance(call, dict) else None
                        )
                        exec_ms = (time.perf_counter() - started) * 1000
                        focused = self.focus_read if unfinished else self.read_focus()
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
                            raised,
                        )
                        self.metrics.append(metric)
                        if action["action"] != "wait":
                            self.quiet_waits = 0
                        else:
                            pass
                        await self.emit(
                            {
                                "type": "action",
                                "t": time.time(),
                                "dispatch_started_ns": dispatch_started_ns,
                                "dispatch_completed_ns": dispatch_completed_ns,
                                **(
                                    {"native_dispatch": self.page.dispatch_timing}
                                    if MACOS
                                    else {}
                                ),
                                "px": pixel,
                                "px_end": pixel_end,
                                "desktop_point": desktop_point,
                                "desktop_end_point": desktop_end_point,
                                "execution_method": execution_method,
                                "action_id": self.action_id,
                                "status": status,
                                "message": message,
                                "failed": status == "failed",
                                **{
                                    key: value
                                    for key, value in metric.__dict__.items()
                                    if key != "raised"
                                    and (key != "drafted" or value is not None)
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
                                or (
                                    status != "succeeded"
                                    and client_outcome != "unchanged"
                                )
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
                                if await complete(answer):
                                    return answer
                                else:
                                    break
                            else:
                                pass
                        else:
                            pass
                        started = time.perf_counter()
                        last_typed = (
                            action["action"] in ("type", "append")
                            and status == "succeeded"
                        )
                        if last_typed:
                            typed_text = action["text"]
                        if (
                            speech is not None
                            and DESKTOP
                            and not CLIENT
                            and STYLE == "line"
                            and status == "succeeded"
                            and action["action"] == "click"
                            and entry is None
                            and not action.get("modifiers")
                            and not action.get("ask")
                            and not action.get("disabled")
                            and "x" in action
                            and "y" in action
                            and self.click_count is None
                            and not speech.refused
                            and not self.irreversible
                            and execution_method != "taskbar_button"
                        ):
                            speech.record_click(action)
                            prior_click = action
                            plan_surface, plan_shot = (self.page, fence), shot
                            if not speech.corrections and (
                                speech.pending or not self.may_act.understood.is_set()
                            ):
                                remaining = await remaining_clicks(
                                    action, stream, CAREFUL_WAIT_S
                                )
                                break
                            else:
                                pass
                        else:
                            prior_click = None
                            if (
                                speech is not None
                                and status == "succeeded"
                                and action["action"] != "wait"
                            ):
                                speech.reset_clicks()
                            else:
                                pass
                        # A failed call ends the step too: the calls after it were planned on its success.
                        # A field that was rebuilt can be another conversation's: nothing is sent before the next look.
                        if (
                            execution_method == "taskbar_button"
                            or (
                                speech is not None
                                and (
                                    speech.pending
                                    or not self.may_act.understood.is_set()
                                    or (
                                        speech.corrections
                                        and self.click_count is None
                                        and action["action"] == "click"
                                    )
                                )
                            )
                            or (
                                action["action"] in ENDS_STEP
                                and not (DESKTOP and action["action"] == "annotate")
                            )
                            or typed_in_rebuilt_field
                            or status == "failed"
                            or (status == "uncertain" and client_outcome != "unchanged")
                        ):
                            break
                # Note (Zihao Wang): group repeated updates, but waiting twice for the first one can miss a short pause.
                if (
                    speech is not None
                    and more_words_at_reply
                    and not speech.recheck
                    and (refresh or self.may_act.is_careful)
                ):
                    await speech.collect(self.may_act.understood)
                else:
                    pass
                if refresh:
                    previous_shot = review = None
                    continue
                else:
                    pass
                if decision_capture is not None and pending_frame is None:
                    await frame_scope.aclose()
                if (
                    self.bad_replies or retry_without_speech
                ) and not self.stopped.is_set():
                    # Note (Jiaxin Deng): what was typed may show only now, and a model told of no effect types it again.
                    # So the last action is judged anew, which counts neither a step nor an idle action.
                    (
                        history[:],
                        outcome,
                        previous_shot,
                        self.table,
                        self.page_lines,
                        self.load_stopped,
                        dialogs,
                        idle_waits,
                        idle_scrolls_since,
                        held_for_note,
                        noted_page,
                        label,
                        looked_at_metric,
                        repetitions,
                        last_fence,
                        last_context,
                        review,
                        review_enabled,
                    ) = before_look
                    if self.tabs.dialogs is not dialogs:
                        self.tabs.dialogs = dialogs + self.tabs.dialogs
                    if noted_result is not None:
                        noted_result[0]["content"] = noted_result[1]
                    steps_left.append(step)
                    continue
                if terminal_only:
                    if self.stopped.is_set():
                        return None
                    if self.lost_reply is not None:
                        raise self.lost_reply
                    break
                # The done that asked for the check may follow lines from before its own actions.
                if checked_done is not None and not (
                    calls and action["action"] == "done"
                ):
                    noted_rows = missing_rows(
                        newest_rows(noted_rows, list_rows(self.last_reply))
                    )
                else:
                    pass
                if self.lost_reply is None:
                    lost_replies = 0
                else:
                    pause_s = wait_after(self.lost_reply, lost_replies)
                    # Note (Jiaxin Deng): this run does not know what the draft did and would do it again; the gateway plans the rest anew.
                    planned_without_draft = (
                        self.drafted and not self.metrics and await self.drafted
                    )
                    if pause_s is None or planned_without_draft:
                        raise self.lost_reply
                    if unfinished:
                        history[-1] += (
                            "   CUT OFF: the connection to the model broke before the rest of this text was typed; "
                            "look at where it ends and append the rest, with a space in front if the next word needs one"
                        )
                    else:
                        pass
                    # Note (Jiaxin Deng): what ran before the break is in the history and the next step looks again, so nothing is done twice.
                    logger.warning(
                        f"Lost the model's reply, looking again in {pause_s} s: {self.lost_reply!r}"
                    )
                    lost_replies += 1
                    await asyncio.sleep(pause_s)
                    if self.stopped.is_set():
                        return None
                    else:
                        pass
                if pending_question is not None:
                    # Note (Jinyan): release the model stream before a human may take minutes to answer.
                    if self.hear_out is not None:
                        await self.hear_out(SpeechCheck())
                    else:
                        pass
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
                    previous_shot = sample if failures_since_change else None
                elif not last_screen_result:
                    last_screen_history_index = len(history) - 1
                    last_screen_tool_id = None
                last_screen_action_id = (
                    self.action_id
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
                dump(
                    "  did: "
                    + "\n    ".join(
                        results or [str(call) for call in calls] or ["(no command)"]
                    )
                )
                if not calls or self.has_refused:
                    if self.stopped.is_set():
                        return None
                    elif self.lost_reply is not None:
                        continue
                    else:
                        pass
                    # Note (Jiaxin Deng): a reply with no command line used to loop silently until the step cap.
                    await self.emit(
                        {
                            "type": "done",
                            "status": "failed",
                            "reason": (
                                "refused"
                                if self.reply_fault() == "refused"
                                else "no_command"
                            ),
                            "answer": "The model gave no usable step. Say it again, or choose another model.",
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
                elif self.kept_screens and not resumed_locally:
                    self.keep_turn(sample, calls)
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
                terminal_eligible = (
                    terminal_result_count is not None
                    and terminal_result_count == len(results)
                    and not unfinished
                )
            await self.may_act.wait()
            partial = ""
            if STYLE == "line" and not self.stopped.is_set():
                partial = await self.partial_result(client, task, history)
            if self.stopped.is_set() or partial is None:
                return None
        await self.emit(
            {
                "type": "done",
                "status": "stuck",
                "reason": "action_limit",
                "answer": "The action limit was reached before the task was completed.",
                "partial_result": partial,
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
        default=(Path(__file__).parents[2] / "testpage" / "form.html").as_uri(),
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
        runner.chinese = any("\u4e00" <= char <= "\u9fff" for char in args.task)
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
