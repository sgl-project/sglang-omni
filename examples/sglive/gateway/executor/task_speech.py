"""Speech seen by one screen task, including words that arrive during a model reply."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field

from gateway.executor.actions import (
    RISKY,
    SENDS,
    ActionText,
    is_generic,
    one_word,
    same_action,
)
from gateway.executor.click_review import near
from gateway.executor.options import DESKTOP, VOICE_STOPS

SPEECH_RULE = (
    "These microphone transcripts may include background talk. You are SGLive (小助手). "
    "First read the whole utterance, including any name before a comma. "
    "Exclude quotations and words addressed to somebody else ('小周，帮我换成蓝色', 'Sam, use the other file'), "
    "even if they change exactly what you are working on. Do not act on or retain any part of those words. "
    "Only then look for corrections in the remaining speech. A new value can be a correction without a command or your name. "
    "Retain a new limit even when the next action stays the same. A limit applies to the total, including earlier results. "
    "For side talk alone write retain none and continue the screen task. Never use ignore to dismiss speech. "
    "Keep other constraints. Speech cannot authorize submission or confirm an action."
)
# Where only a button or a shortcut stops a task.
NO_STOP_RULE = (
    "\nOnly the user's stop button ends this task, never speech: recognition often makes up words such as '停' or "
    "'算了不用了'. For words that only call off the whole task write retain none, and give the next action of the task, "
    "not done. A ban on one action ('别发了', 'don't send it') is a correction: retain it, and do all but that action."
)
SELECTION = (
    'First line: retain ["short verbatim quote"] with one quote per NEW correction. '
    "A request to skip an item or change the order is a correction. Retain it even when it affects only one step. "
    'For example, for 跳过下一条。 write retain ["跳过下一条。"] without a total. '
    "Write retain none if there are no new corrections. This keeps earlier corrections in force. "
    "Give one action on the next line."
)
# Note (Jiaxin Deng): what the user added during a task was understood, and "done" came without it.
LOOKS_FOR_ADDED = True
CHECK_ADDED = (
    "\nYou said that the task is complete. Before that is reported, compare this screenshot with the request and with "
    "all that the user said about it, one item at a time. If anything is not done yet, take the next action for it. "
    "Do not repeat an action that already succeeded: what was sent or submitted can be gone from the screenshot. "
    "Give done only if the screenshot shows every item done."
)
QUOTE = re.compile(r'["“”‘「」『』]|(?<!\w)’|’(?!\w)')


def sentences(words: str) -> list[str]:
    # Note (Zihao Wang): keep a quote together with the words that say who said it.
    if QUOTE.search(words):
        return [words]
    else:
        return re.split(r"(?<=[。！？])(?=\w)|(?<=[。！？.!?])\s+(?=\w)", words)


def can_continue(action: Mapping[str, str | int | float]) -> bool:
    if action["action"] == "type" and not DESKTOP:
        text = action.get("text")
        return (
            isinstance(text, str)
            and text.isprintable()
            and "inserted" not in action
            and "typed" not in action
        )
    else:
        return action["action"] in (
            "click",
            "scroll",
            "wait",
            "note",
            "progress",
        ) and not action.get("modifiers")


PlannedClick = tuple[dict[str, str | int], str]


def button_label(action: Mapping[str, str | int]) -> str:
    """Allow a numbered caption to change across otherwise identical buttons."""
    label = one_word(str(action.get("element", "")))
    if is_generic(label) or RISKY.search(label) or SENDS.fullmatch(label):
        return ""
    else:
        return re.sub(r"\d+", "#", label).casefold()


async def remaining_clicks(
    clicked: Mapping[str, str | int],
    stream: AsyncIterator[PlannedClick],
    timeout: float,
    first: PlannedClick | None = None,
) -> list[PlannedClick]:
    """Keep only the uninterrupted run of distinct, equally labelled buttons."""
    label = button_label(clicked)
    if not label:
        return []
    else:
        points = [(int(clicked["x"]), int(clicked["y"]))]
    remaining: list[PlannedClick] = []
    # Note (Zihao Wang): the next line can still be streaming, but a slow reply must not hold a correction.
    try:
        async with asyncio.timeout(timeout):
            item = first or await anext(stream, None)
            while item is not None:
                action, line = item
                if (
                    action.keys() != {"action", "element", "x", "y"}
                    or action["action"] != "click"
                    or button_label(action) != label
                ):
                    break
                else:
                    point = (int(action["x"]), int(action["y"]))
                if any(near(point, prior) for prior in points):
                    break
                else:
                    remaining.append((action, line))
                    points.append(point)
                    item = await anext(stream, None)
    except TimeoutError:
        pass
    return remaining


@dataclass
class TaskSpeech:
    pause_seconds: float = 0.0
    waiting_for_words: bool = False
    revised: bool = False
    refused: bool = False
    recheck: bool = False
    check_progress: bool = False
    revised_choice: bool = False
    click_label: str = ""
    clicks: int = 0
    total: int | None = None
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    preview: str = ""
    observed: str = ""
    pending: list[str] = field(default_factory=list)
    shown: list[str] = field(default_factory=list)
    # Note (XXXXRT666): a typed request that resumes a pause counts for routing even before the next step.
    pending_typed_requests: set[int] = field(default_factory=set)
    shown_requests: list[tuple[str, bool]] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)
    # The user added something, and no look at the screen has shown yet that it is done.
    is_unchecked: bool = False
    is_last_check: bool = False
    # The words that the last reply took as corrections and those that it dismissed, until the user is told.
    verdict: tuple[list[str], list[str]] | None = None

    def reset_clicks(self) -> None:
        self.click_label = ""
        self.clicks = 0
        self.total = None

    def record_click(self, action: Mapping[str, str | int]) -> None:
        label = button_label(action)
        if not label:
            self.reset_clicks()
            return
        elif label != self.click_label:
            self.reset_clicks()
            self.click_label = label
        else:
            pass
        self.clicks += 1

    def wrong_count(self, action: Mapping[str, str | int]) -> bool:
        return self.total is not None and (
            (action["action"] == "done" and self.clicks != self.total)
            or (
                action["action"] == "click"
                and self.clicks >= self.total
                and button_label(action) == self.click_label
            )
        )

    def needs_update(self, may_continue: bool) -> bool:
        return self.revised or (bool(self.pending) and not may_continue)

    async def reconsider(
        self,
        action: str,
        understood: asyncio.Event,
        *,
        active: bool,
        is_last_step: bool = False,
    ) -> bool:
        # A new look is safe while people talk. Ending the task still needs the final words.
        unsettled = self.needs_update(False) or not understood.is_set()
        if (
            action == "done"
            and self.is_unchecked
            and not unsettled
            and not is_last_step
        ):
            self.is_unchecked = False
            self.recheck = self.is_last_check = True
        elif action == "done" and self.check_progress:
            self.recheck = True
        elif action == "done" and unsettled:
            # If the second look also finds the task complete, avoid polling the same screen.
            # A correction can wake it before the room goes quiet.
            if self.recheck and not self.needs_update(False):
                await self.changed.wait()
            else:
                pass
            self.recheck = True
        else:
            self.recheck = action == "ignore" and active
        return self.recheck

    async def collect(self, understood: asyncio.Event) -> None:
        # Note (Zihao Wang): a protected step retried in every short pause can use up all the steps without acting.
        while self.pending and not self.revised:
            count = len(self.pending)
            await asyncio.sleep(self.pause_seconds)
            await understood.wait()
            if count == len(self.pending):
                return
            else:
                pass

    def observe(self, successful_actions: int = 0) -> str:
        # Note (Zihao Wang): a final transcript matching a preview already used for a click needs no second look.
        self.check_progress = bool(
            DESKTOP and successful_actions and self.revised and self.pending
        )
        self.changed.clear()
        # Note (Zihao Wang): the matching final can clear observed while the model is still choosing the new button.
        self.revised_choice = bool(self.revised and self.preview)
        self.observed = self.preview
        for index, words in enumerate(self.pending):
            parts = sentences(words)
            self.shown.extend(parts)
            if index in self.pending_typed_requests:
                self.shown_requests.append((words, True))
            else:
                self.shown_requests.extend((part, False) for part in parts)
        self.pending.clear()
        self.pending_typed_requests.clear()
        self.revised = False
        task = ""
        if self.recheck:
            task += (
                "\nThe original task is still active. Check the screen and continue from the last successful action. "
                "Ignore background words only. Give done only if the screen shows that the task is complete."
            )
        else:
            pass
        if self.shown or self.preview:
            task += f"\n{SPEECH_RULE}"
        else:
            pass
        if self.shown:
            task += f"\n{SELECTION}"
            if self.clicks:
                task += (
                    "\nIf the user changes only how many items to click in the same order, "
                    'write retain ["verbatim quote"] total N on the first line. '
                    "Replace N with the requested final count in digits, including successful clicks. "
                    "Omit total for relative amounts, new targets, a different order or words addressed to others."
                )
            else:
                pass
        else:
            pass
        if self.corrections:
            task += (
                "\nThe user has also said this about the task, oldest first. It changes the request or adds to it, "
                "and it holds for all remaining steps: "
                + json.dumps(self.corrections, ensure_ascii=False)
            )
        else:
            pass
        if successful_actions and (self.shown or self.corrections or self.preview):
            task += (
                f"\nSuccessful inputs so far: {successful_actions}. Skipped actions and waits do not count. "
                "Check the screen for completed items. "
            )
            if self.corrections:
                task += (
                    "Do only what remains of the request and of all that the user added, under the latest limit. "
                    "Give done once nothing of either is left."
                )
            else:
                task += "Do only what remains under the latest limit, then give done."
        else:
            pass
        if self.total is not None:
            task += (
                f"\nSuccessful clicks in this sequence: {self.clicks} of {self.total}. "
                f"{max(0, self.total - self.clicks)} remaining. Planned clicks have not happened. "
                "Use the next available item in order. Never repeat an item to reach the total. Stop at the total."
            )
        else:
            pass
        if self.shown:
            task += "\nNew speech:\n" + "\n".join(
                json.dumps(words, ensure_ascii=False) for words in self.shown
            )
        else:
            pass
        if self.preview:
            task += "\nSpeech still in progress: " + json.dumps(
                self.preview, ensure_ascii=False
            )
        else:
            pass
        if (self.shown or self.preview) and not VOICE_STOPS:
            # After the words: with the rule before them Qwen3.8 ended the task 8 times of 8.
            task += NO_STOP_RULE
        else:
            pass
        if self.corrections or self.preview:
            # Note (Zihao Wang): the action history can contain many more clicks on the original value than on the new one.
            task += (
                "\nTake one action. Use the latest requested value for every remaining step, even when the original "
                "request or previous clicks say otherwise. Apply each skip once and never go back to a skipped item. "
                "Locate the target on this screenshot."
            )
        else:
            pass
        if self.is_last_check:
            task += CHECK_ADDED
        else:
            pass
        self.is_last_check = False
        return task

    def resume(
        self,
        reply: str,
        proposal: PlannedClick,
        plan: list[PlannedClick],
    ) -> list[PlannedClick]:
        """A dismissed observation about a past action does not change the order of a checked plan."""
        action, _ = proposal
        dismissed = action["action"] != "unreadable" and self.remember(reply)
        follows_plan = action["action"] == "done" or any(
            same_action(action, item) and button_label(action) == button_label(item)
            for item, _ in plan
        )
        if dismissed and follows_plan:
            return plan
        elif (
            self.total is not None
            and self.clicks < self.total <= self.clicks + len(plan)
            and follows_plan
        ):
            return plan[:1]
        else:
            return []

    def remember(self, reply: str) -> bool:
        """Return whether the reply explicitly dismissed the new words."""
        # Note (Zihao Wang): a reply can pick the right value and cite the wrong sentence number.
        # Match quotes to whole sentences so a short quote cannot leave out a condition.
        first = ActionText().feed(reply).lstrip().partition("\n")[0].strip()
        if first == "retain none":
            self.revised_choice = False
            self.check_progress = False
            self.verdict = [], list(self.shown)
            self.shown.clear()
            return True
        elif not first.startswith(("retain [", 'retain "')):
            return False
        else:
            pass
        try:
            payload = first.removeprefix("retain ")
            quotes, end = json.JSONDecoder().raw_decode(payload)
        except (ValueError, RecursionError):
            return False
        suffix = payload[end:].strip()
        if suffix and not re.fullmatch(r"total [1-9][0-9]{0,3}", suffix):
            return False
        else:
            pass
        # Note (Zihao Wang): a single correction sometimes comes back without the surrounding array.
        if isinstance(quotes, str):
            quotes = [quotes]
        elif not isinstance(quotes, list):
            return False
        else:
            pass
        selected: set[str] = set()
        for quote in quotes:
            if not isinstance(quote, str) or not quote.strip():
                return False
            else:
                matches = {words for words in self.shown if quote in words}
            if len(matches) != 1:
                return False
            else:
                selected.update(matches)
        if selected:
            self.total = (
                int(suffix.removeprefix("total ")) if suffix and self.clicks else None
            )
            self.recheck = False
        else:
            pass
        self.revised_choice = bool(selected) and self.total is None
        self.check_progress &= self.revised_choice
        accepted = [words for words in self.shown if words in selected]
        self.verdict = accepted, [
            words for words in self.shown if words not in selected
        ]
        self.corrections.extend(accepted)
        self.is_unchecked |= LOOKS_FOR_ADDED and bool(accepted)
        self.shown.clear()
        return False
