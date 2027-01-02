"""Speech seen by one screen task, including words that arrive during a model reply."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from functools import reduce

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
QUOTE = re.compile(r'["“”‘「」『』]|(?<!\w)’|’(?!\w)')


# Where the user paused inside the request and the task began with its first half.
REST_RULE = (
    "\nThe user said {words} right after the request, with only a pause in between, so it is most likely the rest of "
    "the request. What it asks for belongs to the task: retain it. Leave it out only if it is plainly said to someone "
    "else."
)
# The most words of that which two transcripts can share, and one of Chinese is a character.
OVERLAP_WORDS = 5
WORD = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]|[^\W_\u3040-\u30ff\u4e00-\u9fff]+")
ENDED = re.compile(r"[.!?。！？]\W*$")


def put_after(before: str, after: str) -> str:
    """Two transcripts of parts on both sides of a pause. A word that both have was said twice."""
    if before and after and max(before[-1], after[0]) < "\u2e80":
        return f"{before} {after}"
    else:
        return before + after


def join_parts(before: str, after: str) -> str:
    """Two transcripts of parts that overlap, with the words of both only once, as the second one has them."""
    old, new = list(WORD.finditer(before)), list(WORD.finditer(after))
    for count in range(min(OVERLAP_WORDS, len(old), len(new)), 0, -1):
        if [word[0].lower() for word in old[-count:]] == [
            word[0].lower() for word in new[:count]
        ]:
            before = before[: old[-count].start()].rstrip()
            break
        else:
            pass
    return put_after(before, after)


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


# Characters. People who talk on beside a task would fill the request.
MOST_PASSED_OVER = 300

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
    # The user's requests before this task: what new words may follow on from.
    earlier: list[str] = field(default_factory=list)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    preview: str = ""
    observed: str = ""
    pending: list[str] = field(default_factory=list)
    shown: list[str] = field(default_factory=list)
    # Note (XXXXRT666): a typed request that resumes a pause counts for routing even before the next step.
    pending_typed_requests: set[int] = field(default_factory=set)
    shown_requests: list[tuple[str, bool]] = field(default_factory=list)
    # Note (Jiaxin Deng): a request with a pause in it came as two halves, and neither alone was for SGLive. So the words
    # just passed over are read again with the ones that go on from them, as one.
    passed_over: list[str] = field(default_factory=list)
    goes_on: bool = False
    # What followed the request of the task after a pause.
    rest: str = ""
    # What was said between the pauses of a line, by that line, and whether it was passed over before.
    parts: dict[str, list[tuple[str, bool]]] = field(default_factory=dict)
    corrections: list[str] = field(default_factory=list)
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
        self, action: str, understood: asyncio.Event, *, active: bool
    ) -> bool:
        # A new look is safe while people talk. Ending the task still needs the final words.
        unsettled = self.needs_update(False) or not understood.is_set()
        if action == "done" and self.check_progress:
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
            heard = list(self.pending)
            await asyncio.sleep(self.pause_seconds)
            await understood.wait()
            if heard == self.pending:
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
        # A typed request is whole, and words spoken after it are not the rest of it.
        is_spoken = bool(self.shown) and self.shown_requests[-1:] == [
            (self.shown[-1], False)
        ]
        if self.pending and self.goes_on and (self.passed_over or is_spoken):
            new = self.parts_of(self.pending[0])
            if self.passed_over:
                before = [(words, True) for words in self.passed_over]
            else:
                before = self.parts_of(self.shown.pop())
                self.shown_requests.pop()
            self.pending[0] = self.join([*before, *new])
        else:
            pass
        self.passed_over, self.goes_on = (
            [] if self.pending else self.passed_over
        ), False
        for index, words in enumerate(self.pending):
            parts = [words] if words in self.parts else sentences(words)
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
            if self.earlier:
                task += (
                    "\nThe user's earlier requests to you, oldest first: "
                    + json.dumps(self.earlier, ensure_ascii=False)
                    + ". They only help to tell whether speech is for you, as words that follow on from one of them "
                    "can be. Do not do them again."
                )
            else:
                pass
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
                "\nUser corrections for all remaining steps, oldest first: "
                + json.dumps(self.corrections, ensure_ascii=False)
            )
        else:
            pass
        if successful_actions and (self.shown or self.corrections or self.preview):
            task += (
                f"\nSuccessful inputs so far: {successful_actions}. Skipped actions and waits do not count. "
                "Check the screen for completed items. Do only what remains under the latest limit, then give done."
            )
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
        if self.rest and self.shown:
            task += REST_RULE.format(words=json.dumps(self.rest, ensure_ascii=False))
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

    def hear(self, words: str, goes_on: bool) -> None:
        last = len(self.pending) - 1
        if goes_on and self.pending and last not in self.pending_typed_requests:
            self.pending[last] = self.join(
                [*self.parts_of(self.pending[last]), (words, False)]
            )
        else:
            self.goes_on = goes_on if not self.pending else self.goes_on
            self.pending.append(words)

    def pass_over(self) -> None:
        # Note (Jiaxin Deng): all of them, not only the last. With the last alone Qwen4-35B got fewer changes right, and
        # took more talk for one, as the words before show whom it is for.
        self.passed_over, room = [], MOST_PASSED_OVER
        spoken = [part for line in self.shown for part, _ in self.parts_of(line)]
        for words in reversed(spoken):
            if room > 0:
                self.passed_over.insert(0, words[-room:])
                room -= len(words)
            else:
                break

    def parts_of(self, line: str) -> list[tuple[str, bool]]:
        return self.parts.get(line, [(line, False)])

    def join(self, parts: list[tuple[str, bool]]) -> str:
        line = reduce(put_after, (words for words, _ in parts))
        self.parts[line] = parts
        return line

    def quoted(self, line: str, quote: str) -> set[int]:
        """The parts of the line that the quote is from, the last ones if its words were said twice."""
        parts, begin = self.parts_of(line), line.rindex(quote)
        found, text = set(), ""
        for at, (words, _) in enumerate(parts):
            text = put_after(text, words)
            if len(text) - len(words) < begin + len(quote) and begin < len(text):
                found.add(at)
            else:
                pass
        # A pause inside a sentence does not end it, so a short quote does not leave out its other half.
        for at in [*range(1, len(parts)), *range(len(parts) - 1, 0, -1)]:
            (before, was_old), (_, is_old) = parts[at - 1], parts[at]
            if was_old == is_old and not ENDED.search(before) and found & {at - 1, at}:
                found |= {at - 1, at}
            else:
                pass
        return found

    def remember(self, reply: str) -> bool:
        """Return whether the reply explicitly dismissed the new words."""
        # Note (Zihao Wang): a reply can pick the right value and cite the wrong sentence number.
        # Match quotes to whole sentences so a short quote cannot leave out a condition.
        first = ActionText().feed(reply).lstrip().partition("\n")[0].strip()
        if first == "retain none":
            self.revised_choice = False
            self.check_progress = False
            self.verdict = [], list(self.shown)
            self.pass_over()
            self.rest = ""
            self.shown.clear()
            self.parts.clear()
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
        selected: dict[str, set[int]] = {}
        for quote in quotes:
            if not isinstance(quote, str) or not quote.strip():
                return False
            else:
                matches = {words for words in self.shown if quote in words}
            if len(matches) != 1:
                return False
            else:
                line = matches.pop()
                selected.setdefault(line, set()).update(self.quoted(line, quote))
        if selected:
            self.total = (
                int(suffix.removeprefix("total ")) if suffix and self.clicks else None
            )
            self.recheck = False
        else:
            pass
        self.revised_choice = bool(selected) and self.total is None
        self.check_progress &= self.revised_choice
        # Note (Jiaxin Deng): talk before or after a correction in the same line is not kept with it.
        taken, dismissed = {}, []
        for words in self.shown:
            quoted = selected.get(words, set())
            parts = list(enumerate(self.parts_of(words)))
            if quoted:
                taken[words] = reduce(
                    put_after, [part for at, (part, _) in parts if at in quoted]
                )
                dismissed += [
                    part
                    for at, (part, is_old) in parts
                    if at not in quoted and not is_old
                ]
            else:
                dismissed.append(words)
        accepted = list(taken.values())
        self.shown_requests = [
            (words if typed else taken.get(words, words), typed)
            for words, typed in self.shown_requests
        ]
        self.verdict = accepted, dismissed
        self.corrections.extend(accepted)
        if accepted:
            self.passed_over = []
        else:
            self.pass_over()
        self.rest = ""
        self.shown.clear()
        self.parts.clear()
        return False
