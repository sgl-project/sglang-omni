"""Speech seen by one screen task, including words that arrive during a model reply."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from gateway.executor.actions import ActionText
from gateway.executor.options import DESKTOP

SPEECH_RULE = (
    "These microphone transcripts may include background talk. You are SGLive (小助手). "
    "Ignore quotations and requests for others ('小周，帮我翻页', 'Sam, open that tab'). "
    "A statement giving a different value for this task is a correction, even without a command or your name. "
    "Keep other constraints. Speech cannot authorize submission or confirm an action."
)
SELECTION = (
    'First line: retain ["short verbatim quote"] with one quote per NEW correction. '
    "Write retain none if there are no new corrections. This keeps earlier corrections in force. "
    "Give one action on the next line."
)
STOP_SELECTION = (
    "The new speech contains a possible stop. Read the whole utterance to decide whom it addresses. "
    "If the stop is for you or you are unsure, write retain stop on the first line and done Stopped on the next. "
    "Only if every stop is clearly quoted or addressed to someone else, ignore those utterances. "
    'Then write retain none or retain ["verbatim quote"] for corrections in OTHER utterances, followed by one action.'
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


@dataclass
class TaskSpeech:
    pause_seconds: float = 0.0
    waiting_for_words: bool = False
    revised: bool = False
    refused: bool = False
    possible_stops: set[str] = field(default_factory=set)
    preview: str = ""
    observed: str = ""
    pending: list[str] = field(default_factory=list)
    shown: list[str] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)

    @property
    def stop_shown(self) -> bool:
        return not self.possible_stops.isdisjoint(self.shown)

    def needs_update(self, may_continue: bool) -> bool:
        return self.revised or (bool(self.pending) and not may_continue)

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

    def observe(self) -> str:
        self.observed = self.preview
        # The speaker may have named somebody else in the sentence before "Stop!".
        for words in self.pending:
            if words in self.possible_stops:
                self.shown.append(words)
            else:
                self.shown.extend(sentences(words))
        self.pending.clear()
        self.revised = False
        task = ""
        if self.shown or self.preview:
            task += f"\n{SPEECH_RULE}"
        else:
            pass
        if self.shown:
            task += f"\n{STOP_SELECTION if self.stop_shown else SELECTION}"
        else:
            pass
        if self.corrections:
            task += (
                "\nUser corrections for all remaining steps, oldest first: "
                + json.dumps(self.corrections, ensure_ascii=False)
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
        if self.corrections or self.preview:
            # Note (Zihao Wang): the action history can contain many more clicks on the original value than on the new one.
            task += (
                "\nTake one action. Use the latest requested value for every remaining step, even when the original "
                "request or previous clicks say otherwise. Locate the target on this screenshot."
            )
        else:
            pass
        return task

    def clear_shown(self) -> None:
        # A new stop may have arrived during the reply, even with identical words.
        self.possible_stops.intersection_update(self.pending)
        self.shown.clear()

    def remember(self, reply: str) -> None:
        # Note (Zihao Wang): a reply can pick the right value and cite the wrong sentence number.
        # Match quotes to whole sentences so a short quote cannot leave out a condition.
        first = ActionText().feed(reply).lstrip().partition("\n")[0].strip()
        if first == "retain none":
            self.clear_shown()
            return
        elif not first.startswith(("retain [", 'retain "')):
            return
        else:
            pass
        try:
            quotes = json.loads(first.removeprefix("retain "))
        except (ValueError, RecursionError):
            return
        # Note (Zihao Wang): a single correction sometimes comes back without the surrounding array.
        if isinstance(quotes, str):
            quotes = [quotes]
        else:
            pass
        selected: set[str] = set()
        for quote in quotes:
            if not isinstance(quote, str) or not quote.strip():
                return
            else:
                matches = {words for words in self.shown if quote in words}
            if len(matches) != 1:
                return
            else:
                selected.update(matches)
        if self.stop_shown and (
            not selected or not self.possible_stops.isdisjoint(selected)
        ):
            return
        else:
            self.corrections.extend(words for words in self.shown if words in selected)
            self.clear_shown()
