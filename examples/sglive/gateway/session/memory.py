"""Bounded session memory with recent events and folded requests."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# Note (Yanchuan Tang): events leave the recent window in batches so that the folded lines change once per batch and a server that caches the prompt prefix can reuse it in between.
FOLD_EVENTS = 8
FOLDED_DICTATION_CHARACTERS = 200
# A bound on the prompt of the judges: a verdict during a task is given up after 5 s.
INSTRUCTION_CHARACTERS, INSTRUCTION_CHARACTERS_KEPT = 12000, 8000
# A later line of an event that is not a request stands this far in, deeper than any prefix of the log.
CONTINUATION = "\n      "


class EventKind(Enum):
    """What the gateway logs about a session; the value is the line an event of that kind reads as."""

    INSTRUCTION = 'User: "{}"'
    DICTATION = 'User dictated: "{}"'
    ACTION = "  you: {}"
    RESULT = "  you: done {}"
    INTERRUPTION = "  (interrupted: {})"
    DIALOGUE = "  conversation: {}"
    QUESTION = "  conversation: Question: {}"
    REPLY = "  conversation: User reply: {}"


def action_words(action: dict) -> str:
    """What an action does, without its coordinates."""
    return " ".join(
        str(value)
        for name, value in action.items()
        if name not in ("x", "y", "to_x", "to_y", "path")
    )


@dataclass(kw_only=True)
class Event:
    kind: EventKind
    text: str
    request_number: int


@dataclass(kw_only=True)
class FoldedRequest:
    """One older request, reduced to what was asked and how it ended."""

    kind: EventKind
    text: str
    request_number: int
    dictations: int = 1
    actions: int = 0
    result: str | None = None
    interruption: str | None = None
    is_outcome_kept: bool = True
    clarifications: list[tuple[str, str]] = field(default_factory=list)
    pending_question: str | None = None

    def outcome(self) -> list[str]:
        actions = f"{self.actions} action{'' if self.actions == 1 else 's'}"
        if self.kind is EventKind.DICTATION:
            return []
        elif self.interruption is not None and self.actions:
            # Note (Yanchuan Tang): the marker is never given up, because without it an abandoned request would read as a live one.
            return [f"  (interrupted: {self.interruption} after {actions})"]
        elif self.interruption is not None:
            return [EventKind.INTERRUPTION.value.format(self.interruption)]
        elif self.result is not None and not self.is_outcome_kept:
            # Note (Yanchuan Tang): with no line under it a finished request would read as one nobody answered.
            return ["  you: done"]
        elif self.result is not None and self.actions:
            return [f"  you: {actions}, done {self.result}"]
        elif self.result is not None:
            return [EventKind.RESULT.value.format(self.result)]
        elif self.actions:
            return [f"  you: {actions}"]
        else:
            return []

    def lines(self) -> list[str]:
        if self.kind is EventKind.DICTATION and self.dictations > 1:
            return [f'User dictated {self.dictations} times, starting: "{self.text}"']
        lines = [self.kind.value.format(self.text)]
        for question, reply in self.clarifications:
            lines.append(EventKind.QUESTION.value.format(question))
            lines.append(EventKind.REPLY.value.format(reply))
        lines.extend(self.outcome())
        if self.pending_question is not None:
            # note (XinhhD): A fold can leave the answer in the recent window and its question just outside it.
            lines.append(EventKind.QUESTION.value.format(self.pending_question))
        else:
            pass
        return lines


class SessionMemory:
    """Keeps the newest events word for word and folds older requests, within a fixed number of characters."""

    def __init__(self, *, recent_events: int, budget_characters: int) -> None:
        if recent_events < 1 or budget_characters < 1:
            raise ValueError(
                f"recent_events and budget_characters must be positive, got {recent_events} and {budget_characters}"
            )
        self.recent_events = recent_events
        self.budget_characters = budget_characters
        self.folded: list[FoldedRequest] = []
        self.events: list[Event] = []
        self.instructions: list[str] = []
        self.request_number = 0

    def retains(self, kind: EventKind) -> bool:
        """Whether the current instruction or its pending question still fits in memory."""
        if any(
            event.kind is kind and event.request_number == self.request_number
            for event in reversed(self.events)
        ):
            return True
        elif not self.folded or self.folded[-1].request_number != self.request_number:
            return False
        elif kind is EventKind.QUESTION:
            return self.folded[-1].pending_question is not None
        else:
            return self.folded[-1].kind is kind

    def record(self, kind: EventKind, text: str) -> None:
        if kind in (EventKind.INSTRUCTION, EventKind.DICTATION):
            self.request_number += 1
            if kind is EventKind.INSTRUCTION:
                self.add_instruction(text)
            else:
                pass
        elif kind is EventKind.QUESTION and not self.retains(EventKind.INSTRUCTION):
            return
        elif kind is EventKind.REPLY and not self.retains(EventKind.QUESTION):
            return
        else:
            pass
        if kind not in (EventKind.INSTRUCTION, EventKind.DICTATION):
            # Only the first line gets the prefix, so a later line read from a page would stand in the log like a request of the user.
            text = CONTINUATION.join(text.splitlines())
        else:
            pass
        self.events.append(
            Event(kind=kind, text=text, request_number=self.request_number)
        )
        if len(self.events) > self.recent_events + FOLD_EVENTS:
            while len(self.events) > self.recent_events:
                self.fold(self.events.pop(0))
        while len("\n".join(self.lines())) > self.budget_characters:
            self.shrink()

    def replace_action(self, text: str) -> None:
        """Takes the newest action down again with more of the text it is still typing."""
        if self.events and self.events[-1].kind is EventKind.ACTION:
            self.events.pop()
            self.record(EventKind.ACTION, text)
        else:
            pass

    def shrink(self) -> None:
        """Gives up the least valuable part of the context; the branches are in the order parts are given up."""
        clarified = [request for request in self.folded if request.clarifications]
        abandoned = [
            request for request in self.folded if request.interruption is not None
        ]
        dictated = [
            request for request in self.folded if request.kind is EventKind.DICTATION
        ]
        detailed = [
            request
            for request in self.folded
            if request.result is not None and request.is_outcome_kept
        ]
        # note (XinhhD): Fold a reply before evicting its instruction, or the answer can outlive the question.
        recent_replies = {
            event.request_number
            for event in self.events
            if event.kind is EventKind.REPLY
        }
        earlier = [
            request
            for request in self.folded
            if request.request_number != self.request_number
            and request.request_number not in recent_replies
        ]
        if clarified:
            clarified[0].clarifications.pop(0)
        elif abandoned:
            self.folded.remove(abandoned[0])
        elif dictated:
            self.folded.remove(dictated[0])
        elif detailed:
            detailed[0].is_outcome_kept = False
        elif len(self.events) > self.recent_events:
            self.fold(self.events.pop(0))
        elif earlier:
            self.folded.remove(earlier[0])
        elif self.events:
            # Fold the oldest raw event before giving up the instruction it belongs to.
            self.fold(self.events.pop(0))
        elif self.folded[-1].pending_question is not None:
            self.folded[-1].pending_question = None
        else:
            self.folded.pop()

    def fold(self, event: Event) -> None:
        newest = self.folded[-1] if self.folded else None
        if newest is not None and newest.request_number != event.request_number:
            newest.pending_question = None
        else:
            pass
        if (
            event.kind is EventKind.DICTATION
            and newest is not None
            and newest.kind is EventKind.DICTATION
        ):
            newest.dictations += 1
            newest.request_number = event.request_number
        elif event.kind is EventKind.INSTRUCTION:
            # Note (Yanchuan Tang): an instruction is kept whole, because the detail a later request refers to can be at its end.
            self.folded.append(
                FoldedRequest(
                    kind=event.kind,
                    text=event.text,
                    request_number=event.request_number,
                )
            )
        elif event.kind is EventKind.DICTATION:
            self.folded.append(
                FoldedRequest(
                    kind=event.kind,
                    text=event.text[:FOLDED_DICTATION_CHARACTERS],
                    request_number=event.request_number,
                )
            )
        elif (
            newest is None
            or newest.request_number != event.request_number
            or newest.kind is EventKind.DICTATION
        ):
            # Note (Yanchuan Tang): the typed text of a dictation repeats the dictation, and an event whose request was given up has nothing to join.
            pass
        elif event.kind is EventKind.DIALOGUE:
            pass
        elif event.kind is EventKind.QUESTION:
            newest.pending_question = event.text
        elif event.kind is EventKind.REPLY:
            if newest.pending_question is not None:
                newest.clarifications.append((newest.pending_question, event.text))
                newest.pending_question = None
            else:
                pass
        elif event.kind is EventKind.ACTION:
            newest.actions += 1
        elif event.kind is EventKind.RESULT:
            newest.pending_question = None
            newest.result = event.text
        else:
            newest.pending_question = None
            newest.interruption = event.text

    def reset(self) -> None:
        self.folded.clear()
        self.events.clear()
        self.instructions.clear()
        self.request_number = 0

    def lines(self) -> list[str]:
        return [line for request in self.folded for line in request.lines()] + [
            event.kind.value.format(event.text) for event in self.events
        ]

    @property
    def is_settled(self) -> bool:
        """Whether the newest request ran its course; after a stop or a question, the next words are likely about it."""
        return bool(self.events) and self.events[-1].kind not in (
            EventKind.INTERRUPTION,
            EventKind.QUESTION,
            EventKind.REPLY,
        )

    def add_instruction(self, text: str) -> None:
        """Takes down words of the user for SGLive, for the models that judge whether new words are for it.

        The list only grows at its end, so a server that caches the prompt prefix can reuse it. It is not shrunk with
        the rest of the memory. Only far past any usual session are the oldest given up, many at once.
        """
        if self.instructions and self.instructions[-1] == text:
            return
        else:
            self.instructions.append(text)
        if sum(map(len, self.instructions)) > INSTRUCTION_CHARACTERS:
            while (
                len(self.instructions) > 1
                and sum(map(len, self.instructions)) > INSTRUCTION_CHARACTERS_KEPT
            ):
                self.instructions.pop(0)
        else:
            pass

    def recent_lines(self) -> list[str]:
        """The newest events plus earlier user instructions, for the routing call."""
        recent = self.events[-self.recent_events :]
        earlier_instructions = [
            *[
                request
                for request in self.folded
                if request.kind in (EventKind.INSTRUCTION, EventKind.DICTATION)
            ],
            *[
                event
                for event in self.events[: -self.recent_events]
                if event.kind in (EventKind.INSTRUCTION, EventKind.DICTATION)
            ],
        ]
        earlier_instructions.sort(key=lambda request: request.request_number)
        instructions = [
            (
                request.kind.value.format(request.text)
                if isinstance(request, Event)
                else request.lines()[0]
            )
            for request in earlier_instructions[-3:]
        ]
        return [
            *instructions,
            *(event.kind.value.format(event.text) for event in recent),
        ]
