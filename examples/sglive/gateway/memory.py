"""Bounded session memory: what the executor is told about the session so far, and the newest of it for the router."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# Note (Yanchuan Tang): events leave the recent window in batches so that the folded lines change once per batch and a server that caches the prompt prefix can reuse it in between.
FOLD_EVENTS = 8
FOLDED_DICTATION_CHARACTERS = 200


class EventKind(Enum):
    """What the gateway logs about a session; the value is the line an event of that kind reads as."""

    INSTRUCTION = 'User: "{}"'
    DICTATION = 'User dictated: "{}"'
    ACTION = "  you: {}"
    RESULT = "  you: done {}"
    INTERRUPTION = "  (interrupted: {})"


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
        else:
            return [self.kind.value.format(self.text), *self.outcome()]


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
        self.request_number = 0

    def record(self, kind: EventKind, text: str) -> None:
        if kind in (EventKind.INSTRUCTION, EventKind.DICTATION):
            self.request_number += 1
        self.events.append(
            Event(kind=kind, text=text, request_number=self.request_number)
        )
        if len(self.events) > self.recent_events + FOLD_EVENTS:
            while len(self.events) > self.recent_events:
                self.fold(self.events.pop(0))
        while len("\n".join(self.lines())) > self.budget_characters:
            self.shrink()

    def shrink(self) -> None:
        """Gives up the least valuable part of the context; the branches are in the order parts are given up."""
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
        earlier = [
            request
            for request in self.folded
            if request.request_number != self.request_number
        ]
        if abandoned:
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
            # Note (Yanchuan Tang): only the request in progress is left, and its instruction matters more than its own oldest action lines.
            self.fold(self.events.pop(0))
        else:
            self.folded.pop()

    def fold(self, event: Event) -> None:
        newest = self.folded[-1] if self.folded else None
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
        elif event.kind is EventKind.ACTION:
            newest.actions += 1
        elif event.kind is EventKind.RESULT:
            newest.result = event.text
        else:
            newest.interruption = event.text

    def reset(self) -> None:
        self.folded.clear()
        self.events.clear()
        self.request_number = 0

    def lines(self) -> list[str]:
        return [line for request in self.folded for line in request.lines()] + [
            event.kind.value.format(event.text) for event in self.events
        ]

    def recent_lines(self, *, active_instruction: str | None = None) -> list[str]:
        """Return the bounded router context, optionally keeping the active instruction in an action-only tail."""
        recent = self.events[-self.recent_events :]
        lines = [event.kind.value.format(event.text) for event in recent]
        if (
            not active_instruction
            or self.recent_events < 2
            or not recent
            or not all(
                event.kind is EventKind.ACTION
                and event.request_number == self.request_number
                for event in recent
            )
        ):
            return lines

        # Note (EddieTzy): only restore an instruction still in memory. A reset or a tight budget may have removed it.
        for item in [*self.folded[-1:], *self.events[: -self.recent_events]]:
            if (
                item.request_number == self.request_number
                and item.kind is EventKind.INSTRUCTION
                and item.text == active_instruction
            ):
                return [
                    item.kind.value.format(item.text),
                    *lines[1 - self.recent_events :],
                ]
        return lines
