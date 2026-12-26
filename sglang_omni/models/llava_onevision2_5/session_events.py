# SPDX-License-Identifier: Apache-2.0
"""What a LLaVA-OneVision-2.5 session sends to its client: the control of every step, and each answer while it is written."""

from __future__ import annotations

import codecs
from dataclasses import dataclass, field
from typing import Literal, Protocol

from transformers import PreTrainedTokenizerBase
from transformers.convert_slow_tokenizer import bytes_to_unicode
from typing_extensions import TypedDict

from sglang_omni.models.llava_onevision2_5.session_history import Control
from sglang_omni.proto.session import TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import AnswerEndReason

SESSION_EVENT_FORMAT = "llava_onevision.event"
# note (Yanchuan): a client that pauses must not run into the session's limit of unread chunks, which one chunk per token soon would.
TEXT_INTERVAL_SECONDS = 0.05
BYTES_BY_CHARACTER = {character: byte for byte, character in bytes_to_unicode().items()}


class Clock(Protocol):
    def __call__(self) -> float: ...


class StepResult(TypedDict):
    """The control a step sampled, and the number of the answer it starts."""

    control: Control
    answer: int | None


class ControlEvent(StepResult):
    event: Literal["control"]
    step: int


class AnswerEvent(TypedDict):
    """step is the append that caused the answer; only a text event has text, and only an end event has a reason."""

    event: Literal["start", "text", "end"]
    step: int
    text: str
    end_reason: AnswerEndReason | None


def event_chunk(
    event: ControlEvent | AnswerEvent, milliseconds: int, *, turn: int | None
) -> TimedChunk:
    """One event as a chunk; milliseconds is the time of its step, and turn the number of its answer."""
    return TimedChunk(
        "text",
        float(milliseconds),
        0.0,
        event["step"],
        event,
        format=SESSION_EVENT_FORMAT,
        turn=turn,
    )


def ends_inside_character(
    token_ids: list[int], tokenizer: PreTrainedTokenizerBase
) -> bool:
    """Whether the last character of the tokens still lacks bytes. The text cannot tell, because it then ends like one that spells a replacement character."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    for token in tokenizer.convert_ids_to_tokens(token_ids, skip_special_tokens=True):
        if all(character in BYTES_BY_CHARACTER for character in token):
            decoder.decode(bytes(BYTES_BY_CHARACTER[character] for character in token))
        else:
            # note (Yanchuan): a token that was added to the vocabulary stands for itself.
            decoder.decode(token.encode())
    unfinished_bytes, _ = decoder.getstate()
    return bool(unfinished_bytes)


@dataclass(kw_only=True)
class AnswerStream:
    """Turns the tokens of one answer into its events; step and milliseconds are those of the append that caused it."""

    number: int
    step: int
    milliseconds: int
    tokenizer: PreTrainedTokenizerBase
    clock: Clock
    is_started: bool = False
    pending_token_ids: list[int] = field(default_factory=list)
    sent_text: str = ""
    last_sent_seconds: float | None = None

    def event_chunks(
        self, text: str, end_reason: AnswerEndReason | None
    ) -> list[TimedChunk]:
        """The start unless it was sent before, the text unless it is empty, and the end once there is a reason."""
        events: list[AnswerEvent] = []
        if self.is_started:
            pass
        else:
            self.is_started = True
            events.append(
                AnswerEvent(event="start", step=self.step, text="", end_reason=None)
            )
        if text:
            self.sent_text += text
            events.append(
                AnswerEvent(event="text", step=self.step, text=text, end_reason=None)
            )
        else:
            pass
        if end_reason is None:
            pass
        else:
            events.append(
                AnswerEvent(event="end", step=self.step, text="", end_reason=end_reason)
            )
        return [
            event_chunk(event, self.milliseconds, turn=self.number) for event in events
        ]

    def pending_text(self) -> tuple[str, bool]:
        """The text of the pending tokens without a last character that lacks bytes, and whether there is one."""
        text = self.tokenizer.decode(self.pending_token_ids, skip_special_tokens=True)
        if text.endswith("\ufffd") and ends_inside_character(
            self.pending_token_ids, self.tokenizer
        ):
            return text[:-1], True
        else:
            return text, False

    def add_token(self, token_id: int) -> list[TimedChunk]:
        """Send the pending text at once the first time, and later when the interval has passed."""
        self.pending_token_ids.append(token_id)
        now_seconds = self.clock()
        if (
            self.last_sent_seconds is not None
            and now_seconds - self.last_sent_seconds < TEXT_INTERVAL_SECONDS
        ):
            return []
        else:
            text, is_incomplete = self.pending_text()
        if is_incomplete:
            return self.event_chunks("", None)
        elif text:
            self.pending_token_ids.clear()
            self.last_sent_seconds = now_seconds
        else:
            pass
        return self.event_chunks(text, None)

    def finish(self, end_reason: AnswerEndReason) -> list[TimedChunk]:
        """Send the text that is left and the end; a character that the end cut in half is dropped."""
        text, _ = self.pending_text()
        return self.event_chunks(text, end_reason)
