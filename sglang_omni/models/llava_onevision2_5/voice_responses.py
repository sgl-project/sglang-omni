# SPDX-License-Identifier: Apache-2.0
"""The responses that the client of a LLaVA-OneVision-2.5 voice session gets: one for every question, whatever becomes of it, and one for everything the model says without being asked."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Literal

from sglang_omni.models.llava_onevision2_5.voice_answer import Answer
from sglang_omni.models.llava_onevision2_5.voice_pictures import Frame
from sglang_omni.models.streaming_cascade.base import control_chunk, text_chunk
from sglang_omni.proto.streams import (
    INTERRUPT,
    REPLY_TRUNCATED,
    SESSION_CONTROL_INTERNAL,
    TURN_DONE,
    TURN_EMPTY,
    TURN_INTERRUPTED,
    TURN_QUEUED,
    TURN_STARTED,
    TURN_WITHDRAWN,
)
from sglang_omni.scheduling.session import ChunkEmitter

# note (Yanchuan): speech gives up the questions the model has, so only a client that ends its utterances itself comes near this many.
MAX_WAITING_RESPONSES = 8


@dataclass(kw_only=True, eq=False)
class Response:
    """What becomes of one question, or of one remark, which is what the model says by itself.

    question and frames are what the model is still to be asked with, heard_ms is when its utterance ended, and step is the number of its step that asked, or None until then. outcome is the control that ends the response without its speech, from the moment it is known. The client knows a response once it is open, and the speaker has all of its text once it is written. is_late marks a remark that answers an earlier question.
    """

    turn: int
    question: str = ""
    frames: list[Frame] = field(default_factory=list)
    heard_ms: float = 0.0
    step: int | None = None
    answer: Answer | None = None
    outcome: str | None = None
    is_late: bool = False
    phase: Literal["waiting", "open", "written"] = "waiting"

    @property
    def is_wordless(self) -> bool:
        """Whether the model has ended the answer without a word in it."""
        return (
            self.answer is not None
            and self.answer.is_ended
            and not self.answer.has_spoken_text
        )


class ResponseQueue:
    """The responses the client is still owed, in their order, and beside them the remarks that may become one.

    The client takes one response at a time, so only the first is ever open. What becomes of a later one meanwhile is noted in it and sent when all before it have ended.

    A remark becomes a response only when it has words, nothing else is owed and the user is done. Its turn is queued from the start, because the end of the input waits for every queued turn, and withdrawn if the remark comes to nothing.
    """

    def __init__(self, emit: ChunkEmitter) -> None:
        self.emit = emit
        self.turn_count = 0
        self.queue: deque[Response] = deque()
        self.remarks: list[Response] = []

    @property
    def open_response(self) -> Response | None:
        if self.queue and self.queue[0].phase != "waiting":
            return self.queue[0]
        else:
            return None

    @property
    def next_question(self) -> Response | None:
        """The first question that no step of the model has asked yet."""
        return next(
            (
                response
                for response in self.queue
                if response.step is None and response.outcome is None
            ),
            None,
        )

    @property
    def answers(self) -> list[Answer]:
        """The answers that are or may still be spoken."""
        return [
            response.answer
            for response in [*self.queue, *self.remarks]
            if response.answer is not None and response.outcome is None
        ]

    def queue_turn(self) -> int:
        self.turn_count += 1
        self.emit(control_chunk(TURN_QUEUED, turn=self.turn_count))
        return self.turn_count

    @property
    def is_full(self) -> bool:
        """Whether there are too many responses for another question, also counting those whose outcome is known. The client can only be told all of that one after the other."""
        return len(self.queue) >= MAX_WAITING_RESPONSES

    def add_question(self, question: str, frames: list[Frame], heard_ms: float) -> None:
        self.queue.append(
            Response(
                turn=self.queue_turn(),
                question=question,
                frames=frames,
                heard_ms=heard_ms,
            )
        )

    def keep(self, answer: Answer, step_number: int, *, is_late: bool) -> Answer | None:
        """Let a remark wait until it can be spoken, and return the answer that has to give way: only the newest ordinary one waits."""
        rivals = [rival for rival in self.remarks if rival.is_late == is_late]
        self.remarks.append(
            Response(
                turn=self.queue_turn(), step=step_number, answer=answer, is_late=is_late
            )
        )
        if len(rivals) == (MAX_WAITING_RESPONSES if is_late else 1):
            self.withdraw(rivals[0])
            return rivals[0].answer
        else:
            return None

    def withdraw(self, remark: Response) -> None:
        self.remarks.remove(remark)
        self.emit(control_chunk(TURN_WITHDRAWN, turn=remark.turn))

    def advance(self, *, is_listening: bool) -> None:
        """Open, speak and end the responses as far as they have come. While is_listening, the user is not done, and nothing begins that was not asked for."""
        for response in self.queue:
            if response.is_wordless and not response.answer.is_truncated:
                response.outcome = response.outcome or TURN_EMPTY
            else:
                pass
        for remark in list(self.remarks):
            if remark.is_wordless:
                self.withdraw(remark)
            else:
                pass
        while self.queue or self.take_next_remark(is_listening=is_listening):
            response = self.queue[0]
            if response.phase == "waiting":
                response.phase = "open"
                self.emit(control_chunk(TURN_STARTED, turn=response.turn))
            else:
                pass
            if (
                response.outcome is None
                and response.phase == "open"
                and response.answer is not None
            ):
                self.send_text(response, response.answer)
            else:
                pass
            if response.outcome is None:
                return
            else:
                self.queue.popleft()
                self.emit(control_chunk(response.outcome, turn=response.turn))

    def take_next_remark(self, *, is_listening: bool) -> bool:
        """Make a response of the next remark that has words, a late answer before an ordinary one, and say whether there is one."""
        speakable = [remark for remark in self.remarks if remark.answer.has_spoken_text]
        if is_listening or not speakable:
            return False
        else:
            remark = min(
                speakable, key=lambda waiting: (not waiting.is_late, waiting.turn)
            )
            self.remarks.remove(remark)
            self.queue.append(remark)
            return True

    def send_text(self, response: Response, answer: Answer) -> None:
        """Send the speaker what the answer wrote since the last time, and the end of its text."""
        if answer.text:
            self.emit(text_chunk(answer.text, response.turn))
            answer.text = ""
        else:
            pass
        if answer.is_ended:
            # note (Yanchuan): the speaker repeats the mark also without any text, so the client learns that the answer was cut off.
            self.end_text(response, is_truncated=answer.is_truncated)
        else:
            pass

    def end_text(self, response: Response, *, is_truncated: bool = False) -> None:
        """The speaker then ends the turn once all of its audio is out."""
        fields = {REPLY_TRUNCATED: True} if is_truncated else {}
        text_end = control_chunk(TURN_DONE, turn=response.turn, **fields)
        response.phase = "written"
        self.emit(replace(text_end, format=SESSION_CONTROL_INTERNAL))

    def give_up(self, responses: list[Response]) -> list[Frame]:
        """End these responses without the rest of their speech, unless what becomes of one is known already. Returns the pictures that were waiting for the model with one of their questions."""
        unused_frames: list[Frame] = []
        for response in responses:
            if response in self.remarks:
                self.withdraw(response)
            elif response.outcome is None:
                has_reached_speaker = response.phase == "written" or (
                    response.phase == "open"
                    and response.answer is not None
                    and response.answer.has_spoken_text
                )
                if has_reached_speaker:
                    self.emit(control_chunk(INTERRUPT, turn=response.turn))
                else:
                    pass
                response.outcome = TURN_INTERRUPTED
                unused_frames += response.frames
            else:
                pass
        return unused_frames
