# SPDX-License-Identifier: Apache-2.0
"""Decides when LLaVA-OneVision-2.5 looks and when it speaks in a voice session: frames and questions go to the model one step at a time, and its answers go to the speaker one response at a time."""

from __future__ import annotations

import asyncio
import logging
import math
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass

from sglang_omni.models.llava_onevision2_5.voice_answer import Answer
from sglang_omni.models.llava_onevision2_5.voice_config import (
    CANCEL_ANSWER_FORMAT,
    INPUT_ENDED,
    MODEL_EVENT_FORMAT,
    STEP_FORMAT,
    VoiceConfig,
)
from sglang_omni.models.llava_onevision2_5.voice_pictures import (
    PICTURE_CHECKS,
    Frame,
    find_picture_fault,
    newest_frames,
)
from sglang_omni.models.llava_onevision2_5.voice_questions import read_question
from sglang_omni.models.llava_onevision2_5.voice_responses import (
    MAX_WAITING_RESPONSES,
    Response,
    ResponseQueue,
)
from sglang_omni.models.streaming_cascade.base import StreamComponent
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    COMMIT,
    CONTROL,
    IMAGE_FRAME,
    INTERRUPT,
    REPLY_DELIVERED,
    REPLY_SYNTHESIZED,
    SPEECH_ERROR,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TRANSCRIPT_FORMAT,
    TURN_DONE,
    TURN_EMPTY,
    control_type,
)
from sglang_omni.scheduling.session import ChunkEmitter

logger = logging.getLogger(__name__)

# note (Yanchuan): the model takes this part of its context for a question, in tokens of its JSON text, and no token is shorter than a byte.
QUESTIONS_PER_CONTEXT = 64
UTF8_MAX_BYTES_PER_CHARACTER = 4
TIME_BYTES = 8


@dataclass(kw_only=True)
class Step:
    """A step the model has not reported the control of yet; what it says to a muted one is not spoken."""

    number: int
    is_muted: bool


class Voice(StreamComponent):
    """What is spoken, and when.

    The model looks at the camera all the time, also while the user speaks, so that it knows what happened meanwhile. But what it says by itself to a picture that came while the user was speaking is not spoken, however long the picture or the answer has taken. No remark begins between the end of a speech and its transcript either, because that may be a question, which goes first.

    A question goes to the model as soon as the user is silent, with the newest picture there was when the question was heard. Speech gives up every answer and every question that the model has. The questions it does not have yet are still asked. A client that cancels stops the open response and every remark about the pictures that have come here until then, not about one that is still on its way through the server. Later questions and late answers that already wait are still spoken. As long as the model may still answer a question that it has met with silence, a picture from before the cancel can bring that answer, so then only the remark that already waits is given up.

    The end of the input ends the looking. A picture that the model does not have by then goes to it only along with the last question, never by itself, because the client leaves once everything that was asked is answered.
    """

    emit: ChunkEmitter
    tasks: asyncio.TaskGroup

    def __init__(self, config: VoiceConfig) -> None:
        self.config = config
        self.max_question_bytes = config.context_length // QUESTIONS_PER_CONTEXT
        # note (Yanchuan): replaced and never changed, because the stage counts them from another thread.
        self.frames: list[Frame] = []
        self.checked_frame: Frame | None = None
        self.frame_check: asyncio.Task[None] | None = None
        self.is_user_speaking = False
        self.is_input_ended = False
        self.input_end_ms = 0.0
        # note (Yanchuan): the ends of utterances and their final transcripts, each until its partner is here. They come over two edges of the graph, so either can be first, but both are in the order of the utterances.
        self.utterance_ends: deque[float] = deque()
        self.transcripts: deque[str] = deque()
        self.step: Step | None = None
        self.step_count = 0
        self.step_ms = -math.inf
        self.responses = ResponseQueue(self.send)
        self.silent_question: Response | None = None

    def send(self, chunk: TimedChunk) -> None:
        self.emit(chunk)

    def is_due(self, frame: Frame) -> bool:
        """Whether the interval has passed since the last step, the model may write another answer, and the input goes on."""
        writing_count = sum(not answer.is_ended for answer in self.responses.answers)
        return (
            not self.is_input_ended
            and frame.milliseconds - self.step_ms >= self.config.frame_interval_ms
            and writing_count < self.config.max_answers_per_session
        )

    def look(self, checked_frame: Frame | None = None) -> None:
        """Begin the next step once the last one is over: a question as soon as the user has stopped speaking, a frame alone when it is due. A frame of the camera that has just been decoded goes before a newer one, or a decoder slower than the camera would never let one through."""
        question = None if self.is_user_speaking else self.responses.next_question
        if question is not None:
            frames = question.frames
        elif checked_frame is None or not checked_frame.is_usable:
            frames = self.frames
        else:
            frames = [checked_frame]
        frame = next(
            (frame for frame in reversed(frames) if frame.is_usable is not False), None
        )
        if self.step is not None or self.frame_check is not None:
            pass
        elif question is None and (frame is None or not self.is_due(frame)):
            pass
        elif frame is None or frame.is_usable:
            self.send_step(question, frame)
        else:
            if question is None:
                self.frames = [other for other in self.frames if other is not frame]
                self.checked_frame = frame
            else:
                pass
            self.frame_check = self.tasks.create_task(self.check_frame(frame))

    async def check_frame(self, frame: Frame) -> None:
        """Decode the picture beside the event loop, which other conversations share, and see what is due then: everything else has gone on meanwhile."""
        try:
            fault = await asyncio.get_running_loop().run_in_executor(
                PICTURE_CHECKS, find_picture_fault, frame
            )
        except asyncio.CancelledError:
            # note (Yanchuan): the conversation is over, and the threads keep the frame until one of them is free.
            frame.picture = b""
            raise
        frame.is_usable = fault is None
        if frame.is_usable:
            pass
        else:
            logger.warning(
                f"The frame at {frame.milliseconds:.0f} ms is dropped: {fault}"
            )
        checked_frame = self.checked_frame
        if self.is_input_ended:
            # note (Yanchuan): no step takes it for itself any more, but the last question may still be on its way.
            self.frames = newest_frames(self.waiting_frames)
        else:
            pass
        self.checked_frame = None
        self.frame_check = None
        self.look(checked_frame)

    def send_step(self, question: Response | None, frame: Frame | None) -> None:
        # note (Yanchuan): the graph numbers the appends of a node from 0 as they arrive, and all of the model's come from here; only an append over the chunk limit takes more than one number, and a picture the server accepts is smaller.
        self.step = Step(
            number=self.step_count, is_muted=frame is not None and frame.is_muted
        )
        self.step_count += 1
        milliseconds = question.heard_ms if frame is None else frame.milliseconds
        self.step_ms = max(self.step_ms, milliseconds)
        if frame is None:
            pass
        else:
            self.frames = [
                newer
                for newer in self.frames
                if newer.milliseconds > frame.milliseconds
            ]
        self.send(
            TimedChunk(
                "video",
                self.step_ms,
                0,
                0,
                {
                    "frames": [] if frame is None else [frame.picture],
                    "text": None if question is None else question.question,
                },
                format=STEP_FORMAT,
            )
        )
        if question is None:
            pass
        else:
            question.step = self.step.number
            question.question = ""
            question.frames = []

    def cancel(self, answer: Answer) -> None:
        """Stop the model if it is still writing this answer."""
        if answer.is_ended:
            pass
        else:
            self.send(
                TimedChunk(
                    CONTROL,
                    0,
                    0,
                    0,
                    {"answer": answer.number},
                    format=CANCEL_ANSWER_FORMAT,
                )
            )

    def give_up(self, responses: list[Response]) -> None:
        """End these responses, and stop the model where it is still asked or still writes for one of them."""
        answers = [
            response.answer
            for response in responses
            if response.answer is not None and response.outcome is None
        ]
        if self.step is None:
            pass
        elif any(response.step == self.step.number for response in responses):
            self.step.is_muted = True
        else:
            pass
        unused_frames = self.responses.give_up(responses)
        next_question = self.responses.next_question
        if next_question is None:
            self.frames = newest_frames(unused_frames + self.frames)
        else:
            next_question.frames = newest_frames(
                unused_frames + next_question.frames,
                since_ms=next_question.heard_ms - self.config.frame_interval_ms,
            )
        self.speak()
        for answer in answers:
            self.cancel(answer)

    def speak(self) -> None:
        self.responses.advance(
            is_listening=self.is_user_speaking
            or bool(self.utterance_ends or self.transcripts)
        )

    def handle(self, chunk: TimedChunk) -> None:
        """Take one input, then do what it makes possible."""
        event_type = control_type(chunk)
        open_response = self.responses.open_response
        is_about_open_response = (
            open_response is not None and chunk.turn == open_response.turn
        )
        if chunk.format == IMAGE_FRAME:
            frame = Frame(
                picture=chunk.payload,
                milliseconds=chunk.t_start_ms,
                is_muted=self.is_user_speaking,
            )
            self.frames = newest_frames([*self.frames, frame])
        elif chunk.format == TRANSCRIPT_FORMAT and chunk.payload["is_final"]:
            self.transcripts.append(chunk.payload["text"])
        elif chunk.format == MODEL_EVENT_FORMAT:
            self.follow_model(chunk)
        elif event_type == SPEECH_STARTED:
            self.is_user_speaking = True
            self.mute_pictures()
            asked = [
                response
                for response in self.responses.queue
                if response.step is not None
            ]
            self.give_up(asked + self.responses.remarks)
        elif event_type in (SPEECH_STOPPED, COMMIT):
            # note (Yanchuan): the recognizer reads the same controls in the same order and answers each of the two with one transcript.
            self.is_user_speaking = False
            self.utterance_ends.append(chunk.t_start_ms)
        elif event_type == INPUT_ENDED:
            # note (Yanchuan): the user still speaks here if the detection was turned off in mid-speech, and nothing else ends that utterance.
            self.is_user_speaking = False
            self.is_input_ended = True
            self.input_end_ms = chunk.t_start_ms
        elif (
            event_type == REPLY_SYNTHESIZED
            and SPEECH_ERROR in chunk.payload
            and is_about_open_response
        ):
            self.give_up_speech(open_response)
        elif event_type == TURN_DONE and is_about_open_response:
            self.responses.queue.popleft()
        elif event_type == REPLY_DELIVERED:
            logger.info(
                f"Turn {chunk.turn} was stopped after {chunk.payload['audio_ms']:.0f} ms of its audio"
            )
        else:
            pass
        while self.transcripts and (self.utterance_ends or self.is_input_ended):
            # note (Yanchuan): no stop and no commit comes after the end of the input, so that is the end of an utterance without one.
            heard_ms = (
                self.utterance_ends.popleft()
                if self.utterance_ends
                else self.input_end_ms
            )
            self.take_question(self.transcripts.popleft(), heard_ms)
        self.speak()
        self.look()

    @property
    def waiting_frames(self) -> list[Frame]:
        """The frames of the camera that no step and no question has taken yet."""
        checked_frames = [] if self.checked_frame is None else [self.checked_frame]
        return checked_frames + self.frames

    @property
    def unseen_frames(self) -> list[Frame]:
        """These and the frames that questions have taken: everything the model does not have yet."""
        responses = list(self.responses.queue)
        return [
            *self.waiting_frames,
            *(frame for response in responses for frame in response.frames),
        ]

    def mute_pictures(self) -> None:
        """Speak about nothing that the camera has sent until now."""
        for frame in self.unseen_frames:
            frame.is_muted = True
        if self.step is None:
            pass
        else:
            self.step.is_muted = True

    def take_question(self, transcript: str, heard_ms: float) -> None:
        """Take a question together with the pictures there are now. It is asked with the newest one that the model can take, whatever the camera sends until then. One question too many gives up those before it, as speech does."""
        question = read_question(transcript, self.max_question_bytes)
        if question is None:
            pass
        else:
            if self.responses.is_full:
                logger.warning(
                    f"{MAX_WAITING_RESPONSES} questions are given up for a new one"
                )
                self.give_up([*self.responses.queue, *self.responses.remarks])
            else:
                pass
            # note (Yanchuan): with an older picture the camera was turned off, and the model would take it for the view the user speaks about.
            frames = newest_frames(
                self.waiting_frames,
                since_ms=heard_ms - self.config.frame_interval_ms,
            )
            self.checked_frame = None
            self.frames = []
            self.responses.add_question(question, frames, heard_ms)

    def give_up_speech(self, response: Response) -> None:
        """The speech service failed, and the speaker ends the turn once it has the end of the text. Ending the text here makes sure that none of it follows the end of the turn."""
        if response.phase == "written":
            pass
        else:
            self.cancel(response.answer)
            response.answer = None
            self.responses.end_text(response)

    def follow_model(self, chunk: TimedChunk) -> None:
        """Take one event of the model: the control that ends the step in flight, or more of an answer that is still wanted."""
        event = chunk.payload
        if event["event"] == "control":
            step, self.step = self.step, None
            if step is None or event["step"] != step.number:
                raise ValueError(
                    f"the model reports the control of step {event['step']} while {'no step' if step is None else f'step {step.number}'} is in flight"
                )
            else:
                asked = [
                    response
                    for response in self.responses.queue
                    if response.step == step.number
                ]
            if event["control"] == "response" and asked:
                asked[0].answer = Answer(number=event["answer"])
            elif event["control"] == "response":
                self.take_remark(step, Answer(number=event["answer"]))
            elif asked:
                asked[0].outcome = TURN_EMPTY
                self.silent_question = asked[0]
            else:
                pass
        else:
            for answer in self.responses.answers:
                if answer.number == chunk.turn:
                    answer.is_ended = event["event"] == "end"
                    answer.is_truncated = event["end_reason"] not in (None, "finished")
                    answer.write(event["text"])
                else:
                    pass

    def take_remark(self, step: Step, answer: Answer) -> None:
        """Keep what the model says to a frame, or give it up. After a question that it met with silence, the first answer to a later frame answers that one."""
        is_late = self.silent_question is not None
        if step.is_muted or not (is_late or self.config.is_proactive):
            given_up_answer = answer
        else:
            self.silent_question = None
            given_up_answer = self.responses.keep(answer, step.number, is_late=is_late)
        if given_up_answer is None:
            pass
        else:
            self.cancel(given_up_answer)

    async def control(self, event: TimedChunk) -> None:
        open_response = self.responses.open_response
        if control_type(event) == INTERRUPT and (
            event.turn is None
            or (open_response is not None and event.turn == open_response.turn)
        ):
            if self.silent_question is None:
                self.mute_pictures()
            else:
                pass
            unasked_remarks = [
                remark for remark in self.responses.remarks if not remark.is_late
            ]
            self.give_up(
                ([] if open_response is None else [open_response]) + unasked_remarks
            )
        else:
            pass

    async def process(
        self, inputs: AsyncIterator[TimedChunk], emit: ChunkEmitter
    ) -> None:
        self.emit = emit
        try:
            async with asyncio.TaskGroup() as self.tasks:
                async for chunk in inputs:
                    self.handle(chunk)
        except ExceptionGroup as failures:
            # note (Yanchuan): the session ends with this error, and the message of the group says nothing.
            raise failures.exceptions[0] from None

    async def close(self) -> None:
        self.frames = []
        self.checked_frame = None
        self.utterance_ends.clear()
        self.transcripts.clear()
        self.responses.queue.clear()
        self.responses.remarks.clear()
        self.step = None

    def state_bytes(self) -> int:
        # note (Yanchuan): the stage asks from another thread than the one that handles the input, so everything that changes there is copied first.
        texts = [
            *list(self.transcripts),
            *(response.question for response in list(self.responses.queue)),
            *(answer.opening + answer.text for answer in self.responses.answers),
        ]
        return (
            sum(len(frame.picture) for frame in self.unseen_frames)
            + UTF8_MAX_BYTES_PER_CHARACTER * sum(map(len, texts))
            + TIME_BYTES * len(self.utterance_ends)
        )
