# SPDX-License-Identifier: Apache-2.0
"""LLaVA-OneVision-2.5 in an AR session: every append is one step that samples a control token, and a response control starts an answer that is written while the session goes on."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial

from transformers import PreTrainedTokenizerBase

from sglang_omni.models.llava_onevision2_5.config import AnswerHistory
from sglang_omni.models.llava_onevision2_5.hf_config import (
    RESPONSE_TOKEN_ID,
    SILENCE_TOKEN_ID,
)
from sglang_omni.models.llava_onevision2_5.payloads import LiveStep, is_end_of_input
from sglang_omni.models.llava_onevision2_5.prompt import IMAGE_PAD, check_plain_text
from sglang_omni.models.llava_onevision2_5.request_builders import (
    LlavaOnevision25RequestData,
    build_generation_request,
    set_rope_positions,
    visual_embedding_spans,
)
from sglang_omni.models.llava_onevision2_5.session_events import (
    AnswerStream,
    Clock,
    ControlEvent,
    StepResult,
    event_chunk,
)
from sglang_omni.models.llava_onevision2_5.session_history import (
    ARCHIVED_MEMORIES_PER_KIND,
    Control,
    PlannedTurn,
    SessionHistory,
    SessionTurn,
)
from sglang_omni.models.llava_onevision2_5.visual_inputs import INVALID_REQUEST_PREFIX
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import (
    AnswerEndReason,
    ARSessionAdapter,
    ARSessionPreparation,
    SessionAnswer,
    SessionUnit,
)
from sglang_omni.scheduling.sglang_backend.request_data import EmbeddingSpan
from sglang_omni.scheduling.types import RequestOutput

SYSTEM_PROMPT = "You are a real-time streaming video assistant."
CANCEL_ANSWER_FORMAT = "llava_onevision.cancel_answer"
# note (Yanchuan): ordinary text has about four characters per token, and only runs of spaces come near this many.
MAX_CHARACTERS_PER_TOKEN = 16
CONTROLS: dict[int, Control] = {
    SILENCE_TOKEN_ID: "silence",
    RESPONSE_TOKEN_ID: "response",
}

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class SessionStep:
    """The latest step of a session; result is None until the step has sampled its control."""

    sequence: int
    milliseconds: int
    planned: PlannedTurn
    result: StepResult | None = None


@dataclass(kw_only=True)
class LiveSession:
    history: SessionHistory
    step: SessionStep | None = None
    answer_count: int = 0
    answers: dict[str, AnswerStream] = field(default_factory=dict)


class LlavaOnevision25SessionAdapter(ARSessionAdapter):
    """Writes the text of every step and keeps the history and the running answers of each session."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        vocab_size: int,
        *,
        context_length: int,
        answer_max_tokens: int,
        max_answers_per_session: int,
        max_open_sessions: int,
        answer_history: AnswerHistory,
        clock: Clock = time.monotonic,
    ) -> None:
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.answer_max_tokens = answer_max_tokens
        self.max_answers_per_session = max_answers_per_session
        self.max_open_sessions = max_open_sessions
        self.answer_history = answer_history
        self.clock = clock
        self.encode_text = partial(tokenizer.encode, add_special_tokens=False)
        # note (Yanchuan): a full archive of the largest questions then takes half the context, which leaves the other half to the archived answers and the new step.
        self.max_question_tokens = context_length // (2 * ARCHIVED_MEMORIES_PER_KIND)
        self.max_instruction_tokens = context_length // 8
        self.sessions: dict[SessionIdentity, LiveSession] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        instructions = request.params.get("instructions")
        if instructions is None:
            system_prompt = SYSTEM_PROMPT
        elif not isinstance(instructions, str):
            raise ValueError(f"{INVALID_REQUEST_PREFIX} instructions must be a string")
        elif not instructions.strip():
            system_prompt = SYSTEM_PROMPT
        else:
            self.check_text("instructions", instructions, self.max_instruction_tokens)
            system_prompt = instructions
        self.sessions[session_identity] = LiveSession(
            history=SessionHistory(
                system_prompt=system_prompt,
                context_length=self.context_length,
                answer_max_tokens=self.answer_max_tokens,
                encode_text=self.encode_text,
            )
        )

    def close(self, session_identity: SessionIdentity) -> None:
        self.sessions.pop(session_identity, None)

    def check_text(self, name: str, text: str, max_tokens: int) -> None:
        """Refuse a text of the client that is too long or holds a reserved token."""
        max_characters = MAX_CHARACTERS_PER_TOKEN * max_tokens
        if len(text) > max_characters:
            # note (Yanchuan): every session waits while a text is tokenized, which takes seconds for one of some megabytes.
            raise ValueError(
                f"{INVALID_REQUEST_PREFIX} the {name} must have at most {max_tokens} tokens and {max_characters} characters, not {len(text)} characters"
            )
        else:
            check_plain_text(text, self.tokenizer)
            token_count = len(self.encode_text(text))
        if token_count > max_tokens:
            raise ValueError(
                f"{INVALID_REQUEST_PREFIX} the {name} must have at most {max_tokens} tokens, not {token_count} tokens"
            )
        else:
            pass

    def latest_step(self, session_identity: SessionIdentity) -> SessionStep:
        step = self.sessions[session_identity].step
        assert step is not None, "prepare_unit plans a step before anything reads it"
        return step

    def prepare_unit(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> ARSessionPreparation:
        if is_end_of_input(chunk):
            return ARSessionPreparation()
        else:
            live_step = LiveStep.from_dict(payload.data)
        if live_step.question is None:
            pass
        else:
            # note (Yanchuan): the history stores the escaped text, so that is what has to fit.
            stored_question = json.dumps(live_step.question, ensure_ascii=False)[1:-1]
            self.check_text("question", stored_question, self.max_question_tokens)
        session = self.sessions[session_identity]
        planned = session.history.plan_turn(
            SessionTurn(
                milliseconds=live_step.milliseconds,
                question=live_step.question,
                frame_grids=live_step.frame_grids,
                embeddings=live_step.embeddings,
            )
        )
        session.step = SessionStep(
            sequence=chunk.seq, milliseconds=live_step.milliseconds, planned=planned
        )
        return ARSessionPreparation(reset_history=planned.is_rebuilt)

    def finish_input(
        self, session_identity: SessionIdentity, payload: StagePayload
    ) -> StagePayload:
        return payload

    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> LlavaOnevision25RequestData:
        planned = self.latest_step(session_identity).planned
        request_data = build_generation_request(
            request_id=payload.request_id,
            input_ids=planned.input_ids,
            positions=None,
            embedding_spans=[],
            max_new_tokens=1,
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            vocab_size=self.vocab_size,
            tokenizer=self.tokenizer,
        )
        request_data.allowed_token_ids = tuple(CONTROLS)
        request_data.unit_embedding_spans = visual_embedding_spans(
            planned.input_ids, planned.embeddings
        )
        return request_data

    def bind_request(
        self,
        session_identity: SessionIdentity,
        request_data: LlavaOnevision25RequestData,
        unit: SessionUnit,
    ) -> None:
        positions = self.latest_step(session_identity).planned.positions
        native_token_count = len(request_data.req.origin_input_ids)
        planned_token_count = positions.axes.shape[1]
        if native_token_count != planned_token_count:
            # note (Yanchuan): aborting a step that rebuilds the history leads here: the engine has dropped the old history and never got the new one.
            raise ValueError(
                f"the engine holds {native_token_count} tokens of a history of {planned_token_count}, because a step that replaced it was aborted; open a new session"
            )
        else:
            set_rope_positions(request_data.req, positions)

    def flush(
        self,
        session_identity: SessionIdentity,
        request_data: LlavaOnevision25RequestData,
    ) -> list[TimedChunk]:
        """Commit a step with the control it sampled and send that; the client is never sent the result of an append, only what streams on it."""
        session = self.sessions[session_identity]
        step = self.latest_step(session_identity)
        [control_token_id] = request_data.output_ids
        control = CONTROLS[control_token_id]
        session.history.commit_turn(step.planned, control)
        if control == "response":
            step.result = StepResult(control=control, answer=session.answer_count)
            session.answer_count += 1
        else:
            step.result = StepResult(control=control, answer=None)
        event = ControlEvent(event="control", step=step.sequence, **step.result)
        return [event_chunk(event, step.milliseconds, turn=None)]

    def result(
        self,
        session_identity: SessionIdentity,
        request_data: LlavaOnevision25RequestData,
    ) -> StagePayload:
        payload = request_data.stage_payload
        payload.data = self.latest_step(session_identity).result
        return payload

    def build_answer(
        self,
        session_identity: SessionIdentity,
        unit: SessionUnit,
        history_spans: Sequence[EmbeddingSpan],
    ) -> LlavaOnevision25RequestData | None:
        session = self.sessions[session_identity]
        step = self.latest_step(session_identity)
        answer_number = step.result["answer"]
        if answer_number is None:
            return None
        else:
            request_id = f"{unit.request_id}-answer"
        history_ids = unit.session_request.origin_input_ids
        if self.answer_history == "shared":
            # note (Yanchuan): the engine lends the answer the history with its frames, so the only token left to run is the control.
            input_ids = [RESPONSE_TOKEN_ID]
            embedding_spans = []
        else:
            input_ids = [*history_ids, RESPONSE_TOKEN_ID]
            embedding_spans = list(history_spans)
        session.answers[request_id] = AnswerStream(
            number=answer_number,
            step=step.sequence,
            milliseconds=step.milliseconds,
            tokenizer=self.tokenizer,
            clock=self.clock,
        )
        request_data = build_generation_request(
            request_id=request_id,
            input_ids=input_ids,
            positions=session.history.answer_positions(RESPONSE_TOKEN_ID),
            embedding_spans=embedding_spans,
            max_new_tokens=self.answer_max_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            vocab_size=self.vocab_size,
            tokenizer=self.tokenizer,
        )
        if self.answer_history == "shared":
            request = request_data.req
            request.origin_input_ids = history_ids + request.origin_input_ids
            request.origin_input_ids_unpadded = request.origin_input_ids
        else:
            pass
        return request_data

    def stream_answer(
        self, answer: SessionAnswer, output: RequestOutput
    ) -> list[TimedChunk]:
        session = self.sessions[answer.session_identity]
        return session.answers[answer.request_id].add_token(output.data)

    def finish_answer(
        self, answer: SessionAnswer, end_reason: AnswerEndReason
    ) -> list[TimedChunk]:
        session = self.sessions[answer.session_identity]
        answer_stream = session.answers.pop(answer.request_id)
        chunks = answer_stream.finish(end_reason)
        if end_reason != "finished":
            pass
        elif IMAGE_PAD in answer_stream.sent_text:
            # note (Yanchuan): the model can spell the pad with ordinary tokens, and the history would read it as a frame that has no embeddings.
            logger.warning(
                f"Answer {answer_stream.number} of session {answer.session_identity.id} spells {IMAGE_PAD}, so the history leaves it out"
            )
        else:
            session.history.record_answer(
                answer_stream.milliseconds, answer_stream.sent_text
            )
        return chunks

    def answer_to_cancel(
        self, session_identity: SessionIdentity, event: TimedChunk
    ) -> str:
        """The answer the event cancels; a session takes no other control."""
        if event.format != CANCEL_ANSWER_FORMAT:
            # note (Yanchuan): letting a control that preempts pass would cancel the running step, whose append nothing would answer then.
            raise ValueError(
                f"{INVALID_REQUEST_PREFIX} a session takes only the control {CANCEL_ANSWER_FORMAT}, not {event.format or 'one without a format'}"
            )
        elif isinstance(event.payload, dict):
            answer_number = event.payload.get("answer")
        else:
            answer_number = None
        if isinstance(answer_number, bool) or not isinstance(answer_number, int):
            raise ValueError(
                f"{INVALID_REQUEST_PREFIX} {CANCEL_ANSWER_FORMAT} needs the number of an answer"
            )
        else:
            pass
        running_request_ids = [
            request_id
            for request_id, answer_stream in self.sessions[
                session_identity
            ].answers.items()
            if answer_stream.number == answer_number
        ]
        if running_request_ids:
            return running_request_ids[0]
        else:
            # note (Yanchuan): naming no request would let a control that preempts cancel the running step.
            return f"ended-answer-{answer_number}"
