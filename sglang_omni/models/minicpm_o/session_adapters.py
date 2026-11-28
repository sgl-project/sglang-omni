# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o unit conversion for the shared session runtime."""

import asyncio
import json
import logging
from array import array
from dataclasses import dataclass, field

import torch
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import PreTrainedTokenizerBase

from sglang_omni.audio.vad import StatelessVAD
from sglang_omni.client.client import Client
from sglang_omni.models.minicpm_o.components.code2wav import OUTPUT_SAMPLE_RATE
from sglang_omni.models.minicpm_o.components.streaming_perception import (
    SAMPLE_RATE,
    UNIT_MS,
    PerceptionStepPlan,
)
from sglang_omni.models.minicpm_o.native_config import (
    MAX_DRAIN_UNITS,
    MiniCPMODuplexPipelineConfig,
    MiniCPMODuplexSampling,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.routing import THINKER_STAGE
from sglang_omni.models.minicpm_o.special_tokens import (
    DELEGATE_SPECIAL_TOKENS,
    REQUIRED_SPECIAL_TOKENS,
    MiniCPMOSpecialTokenIds,
    resolve_special_token_ids,
)
from sglang_omni.models.minicpm_o.thinker_state import (
    DuplexUnitRequestData,
    MiniCPMOThinkerSessionState,
    ReplyUnit,
)
from sglang_omni.models.tools.agent import TaskAgent
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    CONTROL,
    INTERRUPT,
    PCM16_BYTES_PER_SAMPLE,
    SESSION_CONTROL,
    TOOL_RESPONSE,
    TRUNCATE,
    control_type,
)
from sglang_omni.proto.tools import ToolResponse, tool_response_chunk, tool_responses_of
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionAdapter,
    ARSessionPreparation,
)
from sglang_omni.scheduling.sglang_backend.history_cut import HistoryCut
from sglang_omni.scheduling.sglang_backend.request_data import EmbeddingSpan
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter, RequestBuilder
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    FunctionCallFinished,
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    ResponseStatus,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.task_cleanup import cancel_local_tasks
from sglang_omni.serve.realtime.types import (
    Capabilities,
    OutputSink,
    ProtocolError,
    Unit,
    samples_to_ms,
)

logger = logging.getLogger(__name__)

# note (ruoyu): A client's truncate follows its stop within a unit or two; this many listen units after a reply's last spoken unit, a cut would re-feed more audio than any stop needs, so the reply is no longer cut.
TRUNCATE_WINDOW_UNITS = 10
DELEGATE_FUNCTION_NAME = "delegate"
# note (cuzmi): The official Venus harness bounds every result it hands the model to this many characters.
MAX_CALL_OUTPUT_CHARS = 3000
PROTOCOL_TOKENS = (*REQUIRED_SPECIAL_TOKENS, *DELEGATE_SPECIAL_TOKENS)


def keep_through_unit_of(event: TimedChunk) -> int | None:
    """The unit a stop or truncate control keeps the reply through; None when the payload carries none, as any session client may send."""
    keep_through_unit = event.payload.get("keep_through_unit")
    if isinstance(keep_through_unit, int):
        return keep_through_unit
    else:
        return None


class ThinkerAdapter(ARSessionAdapter):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        vocab_size: int,
        *,
        window: MiniCPMODuplexWindow,
        rotary_embedding: RotaryEmbedding,
    ) -> None:
        assert (
            rotary_embedding.is_neox_style
            and rotary_embedding.rotary_dim == rotary_embedding.head_size
        ), "the thinker window shifts keys with full-width neox RoPE"
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.vocab_size: int = vocab_size
        self.window: MiniCPMODuplexWindow = window
        self.rotary_embedding: RotaryEmbedding = rotary_embedding
        self.special: MiniCPMOSpecialTokenIds = resolve_special_token_ids(
            tokenizer, bad_token_ids=tuple(tokenizer.bad_token_ids)
        )
        self.states: dict[SessionIdentity, MiniCPMOThinkerSessionState] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.states[session_identity] = MiniCPMOThinkerSessionState(
            sampling=MiniCPMODuplexSampling.model_validate(
                {
                    key: request.params[key]
                    for key in MiniCPMODuplexSampling.model_fields
                }
            ),
            speech_detector=StatelessVAD(),
        )

    def close(self, session_identity: SessionIdentity) -> None:
        self.states.pop(session_identity, None)

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if control_type(event) == INTERRUPT:
            state = self.states[session_identity]
            state.is_interrupt_pending = True
            state.is_listen_held = True
            # note (luojiaxuan): The detector hears no unit between holds, so each hold starts it afresh.
            state.speech_detector.reset()
            state.drain_units_left = 0
            state.is_latest_reply_ended = True
            # note (cuzmi): A stop ends the turn, and a task the model had not finished writing is no task.
            state.delegate_task_ids = None
            state.is_delegate_malformed = False
            self.cut_reply(state, keep_through_unit_of(event))
        elif control_type(event) == TRUNCATE:
            state = self.states[session_identity]
            if state.is_latest_reply_ended:
                self.cut_reply(state, keep_through_unit_of(event))
            else:
                # note (ruoyu): The truncate names a reply that ended, but the model may already have begun the next one, whose units the client will hear.
                pass
        elif event.format == TOOL_RESPONSE:
            state = self.states[session_identity]
            for response in tool_responses_of(event):
                assert isinstance(response.response, str)
                state.backend_token_ids.extend(
                    self.backend_token_ids_of(response.response)
                )
        else:
            pass

    def backend_token_ids_of(self, text: str) -> list[int]:
        """The backend span a call's result enters the history as: no text inside it reads as a special token, so a result can neither open a span nor switch the model between speaking and listening."""
        delegate_tokens = self.special.delegate_tokens
        assert delegate_tokens is not None
        sanitized = text
        # note (cuzmi): The official harness strips the protocol tokens until none is left, so that one spelled across another is gone too.
        while any(token in sanitized for token in PROTOCOL_TOKENS):
            for token in PROTOCOL_TOKENS:
                sanitized = sanitized.replace(token, "")
        return [
            delegate_tokens.backend_start,
            *self.tokenizer.encode(
                sanitized.strip(), add_special_tokens=False, split_special_tokens=True
            ),
            delegate_tokens.backend_end,
        ]

    def cut_reply(
        self, state: MiniCPMOThinkerSessionState, keep_through_unit: int | None
    ) -> None:
        """Drop the latest reply's spoken units past keep_through_unit: the next unit rewinds the session to where the first of them began, refills that unit as the official forced listen, turn_eos first when the turn was open before it, and re-feeds every later unit's own ids followed by a listen, so the user's audio of those seconds stays in context."""
        dropped_positions = [
            position
            for position, unit in enumerate(state.reply_units)
            if keep_through_unit is not None
            and unit.is_spoken
            and unit.unit_index > keep_through_unit
        ]
        if not dropped_positions:
            pass
        else:
            first_dropped_unit = state.reply_units[dropped_positions[0]]
            refill_token_ids = (
                [self.special.listen]
                if first_dropped_unit.is_turn_ended_at_start
                else [self.special.turn_eos, self.special.listen]
            )
            refill_embedding_spans: list[EmbeddingSpan] = []
            for later_unit in state.reply_units[dropped_positions[0] + 1 :]:
                refill_token_ids.append(self.special.unit_end)
                refill_embedding_spans.extend(
                    EmbeddingSpan(
                        start=span.start + len(refill_token_ids),
                        end=span.end + len(refill_token_ids),
                        input_embeds=span.input_embeds,
                    )
                    for span in later_unit.perception_embedding_spans
                )
                refill_token_ids.extend(later_unit.perception_token_ids)
                refill_token_ids.append(self.special.listen)
            state.kept_token_count = first_dropped_unit.kept_token_count
            state.refill_token_ids = refill_token_ids
            state.refill_embedding_spans = refill_embedding_spans
            state.is_turn_ended = True
            state.generated_history = list(
                first_dropped_unit.generated_history_at_start
            )
            for position in dropped_positions:
                state.reply_units[position].is_spoken = False

    def prepare_unit(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> ARSessionPreparation:
        state = self.states[session_identity]
        kept_token_count = state.kept_token_count
        state.kept_token_count = None
        if kept_token_count is not None:
            state.unit_starts = [
                start for start in state.unit_starts if start < kept_token_count
            ]
        else:
            pass
        return ARSessionPreparation(kept_token_count=kept_token_count)

    def finish_input(
        self, session_identity: SessionIdentity, payload: StagePayload
    ) -> StagePayload:
        payload.data = dict(
            talker_conditions=[],
            text="",
            is_listen=True,
            end_of_turn=True,
            is_interrupted=self.states[session_identity].is_interrupt_pending,
            hears_user=False,
            delegates=[],
        )
        return payload

    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> DuplexUnitRequestData:
        state = self.states[session_identity]
        plan: PerceptionStepPlan = payload.data
        is_interrupted = state.is_interrupt_pending
        state.is_interrupt_pending = False
        is_reply_draining = state.drain_units_left > 0
        if state.is_listen_held or is_reply_draining:
            pcm = (
                chunk.payload["pcm"]
                if isinstance(chunk.payload, dict)
                else chunk.payload
            )
            hears_user = any(
                state.speech_detector.step(frame, in_speech=False) is not None
                for frame in state.speech_detector.score(
                    pcm, round(chunk.t_start_ms * SAMPLE_RATE / 1000)
                )
            )
        else:
            hears_user = False
        state.is_listen_held = state.is_listen_held and not hears_user
        state.drain_units_left = 0 if hears_user else max(state.drain_units_left - 1, 0)
        prefix = (
            []
            if state.is_prefix_pending
            else [*state.refill_token_ids, self.special.unit_end]
        )
        refill_embedding_spans = state.refill_embedding_spans
        state.refill_token_ids = []
        state.refill_embedding_spans = []
        if is_interrupted and not state.is_turn_ended:
            # note (ruoyu): Without turn_eos the model reads the stop as a pause in its own turn.
            suffix = [self.special.turn_eos]
        else:
            suffix = []
        sampling = state.sampling
        is_listen_forced = (
            is_interrupted
            or state.is_listen_held
            or state.force_listen_counter < sampling.force_listen_count
        )
        if state.is_turn_ended and not is_reply_draining and not is_listen_forced:
            # note (cuzmi): As in the official harness, a result waits until no speech is in flight and the model is free to answer it; otherwise it breaks into speech the user is hearing, or a forced listen right after it reads as the model passing it over.
            backend_token_ids = state.backend_token_ids
            state.backend_token_ids = []
        else:
            backend_token_ids = []
        own_token_ids = [*plan["token_ids"], *backend_token_ids]
        token_ids = [*prefix, *own_token_ids, *suffix]
        perception_embedding_spans = [
            EmbeddingSpan(
                start=span["token_start"],
                end=span["token_end"],
                input_embeds=plan["input_embeds"][
                    span["embedding_start"] : span["embedding_end"]
                ],
            )
            for span in plan["embedding_spans"]
        ]
        spans = [
            *refill_embedding_spans,
            *(
                EmbeddingSpan(
                    start=span.start + len(prefix),
                    end=span.end + len(prefix),
                    input_embeds=span.input_embeds,
                )
                for span in perception_embedding_spans
            ),
        ]
        sampling_params = SamplingParams(
            max_new_tokens=sampling.max_new_tokens_per_unit,
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            repetition_penalty=1.0,
            stop_token_ids=set(self.special.chunk_terminators),
            no_stop_trim=True,
            skip_special_tokens=False,
        )
        sampling_params.normalize(self.tokenizer)
        adapter_request = Req(
            payload.request_id,
            "",
            array("q", token_ids),
            sampling_params,
            vocab_size=self.vocab_size,
        )
        adapter_request.tokenizer = self.tokenizer
        adapter_request.return_hidden_states = True
        return DuplexUnitRequestData(
            req=adapter_request,
            input_ids=torch.tensor(token_ids),
            max_new_tokens=sampling.max_new_tokens_per_unit,
            stage_payload=payload,
            thinker_state=state,
            # note (0xtoward): The last <unit> is the unit's own; a system prompt ahead of it may spell one.
            unit_token_index=max(
                index
                for index, token_id in enumerate(token_ids)
                if token_id == self.special.unit
            ),
            unit_embedding_spans=spans,
            is_listen_forced=is_listen_forced,
            is_interrupted=is_interrupted,
            hears_user=hears_user,
            unit_index=chunk.seq,
            # note (cuzmi): A cut re-feeds a unit from these ids, so the result it read stays read.
            perception_token_ids=own_token_ids,
            perception_embedding_spans=perception_embedding_spans,
            is_turn_ended_at_start=state.is_turn_ended,
            generated_history_at_start=list(state.generated_history),
        )

    def plan_history_cut(
        self,
        session_identity: SessionIdentity,
        request_data: DuplexUnitRequestData,
        history_length: int,
        history_capacity: int,
    ) -> HistoryCut | None:
        """The checkpoint's StreamDecoder.enforce_window: past the high watermark, the oldest units go until the low one.

        It also cuts early when the next unit would not fit in the context.
        """
        window = self.window
        # note (0xtoward): The checkpoint checks its cache length after </unit>, which here comes with the next unit, so that length is the next <unit>'s position.
        next_unit_start = history_length + request_data.unit_token_index
        fitting_start = history_capacity + request_data.unit_token_index
        if window.sliding_window_mode == "off" or (
            next_unit_start <= window.basic_window_high_tokens
            and next_unit_start <= fitting_start
        ):
            return None
        else:
            state = self.states[session_identity]
            return state.drop_units(
                range(len(state.unit_starts)),
                next_unit_start,
                min(window.basic_window_low_tokens, fitting_start),
            )

    def shift_key_positions(
        self, keys: torch.Tensor, distances: torch.Tensor
    ) -> torch.Tensor:
        cosine, sine = (
            self.rotary_embedding.cos_sin_cache[distances]
            .to(torch.float32)
            .unsqueeze(1)
            .chunk(2, dim=-1)
        )
        first_half, second_half = keys.to(torch.float32).chunk(2, dim=-1)
        return torch.cat(
            (
                first_half * cosine + second_half * sine,
                second_half * cosine - first_half * sine,
            ),
            dim=-1,
        ).to(keys.dtype)

    def result(
        self, session_identity: SessionIdentity, data: DuplexUnitRequestData
    ) -> StagePayload:
        state = self.states[session_identity]
        state.is_prefix_pending = False
        state.unit_starts.append(data.session_history_length + data.unit_token_index)
        if data.is_interrupted:
            # note (ruoyu): Without the ended turn, the next sampled listen is rewritten into speech and the stopped reply resumes.
            state.is_turn_ended = True
        else:
            pass
        output_token_ids = [int(token_id) for token_id in data.output_ids]
        is_spoken, tasks = self.split_delegates(state, data.generated_unit_ids)
        for task in tasks:
            logger.info(
                f"Session {session_identity.id} unit {data.unit_index} delegates {task!r}"
            )
        ends_own_turn = not data.is_interrupted and (
            self.special.turn_eos in output_token_ids
            or any(ends_turn for _, _, ends_turn in data.talker_conditions)
        )
        is_turn_ending = data.is_interrupted or ends_own_turn
        if ends_own_turn:
            state.drain_units_left = MAX_DRAIN_UNITS
            state.speech_detector.reset()
        else:
            pass
        if data.generated_unit_ids and data.is_turn_ended_at_start:
            # note (ruoyu): A new reply begins here, so the reply before it can no longer be cut.
            state.reply_units = []
            state.is_latest_reply_ended = False
        else:
            pass
        if data.generated_unit_ids or state.reply_units:
            state.reply_units.append(
                ReplyUnit(
                    unit_index=data.unit_index,
                    is_spoken=bool(data.generated_unit_ids),
                    # note (ruoyu): The native request's prompt is the retained turns plus this unit's ids, so dropping the unit's output keeps exactly that many tokens.
                    kept_token_count=len(data.req.origin_input_ids),
                    perception_token_ids=data.perception_token_ids,
                    perception_embedding_spans=data.perception_embedding_spans,
                    is_turn_ended_at_start=data.is_turn_ended_at_start,
                    generated_history_at_start=data.generated_history_at_start,
                )
            )
            if data.generated_unit_ids:
                state.units_since_last_spoken = 0
            elif state.units_since_last_spoken < TRUNCATE_WINDOW_UNITS:
                state.units_since_last_spoken += 1
            else:
                state.reply_units = []
                state.is_latest_reply_ended = False
        else:
            pass
        if is_turn_ending and state.reply_units:
            # note (ruoyu): A reply the model ended on hearing the user is cut by a truncate like a stopped one.
            state.is_latest_reply_ended = True
        else:
            pass
        data.stage_payload.data = dict(
            # note (cuzmi): The talker conditions pair one to one, in order, with the generated ids.
            talker_conditions=[
                condition
                for condition, is_condition_spoken in zip(
                    data.talker_conditions, is_spoken
                )
                if is_condition_spoken
            ],
            text=self.tokenizer.decode(
                [
                    token_id
                    for token_id, is_token_spoken in zip(
                        data.generated_unit_ids, is_spoken
                    )
                    if is_token_spoken
                ],
                skip_special_tokens=True,
            ),
            is_listen=bool(
                output_token_ids and output_token_ids[0] == self.special.listen
            ),
            end_of_turn=is_turn_ending,
            is_interrupted=data.is_interrupted,
            hears_user=data.hears_user,
            delegates=tasks,
        )
        return data.stage_payload

    def split_delegates(
        self, state: MiniCPMOThinkerSessionState, generated_unit_ids: list[int]
    ) -> tuple[list[bool], list[str]]:
        """Whether each of a unit's generated ids is speech, and the task of each delegate span the unit closes; a span is never spoken, and it may open and close in different units."""
        delegate_tokens = self.special.delegate_tokens
        if delegate_tokens is None:
            return [True] * len(generated_unit_ids), []
        else:
            is_spoken: list[bool] = []
            tasks: list[str] = []
            for token_id in generated_unit_ids:
                if token_id == delegate_tokens.delegate_start:
                    if state.delegate_task_ids is None:
                        state.delegate_task_ids = []
                    else:
                        state.is_delegate_malformed = True
                    is_spoken.append(False)
                elif state.delegate_task_ids is not None and token_id in (
                    delegate_tokens.delegate_end,
                    self.special.turn_eos,
                ):
                    task = self.tokenizer.decode(
                        state.delegate_task_ids, skip_special_tokens=True
                    ).strip()
                    if task and not state.is_delegate_malformed:
                        tasks.append(task)
                    else:
                        pass
                    state.delegate_task_ids = None
                    state.is_delegate_malformed = False
                    # note (cuzmi): The checkpoint may close a task with turn_eos instead of its end token, and the turn still ends there.
                    is_spoken.append(token_id == self.special.turn_eos)
                elif state.delegate_task_ids is not None:
                    state.delegate_task_ids.append(token_id)
                    is_spoken.append(False)
                else:
                    is_spoken.append(token_id != delegate_tokens.delegate_end)
            return is_spoken, tasks


@dataclass(frozen=True, kw_only=True)
class KeptReply:
    """A reply a client stop or truncate cuts: its turn, and the last unit it keeps, the last one the client received or the last one it played, whichever is earlier."""

    turn: int | None
    keep_through_unit: int


@dataclass(frozen=True, kw_only=True)
class DeliveredUnit:
    """A unit whose output the client received, and where its audio ends in the reply's audio."""

    unit_index: int
    audio_end_ms: float


@dataclass(kw_only=True)
class Reply:
    """The latest reply: its ids and turn, what the client received of it, and the unit a stop or a truncate keeps it through."""

    response_id: str
    item_id: str
    turn: int | None
    text: str = ""
    has_audio: bool = False
    audio_samples: int = 0
    is_open: bool = True
    is_cancelled: bool = False
    call_count: int = 0
    delivered_units: list[DeliveredUnit] = field(default_factory=list)
    keep_through_unit: int | None = None

    @property
    def last_delivered_unit(self) -> int:
        return self.delivered_units[-1].unit_index

    def played_through_unit(self, audio_end_ms: float) -> int:
        """The last delivered unit whose audio had fully ended at audio_end_ms, so a position inside a unit rounds down; the unit before the first one when none had."""
        played_unit_indices = [
            unit.unit_index
            for unit in self.delivered_units
            if unit.audio_end_ms <= audio_end_ms
        ]
        if played_unit_indices:
            return played_unit_indices[-1]
        else:
            return self.delivered_units[0].unit_index - 1


class OutputConverter:
    def __init__(self) -> None:
        self.reply: Reply | None = None
        self.serial: int = 0
        self.call_serial: int = 0
        self.unanswered_call_ids: set[str] = set()

    def cancel(self) -> KeptReply | None:
        """Mark the open reply cancelled and keep it through the last unit the client received; None when no reply is open or it is already cancelled."""
        reply = self.reply
        if reply is None or not reply.is_open or reply.is_cancelled:
            return None
        else:
            reply.is_cancelled = True
            reply.keep_through_unit = reply.last_delivered_unit
            return KeptReply(turn=reply.turn, keep_through_unit=reply.keep_through_unit)

    def answer(self, call_id: str) -> None:
        """Take call_id off the calls waiting for their result; a call the session never made, or one already answered, is the client's error."""
        if call_id in self.unanswered_call_ids:
            self.unanswered_call_ids.remove(call_id)
        else:
            raise ProtocolError(
                "invalid_request",
                "call_id names no function call awaiting output",
                "item.call_id",
            )

    def truncate(self, item_id: str, audio_end_ms: float) -> KeptReply | None:
        """Keep the latest reply, when item_id names it and the client stopped it or the model ended it, through the last unit the client had played at audio_end_ms, never past a unit it received or a unit already kept; None when the position does not move back."""
        reply = self.reply
        if (
            reply is None
            or reply.item_id != item_id
            or (reply.is_open and not reply.is_cancelled)
        ):
            # note (luojiaxuan): Only the latest reply's units are still in reach of a cut, and an open reply the client has not stopped goes on past any cut.
            return None
        else:
            keep_through_unit = reply.played_through_unit(audio_end_ms)
            if (
                reply.keep_through_unit is not None
                and keep_through_unit >= reply.keep_through_unit
            ):
                return None
            else:
                reply.keep_through_unit = keep_through_unit
                return KeptReply(turn=reply.turn, keep_through_unit=keep_through_unit)

    def finish(self, is_speech_cut: bool) -> list[OutputEvent]:
        """End the open response: cancelled when the client stopped it, incomplete when the talker's budget cut its speech."""
        reply = self.reply
        if reply is None or not reply.is_open:
            return []
        else:
            if reply.is_cancelled:
                status: ResponseStatus = "cancelled"
                reason = "interrupted"
            elif is_speech_cut:
                status = "incomplete"
                reason = "max_output_tokens"
            else:
                status = "completed"
                reason = "stop"
            events: list[OutputEvent] = [
                TextFinished(reply.response_id, reply.item_id, reply.text)
            ]
            if reply.has_audio:
                events.append(AudioFinished(reply.response_id, reply.item_id))
            else:
                pass
            events.append(
                ResponseFinished(
                    reply.response_id,
                    reply.item_id,
                    reply.text,
                    reply.has_audio,
                    status,
                    reason,
                )
            )
            reply.is_open = False
            return events

    def __call__(self, output: OutputChunk) -> list[OutputEvent]:
        value = output.payload
        reply = self.reply
        events: list[OutputEvent] = []
        if (
            reply is not None
            and reply.is_open
            and reply.is_cancelled
            and output.turn == reply.turn
        ):
            # note (ruoyu): The client stopped this reply, so what the pipeline still produces for its turn is not played.
            pass
        elif value["text"] or value["pcm"] or value["delegates"]:
            # note (cuzmi): A unit that only hands off a task still reached the client, so a stop keeps it in the history the task's result answers.
            if reply is None or not reply.is_open:
                response_id = f"{output.session_identity.id}-response-{self.serial}"
                reply = Reply(
                    response_id=response_id,
                    item_id=response_id + "-message",
                    turn=output.turn,
                )
                self.reply = reply
                self.serial += 1
                events.append(ResponseStarted(response_id))
            else:
                pass
            reply.audio_samples += len(value["pcm"]) // PCM16_BYTES_PER_SAMPLE
            delivered_unit = DeliveredUnit(
                unit_index=output.input_seq,
                audio_end_ms=samples_to_ms(reply.audio_samples, OUTPUT_SAMPLE_RATE),
            )
            if (
                reply.delivered_units
                and reply.delivered_units[-1].unit_index == output.input_seq
            ):
                # note (ruoyu): A unit vocoded in several chunks ends where its last chunk ends, so a position between its chunks still rounds down to the unit before it.
                reply.delivered_units[-1] = delivered_unit
            else:
                reply.delivered_units.append(delivered_unit)
            if value["text"]:
                reply.text += value["text"]
                events.append(
                    TextDelta(reply.response_id, reply.item_id, value["text"])
                )
            else:
                pass
            if value["pcm"]:
                reply.has_audio = True
                events.append(
                    AudioDelta(reply.response_id, reply.item_id, value["pcm"])
                )
            else:
                pass
            for task in value["delegates"]:
                reply.call_count += 1
                call_id = f"{output.session_identity.id}-call-{self.call_serial}"
                self.call_serial += 1
                self.unanswered_call_ids.add(call_id)
                events.append(
                    FunctionCallFinished(
                        reply.response_id,
                        item_id=f"{reply.response_id}-function-call-{reply.call_count}",
                        # note (cuzmi): The message is the response's first output item and its calls follow it.
                        output_index=reply.call_count,
                        call_id=call_id,
                        name=DELEGATE_FUNCTION_NAME,
                        arguments=json.dumps({"task": task}),
                    )
                )
        else:
            pass
        if value["end_of_turn"] or output.eos:
            events.extend(self.finish(value["is_speech_cut"]))
        else:
            pass
        return events


class RealtimeAdapter(CoordinatorAdapter):
    """The coordinator adapter with the client stop and the client truncate of a native duplex reply; with a task agent, the server completes the tasks the model delegates."""

    output_converter: OutputConverter

    def __init__(
        self,
        client: Client,
        *,
        request_builder: RequestBuilder,
        task_agent: TaskAgent | None,
    ) -> None:
        super().__init__(
            client,
            request_builder=request_builder,
            output_converter=OutputConverter(),
            input_sample_rate_hz=SAMPLE_RATE,
            atomic_consumption=True,
        )
        self.task_agent = task_agent
        self.client_output_sink: OutputSink | None = None
        self.delegated_tasks: set[asyncio.Task[None]] = set()

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        """Open the session; with a task agent, the client gets every output but the calls, which the agent completes."""
        if self.task_agent is None:
            await super().open(session_id, config, emit)
        else:
            self.client_output_sink = emit
            await super().open(session_id, config, self.publish)

    async def publish(self, event: OutputEvent, unit: Unit | None = None) -> None:
        """Pass an event of a finished unit to the client, but start the task agent on a delegated task, which runs while the reply goes on."""
        assert self.client_output_sink is not None
        if not isinstance(event, FunctionCallFinished):
            await self.client_output_sink(event, unit)
        elif self.is_closing:
            # note (cuzmi): No one is left to hear the answer to a task delegated while the session closes.
            pass
        else:
            task = asyncio.create_task(
                self.complete_delegated_task(
                    event.call_id, json.loads(event.arguments)["task"]
                )
            )
            self.delegated_tasks.add(task)
            task.add_done_callback(self.forget_delegated_task)

    async def complete_delegated_task(self, call_id: str, task: str) -> None:
        """Complete task with the task agent and hand the thinker its spoken answer as the output of call_id."""
        assert self.task_agent is not None
        logger.info(f"{call_id} delegated {task!r} to the task agent")
        answer = await self.task_agent.run(task)
        await self.answer_call(call_id, answer[:MAX_CALL_OUTPUT_CHARS])

    def forget_delegated_task(self, task: asyncio.Task[None]) -> None:
        """Drop a finished delegated task, logging the error it failed with."""
        self.delegated_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error("delegated task failed", exc_info=task.exception())
        else:
            pass

    async def close(self) -> None:
        """Stop the delegated tasks still running, whose answers no one is left to hear, then close the session."""
        self.is_closing = True
        await cancel_local_tasks(self.delegated_tasks, self.cleanup_timeout_s)
        await super().close()

    async def cancel(self) -> None:
        """Interrupt the open reply's turn: the turn's later audio is dropped, and the thinker forgets the units the client did not receive, then listens until the user speaks again."""
        assert self.session_identity is not None
        kept_reply = self.output_converter.cancel()
        if kept_reply is None:
            pass
        else:
            await self.client.control_session(
                self.session_identity,
                TimedChunk(
                    CONTROL,
                    0,
                    0,
                    0,
                    {
                        "type": INTERRUPT,
                        "keep_through_unit": kept_reply.keep_through_unit,
                    },
                    format=SESSION_CONTROL,
                    turn=kept_reply.turn,
                ),
            )

    async def truncate(self, item_id: str, audio_end_ms: float) -> None:
        """Cut the reply item_id names where the client stopped playing it: the thinker keeps it through the last unit whose audio had ended by then and forgets the rest, never more than the stop already kept."""
        assert self.session_identity is not None
        kept_reply = self.output_converter.truncate(item_id, audio_end_ms)
        if kept_reply is None:
            pass
        else:
            await self.client.control_session(
                self.session_identity,
                TimedChunk(
                    CONTROL,
                    0,
                    0,
                    0,
                    {
                        "type": TRUNCATE,
                        "t_ms": audio_end_ms,
                        "keep_through_unit": kept_reply.keep_through_unit,
                    },
                    format=SESSION_CONTROL,
                    turn=kept_reply.turn,
                ),
            )

    async def answer_call(self, call_id: str, output: str) -> None:
        """Hand the thinker the result of a call the model made; the model reads it at its next idle unit, so a reply it is speaking goes on."""
        assert self.session_identity is not None
        if not output.strip():
            raise ProtocolError(
                "invalid_request", "function call output is blank", "item.output"
            )
        elif len(output) > MAX_CALL_OUTPUT_CHARS:
            raise ProtocolError(
                "invalid_request",
                f"function call output exceeds {MAX_CALL_OUTPUT_CHARS} characters",
                "item.output",
            )
        else:
            self.output_converter.answer(call_id)
        await self.client.control_session(
            self.session_identity,
            tool_response_chunk(
                [
                    ToolResponse(
                        id=call_id, name=DELEGATE_FUNCTION_NAME, response=output
                    )
                ],
                None,
            ),
            stages=[THINKER_STAGE],
        )


def build_realtime_deployment(
    client: Client, config: MiniCPMODuplexPipelineConfig
) -> RealtimeDeployment:
    task_agent = None if config.delegate is None else TaskAgent(config.delegate)

    def factory() -> RealtimeAdapter:
        return RealtimeAdapter(
            client,
            request_builder=lambda session: OmniRequest(
                None,
                params={
                    "instructions": session.get("instructions")
                    or "Streaming Omni Conversation.",
                    **config.sampling.model_dump(),
                    **session.get("sglang", {}).get("sampling", {}),
                    **{
                        field: reference.data
                        for field in ("reference_audio", "tts_reference_audio")
                        if (reference := session.get("sglang", {}).get(field))
                        is not None
                    },
                    "max_slice_nums": session.get("sglang", {}).get(
                        "max_slice_nums", config.vision.max_slice_nums
                    ),
                },
            ),
            task_agent=task_agent,
        )

    return RealtimeDeployment(
        Capabilities(
            native_unit_ms=UNIT_MS,
            output_sample_rate_hz=OUTPUT_SAMPLE_RATE,
            output_modalities=("audio", "text"),
            input_modalities=("audio", "image"),
            image_frames_per_unit=tuple(
                min(
                    config.vision.max_frames_per_unit,
                    config.vision.max_tiles_per_unit
                    // (1 if slices == 1 else slices + 1),
                )
                for slices in range(1, config.vision.max_slice_nums_limit + 1)
            ),
            default_max_slice_nums=config.vision.max_slice_nums,
            tail_policy="pad",
            supports_reference_audio=True,
            supports_truncate=True,
            supports_cancel=True,
            sampling_parameters=tuple(MiniCPMODuplexSampling.model_fields),
        ),
        factory,
        limits=runtime_limits_for_pipeline(config),
        max_connections=config.max_sessions,
    )
