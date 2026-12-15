# SPDX-License-Identifier: Apache-2.0
"""AmphionLive streaming session lifecycle and frame payloads."""

from __future__ import annotations

import logging
import math
import time
from array import array
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import PreTrainedTokenizerBase

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.models.amphionlive.config import DEFAULT_COALESCE_MS
from sglang_omni.models.amphionlive.fusion import (
    DuplexHeads,
    validate_null_logit_penalty,
)
from sglang_omni.models.amphionlive.spec import (
    FRAME_DURATION_MS,
    MAX_SPEECH_GRACE_FRAMES,
    SUPPORTED_PROMPT_LANGUAGES,
    SUPPORTED_SESSION_MODES,
    TALKER_SPEAKING_CONTROL_TYPE,
    AmphionLiveSpec,
    PromptLanguage,
    ReplyDoneReason,
    SessionMode,
    SessionPromptLayout,
    ThinkerFramePayload,
    optional_bool,
    optional_float,
    optional_int,
)
from sglang_omni.models.amphionlive.thinker import AmphionLiveBackboneModel
from sglang_omni.models.amphionlive.thinker_state import (
    DEFAULT_MAX_TOOL_TOKENS,
    DEFAULT_REPLAY_MAX_FRAMES,
    DEFAULT_VOICE_RMS_THRESHOLD,
    AmphionLiveSessionState,
    AmphionLiveUnitRequestData,
    DeferredOpening,
    PendingPrefillFusionPlan,
    decode_tokens_text,
    fuse_system_prefix,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionAdapter,
    ARSessionPreparation,
    SessionUnit,
)
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.utils.json import JsonValue

logger = logging.getLogger(__name__)

IDLE_PAUSE_QUIET_FRAMES = 37
FRAME_DURATION_SECONDS = FRAME_DURATION_MS / 1000.0
FRAME_ROUNDING_EPSILON = 1e-9
TALKER_SPEAKING_CONTROL_FORMAT = "session"


def seconds_to_frame_count(duration_seconds: float) -> int:
    """Convert a non-negative duration in seconds to an 80 ms frame count."""
    if duration_seconds <= 0.0:
        return 0
    else:
        return math.ceil(
            float(duration_seconds) / FRAME_DURATION_SECONDS - FRAME_ROUNDING_EPSILON
        )


def parse_session_mode(raw_mode: JsonValue) -> SessionMode:
    if raw_mode is None:
        return "qa"
    elif raw_mode == "qa":
        return "qa"
    elif raw_mode == "delegation":
        return "delegation"
    else:
        raise ValueError(
            f"mode must be one of {SUPPORTED_SESSION_MODES}, got {raw_mode!r}"
        )


def parse_prompt_language(raw_language: JsonValue) -> PromptLanguage:
    if raw_language is None:
        return "en"
    elif raw_language == "en":
        return "en"
    elif raw_language == "zh":
        return "zh"
    else:
        raise ValueError(
            f"prompt_language must be one of {SUPPORTED_PROMPT_LANGUAGES}, got {raw_language!r}"
        )


def parse_string_list(
    raw_value: JsonValue | tuple[str, ...], *, field_name: str
) -> list[str]:
    if raw_value is None:
        return []
    elif isinstance(raw_value, (list, tuple)) and all(
        isinstance(element, str) for element in raw_value
    ):
        return list(raw_value)
    else:
        raise ValueError(f"{field_name} must be a sequence of strings")


@dataclass(kw_only=True)
class FrameCheckpoint:
    """Reuse a shallow state snapshot and cursors into append-only histories per session."""

    saved: AmphionLiveSessionState
    chunk: TimedChunk | None = None
    fusion_row_count: int = 0
    block_count: int = 0
    spare_inserts: list[list[int]] = field(default_factory=list)
    last_user: tuple[int, torch.Tensor, bool] | None = None
    evicted_user: tuple[int, torch.Tensor, bool] | None = None
    reply_token_count: int = 0
    sent_chars: int = 0
    text_finished: bool = False
    speech_pending: bool = False
    was_yielded: bool = False

    def begin(self, state: AmphionLiveSessionState, chunk: TimedChunk) -> None:
        self.chunk = chunk
        vars(self.saved).update(vars(state))
        self.fusion_row_count = len(state.fusion_rows)
        self.block_count = len(state.block_listening)
        if state.pending_inserts:
            self.spare_inserts.clear()
            state.pending_inserts, self.spare_inserts = (
                self.spare_inserts,
                state.pending_inserts,
            )
        else:
            pass
        users = state.recent_users
        self.last_user = users[-1] if users else None
        self.evicted_user = users[0] if len(users) == users.maxlen else None
        reply = state.active_reply
        if reply is not None:
            self.reply_token_count = len(reply.token_ids)
            self.sent_chars = reply.sent_chars
            self.text_finished = reply.text_finished
            self.speech_pending = reply.speech_pending
            self.was_yielded = reply.reply_id in state.yielded_reply_ids
        else:
            pass

    def restore(self, state: AmphionLiveSessionState) -> None:
        if state.pending_inserts is not self.saved.pending_inserts:
            self.spare_inserts = state.pending_inserts
        else:
            pass
        vars(state).update(vars(self.saved))
        del state.fusion_rows[self.fusion_row_count :]
        del state.block_listening[self.block_count :]
        del state.block_talking_over[self.block_count :]
        users = state.recent_users
        if users and users[-1] is not self.last_user:
            users.pop()
            if self.evicted_user is not None:
                users.appendleft(self.evicted_user)
            else:
                pass
        else:
            pass
        reply = state.active_reply
        if reply is not None:
            del reply.token_ids[self.reply_token_count :]
            reply.sent_chars = self.sent_chars
            reply.text_finished = self.text_finished
            reply.speech_pending = self.speech_pending
            if not self.was_yielded:
                state.yielded_reply_ids.discard(reply.reply_id)
            else:
                pass
        else:
            pass
        self.chunk = None


class AmphionLiveThinkerAdapter(ARSessionAdapter):
    """ARSessionAdapter driving AmphionLive 80 ms frame units over SGLang sessions."""

    def __init__(
        self,
        model: AmphionLiveBackboneModel,
        heads: DuplexHeads,
        *,
        spec: AmphionLiveSpec,
        layout: SessionPromptLayout,
        tokenizer: PreTrainedTokenizerBase,
        context_length: int,
        default_idle_pause: bool,
        prefill_coalesce_wait_ms: float = DEFAULT_COALESCE_MS,
    ) -> None:
        self.model: AmphionLiveBackboneModel = model
        self.heads: DuplexHeads = heads
        self.spec: AmphionLiveSpec = spec
        self.layout: SessionPromptLayout = layout
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.context_length: int = context_length
        self.default_idle_pause: bool = default_idle_pause
        self.prefill_coalesce_wait_ms: float = max(0.0, float(prefill_coalesce_wait_ms))
        self.scheduler: OmniScheduler[AmphionLiveUnitRequestData] | None = None
        self.fusion_history_frames: int = max(0, spec.fusion_window_frames - 1)
        self.placeholder_token_id: int = 1 if tokenizer.bos_token_id == 0 else 0
        self.states: dict[SessionIdentity, AmphionLiveSessionState] = {}
        self.checkpoints: dict[SessionIdentity, FrameCheckpoint] = {}

    def bind_scheduler(
        self, scheduler: OmniScheduler[AmphionLiveUnitRequestData]
    ) -> None:
        """Attach the live OmniScheduler so prefill coalescing tracks active sessions."""
        self.scheduler = scheduler
        self.sync_coalesce_target()

    def sync_coalesce_target(self) -> None:
        """Coalesce prefills only when multiple sessions are active."""
        if self.scheduler is None or self.prefill_coalesce_wait_ms <= 0.0:
            return
        else:
            active_sessions = sum(
                1
                for session_state in self.states.values()
                if not session_state.is_idle_paused
            )
            self.scheduler.prefill_coalesce_requests = (
                active_sessions if active_sessions > 1 else 0
            )

    def open(
        self, session_identity: SessionIdentity, request: OmniRequest
    ) -> TimedChunk | None:
        session_parameters: Mapping[str, JsonValue] = (
            request.params if isinstance(request.params, Mapping) else {}
        )
        mode = parse_session_mode(session_parameters.get("mode"))
        language = parse_prompt_language(session_parameters.get("prompt_language"))
        memories = parse_string_list(
            session_parameters.get("memories"), field_name="memories"
        )
        account_instructions_raw = session_parameters.get("account_instructions", "")
        if account_instructions_raw is None:
            account_instructions = ""
        elif isinstance(account_instructions_raw, str):
            account_instructions = account_instructions_raw
        else:
            raise ValueError("account_instructions must be a string")

        raw_system_ids = session_parameters.get("system_ids")
        if raw_system_ids is not None:
            if not isinstance(raw_system_ids, list) or not all(
                isinstance(token_id, int) and not isinstance(token_id, bool)
                for token_id in raw_system_ids
            ):
                raise ValueError("system_ids must be a list of integer token IDs")
            elif not raw_system_ids:
                raise ValueError("system_ids must not be empty")
            elif any(
                not 0 <= token_id < self.spec.vocab_size for token_id in raw_system_ids
            ):
                raise ValueError(f"system_ids must be in [0, {self.spec.vocab_size})")
            else:
                system_ids = list(raw_system_ids)
        else:
            prompt_context = self.layout.build_session_context(
                session_parameters,
                mode=mode,
                language=language,
                memories=memories,
                account_instructions=account_instructions,
            )
            selection = prompt_context.tool_selection
            system_ids = self.layout.system_token_ids(
                prompt_context.system_text,
                tools=selection if mode == "delegation" or selection.tools else False,
            )

        raw_decode = session_parameters.get("decode")
        if raw_decode is None:
            decode_overrides: Mapping[str, JsonValue] = {}
        elif isinstance(raw_decode, Mapping):
            decode_overrides = raw_decode
        else:
            raise ValueError("decode session parameter must be a mapping")
        decode_preset = self.spec.decode_preset.with_overrides(decode_overrides)
        if not 0 <= decode_preset.yield_speech_grace_frames <= MAX_SPEECH_GRACE_FRAMES:
            raise ValueError(
                f"yield_speech_grace_frames must be between 0 and {MAX_SPEECH_GRACE_FRAMES}"
            )
        else:
            pass
        apply_bias_window = (
            "bias_window" not in decode_overrides
            or decode_overrides["bias_window"] is not None
        )
        idle_pause = optional_bool(
            session_parameters, "idle_pause", self.default_idle_pause
        )
        replay_barge_in = optional_bool(decode_overrides, "replay_barge_in", True)
        replay_max_frames = max(
            1,
            optional_int(
                decode_overrides, "replay_max_frames", DEFAULT_REPLAY_MAX_FRAMES
            ),
        )
        max_tool_tokens = max(
            1,
            optional_int(decode_overrides, "max_tool_tokens", DEFAULT_MAX_TOOL_TOKENS),
        )
        voice_rms_threshold = optional_float(
            decode_overrides, "voice_rms", DEFAULT_VOICE_RMS_THRESHOLD
        )
        null_logit_penalty = validate_null_logit_penalty(
            optional_float(decode_overrides, "yield_null_logit_penalty", 0.0)
        )
        force_reply_frames = seconds_to_frame_count(
            optional_float(decode_overrides, "force_reply_after", 0.0)
        )
        force_min_speech_blocks = max(
            1,
            seconds_to_frame_count(
                optional_float(decode_overrides, "force_min_speech", 0.4)
            ),
        )
        force_result_frames = seconds_to_frame_count(
            optional_float(decode_overrides, "force_result_after", 0.0)
        )
        force_yield_blocks = seconds_to_frame_count(
            optional_float(decode_overrides, "force_yield_after", 0.0)
        )

        self.states[session_identity] = AmphionLiveSessionState(
            mode=mode,
            decode_preset=decode_preset,
            system_ids=system_ids,
            prev_token_id=self.spec.pad_token_id,
            idle_pause=idle_pause,
            replay_barge_in=replay_barge_in,
            replay_max_frames=replay_max_frames,
            max_tool_tokens=max_tool_tokens,
            voice_rms_threshold=voice_rms_threshold,
            yield_null_logit_penalty=null_logit_penalty,
            force_reply_frames=force_reply_frames,
            force_min_speech_blocks=force_min_speech_blocks,
            force_result_frames=force_result_frames,
            force_yield_blocks=force_yield_blocks,
            apply_bias_window=apply_bias_window,
        )
        self.checkpoints[session_identity] = FrameCheckpoint(
            saved=copy(self.states[session_identity])
        )
        self.sync_coalesce_target()
        if system_ids and self.spec.is_hybrid_backbone:
            chunk = TimedChunk("text", 0.0, 0.0, -1, b"")
            self.states[session_identity].opening_chunk = chunk
            return chunk
        else:
            pass
        return None

    def close(self, session_identity: SessionIdentity) -> None:
        self.checkpoints.pop(session_identity, None)
        self.states.pop(session_identity, None)
        self.sync_coalesce_target()

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        """Apply session control events such as Stage 2 Talker speaking transitions."""
        state = self.states.get(session_identity)
        if state is None:
            return
        elif (
            event.format == TALKER_SPEAKING_CONTROL_FORMAT
            and isinstance(event.payload, Mapping)
            and event.payload.get("type") == TALKER_SPEAKING_CONTROL_TYPE
        ):
            raw_speaking = event.payload.get("talker_speaking")
            if isinstance(raw_speaking, bool):
                raw_reply_id = event.payload.get("reply_id")
                if isinstance(raw_reply_id, int) and not isinstance(raw_reply_id, bool):
                    reply_id: int | None = raw_reply_id
                else:
                    reply_id = None
                state.update_talker_speaking(raw_speaking, reply_id=reply_id)
            else:
                pass
        else:
            pass

    def next_frame_token_counts(
        self, state: AmphionLiveSessionState
    ) -> tuple[int, int]:
        system_tokens = len(state.system_ids) if state.position_count == 0 else 0
        replay_tokens = sum(
            int(tensor.shape[1]) for tensor in state.pending_replay_users or []
        )
        insert_tokens = sum(map(len, state.pending_inserts))
        burst_tokens = len(self.layout.header_ids) + state.max_tool_tokens + 4
        return system_tokens + replay_tokens + insert_tokens + 1, burst_tokens

    def queue_insert_if_present(
        self,
        state: AmphionLiveSessionState,
        payload_mapping: Mapping[str, JsonValue | torch.Tensor],
    ) -> bool:
        raw_insert = payload_mapping.get("insert")
        if raw_insert is None:
            return True
        elif not isinstance(raw_insert, Mapping):
            raise ValueError("insert payload must be a mapping with role and text")
        else:
            raw_role = raw_insert.get("role")
            raw_text = raw_insert.get("text")
            if not isinstance(raw_role, str) or not isinstance(raw_text, str):
                raise ValueError("insert payload requires string role and text fields")
            else:
                message_ids = self.layout.message_token_ids(raw_role, raw_text)
                frame_tokens, burst_tokens = self.next_frame_token_counts(state)
                remaining_tokens = (
                    self.context_length
                    - state.position_count
                    - frame_tokens
                    - burst_tokens
                )
                if raw_role == "tool" and len(message_ids) > remaining_tokens:
                    return False
                else:
                    state.pending_inserts.append(message_ids)
                if (
                    raw_role == "tool"
                    and state.force_result_frames > 0
                    and raw_text.startswith(("result done", "result failed"))
                ):
                    state.result_wait_frames = 0
                else:
                    pass
                state.is_idle_paused = False
                state.quiet_frames_since_reply = 0
                self.sync_coalesce_target()
                return True

    def extract_payload_mapping(
        self, payload: StagePayload
    ) -> Mapping[str, JsonValue | torch.Tensor]:
        if not isinstance(payload.data, Mapping):
            raise ValueError("Thinker stage payload.data must be a mapping")
        else:
            return payload.data

    def extract_micro_timings(
        self, payload_mapping: Mapping[str, JsonValue | torch.Tensor]
    ) -> dict[str, float]:
        raw_timings = payload_mapping.get("micro_timings")
        if not isinstance(raw_timings, Mapping):
            return {}
        else:
            timings: dict[str, float] = {}
            for metric_name, metric_value in raw_timings.items():
                if (
                    isinstance(metric_name, str)
                    and isinstance(metric_value, (int, float))
                    and not isinstance(metric_value, bool)
                ):
                    timings[metric_name] = float(metric_value)
                else:
                    pass
            return timings

    def extract_vad_flags(
        self,
        state: AmphionLiveSessionState,
        payload_mapping: Mapping[str, JsonValue | torch.Tensor],
    ) -> tuple[bool, bool]:
        block_rms = optional_float(payload_mapping, "block_rms", 0.0)
        energy_speech = block_rms >= state.voice_rms_threshold
        is_listening = optional_bool(
            payload_mapping, "is_listening_speech", energy_speech
        )
        is_talking_over = optional_bool(
            payload_mapping, "is_talking_over_speech", energy_speech
        )
        return is_listening, is_talking_over

    def record_vad_flags(
        self,
        state: AmphionLiveSessionState,
        payload_mapping: Mapping[str, JsonValue | torch.Tensor],
    ) -> None:
        is_listening, is_talking_over = self.extract_vad_flags(state, payload_mapping)
        state.block_listening.append(is_listening)
        state.block_talking_over.append(is_talking_over)

    def empty_frame_output(
        self,
        *,
        frame_index: int,
        eos: bool,
        micro_timings: dict[str, float],
        reply_finished: bool = False,
        reply_id: int | None = None,
        reply_text: str = "",
        reply_done_reason: ReplyDoneReason | None = None,
    ) -> ThinkerFramePayload:
        return {
            "frame_index": frame_index,
            "eos": eos,
            "reply_id": reply_id,
            "reply_started": False,
            "reply_forced": False,
            "speech_delay_frames": self.spec.speech_delay_frames,
            "reply_token_id": None,
            "reply_text_delta": "",
            "reply_text": reply_text,
            "reply_finished": reply_finished,
            "reply_done_reason": reply_done_reason,
            "previous_reply_finished": False,
            "previous_reply_id": None,
            "previous_reply_text": "",
            "previous_reply_done_reason": None,
            "yield_fired": False,
            "yield_prob": 0.0,
            "tool_calls": [],
            "micro_timings": micro_timings,
        }

    def early_result(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> StagePayload | None:
        assert isinstance(request_data, AmphionLiveUnitRequestData)
        if request_data.phase != "header_burst" or request_data.header_step_index != 0:
            return None
        else:
            state = request_data.session_state
            assert state is not None
        # note (yutong): An early result would miss audio or an interruption from the active turn.
        if (
            request_data.unit_eos
            or request_data.yield_fired
            or state.active_reply is not None
            or state.talker_speaking
            or self.spec.speech_delay_frames < 1
            or self.spec.header_frames != 0
        ):
            return None
        else:
            return self.result(session_identity, request_data)

    def finish_continuation(self, request_data: SGLangARRequestData) -> None:
        assert isinstance(request_data, AmphionLiveUnitRequestData)
        state = request_data.session_state
        assert state is not None and state.deferred_opening is None
        state.deferred_opening = DeferredOpening(
            reply_id=request_data.reply_id,
            forced=request_data.reply_forced,
            first_token_id=request_data.reply_token_id,
            text=request_data.reply_text,
            text_delta=request_data.reply_text_delta,
            finished=request_data.reply_finished,
            tool_calls=request_data.tool_calls,
            tool_call_error=request_data.tool_call_error,
        )

    def include_deferred_opening(
        self, state: AmphionLiveSessionState, frame: ThinkerFramePayload
    ) -> ThinkerFramePayload:
        opening = state.deferred_opening
        if opening is None:
            return frame
        else:
            state.deferred_opening = None
        if opening.tool_call_error is not None:
            logger.warning(f"Dropping tool call: {opening.tool_call_error}")
        else:
            pass
        if opening.reply_id is not None:
            frame["reply_started"] = True
            frame["reply_id"] = opening.reply_id
            frame["reply_forced"] = opening.forced
            frame["speech_delay_frames"] = self.spec.speech_delay_frames - 1
            frame["reply_token_id"] = opening.first_token_id
            delta = frame["reply_text_delta"]
            frame["reply_text_delta"] = opening.text_delta + delta
            frame["reply_text"] = frame["reply_text"] or opening.text
            if opening.finished:
                frame["reply_finished"] = True
                frame["reply_done_reason"] = "eos"
            else:
                pass
        else:
            pass
        if opening.tool_calls:
            calls = frame["tool_calls"]
            frame["tool_calls"] = [
                call.to_payload_dict() for call in opening.tool_calls
            ] + calls
        else:
            pass
        return frame

    def prepare_unit(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> ARSessionPreparation:
        state = self.states[session_identity]
        payload_mapping = self.extract_payload_mapping(payload)
        if "encoder_frame" not in payload_mapping:
            raise ValueError("Thinker stage payload missing 'encoder_frame'")
        else:
            encoder_frame = payload_mapping["encoder_frame"]
        if not self.queue_insert_if_present(state, payload_mapping):
            payload.data = {"tool_output_rejected": True}
            return ARSessionPreparation(bypass_generation=True)
        elif encoder_frame is None:
            return ARSessionPreparation(bypass_generation=True)
        else:
            pass
        if not isinstance(encoder_frame, torch.Tensor):
            raise ValueError("encoder_frame must be a torch.Tensor or None")
        else:
            pass
        can_pause = (
            state.idle_pause
            and state.deferred_opening is None
            and state.active_reply is None
            and not state.is_open
            and not state.in_header
            and not state.pending_inserts
            and not state.yield_consumed
            and state.pending_replay_users is None
        )
        previous_paused = state.is_idle_paused
        if can_pause:
            is_listening, _ = self.extract_vad_flags(state, payload_mapping)
            if is_listening:
                state.is_idle_paused = False
                state.quiet_frames_since_reply = 0
                preparation = ARSessionPreparation()
            else:
                state.quiet_frames_since_reply += 1
                if state.quiet_frames_since_reply > IDLE_PAUSE_QUIET_FRAMES:
                    state.is_idle_paused = True
                    preparation = ARSessionPreparation(bypass_generation=True)
                else:
                    preparation = ARSessionPreparation()
        else:
            state.is_idle_paused = False
            state.quiet_frames_since_reply = 0
            preparation = ARSessionPreparation()
        if state.is_idle_paused != previous_paused:
            self.sync_coalesce_target()
        else:
            pass
        return preparation

    def complete_without_generation(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> StagePayload:
        state = self.states[session_identity]
        payload_mapping = self.extract_payload_mapping(payload)
        if payload_mapping.get("tool_output_rejected"):
            return payload
        else:
            pass
        micro_timings = self.extract_micro_timings(payload_mapping)
        eos = optional_bool(payload_mapping, "eos", bool(chunk.eos))
        frame_index = (
            state.frame_index
            if eos and payload_mapping.get("encoder_frame") is None
            else optional_int(payload_mapping, "frame_index", state.frame_index)
        )
        if eos and state.active_reply is not None:
            closed_reply = state.active_reply
            state.active_reply = None
            frame = self.empty_frame_output(
                frame_index=frame_index,
                eos=True,
                micro_timings=micro_timings,
                reply_finished=True,
                reply_id=closed_reply.reply_id,
                reply_text=decode_tokens_text(self.tokenizer, closed_reply.token_ids),
                reply_done_reason="session_end",
            )
        else:
            has_audio_block = payload_mapping.get("insert") is None and not (
                eos and payload_mapping.get("encoder_frame") is None
            )
            if (
                state.is_idle_paused
                and payload_mapping.get("encoder_frame") is not None
            ):
                self.record_vad_flags(state, payload_mapping)
                state.frame_index += 1
            elif has_audio_block and payload_mapping.get("encoder_frame") is None:
                self.record_vad_flags(state, payload_mapping)
            else:
                pass
            frame = self.empty_frame_output(
                frame_index=frame_index,
                eos=eos,
                micro_timings=micro_timings,
            )
        payload.data = self.include_deferred_opening(state, frame) if eos else frame
        return payload

    @torch.inference_mode()
    def make_request(
        self, payload: StagePayload, opening_token_ids: list[int], max_new_tokens: int
    ) -> Req:
        sampling_parameters = SamplingParams(
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            ignore_eos=True,
            skip_special_tokens=False,
        )
        sampling_parameters.normalize(self.tokenizer)
        sglang_request = Req(
            payload.request_id,
            "",
            array("q", opening_token_ids),
            sampling_parameters,
            vocab_size=self.spec.vocab_size,
        )
        sglang_request.tokenizer = self.tokenizer
        sglang_request.return_hidden_states = True
        return sglang_request

    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> AmphionLiveUnitRequestData:
        unit_start_time = time.perf_counter()
        state = self.states[session_identity]
        if chunk is state.opening_chunk:
            self.checkpoints[session_identity].begin(state, chunk)
            opening_ids = [self.placeholder_token_id] * len(state.system_ids)
            if len(opening_ids) >= self.context_length:
                raise ValueError("AmphionLive system prefix exceeds context length")
            else:
                pass
            rows = fuse_system_prefix(
                self.model.get_input_embeddings(),
                self.heads,
                state.system_ids,
                state,
                self.fusion_history_frames,
            )
            state.fusion_rows.append(rows)
            state.position_count = len(opening_ids)
            state.opening_chunk = None
            return AmphionLiveUnitRequestData(
                req=self.make_request(payload, opening_ids, 1),
                input_ids=torch.tensor(opening_ids),
                max_new_tokens=1,
                input_embeds_are_projected=True,
                stage_payload=payload,
                session_state=state,
                phase="system_prefix",
                next_decode_input_token_id=self.placeholder_token_id,
            )
        else:
            pass
        spec = self.spec
        payload_mapping = self.extract_payload_mapping(payload)
        needs_system_prefill = state.position_count == 0
        system_ids = list(state.system_ids) if needs_system_prefill else []
        replay_users = state.pending_replay_users
        insert_ids = [
            token_id
            for message_ids in state.pending_inserts
            for token_id in message_ids
        ]

        new_position_count, max_burst_tokens = self.next_frame_token_counts(state)
        if (
            state.position_count + new_position_count + max_burst_tokens
            > self.context_length
        ):
            raise ContextExhaustedError(
                f"{ContextExhaustedError.CODE}: AmphionLive Thinker session reached context limit "
                f"{self.context_length}"
            )
        else:
            pass
        self.checkpoints[session_identity].begin(state, chunk)
        raw_talker_speaking = payload_mapping.get("talker_speaking")
        if isinstance(raw_talker_speaking, bool):
            raw_talker_reply_id = payload_mapping.get("talker_speaking_reply_id")
            if isinstance(raw_talker_reply_id, int) and not isinstance(
                raw_talker_reply_id, bool
            ):
                talker_reply_id: int | None = raw_talker_reply_id
            else:
                talker_reply_id = None
            state.update_talker_speaking(raw_talker_speaking, reply_id=talker_reply_id)
        else:
            pass
        raw_frame = payload_mapping.get("encoder_frame")
        assert isinstance(raw_frame, torch.Tensor)
        self.record_vad_flags(state, payload_mapping)

        state.pending_replay_users = None

        token_in = state.prev_token_id
        consumed = state.yield_consumed
        if token_in == spec.im_start_token_id:
            state.is_open = True
        else:
            pass
        is_closed_slot = (not (state.is_open or consumed)) or (
            token_in == spec.pad_token_id and not consumed
        )
        if token_in == spec.im_end_token_id or consumed:
            state.is_open = False
        else:
            pass
        pending_barge_frames = state.pending_barge_frames
        state.pending_barge_frames = None

        if state.position_count == 0:
            opening_token_ids = [self.placeholder_token_id] * new_position_count
        else:
            opening_token_ids = [self.placeholder_token_id] * (new_position_count - 1)

        prefill_plan = PendingPrefillFusionPlan(
            needs_system_prefill=needs_system_prefill,
            system_ids=system_ids,
            replay_users=replay_users,
            insert_ids=insert_ids,
            token_in=token_in,
            yield_consumed=consumed,
            is_closed_slot=is_closed_slot,
            pending_barge_frames=pending_barge_frames,
            expected_new_positions=new_position_count,
        )

        sglang_request = self.make_request(payload, opening_token_ids, max_burst_tokens)
        unit_eos = optional_bool(payload_mapping, "eos", bool(chunk.eos))
        return AmphionLiveUnitRequestData(
            req=sglang_request,
            input_ids=torch.tensor(opening_token_ids, dtype=torch.long),
            max_new_tokens=max_burst_tokens,
            input_embeds_are_projected=True,
            stage_payload=payload,
            session_state=state,
            prefill_plan=prefill_plan,
            encoder_frame=raw_frame.reshape(-1),
            frame_index=state.frame_index,
            is_closed_slot=is_closed_slot,
            yield_consumed=consumed,
            unit_eos=unit_eos,
            upstream_micro_timings=self.extract_micro_timings(payload_mapping),
            unit_start_time=unit_start_time,
        )

    def on_abort(self, session_identity: SessionIdentity, unit: SessionUnit) -> None:
        checkpoint = self.checkpoints.get(session_identity)
        if checkpoint is not None and checkpoint.chunk is unit.chunk:
            checkpoint.restore(self.states[session_identity])
        else:
            pass

    def result(
        self,
        session_identity: SessionIdentity,
        request_data: SGLangARRequestData,
    ) -> StagePayload:
        assert isinstance(request_data, AmphionLiveUnitRequestData)
        if request_data.tool_call_error is not None:
            logger.warning(f"Dropping tool call: {request_data.tool_call_error}")
        else:
            pass
        state = request_data.session_state
        assert state is not None
        payload = request_data.stage_payload
        assert payload is not None

        if request_data.phase == "system_prefix":
            self.checkpoints[session_identity].chunk = None
            payload.data = {"opened": True}
            return payload
        else:
            pass
        if request_data.unit_eos and state.active_reply is not None:
            closed_reply = state.active_reply
            state.active_reply = None
            request_data.reply_id = closed_reply.reply_id
            request_data.reply_finished = True
            request_data.reply_done_reason = "session_end"
            request_data.reply_text = decode_tokens_text(
                self.tokenizer, closed_reply.token_ids
            )
        else:
            pass

        result_time = time.perf_counter()
        thinker_step_ms = (result_time - request_data.unit_start_time) * 1000.0
        merged_timings: dict[str, float] = {
            **request_data.upstream_micro_timings,
            "audio_proj_ms": request_data.audio_proj_ms,
            "fusion_window_ms": request_data.fusion_window_ms,
            "sglang_backbone_ms": request_data.sglang_backbone_ms,
            "yield_head_ms": request_data.yield_head_ms,
            "thinker_step_ms": thinker_step_ms,
            "build_to_prefill_ms": request_data.build_to_prefill_ms,
            "sample_to_result_ms": (
                (result_time - request_data.last_sample_time) * 1000.0
                if request_data.last_sample_time is not None
                else 0.0
            ),
            "thinker_forward_steps": float(request_data.generation_steps),
        }
        frame: ThinkerFramePayload = {
            "frame_index": request_data.frame_index,
            "eos": request_data.unit_eos,
            "reply_id": request_data.reply_id,
            "reply_started": request_data.reply_started,
            "reply_forced": request_data.reply_forced,
            "speech_delay_frames": self.spec.speech_delay_frames,
            "reply_token_id": request_data.reply_token_id,
            "reply_text_delta": request_data.reply_text_delta,
            "reply_text": request_data.reply_text,
            "reply_finished": request_data.reply_finished,
            "reply_done_reason": request_data.reply_done_reason,
            "previous_reply_finished": request_data.previous_reply_finished,
            "previous_reply_id": request_data.previous_reply_id,
            "previous_reply_text": request_data.previous_reply_text,
            "previous_reply_done_reason": request_data.previous_reply_done_reason,
            "yield_fired": request_data.yield_fired,
            "yield_prob": request_data.yield_prob,
            "tool_calls": [
                parsed_call.to_payload_dict() for parsed_call in request_data.tool_calls
            ],
            "micro_timings": merged_timings,
        }
        payload.data = self.include_deferred_opening(state, frame)
        if request_data.phase != "header_burst":
            self.checkpoints[session_identity].chunk = None
        else:
            pass
        return payload
