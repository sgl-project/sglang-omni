# SPDX-License-Identifier: Apache-2.0
"""Thinker frame completion and reply payloads."""

from __future__ import annotations

import logging
import time

import torch
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.amphionlive.frame_payloads import (
    ReplyDoneReason,
    ThinkerFramePayload,
    ToolRejectionPayload,
)
from sglang_omni.models.amphionlive.json_fields import read_bool, read_int
from sglang_omni.models.amphionlive.prefill_fusion import AmphionLiveUnitRequestData
from sglang_omni.models.amphionlive.reply_text import decode_tokens_text
from sglang_omni.models.amphionlive.session_requests import FrameCheckpoint
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.models.amphionlive.thinker_state import (
    AmphionLiveSessionState,
    DeferredOpening,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionPreparation
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData

logger = logging.getLogger(__name__)

IDLE_PAUSE_QUIET_FRAMES = 37


class SessionResultsMixin:
    """Complete Thinker units and assemble frame payloads."""

    checkpoints: dict[SessionIdentity, FrameCheckpoint]
    spec: AmphionLiveSpec
    states: dict[SessionIdentity, AmphionLiveSessionState]
    tokenizer: PreTrainedTokenizerBase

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
        # note (bianyutong): An early result would miss audio or an interruption from the active turn.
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
            rejection: ToolRejectionPayload = {"tool_output_rejected": True}
            payload.data = rejection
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
        eos = read_bool(payload_mapping, "eos", bool(chunk.eos))
        frame_index = (
            state.frame_index
            if eos and payload_mapping.get("encoder_frame") is None
            else read_int(payload_mapping, "frame_index", state.frame_index)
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

        result_seconds = time.perf_counter()
        thinker_step_ms = (result_seconds - request_data.unit_start_seconds) * 1000.0
        merged_timings: dict[str, float] = {
            **request_data.upstream_micro_timings,
            "audio_proj_ms": request_data.audio_projection_ms,
            "fusion_window_ms": request_data.fusion_window_ms,
            "sglang_backbone_ms": request_data.sglang_backbone_ms,
            "yield_head_ms": request_data.yield_head_ms,
            "thinker_step_ms": thinker_step_ms,
            "build_to_prefill_ms": request_data.build_to_prefill_ms,
            "sample_to_result_ms": (
                (result_seconds - request_data.last_sample_seconds) * 1000.0
                if request_data.last_sample_seconds is not None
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
            "yield_prob": request_data.yield_probability,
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
