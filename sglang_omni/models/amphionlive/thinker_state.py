# SPDX-License-Identifier: Apache-2.0
"""Session state, unit requests and their retained fusion rows."""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import torch
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.amphionlive.fusion import DuplexHeads
from sglang_omni.models.amphionlive.spec import (
    DecodePresetSpec,
    ReplyDoneReason,
    SessionMode,
    ToolCallPayload,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.types import SchedulerRequest

DEFAULT_MAX_TOOL_TOKENS = 512
DEFAULT_VOICE_RMS_THRESHOLD = 0.02
DEFAULT_REPLAY_MAX_FRAMES = 25
RECENT_USER_HISTORY_FRAMES = 64
BARGE_IN_QUIET_TOLERANCE_FRAMES = 3
USER_RUN_QUIET_TOLERANCE_FRAMES = 1
FUNCTION_ENVELOPE_PATTERN = re.compile(r"<function=([^>]+)>(.*?)</function>", re.S)
PARAMETER_PATTERN = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.S)
IDENTIFIER_PATTERN = re.compile(r"[^\s<>]+")
UnitPhase = Literal[
    "frame_step",
    "system_prefix",
    "header_burst",
    "decision_word",
    "tool_burst",
    "tool_close_tail",
]


@dataclass(frozen=True, kw_only=True)
class ParsedToolCall:
    """Validated AmphionLive XML-style tool call."""

    name: str
    arguments: dict[str, str]
    text: str
    delegate_mode: str | None = None

    def to_payload_dict(self) -> ToolCallPayload:
        payload: ToolCallPayload = {
            "name": self.name,
            "arguments": dict(self.arguments),
            "text": self.text,
        }
        if self.delegate_mode is not None:
            payload["delegate_mode"] = self.delegate_mode
        else:
            pass
        return payload


def checked_tool_call(
    call_text: str, *, delegate_mode: str | None = None
) -> ParsedToolCall:
    """Validate a complete tool_call envelope and return a structured ParsedToolCall."""
    open_tag = "<tool_call>"
    close_tag = "</tool_call>"
    if not call_text.startswith(open_tag) or not call_text.endswith(close_tag):
        raise ValueError("Invalid generated tool call: incomplete envelope")
    else:
        pass
    envelope_body = call_text[len(open_tag) : -len(close_tag)].strip()
    match = FUNCTION_ENVELOPE_PATTERN.fullmatch(envelope_body)
    if match is None or IDENTIFIER_PATTERN.fullmatch(match.group(1).strip()) is None:
        raise ValueError("Invalid generated tool call: malformed function")
    else:
        pass
    arguments: dict[str, str] = {}
    previous_end = 0
    parameter_payload = match.group(2)
    for parameter_match in PARAMETER_PATTERN.finditer(parameter_payload):
        if parameter_payload[previous_end : parameter_match.start()].strip():
            raise ValueError("Invalid generated tool call: malformed parameters")
        else:
            pass
        parameter_name = parameter_match.group(1).strip()
        parameter_value = parameter_match.group(2)
        if (
            IDENTIFIER_PATTERN.fullmatch(parameter_name) is None
            or parameter_name in arguments
        ):
            raise ValueError(
                "Invalid generated tool call: malformed or duplicate parameter"
            )
        else:
            pass
        arguments[parameter_name] = parameter_value
        previous_end = parameter_match.end()
    if parameter_payload[previous_end:].strip():
        raise ValueError("Invalid generated tool call: malformed parameters")
    else:
        pass
    function_name = match.group(1).strip()
    resolved_delegate_mode = delegate_mode if function_name == "delegate" else None
    return ParsedToolCall(
        name=function_name,
        arguments=arguments,
        text=call_text,
        delegate_mode=resolved_delegate_mode,
    )


def decode_tokens_text(
    tokenizer: PreTrainedTokenizerBase,
    token_ids: list[int],
    *,
    keep_special: bool = False,
) -> str:
    """Decode Thinker token IDs using the checkpoint tokenizer."""
    if not token_ids:
        return ""
    else:
        return tokenizer.decode(token_ids, skip_special_tokens=not keep_special)


@dataclass(kw_only=True)
class ActiveReplyState:
    """State of the assistant reply currently open in Stage 1 Thinker."""

    reply_id: int
    start_frame: int
    token_ids: list[int] = field(default_factory=list)
    text_finished: bool = False
    sent_chars: int = 0
    speech_pending: bool = True


@dataclass(kw_only=True)
class DeferredOpening:
    reply_id: int | None
    forced: bool
    first_token_id: int | None
    text: str
    text_delta: str
    finished: bool
    tool_calls: list[ParsedToolCall]
    tool_call_error: str | None


@dataclass(kw_only=True)
class AmphionLiveSessionState:
    """Per-session 80 ms full-duplex state retained across streaming units."""

    mode: SessionMode
    decode_preset: DecodePresetSpec
    system_ids: list[int]
    prev_token_id: int
    idle_pause: bool = False
    replay_barge_in: bool = True
    replay_max_frames: int = DEFAULT_REPLAY_MAX_FRAMES
    max_tool_tokens: int = DEFAULT_MAX_TOOL_TOKENS
    voice_rms_threshold: float = DEFAULT_VOICE_RMS_THRESHOLD
    yield_null_logit_penalty: float = 0.0
    force_reply_frames: int = 0
    force_min_speech_blocks: int = 5
    force_result_frames: int = 0
    force_yield_blocks: int = 0
    apply_bias_window: bool = True
    fusion_rows: list[torch.Tensor] = field(default_factory=list)
    opening_chunk: TimedChunk | None = None
    position_count: int = 0
    fusion_history: torch.Tensor | None = None
    yield_audio_history: torch.Tensor | None = None
    frame_index: int = 0
    yield_consumed: bool = False
    is_open: bool = False
    in_header: bool = False
    reply_counter: int = 0
    active_reply: ActiveReplyState | None = None
    deferred_opening: DeferredOpening | None = None
    pending_inserts: list[list[int]] = field(default_factory=list)
    block_listening: list[bool] = field(default_factory=list)
    block_talking_over: list[bool] = field(default_factory=list)
    last_voice_frame: int | None = None
    answered: bool = True
    recent_yield_probs: list[float] = field(default_factory=list)
    yield_pending: bool = False
    yields_held: int = 0
    last_confirmed_speech: tuple[int, int] | None = None
    force_voice_blocks: int = 0
    force_speech_run: int = 0
    force_last_voice_frame: int | None = None
    result_wait_frames: int | None = None
    talk_over_run: int = 0
    talk_over_quiet: int = 0
    recent_users: deque[tuple[int, torch.Tensor, bool]] = field(
        default_factory=lambda: deque(maxlen=RECENT_USER_HISTORY_FRAMES)
    )
    pending_barge_frames: list[torch.Tensor] | None = None
    pending_replay_users: list[torch.Tensor] | None = None
    is_idle_paused: bool = False
    quiet_frames_since_reply: int = 0
    talker_speaking: bool = False
    talker_speaking_reply_id: int | None = None
    yielded_reply_ids: set[int] = field(default_factory=set)

    def update_talker_speaking(
        self,
        speaking: bool,
        *,
        reply_id: int | None = None,
    ) -> None:
        """Update Stage 2 Talker playback status and retire finished replies once silent."""
        if (
            not speaking
            and reply_id is not None
            and self.active_reply is not None
            and reply_id != self.active_reply.reply_id
        ):
            return
        else:
            pass
        self.talker_speaking = bool(speaking)
        self.talker_speaking_reply_id = reply_id
        if (
            not self.talker_speaking
            and self.active_reply is not None
            and self.active_reply.text_finished
        ):
            self.active_reply = None
        else:
            pass

    def is_reply_speaking(self) -> bool:
        """Return whether the active reply can yield while speaking or generating text."""
        return (
            self.active_reply is not None
            and self.active_reply.reply_id not in self.yielded_reply_ids
            and not self.active_reply.speech_pending
            and (self.talker_speaking or not self.active_reply.text_finished)
        )

    def is_speech_at(self, block_index: int, *, over_reply: bool = False) -> bool:
        if not 0 <= block_index < len(self.block_listening):
            return False
        elif over_reply:
            return self.block_talking_over[block_index]
        else:
            return self.block_listening[block_index]

    def is_bias_open(self, frame_index: int, user_frame_lag: int) -> bool:
        if not self.apply_bias_window:
            return True
        else:
            pass
        if self.is_speech_at(frame_index - user_frame_lag, over_reply=False):
            self.last_voice_frame = frame_index
            self.answered = False
        else:
            pass
        if self.answered or self.last_voice_frame is None:
            return False
        else:
            frames_since_voice = frame_index - self.last_voice_frame
            bias_start, bias_end = self.decode_preset.bias_window
            return bias_start <= frames_since_voice <= bias_end

    def user_speech_run(
        self, frame_index: int, user_frame_lag: int, min_user_speech_frames: int
    ) -> int:
        block_index = frame_index - user_frame_lag
        speech_run = 0
        quiet_run = 0
        while (
            0 <= block_index < len(self.block_listening)
            and speech_run < min_user_speech_frames
        ):
            if self.is_speech_at(block_index, over_reply=True):
                speech_run += 1
                quiet_run = 0
            else:
                quiet_run += 1
                if quiet_run > USER_RUN_QUIET_TOLERANCE_FRAMES:
                    break
                else:
                    pass
            block_index -= 1
        return speech_run

    def is_result_unanswered(self, frame_index: int, user_frame_lag: int) -> bool:
        if self.result_wait_frames is None:
            return False
        else:
            pass
        user_talking = self.is_speech_at(frame_index - user_frame_lag, over_reply=False)
        if (
            self.active_reply is not None
            or self.is_open
            or self.in_header
            or self.yield_consumed
            or user_talking
        ):
            self.result_wait_frames = 0
            return False
        else:
            self.result_wait_frames += 1
            return self.result_wait_frames >= self.force_result_frames

    def should_force_reply(self, frame_index: int, user_frame_lag: int) -> bool:
        if self.is_result_unanswered(frame_index, user_frame_lag):
            return True
        elif self.force_reply_frames <= 0:
            return False
        else:
            pass
        block_index = frame_index - user_frame_lag
        if self.active_reply is None and 0 <= block_index < len(self.block_listening):
            if self.is_speech_at(block_index, over_reply=False):
                self.force_speech_run += 1
                if self.force_speech_run >= self.force_min_speech_blocks:
                    self.force_voice_blocks = max(
                        self.force_voice_blocks, self.force_speech_run
                    )
                else:
                    pass
                if self.force_voice_blocks >= self.force_min_speech_blocks:
                    self.force_last_voice_frame = frame_index
                else:
                    pass
            else:
                self.force_speech_run = 0
        else:
            pass
        if (
            self.force_last_voice_frame is None
            or self.force_voice_blocks < self.force_min_speech_blocks
        ):
            return False
        elif (
            self.active_reply is not None
            or self.is_open
            or self.in_header
            or self.yield_consumed
        ):
            return False
        else:
            return frame_index - self.force_last_voice_frame >= self.force_reply_frames

    def mark_answered(self) -> None:
        self.answered = True
        self.result_wait_frames = None
        self.force_voice_blocks = 0
        self.force_last_voice_frame = None
        self.force_speech_run = 0

    def check_talked_over(
        self, frame_index: int, user_frame_lag: int, *, speaking: bool
    ) -> bool:
        if self.force_yield_blocks <= 0 or not speaking:
            self.talk_over_run = 0
            self.talk_over_quiet = 0
            return False
        else:
            pass
        if self.is_speech_at(frame_index - user_frame_lag, over_reply=True):
            self.talk_over_run += 1
            self.talk_over_quiet = 0
        else:
            self.talk_over_quiet += 1
            if self.talk_over_quiet > BARGE_IN_QUIET_TOLERANCE_FRAMES:
                self.talk_over_run = 0
                self.talk_over_quiet = 0
            else:
                pass
        return self.talk_over_run >= self.force_yield_blocks

    def collect_barge_frames(
        self, frame_index: int, user_frame_lag: int, reply: ActiveReplyState | None
    ) -> list[torch.Tensor] | None:
        if not self.replay_barge_in or reply is None:
            return None
        else:
            pass
        onset_frame: int | None = None
        quiet_frames = 0
        earliest_frame = max(
            reply.start_frame, frame_index - (RECENT_USER_HISTORY_FRAMES - 1)
        )
        for scan_frame in range(frame_index, earliest_frame - 1, -1):
            if self.is_speech_at(scan_frame - user_frame_lag, over_reply=True):
                onset_frame = scan_frame
                quiet_frames = 0
            else:
                quiet_frames += 1
                if (
                    quiet_frames > BARGE_IN_QUIET_TOLERANCE_FRAMES
                    and onset_frame is not None
                ):
                    break
                else:
                    pass
        if onset_frame is None:
            return None
        else:
            frames = [
                user_embedding
                for recorded_frame, user_embedding, was_closed in self.recent_users
                if onset_frame <= recorded_frame <= frame_index and not was_closed
            ]
            if not frames:
                return None
            else:
                return frames[-self.replay_max_frames :]

    def advance_yield_decision(
        self,
        yield_prob: float,
        *,
        speaking: bool,
        consumed: bool,
        user_run: int,
    ) -> tuple[bool, float]:
        """Return the speech-gated yield decision and its window score."""
        window_size = max(1, int(self.decode_preset.yield_window))
        if not consumed and speaking:
            self.recent_yield_probs = (self.recent_yield_probs + [float(yield_prob)])[
                -window_size:
            ]
        else:
            self.recent_yield_probs = []
        keep_probability = 1.0
        for probability in self.recent_yield_probs:
            keep_probability *= 1.0 - probability
        window_score = 1.0 - keep_probability
        fires = (
            bool(self.recent_yield_probs)
            and window_score >= self.decode_preset.yield_threshold
        )

        min_speech_frames = int(self.decode_preset.min_user_speech_frames)
        if min_speech_frames > 0:
            confirmed = user_run >= min_speech_frames
            grace_frames = int(self.decode_preset.yield_speech_grace_frames)
            if grace_frames > 0:
                if not speaking or consumed:
                    self.last_confirmed_speech = None
                elif confirmed and self.active_reply is not None:
                    self.last_confirmed_speech = (
                        self.active_reply.reply_id,
                        self.frame_index,
                    )
                elif (
                    fires
                    and self.last_confirmed_speech is not None
                    and self.active_reply is not None
                ):
                    recorded_reply_id, recorded_frame = self.last_confirmed_speech
                    confirmed = (
                        recorded_reply_id == self.active_reply.reply_id
                        and 0 < self.frame_index - recorded_frame <= grace_frames
                    )
                else:
                    pass
            else:
                pass

            if not speaking or consumed:
                self.yield_pending = False
            elif fires or self.yield_pending:
                if confirmed:
                    fires = True
                    self.yield_pending = False
                else:
                    self.yields_held += int(fires)
                    fires = False
                    self.yield_pending = user_run > 0
            else:
                pass
        else:
            pass
        return fires, window_score


@dataclass(kw_only=True)
class PendingPrefillFusionPlan:
    """Deferred per-unit fusion inputs materialized as one batch in before_prefill."""

    needs_system_prefill: bool
    system_ids: list[int]
    replay_users: list[torch.Tensor] | None
    insert_ids: list[int]
    token_in: int
    yield_consumed: bool
    is_closed_slot: bool
    pending_barge_frames: list[torch.Tensor] | None
    expected_new_positions: int
    is_materialized: bool = False


@dataclass
class AmphionLiveUnitRequestData(SGLangARRequestData):
    """Per-frame SGLang AR request state and structured output fields for Stage 1."""

    session_state: AmphionLiveSessionState | None = None
    prefill_plan: PendingPrefillFusionPlan | None = None
    encoder_frame: torch.Tensor | None = None
    frame_index: int = 0
    is_closed_slot: bool = True
    yield_consumed: bool = False
    unit_eos: bool = False
    phase: UnitPhase = "frame_step"
    header_step_index: int = 0
    header_embeds: torch.Tensor | None = None
    next_decode_input_token_id: int = 0
    force_start: bool = False
    is_unit_done: bool = False
    final_frame_token_id: int = 0
    tool_call_tokens: list[int] = field(default_factory=list)
    tool_call_error: str | None = None
    reply_id: int | None = None
    reply_started: bool = False
    reply_forced: bool = False
    reply_token_id: int | None = None
    reply_text_delta: str = ""
    reply_text: str = ""
    reply_finished: bool = False
    reply_done_reason: ReplyDoneReason | None = None
    previous_reply_finished: bool = False
    previous_reply_id: int | None = None
    previous_reply_text: str = ""
    previous_reply_done_reason: ReplyDoneReason | None = None
    yield_fired: bool = False
    yield_prob: float = 0.0
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    upstream_micro_timings: dict[str, float] = field(default_factory=dict)
    audio_proj_ms: float = 0.0
    fusion_window_ms: float = 0.0
    sglang_backbone_ms: float = 0.0
    yield_head_ms: float = 0.0
    build_to_prefill_ms: float = 0.0
    last_sample_time: float | None = None
    unit_start_time: float = field(default_factory=time.perf_counter)

    def start_tool_burst(self, opening_token_id: int) -> None:
        self.phase = "tool_burst"
        self.tool_call_tokens = [opening_token_id]
        self.next_decode_input_token_id = opening_token_id


def extract_unit_request_data(
    scheduler_request: SchedulerRequest,
) -> AmphionLiveUnitRequestData:
    request_data = scheduler_request.data
    assert isinstance(request_data, AmphionLiveUnitRequestData)
    return request_data


def slice_fusion_suffix(
    state: AmphionLiveSessionState,
    cached_positions: int,
    uncached_positions: int,
) -> list[torch.Tensor]:
    """Slice the exact trailing uncached fusion rows aligned with session KV."""
    if cached_positions + uncached_positions != state.position_count:
        raise RuntimeError(
            "AmphionLive fusion history is not aligned with session KV: "
            f"cached={cached_positions} uncached={uncached_positions} "
            f"position_count={state.position_count}"
        )
    else:
        pass
    remaining_positions = uncached_positions
    suffix_blocks: list[torch.Tensor] = []
    for block in reversed(state.fusion_rows):
        take_positions = min(remaining_positions, int(block.shape[0]))
        suffix_blocks.append(block[-take_positions:])
        remaining_positions -= take_positions
        if remaining_positions == 0:
            break
        else:
            pass
    if remaining_positions != 0:
        raise RuntimeError("AmphionLive fusion history is incomplete")
    else:
        suffix_blocks.reverse()
        return suffix_blocks


def fuse_system_prefix(
    embed_layer: torch.nn.Embedding,
    heads: DuplexHeads,
    system_ids: list[int],
    state: AmphionLiveSessionState,
    fusion_history_frames: int,
) -> torch.Tensor:
    device = embed_layer.weight.device
    with (
        torch.inference_mode(),
        torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        system_tensor = torch.tensor([system_ids], dtype=torch.long, device=device)
        system_embeddings = embed_layer(system_tensor)
        fused_system, projected_system = heads.fusion(
            system_embeddings,
            torch.zeros_like(system_embeddings),
            torch.zeros((1, len(system_ids)), dtype=torch.bool, device=device),
            history=None,
        )
        append_fusion_history(state, projected_system, fusion_history_frames)
        return fused_system[0].to(dtype=embed_layer.weight.dtype)


@torch.inference_mode()
def materialize_prefill_fusion_batch(
    units: list[AmphionLiveUnitRequestData],
    *,
    embed_layer: torch.nn.Embedding,
    heads: DuplexHeads,
    pad_token_id: int,
    fusion_history_frames: int,
) -> None:
    """Materialize deferred audio_proj and UserChannelFusion rows as one batch across sessions."""
    pending_units = [
        unit_data
        for unit_data in units
        if unit_data.prefill_plan is not None
        and not unit_data.prefill_plan.is_materialized
    ]
    if not pending_units:
        return
    else:
        pass
    device = embed_layer.weight.device
    embedding_dtype = embed_layer.weight.dtype
    prefix_blocks_per_unit: list[list[torch.Tensor]] = [[] for _ in pending_units]
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        for unit_index, unit_data in enumerate(pending_units):
            plan = unit_data.prefill_plan
            state = unit_data.session_state
            assert plan is not None and state is not None
            unit_blocks = prefix_blocks_per_unit[unit_index]
            if plan.needs_system_prefill:
                fusion_start = time.perf_counter()
                fused_system = fuse_system_prefix(
                    embed_layer, heads, plan.system_ids, state, fusion_history_frames
                )
                unit_data.fusion_window_ms += (
                    time.perf_counter() - fusion_start
                ) * 1000.0
                unit_blocks.append(fused_system)
            else:
                pass

            if plan.replay_users is not None:
                fusion_start = time.perf_counter()
                replay_users = torch.cat(plan.replay_users, dim=1)
                replay_length = int(replay_users.shape[1])
                replay_pads = embed_layer(
                    torch.full(
                        (1, replay_length),
                        pad_token_id,
                        dtype=torch.long,
                        device=device,
                    )
                )
                fused_replay, projected_replay = heads.fusion(
                    replay_pads,
                    replay_users.to(device=device, dtype=embedding_dtype),
                    torch.ones((1, replay_length), dtype=torch.bool, device=device),
                    history=state.fusion_history,
                )
                append_fusion_history(state, projected_replay, fusion_history_frames)
                unit_data.fusion_window_ms += (
                    time.perf_counter() - fusion_start
                ) * 1000.0
                unit_blocks.append(fused_replay[0].to(dtype=embedding_dtype))
            else:
                pass

            if plan.insert_ids:
                fusion_start = time.perf_counter()
                insert_embeddings = embed_layer(
                    torch.tensor([plan.insert_ids], dtype=torch.long, device=device)
                )
                fused_inserts, projected_inserts = heads.fusion(
                    insert_embeddings,
                    torch.zeros_like(insert_embeddings),
                    torch.zeros(
                        (1, len(plan.insert_ids)), dtype=torch.bool, device=device
                    ),
                    history=state.fusion_history,
                )
                append_fusion_history(state, projected_inserts, fusion_history_frames)
                unit_data.fusion_window_ms += (
                    time.perf_counter() - fusion_start
                ) * 1000.0
                unit_blocks.append(fused_inserts[0].to(dtype=embedding_dtype))
            else:
                pass

        projection_start_seconds = time.perf_counter()
        raw_encoder_frames: list[torch.Tensor] = []
        for unit_data in pending_units:
            assert unit_data.encoder_frame is not None
            raw_encoder_frames.append(unit_data.encoder_frame.reshape(-1))
        stacked_encoder_frames = torch.stack(raw_encoder_frames, dim=0).to(
            device=device, dtype=torch.float32
        )
        projected_user_embeddings = (
            heads.project_user(stacked_encoder_frames)
            .to(dtype=embedding_dtype)
            .unsqueeze(1)
        )
        batch_audio_projection_ms = (
            time.perf_counter() - projection_start_seconds
        ) * 1000.0

        fusion_start = time.perf_counter()
        token_in_values: list[list[int]] = []
        consumed_flags: list[bool] = []
        closed_flags: list[list[bool]] = []
        fusion_histories: list[torch.Tensor | None] = []
        for unit_data in pending_units:
            plan = unit_data.prefill_plan
            state = unit_data.session_state
            assert plan is not None and state is not None
            token_in_values.append([plan.token_in])
            consumed_flags.append(plan.yield_consumed)
            closed_flags.append([plan.is_closed_slot])
            fusion_histories.append(state.fusion_history)
        slot_text_embeddings = embed_layer(
            torch.tensor(token_in_values, dtype=torch.long, device=device)
        )
        if any(consumed_flags):
            consumed_mask = torch.tensor(
                consumed_flags, dtype=torch.bool, device=device
            )[:, None, None]
            yield_control = heads.yield_control_embedding(embedding_dtype).view(
                1, 1, -1
            )
            slot_text_embeddings = torch.where(
                consumed_mask, yield_control, slot_text_embeddings
            )
        else:
            pass
        closed_mask_tensor = torch.tensor(closed_flags, dtype=torch.bool, device=device)
        fused_slots, projected_slots = heads.fusion.forward_batched_histories(
            slot_text_embeddings,
            projected_user_embeddings,
            closed_mask_tensor,
            fusion_histories,
        )
        fused_slot_embeddings = fused_slots.to(dtype=embedding_dtype).detach()
        projected_slots_detached = projected_slots.detach()
        projected_users_detached = projected_user_embeddings.detach()
        batch_fusion_ms = (time.perf_counter() - fusion_start) * 1000.0

    for unit_index, unit_data in enumerate(pending_units):
        plan = unit_data.prefill_plan
        state = unit_data.session_state
        assert plan is not None and state is not None
        unit_data.encoder_frame = stacked_encoder_frames[unit_index].detach().clone()
        unit_data.audio_proj_ms += batch_audio_projection_ms
        unit_data.fusion_window_ms += batch_fusion_ms
        append_fusion_history(
            state,
            projected_slots_detached[unit_index : unit_index + 1].clone(),
            fusion_history_frames,
        )
        slot_row = fused_slot_embeddings[unit_index].clone()
        unit_blocks = prefix_blocks_per_unit[unit_index]
        if unit_blocks:
            unit_blocks.append(slot_row)
            new_fusion_rows = torch.cat(unit_blocks, dim=0).detach()
        else:
            new_fusion_rows = slot_row
        assert int(new_fusion_rows.shape[0]) == plan.expected_new_positions
        state.fusion_rows.append(new_fusion_rows)
        state.position_count += plan.expected_new_positions
        if state.replay_barge_in:
            slot_user_embedding = projected_users_detached[
                unit_index : unit_index + 1
            ].clone()
            state.recent_users.append(
                (unit_data.frame_index, slot_user_embedding, plan.is_closed_slot)
            )
            if plan.yield_consumed and plan.pending_barge_frames is not None:
                state.pending_replay_users = [
                    *plan.pending_barge_frames,
                    slot_user_embedding,
                ]
            else:
                pass
        else:
            pass
        plan.is_materialized = True


def append_fusion_history(
    state: AmphionLiveSessionState,
    projected_step: torch.Tensor,
    max_history_frames: int,
) -> None:
    """Append projected fusion frames and retain the causal lookback tail."""
    if max_history_frames <= 0:
        state.fusion_history = None
    elif state.fusion_history is None:
        state.fusion_history = projected_step[:, -max_history_frames:].detach()
    else:
        combined = torch.cat([state.fusion_history, projected_step], dim=1)
        state.fusion_history = combined[:, -max_history_frames:].detach()


def advance_reply_text(
    tokenizer: PreTrainedTokenizerBase, reply: ActiveReplyState
) -> tuple[str, str]:
    """Incrementally decode reply tokens without splitting multi-byte UTF-8 characters."""
    full_text = decode_tokens_text(tokenizer, reply.token_ids, keep_special=False)
    if len(full_text) > reply.sent_chars and not full_text.endswith("\ufffd"):
        delta = full_text[reply.sent_chars :]
        reply.sent_chars = len(full_text)
        return delta, full_text
    else:
        return "", full_text
