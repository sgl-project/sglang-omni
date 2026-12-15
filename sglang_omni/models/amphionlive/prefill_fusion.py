# SPDX-License-Identifier: Apache-2.0
"""Thinker unit requests and batched prefill fusion."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import torch

from sglang_omni.models.amphionlive.frame_payloads import ReplyDoneReason
from sglang_omni.models.amphionlive.fusion import YIELD_CONTROL_SLOT, DuplexHeads
from sglang_omni.models.amphionlive.reply_text import ParsedToolCall
from sglang_omni.models.amphionlive.thinker_state import AmphionLiveSessionState
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.types import SchedulerRequest

UnitPhase = Literal[
    "frame_step",
    "system_prefix",
    "header_burst",
    "decision_word",
    "tool_burst",
    "tool_close_tail",
]


@dataclass(kw_only=True)
class PendingPrefillFusionPlan:
    """Deferred per-unit fusion inputs materialized as one batch in before_prefill."""

    needs_system_prefill: bool
    system_ids: list[int]
    replay_users: list[torch.Tensor] | None
    insert_ids: list[int]
    input_token_id: int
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
    header_embeddings: torch.Tensor | None = None
    next_decode_input_token_id: int = 0
    force_start: bool = False
    is_unit_done: bool = False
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
    yield_probability: float = 0.0
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    upstream_micro_timings: dict[str, float] = field(default_factory=dict)
    audio_projection_ms: float = 0.0
    fusion_window_ms: float = 0.0
    sglang_backbone_ms: float = 0.0
    yield_head_ms: float = 0.0
    build_to_prefill_ms: float = 0.0
    last_sample_seconds: float | None = None
    unit_start_seconds: float = field(default_factory=time.perf_counter)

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
    assert cached_positions + uncached_positions == state.position_count, (
        "AmphionLive fusion history is not aligned with session KV: "
        f"cached={cached_positions} uncached={uncached_positions} "
        f"position_count={state.position_count}"
    )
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
    assert remaining_positions == 0, "AmphionLive fusion history is incomplete"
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
                fusion_start_seconds = time.perf_counter()
                fused_system = fuse_system_prefix(
                    embed_layer, heads, plan.system_ids, state, fusion_history_frames
                )
                unit_data.fusion_window_ms += (
                    time.perf_counter() - fusion_start_seconds
                ) * 1000.0
                unit_blocks.append(fused_system)
            else:
                pass

            if plan.replay_users is not None:
                fusion_start_seconds = time.perf_counter()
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
                    time.perf_counter() - fusion_start_seconds
                ) * 1000.0
                unit_blocks.append(fused_replay[0].to(dtype=embedding_dtype))
            else:
                pass

            if plan.insert_ids:
                fusion_start_seconds = time.perf_counter()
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
                    time.perf_counter() - fusion_start_seconds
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

        fusion_start_seconds = time.perf_counter()
        batched_input_token_ids: list[list[int]] = []
        consumed_flags: list[bool] = []
        closed_flags: list[list[bool]] = []
        fusion_histories: list[torch.Tensor | None] = []
        for unit_data in pending_units:
            plan = unit_data.prefill_plan
            state = unit_data.session_state
            assert plan is not None and state is not None
            batched_input_token_ids.append([plan.input_token_id])
            consumed_flags.append(plan.yield_consumed)
            closed_flags.append([plan.is_closed_slot])
            fusion_histories.append(state.fusion_history)
        slot_text_embeddings = embed_layer(
            torch.tensor(batched_input_token_ids, dtype=torch.long, device=device)
        )
        if any(consumed_flags):
            consumed_mask = torch.tensor(
                consumed_flags, dtype=torch.bool, device=device
            )[:, None, None]
            yield_control = (
                heads.control_embedding.weight[YIELD_CONTROL_SLOT]
                .to(dtype=embedding_dtype)
                .view(1, 1, -1)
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
        batch_fusion_ms = (time.perf_counter() - fusion_start_seconds) * 1000.0

    for unit_index, unit_data in enumerate(pending_units):
        plan = unit_data.prefill_plan
        state = unit_data.session_state
        assert plan is not None and state is not None
        unit_data.encoder_frame = stacked_encoder_frames[unit_index].detach().clone()
        unit_data.audio_projection_ms += batch_audio_projection_ms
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
