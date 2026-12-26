# SPDX-License-Identifier: Apache-2.0
"""Thinker frame checkpoints and request construction."""

from __future__ import annotations

from array import array
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import PreTrainedTokenizerBase

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.models.amphionlive.config import AmphionLiveWindow
from sglang_omni.models.amphionlive.frame_payloads import PerceptionFramePayload
from sglang_omni.models.amphionlive.fusion import DuplexHeads
from sglang_omni.models.amphionlive.json_fields import read_bool
from sglang_omni.models.amphionlive.prefill_fusion import (
    AmphionLiveUnitRequestData,
    PendingPrefillFusionPlan,
    fuse_system_prefix,
)
from sglang_omni.models.amphionlive.prompt_layout import SessionPromptLayout
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.models.amphionlive.thinker_backbone import AmphionLiveBackboneModel
from sglang_omni.models.amphionlive.thinker_state import (
    AmphionLiveSessionState,
    frame_decode_budget,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import SessionUnit


@dataclass(kw_only=True)
class FrameCheckpoint:
    """Reuse a shallow state snapshot and cursors into append-only histories per session."""

    saved: AmphionLiveSessionState
    chunk: TimedChunk | None = None
    fusion_row_count: int = 0
    block_count: int = 0
    frame_count: int = 0
    spare_inserts: list[list[int]] = field(default_factory=list)
    last_user: tuple[int, torch.Tensor, bool] | None = None
    evicted_user: tuple[int, torch.Tensor, bool] | None = None
    reply_token_count: int = 0
    sent_character_count: int = 0
    text_finished: bool = False
    speech_pending: bool = False
    was_yielded: bool = False

    def begin(self, state: AmphionLiveSessionState, chunk: TimedChunk) -> None:
        self.chunk = chunk
        vars(self.saved).update(vars(state))
        self.fusion_row_count = len(state.fusion_rows)
        self.block_count = len(state.block_listening)
        self.frame_count = len(state.frame_starts or [])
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
            self.sent_character_count = reply.sent_character_count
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
        if state.frame_starts is not None:
            del state.frame_starts[self.frame_count :]
        else:
            pass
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
            reply.sent_character_count = self.sent_character_count
            reply.text_finished = self.text_finished
            reply.speech_pending = self.speech_pending
            if not self.was_yielded:
                state.yielded_reply_ids.discard(reply.reply_id)
            else:
                pass
        else:
            pass
        self.chunk = None


class SessionRequestsMixin:
    """Build and roll back per-frame Thinker requests."""

    checkpoints: dict[SessionIdentity, FrameCheckpoint]
    context_length: int
    fusion_history_frames: int
    heads: DuplexHeads
    layout: SessionPromptLayout
    model: AmphionLiveBackboneModel
    placeholder_token_id: int
    spec: AmphionLiveSpec
    states: dict[SessionIdentity, AmphionLiveSessionState]
    tokenizer: PreTrainedTokenizerBase
    window: AmphionLiveWindow

    def next_frame_token_counts(
        self, state: AmphionLiveSessionState
    ) -> tuple[int, int]:
        system_tokens = len(state.system_ids) if state.position_count == 0 else 0
        replay_tokens = sum(
            int(tensor.shape[1]) for tensor in state.pending_replay_users or []
        )
        insert_tokens = sum(map(len, state.pending_inserts))
        burst_tokens = frame_decode_budget(len(self.layout.header_ids))
        return system_tokens + replay_tokens + insert_tokens + 1, burst_tokens

    def frame_budget(self, state: AmphionLiveSessionState, burst_tokens: int) -> int:
        available = self.context_length - burst_tokens
        starts = state.frame_starts
        if starts is None:
            return available - state.position_count
        else:
            remaining = (
                min(available, self.window.window_high_tokens) - state.position_count
            )
        if starts:
            return remaining + starts[-1][0] - starts[0][0]
        else:
            # note (wangzihao): The first frame must leave a slot for its successor before it becomes droppable.
            return remaining - 1

    def queue_insert_if_present(
        self,
        state: AmphionLiveSessionState,
        payload_mapping: PerceptionFramePayload,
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
                remaining_tokens = self.frame_budget(state, burst_tokens) - frame_tokens
                if raw_role == "tool" and state.frame_starts is not None:
                    # note (wangzihao): The next append must keep this entire frame, including its decode burst and carried token.
                    prefix = len(state.system_ids) if state.position_count else 0
                    remaining_tokens = min(
                        remaining_tokens,
                        self.window.window_high_tokens
                        - prefix
                        - frame_tokens
                        - burst_tokens,
                    )
                else:
                    pass
                if raw_role == "tool" and len(message_ids) > remaining_tokens:
                    return False
                elif (
                    state.frame_starts is not None
                    and len(message_ids) > remaining_tokens
                ):
                    raise ContextExhaustedError(
                        f"{ContextExhaustedError.CODE}: insert exceeds AmphionLive window"
                    )
                else:
                    state.pending_inserts.append(message_ids)
                state.is_idle_paused = False
                state.quiet_frames_since_reply = 0
                self.sync_coalesce_target()
                return True

    def record_vad_flags(
        self,
        state: AmphionLiveSessionState,
        payload_mapping: PerceptionFramePayload,
    ) -> None:
        state.block_listening.append(payload_mapping["is_listening_speech"])
        state.block_talking_over.append(payload_mapping["is_talking_over_speech"])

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
        if new_position_count > self.frame_budget(state, max_burst_tokens):
            raise ContextExhaustedError(
                f"{ContextExhaustedError.CODE}: AmphionLive Thinker cannot fit the next frame "
                "and decode burst in the available context"
            )
        else:
            pass
        self.checkpoints[session_identity].begin(state, chunk)
        raw_frame = payload_mapping.get("encoder_frame")
        assert isinstance(raw_frame, torch.Tensor)
        self.record_vad_flags(state, payload_mapping)

        state.pending_replay_users = None

        input_token_id = state.previous_token_id
        consumed = state.yield_consumed
        if input_token_id == spec.im_start_token_id:
            state.is_open = True
        else:
            pass
        is_closed_slot = (not (state.is_open or consumed)) or (
            input_token_id == spec.pad_token_id and not consumed
        )
        if input_token_id == spec.im_end_token_id or consumed:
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
            input_token_id=input_token_id,
            yield_consumed=consumed,
            is_closed_slot=is_closed_slot,
            pending_barge_frames=pending_barge_frames,
            expected_new_positions=new_position_count,
        )

        sglang_request = self.make_request(payload, opening_token_ids, max_burst_tokens)
        unit_eos = read_bool(payload_mapping, "eos", bool(chunk.eos))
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
        )

    def on_abort(self, session_identity: SessionIdentity, unit: SessionUnit) -> None:
        checkpoint = self.checkpoints.get(session_identity)
        if checkpoint is not None and checkpoint.chunk is unit.chunk:
            checkpoint.restore(self.states[session_identity])
        else:
            pass
