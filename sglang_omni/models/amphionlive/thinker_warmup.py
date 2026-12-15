# SPDX-License-Identifier: Apache-2.0
"""Thinker scheduler warmup and replay preparation."""

from __future__ import annotations

import torch
from sglang.srt.managers.scheduler import GenerationBatchResult

from sglang_omni.models.amphionlive.frame_payloads import FRAME_DURATION_MS
from sglang_omni.models.amphionlive.prefill_fusion import AmphionLiveUnitRequestData
from sglang_omni.models.amphionlive.session_adapters import AmphionLiveThinkerAdapter
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.models.amphionlive.thinker_state import (
    RECENT_USER_HISTORY_FRAMES,
    AmphionLiveSessionState,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, SessionOperation, TimedChunk
from sglang_omni.scheduling.omni_scheduler import OmniScheduler

DEFAULT_OPENING_SYSTEM_TOKENS = 24


class ThinkerWarmupMixin:
    """Warm up Thinker sessions and replay batches."""

    adapter: AmphionLiveThinkerAdapter
    max_open_sessions: int
    spec: AmphionLiveSpec

    def prepare_warmup_replay(
        self,
        state: AmphionLiveSessionState,
        replay_frames: int,
        max_input_tokens: int,
    ) -> bool:
        """Stop before the next replay exceeds the session context or scheduler KV limit."""
        frame_tokens, burst_tokens = self.adapter.next_frame_token_counts(state)
        positions = state.position_count + replay_frames + frame_tokens
        if (
            positions + burst_tokens > self.adapter.context_length
            or positions >= max_input_tokens
        ):
            return False
        else:
            _, embedding, _ = state.recent_users[-1]
            state.pending_replay_users = [embedding] * replay_frames
            return True

    @torch.inference_mode()
    def warm_up_sessions(
        self, scheduler: OmniScheduler[AmphionLiveUnitRequestData]
    ) -> None:
        bridge = scheduler.session_bridge
        assert bridge is not None
        frame = torch.zeros(self.spec.encoder_dim)
        for batch_size in range(1, min(2, self.max_open_sessions) + 1):
            identities = [
                SessionIdentity(f"thinker-warmup-{batch_size}-{row}")
                for row in range(batch_size)
            ]
            request = OmniRequest(
                inputs=None,
                params={
                    "system_ids": [self.spec.pad_token_id]
                    * DEFAULT_OPENING_SYSTEM_TOKENS
                },
            )
            try:
                for identity in identities:
                    bridge.apply_operation(
                        StagePayload(identity.id, request, None),
                        SessionOperation("open", identity, ("thinker",)),
                    )
                warm_replay = self.spec.is_hybrid_backbone and batch_size == 1
                # note (bianyutong): Replay can include the entire history plus the yield slot before the current frame.
                warmup_frames = RECENT_USER_HISTORY_FRAMES + 2 if warm_replay else 2
                for sequence in range(
                    -1 if self.spec.is_hybrid_backbone else 0, warmup_frames
                ):
                    if sequence >= 2 and not self.prepare_warmup_replay(
                        self.adapter.states[identities[0]],
                        sequence,
                        scheduler.max_req_input_len,
                    ):
                        break
                    else:
                        pass
                    chunk = TimedChunk(
                        "audio",
                        sequence * FRAME_DURATION_MS,
                        FRAME_DURATION_MS,
                        sequence,
                        b"",
                        "pcm16",
                    )
                    for identity in identities:
                        payload = StagePayload(
                            f"{identity.id}-{sequence}",
                            request,
                            {"encoder_frame": frame},
                        )
                        if sequence < 0:
                            payload.request_id = identity.id
                            opening_unit = bridge.units_by_request_id[identity.id]
                            unit_request = self.adapter.build(
                                identity, opening_unit.chunk, payload
                            )
                            scheduler.enqueue_built_request(
                                payload, False, unit_request
                            )
                            continue
                        else:
                            pass
                        unit = bridge.accept(
                            payload,
                            SessionOperation("append", identity, ("thinker",), chunk),
                        )
                        bridge.prepare_unit(unit, payload)
                        unit_request = self.adapter.build(identity, chunk, payload)
                        unit_request.req.sampling_params.max_new_tokens = 1
                        scheduler.enqueue_built_request(payload, False, unit_request)
                    batch = scheduler.get_next_batch_to_run()
                    if batch is None or len(batch.reqs) != batch_size:
                        raise RuntimeError(
                            f"Thinker warmup could not schedule batch of {batch_size}"
                        )
                    else:
                        scheduler.cur_batch = batch
                    result = scheduler.run_batch(batch)
                    if not isinstance(result, GenerationBatchResult):
                        raise RuntimeError("Thinker warmup forward failed")
                    else:
                        scheduler.process_batch_result(batch, result)
                    scheduler.last_batch = batch
                    completed = set()
                    while not scheduler.outbox.empty():
                        message = scheduler.outbox.get_nowait()
                        if message.type == "error":
                            raise RuntimeError(f"Thinker warmup failed: {message.data}")
                        elif message.type == "result":
                            completed.add(message.request_id)
                        else:
                            pass
                    if completed != {
                        (identity.id if sequence < 0 else f"{identity.id}-{sequence}")
                        for identity in identities
                    }:
                        raise RuntimeError(
                            "Thinker warmup did not finish all session units"
                        )
                    else:
                        for request_id in completed:
                            scheduler.completed_request_ids.pop(request_id, None)
                if scheduler.get_next_batch_to_run() is not None:
                    raise RuntimeError("Unexpected pending batch after Thinker warmup")
                else:
                    scheduler.last_batch = scheduler.cur_batch = None
            finally:
                bridge.close_open_sessions()
