# SPDX-License-Identifier: Apache-2.0
"""Omni ModelRunner hooks for dots.tts continuous latent feedback."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from sglang.srt.managers.req_types import FINISH_MATCHED_TOKEN
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch

from sglang_omni.model_runner.base import ModelRunner, PendingStep
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.dots_tts.flow_head import (
    DotsBatchedEosHandle,
    DotsFlowState,
    DotsFlowStep,
)
from sglang_omni.models.dots_tts.request_builders import (
    DotsFlowResume,
    DotsTTSSGLangRequestData,
)
from sglang_omni.models.dots_tts.tail import PinnedHostRing
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerOutput, SchedulerRequest

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import GenerationBatchResult

    from sglang_omni.models.dots_tts.sglang_model import DotsTTSSGLangModel
else:
    pass


@dataclass(eq=False)
class DotsFlowLaunchBuf:
    """The exact state objects and RNG positions owned by one launch."""

    data_rows: list[DotsTTSSGLangRequestData]
    states: list[DotsFlowState]
    rng_states: dict[int, torch.Tensor | None]
    steps: list[DotsFlowStep] = field(default_factory=list)
    eos: DotsBatchedEosHandle | None = None
    queued: list[tuple[DotsTTSSGLangRequestData, torch.Tensor]] = field(
        default_factory=list
    )


class DotsTTSModelRunner(ModelRunner[DotsTTSSGLangRequestData]):
    """Use the shared SGLang forward path and own only latent recurrence."""

    model: DotsTTSSGLangModel

    def __init__(
        self, tp_worker: ModelWorker, output_processor: SGLangOutputProcessor
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.request_data: dict[str, DotsTTSSGLangRequestData] = {}
        self.flow_lock = threading.RLock()
        self.active_launches: list[DotsFlowLaunchBuf] = []
        self.deferred_releases: dict[int, DotsFlowState] = {}
        self.token_id_ring: PinnedHostRing | None = None

    def before_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        if not requests:
            return
        else:
            pass
        self.release_retracted_flow_states()
        rows: list[torch.Tensor] = []
        materialized: list[tuple[str, DotsTTSSGLangRequestData]] = []
        try:
            for request in requests:
                data: DotsTTSSGLangRequestData = request.data
                schedule = data.generation_schedule
                if schedule is None or data.span_positions is None:
                    raise RuntimeError(
                        "dots.tts request is missing its generation schedule"
                    )
                else:
                    pass
                if data.flow_state is not None and not isinstance(
                    data.flow_state, DotsFlowResume
                ):
                    self.release_flow(data, resume=True)
                else:
                    pass
                with self.flow_lock:
                    self.request_data.pop(request.request_id, None)
                    resume = data.flow_state
                flow_state, prompt_embeddings = self.model.flow.new_request(
                    max_audio_patch_count=int(data.span_positions.numel()),
                    prompt_latents=data.state.prompt_latents,
                    speaker_embedding=data.state.speaker_embedding,
                    speaker_scale=data.state.speaker_scale,
                    rng=(
                        resume.rng_state
                        if isinstance(resume, DotsFlowResume)
                        else data.state.seed
                    ),
                )
                with self.flow_lock:
                    data.flow_state = flow_state
                    self.request_data[request.request_id] = data
                materialized.append((request.request_id, data))
                device = forward_batch.input_ids.device
                prefill_ids = schedule[:, : data.prefill_end].to(device=device)
                embeddings = self.model.get_input_embeddings()(prefill_ids).clone()
                prompt_positions = data.prompt_span_positions
                if prompt_positions is not None and prompt_positions.numel():
                    if prompt_embeddings is None:
                        raise RuntimeError(
                            "dots.tts prompt spans require prompt embeddings"
                        )
                    else:
                        pass
                    embeddings[:, prompt_positions.to(device=device), :] = (
                        prompt_embeddings.to(device=device, dtype=embeddings.dtype)
                    )
                else:
                    pass
                prefix_len = data.req.prefix_len
                req_len = data.req.extend_len
                assert prefix_len == 0, "dots.tts radix prefix reuse is disabled"
                prompt_len = embeddings.size(1)
                generated_count = req_len - prompt_len
                assert (
                    generated_count
                    == len(data.req.output_ids)
                    == len(data.decoded_latent_patches)
                ), "dots.tts re-prefill history must match generated tokens"
                request_rows = [embeddings[0]]
                if generated_count:
                    request_rows.append(
                        self.model.flow.replay_feedback(
                            flow_state,
                            data.decoded_latent_patches,
                        ).to(device=device, dtype=embeddings.dtype)
                    )
                else:
                    pass
                rows.append(torch.cat(request_rows, dim=0))
            attach_omni_prefill_inputs(
                forward_batch, OmniPrefillInputs(input_embeds=torch.cat(rows, dim=0))
            )
        except BaseException:
            for request_id, data in materialized:
                with self.flow_lock:
                    self.request_data.pop(request_id, None)
                self.release_flow(data, resume=False)
            raise

    def before_decode(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
        *,
        is_lookahead: bool = False,
    ) -> None:
        if not requests:
            return
        else:
            pass
        rows: list[torch.Tensor] = []
        for request in requests:
            queue = request.data.pending_feedback_queue
            if not queue:
                raise RuntimeError("dots.tts decode is missing its latent feedback")
            else:
                pass
            feedback = queue.popleft()
            if feedback.ndim > 1:
                feedback = feedback.reshape(-1, feedback.shape[-1])[-1]
            else:
                pass
            rows.append(feedback)
        buffer = self.model.graph_feedback_buffer
        if buffer is not None:
            # note (luojiaxuan): stack writes in forward-batch row order on the
            # same stream as the graph or eager forward. forward() reads this
            # persistent buffer directly.
            torch.stack(rows, out=buffer[: len(rows)])
        else:
            forward_batch.input_embeds = torch.stack(rows).to(
                device=forward_batch.input_ids.device,
                dtype=next(self.model.parameters()).dtype,
            )

    def requested_capture_hidden_mode_prefill(
        self, schedule_batch: ScheduleBatch | None, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        return CaptureHiddenMode.FULL

    def requested_capture_hidden_mode_decode(
        self, schedule_batch: ScheduleBatch | None, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        # note (luojiaxuan): decode runs one token per request, so FULL and LAST return the same
        # rows. The decode CUDA graph is captured with FULL (via
        # enable_return_hidden_states) and load_batch raises when a batch requests
        # more than the captured mode, so request FULL whenever the graph path is on.
        if self.model.graph_feedback_buffer is not None:
            return CaptureHiddenMode.FULL
        else:
            pass
        return CaptureHiddenMode.LAST

    def post_prefill(
        self,
        result: GenerationBatchResult | None,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        if schedule_batch is not None and schedule_batch.is_prefill_only:
            return
        else:
            pass
        if not requests:
            return
        else:
            pass
        hidden = self.hidden_states(result)
        if hidden.ndim == 3:
            hidden = hidden.reshape(-1, hidden.shape[-1])
        elif hidden.ndim != 2:
            raise RuntimeError(
                f"dots.tts expected rank-2/3 prefill hidden, got {hidden.ndim}"
            )
        else:
            pass
        offset = 0
        last_hidden: list[torch.Tensor] = []
        for request in requests:
            data: DotsTTSSGLangRequestData = request.data
            length = data.req.extend_len
            request_hidden = hidden[offset : offset + length].unsqueeze(0)
            if request_hidden.size(1) != length:
                raise RuntimeError("dots.tts prefill hidden rows are incomplete")
            else:
                pass
            schedule = (
                data.generation_schedule
                if data.flow_state is not None
                and not isinstance(data.flow_state, DotsFlowResume)
                and data.flow_state.slot is not None
                else data.generation_schedule.to(hidden.device)
            )
            self.model.flow.initialize_history(
                data.flow_state,
                hidden_states=request_hidden,
                prompt_span_positions=data.prompt_span_positions,
                audio_span_token_ids=set(data.state.audio_span_token_ids),
                generation_schedule=schedule,
                prefill_end=data.prefill_end,
                decoded_latent_patches=data.decoded_latent_patches,
            )
            last_hidden.append(request_hidden[0, -1])
            offset += length
        if offset != hidden.size(0):
            raise RuntimeError("dots.tts prefill hidden rows do not match requests")
        else:
            pass
        launch_buf = self.launch_flow_batch(
            result,
            requests,
            torch.stack(last_hidden),
            append_hidden=False,
        )
        self.resolve_flow_finish(launch_buf)

    def lookahead_eligible(self, batch: ScheduleBatch) -> bool:
        tail = self.model.flow.batched_tail
        if tail is None:
            return False
        else:
            pass
        with self.flow_lock:
            for request in batch.reqs:
                data = self.request_data.get(request.rid)
                if data is None or not data.pending_feedback_queue:
                    return False
                else:
                    state = data.flow_state
                if (
                    state is None
                    or isinstance(state, DotsFlowResume)
                    or state.slot is None
                ):
                    return False
                else:
                    slot = state.slot
                # note (0xtoward): A pending decode can overrun EOS by one patch.
                dit_end = tail.fm_sequence_lengths[slot] + 2 * tail.spec.unit_len
                encoder_end = tail.encoder_seq_len[slot] + 2 * tail.encoder_block
                if (
                    dit_end > tail.spec.dit_cache_tokens
                    or encoder_end > tail.encoder_k.size(3)
                ):
                    return False
                else:
                    pass
        return True

    def post_decode(
        self,
        result: GenerationBatchResult | None,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        launch_buf = self.post_decode_launch(result, forward_batch, requests)
        self.post_decode_resolve(
            launch_buf, result, forward_batch, schedule_batch, requests
        )

    def post_decode_launch(
        self,
        result: GenerationBatchResult | None,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> DotsFlowLaunchBuf | None:
        if not requests:
            return None
        else:
            pass
        hidden = self.hidden_states(result)
        if hidden.ndim == 3:
            hidden = hidden[:, -1]
        elif hidden.ndim != 2:
            raise RuntimeError(
                f"dots.tts expected rank-2/3 decode hidden, got {hidden.ndim}"
            )
        else:
            pass
        return self.launch_flow_batch(result, requests, hidden, append_hidden=True)

    def execute_launch(self, scheduler_output: SchedulerOutput) -> PendingStep | None:
        with self.flow_lock:
            before = len(self.active_launches)
        try:
            return super().execute_launch(scheduler_output)
        except BaseException:
            with self.flow_lock:
                while len(self.active_launches) > before:
                    self.retire_launch(self.active_launches[-1], failed=True)
            raise

    def post_decode_resolve(
        self,
        launch_buf: DotsFlowLaunchBuf | None,
        result: GenerationBatchResult | None,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        self.resolve_flow_finish(launch_buf)

    def launch_flow_batch(
        self,
        result: GenerationBatchResult,
        requests: list[SchedulerRequest],
        hidden: torch.Tensor,
        *,
        append_hidden: bool,
    ) -> DotsFlowLaunchBuf:
        data_rows: list[DotsTTSSGLangRequestData] = [
            request.data for request in requests
        ]
        flow = self.model.flow
        tail = flow.batched_tail
        with self.flow_lock:
            states = [data.flow_state for data in data_rows]
            assert all(
                state is not None and not isinstance(state, DotsFlowResume)
                for state in states
            )
            snapshots = {
                id(state): tail.slot_rng_state(state.slot) if tail is not None else None
                for state in states
            }
            launch = DotsFlowLaunchBuf(data_rows, states, snapshots)
            self.active_launches.append(launch)
        try:
            launch.steps, launch.eos = flow.decode_batch_with_eos(
                states,
                hidden_states=hidden,
                num_steps=[data.state.num_steps for data in data_rows],
                ode_methods=[data.state.ode_method for data in data_rows],
                guidance_scales=[data.state.guidance_scale for data in data_rows],
                eos_thresholds=[data.state.eos_threshold for data in data_rows],
                append_hidden=append_hidden,
            )
            token_ids = torch.tensor(
                [data.control_token_id for data in data_rows],
                dtype=torch.long,
                device="cpu",
            )
            self.stage_token_ids(result, token_ids)
            if self.token_id_ring is None:
                self.token_id_ring = PinnedHostRing(
                    max(len(token_ids), tail.spec.num_slots if tail is not None else 1),
                    torch.long,
                    hidden.device,
                )
            else:
                pass
            result.next_token_ids = self.token_id_ring.upload(token_ids)
            with self.flow_lock:
                for data, state, step in zip(
                    data_rows, states, launch.steps, strict=True
                ):
                    if data.flow_state is state:
                        feedback = step.feedback_embedding.detach()
                        data.pending_feedback_queue.append(feedback)
                        launch.queued.append((data, feedback))
                    else:
                        pass
            return launch
        except BaseException:
            self.retire_launch(launch, failed=True)
            raise

    def retire_launch(self, launch: DotsFlowLaunchBuf, *, failed: bool) -> None:
        with self.flow_lock:
            if launch in self.active_launches:
                self.active_launches.remove(launch)
            else:
                return
            try:
                if launch.eos is not None:
                    self.model.flow.retire_batched_eos(launch.eos)
                elif (
                    failed and self.device.type == "cuda" and current_platform.is_cuda()
                ):
                    torch.cuda.current_stream(self.device).synchronize()
                else:
                    pass
            finally:
                if failed:
                    for data, feedback in launch.queued:
                        queue = data.pending_feedback_queue
                        if queue and queue[-1] is feedback:
                            queue.pop()
                        else:
                            pass
                else:
                    pass
                for key in list(self.deferred_releases):
                    if any(key in other.rng_states for other in self.active_launches):
                        continue
                    else:
                        self.model.flow.release_request(self.deferred_releases.pop(key))

    def resolve_flow_finish(self, launch_buf: DotsFlowLaunchBuf | None) -> None:
        if launch_buf is None:
            return
        else:
            pass
        try:
            if launch_buf.eos is not None:
                finished_flags = self.model.flow.resolve_batched_eos(launch_buf.eos)
            else:
                finished_flags = [step.finished for step in launch_buf.steps]
            if len(finished_flags) != len(launch_buf.data_rows):
                raise RuntimeError("dots.tts batched EOS resolve size mismatch")
            else:
                pass
            with self.flow_lock:
                for data, state, step, finished in zip(
                    launch_buf.data_rows,
                    launch_buf.states,
                    launch_buf.steps,
                    finished_flags,
                    strict=True,
                ):
                    if data.flow_state is not state:
                        continue
                    elif data.req.is_retracted:
                        self.release_flow(data, resume=True)
                    elif data.req.finished():
                        data.pending_feedback_queue.clear()
                        data.latest_latent_patch = None
                    else:
                        patch = step.latent_patch.detach()
                        data.decoded_latent_patches.append(patch)
                        data.latest_latent_patch = patch if step.emit else None
                        if step.emit:
                            data.latent_patches.append(patch)
                        else:
                            pass
                        if finished:
                            data.req.finished_reason = FINISH_MATCHED_TOKEN(
                                data.control_token_id
                            )
                        else:
                            pass
        finally:
            self.retire_launch(launch_buf, failed=False)

    @staticmethod
    def hidden_states(result: GenerationBatchResult | None) -> torch.Tensor:
        hidden = (
            result.logits_output.hidden_states
            if result is not None and result.logits_output is not None
            else None
        )
        if not isinstance(hidden, torch.Tensor):
            raise RuntimeError("dots.tts SGLang forward did not return hidden states")
        else:
            pass
        return hidden

    def on_request_finished(
        self, request_id: str, req_data: DotsTTSSGLangRequestData
    ) -> None:
        with self.flow_lock:
            self.request_data.pop(request_id, None)
        self.release_flow(req_data, resume=False)

    def reset_request(self, request_id: str) -> None:
        with self.flow_lock:
            req_data = self.request_data.pop(request_id, None)
        if req_data is not None:
            self.release_flow(req_data, resume=False)
        else:
            pass

    def release_retracted_flow_states(self) -> None:
        with self.flow_lock:
            requests = list(self.request_data.values())
        for req_data in requests:
            if (
                req_data.flow_state is not None
                and not isinstance(req_data.flow_state, DotsFlowResume)
                and req_data.req.is_retracted
            ):
                self.release_flow(req_data, resume=True)
            else:
                pass

    def release_flow(self, data: DotsTTSSGLangRequestData, *, resume: bool) -> None:
        with self.flow_lock:
            state = data.flow_state
            data.pending_feedback_queue.clear()
            data.latest_latent_patch = None
            data.flow_state = None
            if state is None or isinstance(state, DotsFlowResume):
                return
            else:
                pass
            # note (0xtoward): Re-prefill must restart before the oldest uncommitted draw, even if two launches still own the slot.
            for launch in self.active_launches:
                if id(state) in launch.rng_states:
                    self.deferred_releases[id(state)] = state
                    if resume:
                        data.flow_state = DotsFlowResume(launch.rng_states[id(state)])
                    else:
                        pass
                    return
                else:
                    pass
            if resume:
                data.flow_state = DotsFlowResume(self.model.flow.suspend_request(state))
            else:
                self.model.flow.release_request(state)

    def on_shutdown(self) -> None:
        flow = self.model.flow
        with self.flow_lock:
            while self.active_launches:
                self.retire_launch(self.active_launches[-1], failed=True)
            while flow.pending_eos:
                flow.retire_batched_eos(flow.pending_eos[-1])
            for data in self.request_data.values():
                self.release_flow(data, resume=False)
            self.request_data.clear()
        if flow.batched_tail is not None:
            flow.batched_tail.log_graph_counters()
        else:
            pass


__all__ = ["DotsTTSModelRunner"]
