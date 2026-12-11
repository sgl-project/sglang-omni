# SPDX-License-Identifier: Apache-2.0
"""Omni ModelRunner hooks for dots.tts continuous latent feedback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from sglang.srt.managers.schedule_batch import FINISH_MATCHED_TOKEN, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.dots_tts.flow_head import DotsFlowState, DotsFlowStep
from sglang_omni.models.dots_tts.request_builders import (
    DotsFlowResume,
    DotsTTSSGLangRequestData,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import (
    session_projected_prefill_rows,
)
from sglang_omni.scheduling.types import SchedulerRequest

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import GenerationBatchResult

    from sglang_omni.models.dots_tts.sglang_model import DotsTTSSGLangModel
else:
    pass


@dataclass
class DotsFlowLaunchBuf:
    """Acoustic-tail launch payload; finish is applied in _resolve_flow_finish."""

    data_rows: list[DotsTTSSGLangRequestData]
    steps: list[DotsFlowStep]
    batched: bool
    finished_flags: list[bool] | None = None


def is_incremental_request(data: DotsTTSSGLangRequestData) -> bool:
    """Whether the request is one continuation unit of a streaming session."""
    return bool(getattr(data, "is_incremental_session", False))


class DotsTTSModelRunner(ModelRunner[DotsTTSSGLangRequestData]):
    """Use the shared SGLang forward path and own only latent recurrence."""

    model: DotsTTSSGLangModel

    def __init__(
        self, tp_worker: ModelWorker, output_processor: SGLangOutputProcessor
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.request_data: dict[str, DotsTTSSGLangRequestData] = {}
        self.session_flow_states: dict[str, DotsFlowState] = {}
        self.session_patch_counts: dict[str, int] = {}

    def session_flow_store(self) -> dict[str, DotsFlowState]:
        # note (yutong): runners built through object.__new__ skip __init__.
        if not hasattr(self, "session_flow_states"):
            self.session_flow_states = {}
        else:
            pass
        return self.session_flow_states

    def session_patch_count_store(self) -> dict[str, int]:
        if not hasattr(self, "session_patch_counts"):
            self.session_patch_counts = {}
        else:
            pass
        return self.session_patch_counts

    def release_session(self, session_id: str) -> None:
        """Release the flow slot a streaming session keeps across its units."""
        flow_state = self.session_flow_store().pop(session_id, None)
        self.session_patch_count_store().pop(session_id, None)
        if flow_state is not None:
            self.model.flow.release_request(flow_state)
        else:
            pass

    def before_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        del schedule_batch
        if not requests:
            return
        else:
            pass
        self.release_retracted_flow_states()
        rows: list[torch.Tensor] = []
        materialized: list[tuple[str, DotsTTSSGLangRequestData]] = []
        created_sessions: set[str] = set()
        try:
            for row_index, request in enumerate(requests):
                data: DotsTTSSGLangRequestData = request.data
                if is_incremental_request(data):
                    flow_store = self.session_flow_store()
                    patch_counts = self.session_patch_count_store()
                    flow_state = flow_store.get(data.session_id)
                    if flow_state is None:
                        flow_state, _ = self.model.flow.new_request(
                            max_audio_patch_count=int(data.max_audio_patches),
                            prompt_latents=None,
                            speaker_embedding=data.state.speaker_embedding,
                            speaker_scale=data.state.speaker_scale,
                            rng=data.state.seed,
                        )
                        flow_store[data.session_id] = flow_state
                        created_sessions.add(data.session_id)
                    else:
                        pass
                    patch_counts.setdefault(data.session_id, 0)
                    data.flow_state = flow_state
                    data.session_patch_index = patch_counts[data.session_id]
                    self.request_data[request.request_id] = data
                    materialized.append((request.request_id, data))
                    device = forward_batch.input_ids.device
                    prefix_lens = getattr(forward_batch, "extend_prefix_lens_cpu", None)
                    extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
                    if prefix_lens is not None and extend_lens is not None:
                        prefix_len = int(prefix_lens[row_index])
                        extend_len = int(extend_lens[row_index])
                    else:
                        prefix_len = int(data.req.prefix_len)
                        extend_len = int(data.req.extend_len)
                    embed_tokens = self.model.get_input_embeddings()
                    embed_dtype = next(self.model.parameters()).dtype
                    if data.session_embedding_spans:
                        rows.append(
                            session_projected_prefill_rows(
                                data,
                                embed_tokens,
                                device,
                                embed_dtype,
                                prefix_len=prefix_len,
                                extend_len=extend_len,
                            )
                        )
                    else:
                        token_ids = torch.tensor(
                            data.req.get_fill_ids()[
                                prefix_len : prefix_len + extend_len
                            ],
                            dtype=torch.long,
                            device=device,
                        )
                        rows.append(embed_tokens(token_ids).to(embed_dtype))
                    continue
                else:
                    pass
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
                    self.suspend_request_data(data)
                else:
                    pass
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
            forward_batch.input_embeds = torch.cat(rows, dim=0)
        except BaseException:
            for request_id, data in materialized:
                self.request_data.pop(request_id, None)
                if not is_incremental_request(data):
                    self.clear_request_data(data)
                elif data.session_id in created_sessions:
                    self.release_session(data.session_id)
                    data.flow_state = None
                else:
                    pass
            raise

    def before_decode(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
        *,
        is_lookahead: bool = False,
    ) -> None:
        del schedule_batch, is_lookahead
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
        del schedule_batch, requests
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

        return CaptureHiddenMode.FULL

    def requested_capture_hidden_mode_decode(
        self, schedule_batch: ScheduleBatch | None, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        del schedule_batch, requests
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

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
        if bool(getattr(schedule_batch, "is_prefill_only", False)):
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
        incremental = [is_incremental_request(request.data) for request in requests]
        if any(incremental) and not all(incremental):
            raise RuntimeError(
                "dots.tts cannot batch session units with standalone requests"
            )
        else:
            pass
        extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        offset = 0
        last_hidden: list[torch.Tensor] = []
        for row_index, request in enumerate(requests):
            data: DotsTTSSGLangRequestData = request.data
            if incremental[row_index] and extend_lens is not None:
                length = int(extend_lens[row_index])
            else:
                length = data.req.extend_len
            request_hidden = hidden[offset : offset + length].unsqueeze(0)
            if request_hidden.size(1) != length:
                raise RuntimeError("dots.tts prefill hidden rows are incomplete")
            else:
                pass
            if incremental[row_index]:
                last_hidden.append(request_hidden[0, -1])
                offset += length
                continue
            else:
                pass
            self.model.flow.initialize_history(
                data.flow_state,
                hidden_states=request_hidden,
                prompt_span_positions=data.prompt_span_positions,
                audio_span_token_ids=set(data.state.audio_span_token_ids),
                generation_schedule=data.generation_schedule.to(hidden.device),
                prefill_end=data.prefill_end,
                decoded_latent_patches=data.decoded_latent_patches,
            )
            last_hidden.append(request_hidden[0, -1])
            offset += length
        if offset != hidden.size(0):
            raise RuntimeError("dots.tts prefill hidden rows do not match requests")
        else:
            pass
        if all(incremental):
            launch_buf = self.launch_incremental_flow_batch(
                result, requests, torch.stack(last_hidden)
            )
        else:
            launch_buf = self.launch_flow_batch(
                result,
                requests,
                torch.stack(last_hidden),
                append_hidden=False,
            )
        self.resolve_flow_finish(launch_buf)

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
        del forward_batch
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
        if is_incremental_request(requests[0].data):
            if not all(is_incremental_request(request.data) for request in requests):
                raise RuntimeError(
                    "dots.tts cannot batch session units with standalone requests"
                )
            else:
                pass
            return self.launch_incremental_flow_batch(result, requests, hidden)
        else:
            pass
        return self.launch_flow_batch(result, requests, hidden, append_hidden=True)

    def post_decode_resolve(
        self,
        launch_buf: DotsFlowLaunchBuf | None,
        result: GenerationBatchResult | None,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        del result, forward_batch, schedule_batch, requests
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
        steps = self.model.flow.decode_batch(
            [data.flow_state for data in data_rows],
            hidden_states=hidden,
            num_steps=[data.state.num_steps for data in data_rows],
            ode_methods=[data.state.ode_method for data in data_rows],
            guidance_scales=[data.state.guidance_scale for data in data_rows],
            eos_thresholds=[data.state.eos_threshold for data in data_rows],
            append_hidden=append_hidden,
        )
        next_token_ids: list[int] = []
        for data, step in zip(data_rows, steps, strict=True):
            data.pending_feedback_queue.append(step.feedback_embedding.detach())
            decoded_latent = step.latent_patch.detach()
            data.decoded_latent_patches.append(decoded_latent)
            if step.emit:
                data.latest_latent_patch = decoded_latent
                data.latent_patches.append(decoded_latent)
            else:
                pass
            next_token_ids.append(data.control_token_id)
        result.next_token_ids = torch.tensor(
            next_token_ids,
            dtype=torch.long,
            device=hidden.device,
        )
        return DotsFlowLaunchBuf(
            data_rows=data_rows,
            steps=steps,
            batched=bool(self.model.flow.is_batched),
        )

    def launch_incremental_flow_batch(
        self,
        result: GenerationBatchResult,
        requests: list[SchedulerRequest],
        hidden: torch.Tensor,
    ) -> DotsFlowLaunchBuf:
        """Sample one patch per session unit, swapping in preroll patches before commit."""
        data_rows: list[DotsTTSSGLangRequestData] = [
            request.data for request in requests
        ]
        flow = self.model.flow
        eos_weight_dtype = next(flow.eos_proj.parameters()).dtype
        probabilities = (
            flow.eos_proj(hidden.to(dtype=eos_weight_dtype))
            .float()
            .softmax(dim=-1)[:, 1]
        )
        eos_prob_values = [
            float(value) for value in probabilities.detach().cpu().tolist()
        ]
        slots = [data.flow_state.slot for data in data_rows]
        if any(slot is None for slot in slots):
            raise RuntimeError("dots.tts session unit is missing its tail slot")
        else:
            pass
        if all(bool(data.pending_noise_patches) for data in data_rows):
            noise_patches = torch.stack(
                [data.pending_noise_patches.popleft() for data in data_rows]
            ).to(device=hidden.device)
        else:
            noise_patches = None
        raw_patches = flow.sample_patches(
            slots,
            hidden_states=hidden,
            noise_patches=noise_patches,
            guidance_scales=[data.state.guidance_scale for data in data_rows],
        )
        accepted_rows: list[torch.Tensor] = []
        preroll_flags: list[bool] = []
        for i, data in enumerate(data_rows):
            if not data.check_eos and data.session_patch_index < len(
                data.preroll_patches
            ):
                accepted_rows.append(
                    data.preroll_patches[data.session_patch_index]
                    .to(raw_patches[i])
                    .reshape_as(raw_patches[i])
                )
                preroll_flags.append(True)
            else:
                accepted_rows.append(raw_patches[i])
                preroll_flags.append(False)
        accepted_patches = torch.stack(accepted_rows)
        denorm_patches, feedback_embeddings = flow.commit_patches(
            slots, accepted_patches
        )
        if flow.tail is not None:
            flow.tail.note_decode_cycle()
        else:
            pass
        patch_counts = self.session_patch_count_store()
        next_token_ids: list[int] = []
        finished_flags: list[bool] = []
        for i, data in enumerate(data_rows):
            feedback_row = (
                feedback_embeddings[i]
                .detach()
                .reshape(-1)
                .to(device=hidden.device, dtype=hidden.dtype)
            )
            data.pending_feedback_queue.append(feedback_row)
            if data.decode_input_embeds is None:
                data.decode_input_embeds = []
            else:
                pass
            data.decode_input_embeds.append(feedback_row)
            denorm_patch = denorm_patches[i : i + 1].detach()
            data.decoded_latent_patches.append(denorm_patch)
            data.latent_patches.append(denorm_patch)
            data.latest_latent_patch = denorm_patch
            data.latest_patch_is_preroll = preroll_flags[i]
            data.emitted_preroll_flags.append(preroll_flags[i])
            if data.record_raw_latents:
                data.raw_latent_patches.append(raw_patches[i : i + 1].detach())
            else:
                pass
            data.session_patch_index += 1
            patch_counts[data.session_id] = data.session_patch_index
            eos_probability = eos_prob_values[i]
            data.eos_probs.append(eos_probability)
            next_token_ids.append(data.control_token_id)
            finished_flags.append(
                bool(data.check_eos)
                and eos_probability > float(data.state.eos_threshold)
            )
        result.next_token_ids = torch.tensor(
            next_token_ids,
            dtype=torch.long,
            device=hidden.device,
        )
        return DotsFlowLaunchBuf(
            data_rows=data_rows,
            steps=[],
            batched=True,
            finished_flags=finished_flags,
        )

    def resolve_flow_finish(self, launch_buf: DotsFlowLaunchBuf | None) -> None:
        if launch_buf is None:
            return
        else:
            pass
        if launch_buf.finished_flags is not None:
            finished_flags = launch_buf.finished_flags
            for data, finished in zip(
                launch_buf.data_rows, finished_flags, strict=True
            ):
                if finished:
                    data.eos_reached = True
                else:
                    pass
        elif launch_buf.batched:
            finished_flags = self.model.flow.resolve_batched_eos()
            if len(finished_flags) != len(launch_buf.data_rows):
                raise RuntimeError(
                    "dots.tts batched EOS resolve size mismatch: "
                    f"flags={len(finished_flags)} requests={len(launch_buf.data_rows)}"
                )
            else:
                pass
        else:
            finished_flags = [bool(step.finished) for step in launch_buf.steps]
        for data, finished in zip(launch_buf.data_rows, finished_flags, strict=True):
            if finished:
                data.req.finished_reason = FINISH_MATCHED_TOKEN(data.control_token_id)
            else:
                pass

    @staticmethod
    def hidden_states(result: GenerationBatchResult | None) -> torch.Tensor:
        logits_output = getattr(result, "logits_output", None)
        hidden = getattr(logits_output, "hidden_states", None)
        if hidden is None:
            hidden = getattr(result, "hidden_states", None)
        else:
            pass
        if not isinstance(hidden, torch.Tensor):
            raise RuntimeError("dots.tts SGLang forward did not return hidden states")
        else:
            pass
        return hidden

    def on_request_finished(
        self, request_id: str, req_data: DotsTTSSGLangRequestData
    ) -> None:
        self.request_data.pop(request_id, None)
        if is_incremental_request(req_data):
            req_data.pending_feedback_queue.clear()
            # note (yutong): a non-final unit keeps the session slot for the next unit.
            if req_data.eos_reached or req_data.release_flow_on_finish:
                self.release_session(req_data.session_id)
                req_data.flow_state = None
            else:
                pass
        else:
            self.clear_request_data(req_data)

    def reset_request(self, request_id: str) -> None:
        req_data = self.request_data.pop(request_id, None)
        if req_data is not None and is_incremental_request(req_data):
            req_data.pending_feedback_queue.clear()
            self.release_session(req_data.session_id)
            req_data.flow_state = None
        elif req_data is not None:
            self.clear_request_data(req_data)
        else:
            pass

    def release_retracted_flow_states(self) -> None:
        for req_data in self.request_data.values():
            if (
                not is_incremental_request(req_data)
                and req_data.flow_state is not None
                and not isinstance(req_data.flow_state, DotsFlowResume)
                and req_data.req.is_retracted
            ):
                self.suspend_request_data(req_data)
            else:
                pass

    def suspend_request_data(self, req_data: DotsTTSSGLangRequestData) -> None:
        flow_state = req_data.flow_state
        assert flow_state is not None and not isinstance(flow_state, DotsFlowResume)
        req_data.flow_state = DotsFlowResume(
            self.model.flow.suspend_request(flow_state)
        )
        req_data.pending_feedback_queue.clear()

    def clear_request_data(self, req_data: DotsTTSSGLangRequestData) -> None:
        flow_state = req_data.flow_state
        if flow_state is not None and not isinstance(flow_state, DotsFlowResume):
            self.model.flow.release_request(flow_state)
        else:
            pass
        req_data.pending_feedback_queue.clear()
        req_data.flow_state = None


__all__ = ["DotsTTSModelRunner"]
