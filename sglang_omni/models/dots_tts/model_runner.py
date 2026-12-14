# SPDX-License-Identifier: Apache-2.0
"""Omni ModelRunner hooks for dots.tts continuous latent feedback."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from sglang.srt.managers.schedule_batch import FINISH_MATCHED_TOKEN, ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
    get_omni_prefill_inputs,
)
from sglang_omni.models.dots_tts.flow_head import DotsFlowState, DotsFlowStep
from sglang_omni.models.dots_tts.request_builders import (
    DotsFlowResume,
    DotsTTSSGLangRequestData,
)
from sglang_omni.models.dots_tts.sglang_model import DotsTTSSGLangModel
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import splice_embedding_spans
from sglang_omni.scheduling.types import SchedulerRequest


@dataclass
class DotsFlowLaunchBuf:
    """Acoustic-tail launch payload; finish is applied in resolve_flow_finish."""

    data_rows: list[DotsTTSSGLangRequestData]
    steps: list[DotsFlowStep]
    batched: bool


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

    def release_session(self, session_id: str) -> None:
        """Release the flow slot a streaming session keeps across its units."""
        flow_state = self.session_flow_states.pop(session_id, None)
        self.session_patch_counts.pop(session_id, None)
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
        if not requests:
            return
        else:
            pass
        self.release_retracted_flow_states()
        rows: list[torch.Tensor] = []
        materialized: list[tuple[str, DotsTTSSGLangRequestData]] = []
        created_sessions: set[str] = set()
        token_offset = 0
        try:
            for row_index, request in enumerate(requests):
                data: DotsTTSSGLangRequestData = request.data
                if data.is_incremental_session:
                    flow_state = self.session_flow_states.get(data.session_id)
                    if flow_state is None:
                        flow_state, _ = self.model.flow.new_batched_request(
                            prompt_latents=None,
                            speaker_embedding=data.state.speaker_embedding,
                            speaker_scale=data.state.speaker_scale,
                            rng=data.state.seed,
                        )
                        self.session_flow_states[data.session_id] = flow_state
                        created_sessions.add(data.session_id)
                    else:
                        pass
                    data.flow_state = flow_state
                    data.session_patch_index = self.session_patch_counts.setdefault(
                        data.session_id, 0
                    )
                    self.request_data[request.request_id] = data
                    materialized.append((request.request_id, data))
                    prefix_len = forward_batch.extend_prefix_lens_cpu[row_index]
                    extend_len = forward_batch.extend_seq_lens_cpu[row_index]
                    window_ids = forward_batch.input_ids[
                        token_offset : token_offset + extend_len
                    ]
                    token_offset += extend_len
                    spans = data.session_embedding_spans
                    if (
                        spans
                        and spans[-1].start == prefix_len
                        and spans[-1].end == prefix_len + extend_len
                    ):
                        rows.append(
                            spans[-1].input_embeds.to(
                                device=window_ids.device,
                                dtype=next(self.model.parameters()).dtype,
                            )
                        )
                        continue
                    else:
                        pass
                    if prefix_len and extend_len <= 2:
                        # note (yutong): dots feedback spans are appended in token order.
                        first = len(spans)
                        while first and spans[first - 1].end > prefix_len:
                            first -= 1
                        spans = spans[first:]
                    else:
                        pass
                    # Talker control IDs are in-vocabulary; overwrite feedback rows without a device-side coverage check.
                    embeddings = self.model.get_input_embeddings()(window_ids)
                    rows.append(splice_embedding_spans(embeddings, prefix_len, spans))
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
            attach_omni_prefill_inputs(
                forward_batch, OmniPrefillInputs(input_embeds=torch.cat(rows, dim=0))
            )
        except BaseException:
            for request_id, data in materialized:
                self.request_data.pop(request_id, None)
                if not data.is_incremental_session:
                    self.clear_request_data(data)
                elif data.session_id in created_sessions:
                    self.release_session(data.session_id)
                    data.flow_state = None
                else:
                    pass
            raise

    def custom_prefill_forward(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult | None:
        """Replay retained single-token repeats and two-token pushes in causal order."""
        if (
            not requests
            or not all(request.data.is_incremental_session for request in requests)
            or forward_batch is None
            or forward_batch.forward_mode != ForwardMode.EXTEND
        ):
            return None
        else:
            pass
        lengths = forward_batch.extend_seq_lens_cpu
        prefixes = forward_batch.extend_prefix_lens_cpu
        buffer = self.model.graph_feedback_buffer
        model_runner = self.tp_worker.model_runner
        graph = model_runner.decode_cuda_graph_runner
        if (
            buffer is None
            or graph is None
            or not lengths
            or not prefixes
            or not all(prefix > 0 for prefix in prefixes)
            or not all(length == lengths[0] for length in lengths)
            or lengths[0] not in (1, 2)
            or forward_batch.global_num_tokens_cpu is not None
            or forward_batch.batch_size > buffer.shape[0]
        ):
            return None
        else:
            pass
        width = lengths[0]
        batch_size = forward_batch.batch_size
        prefill_inputs = get_omni_prefill_inputs(forward_batch)
        assert prefill_inputs is not None
        embeddings = prefill_inputs.input_embeds
        virtual_slots = forward_batch.out_cache_loc_virtual
        if virtual_slots is None:
            virtual_slots = forward_batch.out_cache_loc
        else:
            pass
        packed_hidden = None
        for column in range(width):
            remaining = width - column - 1
            sequence_lengths = forward_batch.seq_lens
            sequence_lengths_cpu = forward_batch.seq_lens_cpu
            if remaining:
                sequence_lengths = sequence_lengths - remaining
                if sequence_lengths_cpu is not None:
                    sequence_lengths_cpu = sequence_lengths_cpu - remaining
                else:
                    pass
            else:
                pass
            decode = ForwardBatch(
                forward_mode=ForwardMode.DECODE,
                batch_size=batch_size,
                input_ids=forward_batch.input_ids[column::width],
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=sequence_lengths,
                seq_lens_cpu=sequence_lengths_cpu,
                seq_lens_sum=sum(prefixes) + (column + 1) * batch_size,
                max_seq_len_host=max(prefixes) + column + 1,
                out_cache_loc=virtual_slots[column::width],
                positions=forward_batch.positions[column::width],
                capture_hidden_mode=forward_batch.capture_hidden_mode,
                global_num_token_non_padded_cpu=batch_size,
            )
            if column == 0 and not graph.can_run_graph(decode):
                return None
            else:
                pass
            runner_ids = model_runner.runner_ids
            runner_ids.own_plan(decode).bind(decode, runner_ids)
            buffer[:batch_size].copy_(embeddings[column::width])
            result = self.tp_worker.forward_batch_generation(decode)
            if width == 1:
                return result
            else:
                # Preserve row-major prefill output before the next replay overwrites the graph buffer.
                hidden = self.hidden_states(result)
                if packed_hidden is None:
                    packed_hidden = hidden.new_empty(
                        (batch_size * width, *hidden.shape[1:])
                    )
                else:
                    pass
                packed_hidden[column::width].copy_(hidden)
        result.logits_output.hidden_states = packed_hidden
        return result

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
        incremental = [request.data.is_incremental_session for request in requests]
        if any(incremental) and not all(incremental):
            raise ValueError(
                "dots.tts cannot batch session units with standalone requests"
            )
        else:
            pass
        offset = 0
        last_hidden: list[torch.Tensor] = []
        for row_index, request in enumerate(requests):
            data: DotsTTSSGLangRequestData = request.data
            if incremental[row_index]:
                length = forward_batch.extend_seq_lens_cpu[row_index]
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
        is_session_flags = [request.data.is_incremental_session for request in requests]
        if any(is_session_flags) and not all(is_session_flags):
            raise ValueError(
                "dots.tts cannot batch session units with standalone requests"
            )
        elif all(is_session_flags):
            return self.launch_incremental_flow_batch(result, requests, hidden)
        else:
            return self.launch_flow_batch(result, requests, hidden, append_hidden=True)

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
        steps = self.model.flow.decode_batch(
            [patch_request.flow_state for patch_request in data_rows],
            hidden_states=hidden,
            num_steps=[patch_request.state.num_steps for patch_request in data_rows],
            ode_methods=[patch_request.state.ode_method for patch_request in data_rows],
            guidance_scales=[
                patch_request.state.guidance_scale for patch_request in data_rows
            ],
            eos_thresholds=[
                patch_request.state.eos_threshold for patch_request in data_rows
            ],
            append_hidden=append_hidden,
        )
        try:
            next_token_ids: list[int] = []
            for patch_request, step in zip(data_rows, steps, strict=True):
                patch_request.pending_feedback_queue.append(
                    step.feedback_embedding.detach()
                )
                decoded_latent = step.latent_patch.detach()
                patch_request.decoded_latent_patches.append(decoded_latent)
                if step.emit:
                    patch_request.latest_latent_patch = decoded_latent
                    patch_request.latent_patches.append(decoded_latent)
                else:
                    pass
                next_token_ids.append(patch_request.control_token_id)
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
        except BaseException:
            if self.model.flow.is_batched:
                self.model.flow.discard_batched_eos()
            else:
                pass
            raise

    def launch_incremental_flow_batch(
        self,
        result: GenerationBatchResult,
        requests: list[SchedulerRequest],
        hidden: torch.Tensor,
    ) -> DotsFlowLaunchBuf | None:
        """Sample one patch per session unit, swapping in preroll patches before commit."""
        data_rows: list[DotsTTSSGLangRequestData] = [
            request.data for request in requests
        ]
        flow = self.model.flow
        slots: list[int] = []
        for patch_request in data_rows:
            if (
                patch_request.flow_state is None
                or isinstance(patch_request.flow_state, DotsFlowResume)
                or patch_request.flow_state.slot is None
            ):
                raise RuntimeError("dots.tts session unit is missing its tail slot")
            else:
                slots.append(patch_request.flow_state.slot)
        flow.check_batched_eos_available()
        check_eos = any(patch_request.check_eos for patch_request in data_rows)
        if check_eos:
            eos_weight_dtype = next(flow.eos_proj.parameters()).dtype
            probabilities = (
                flow.eos_proj(hidden.to(dtype=eos_weight_dtype))
                .float()
                .softmax(dim=-1)[:, 1]
            )
            thresholds = torch.tensor(
                [
                    (
                        patch_request.state.eos_threshold
                        if patch_request.check_eos
                        else 1.0
                    )
                    for patch_request in data_rows
                ],
                dtype=probabilities.dtype,
                device="cpu",
            ).to(probabilities.device, non_blocking=True)
            flow.stage_batched_eos(probabilities.gt(thresholds))
        else:
            pass
        try:
            preroll_patches = {
                i: patch_request.preroll_patches[patch_request.session_patch_index]
                for i, patch_request in enumerate(data_rows)
                if not patch_request.check_eos
                and patch_request.session_patch_index
                < len(patch_request.preroll_patches)
            }
            accepted_patches = flow.sample_patches(
                slots,
                hidden_states=hidden,
                guidance_scales=[
                    patch_request.state.guidance_scale for patch_request in data_rows
                ],
                preroll_patches=preroll_patches,
            )
            denorm_patches, feedback_embeddings = flow.encode_patches(
                slots, accepted_patches
            )
            if flow.tail is not None:
                flow.tail.note_decode_cycle()
            else:
                pass
            next_token_ids: list[int] = []
            for i, patch_request in enumerate(data_rows):
                feedback_row = (
                    feedback_embeddings[i]
                    .detach()
                    .reshape(-1)
                    .to(device=hidden.device, dtype=hidden.dtype)
                )
                patch_request.pending_feedback_queue.append(feedback_row)
                if patch_request.decode_input_embeds is None:
                    patch_request.decode_input_embeds = []
                else:
                    pass
                patch_request.decode_input_embeds.append(feedback_row)
                denorm_patch = denorm_patches[i : i + 1].detach()
                patch_request.decoded_latent_patches.append(denorm_patch)
                patch_request.latent_patches.append(denorm_patch)
                patch_request.latest_latent_patch = denorm_patch
                patch_request.session_patch_index += 1
                self.session_patch_counts[patch_request.session_id] = (
                    patch_request.session_patch_index
                )
                next_token_ids.append(patch_request.control_token_id)
            if all(token_id == next_token_ids[0] for token_id in next_token_ids):
                result.next_token_ids = torch.full(
                    (len(next_token_ids),),
                    next_token_ids[0],
                    dtype=torch.long,
                    device=hidden.device,
                )
            else:
                result.next_token_ids = torch.tensor(
                    next_token_ids, dtype=torch.long, device=hidden.device
                )
            if check_eos:
                return DotsFlowLaunchBuf(data_rows=data_rows, steps=[], batched=True)
            else:
                return None
        except BaseException:
            if check_eos:
                flow.discard_batched_eos()
            else:
                pass
            raise

    def resolve_flow_finish(self, launch_buf: DotsFlowLaunchBuf | None) -> None:
        if launch_buf is None:
            return
        else:
            pass
        if launch_buf.batched:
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
                if data.is_incremental_session:
                    data.eos_reached = True
                else:
                    pass
                data.req.finished_reason = FINISH_MATCHED_TOKEN(data.control_token_id)
            else:
                pass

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
        self.request_data.pop(request_id, None)
        if req_data.is_incremental_session:
            req_data.pending_feedback_queue.clear()
            # note (yutong): a non-final unit keeps the session slot for the next unit.
            if req_data.eos_reached:
                self.release_session(req_data.session_id)
                req_data.flow_state = None
            else:
                pass
        else:
            self.clear_request_data(req_data)

    def reset_request(self, request_id: str) -> None:
        req_data = self.request_data.pop(request_id, None)
        if req_data is not None and req_data.is_incremental_session:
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
                not req_data.is_incremental_session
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
