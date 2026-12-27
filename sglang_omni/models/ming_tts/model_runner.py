# SPDX-License-Identifier: Apache-2.0
"""Ming-Omni-TTS model runner for the OmniScheduler AR stage."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_pin_memory_available

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.model_runner.sglang_execution import attn_forward_context
from sglang_omni.models.ming_tts.engine_io import (
    MingTTSLatentPatch,
    MingTTSSGLangRequestData,
)
from sglang_omni.models.ming_tts.sglang_model import (
    MingTTSSGLangModel,
    MingTTSTailInputs,
)
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerOutput, SchedulerRequest


@dataclass
class MingTTSTPStepUpdate:
    """Rank-synchronized output of one Ming AR recurrence step.

    Only the entry rank owns generated acoustic latents for serialization.
    Follower ranks consume the synchronized token and feedback fields only to
    keep their next backbone decode input aligned.
    """

    control_tensor: torch.Tensor
    feedback_embeddings: torch.Tensor

    @classmethod
    def empty_for_broadcast(
        cls,
        *,
        batch_size: int,
        hidden_size: int,
        device: torch.device,
        feedback_dtype: torch.dtype,
    ) -> "MingTTSTPStepUpdate":
        return cls(
            control_tensor=torch.zeros(
                3,
                int(batch_size),
                dtype=torch.long,
                device=device,
            ),
            feedback_embeddings=torch.zeros(
                int(batch_size),
                int(hidden_size),
                dtype=feedback_dtype,
                device=device,
            ),
        )

    @property
    def next_token_ids(self) -> torch.Tensor:
        return self.control_tensor[0]

    @property
    def feedback_mask(self) -> torch.Tensor:
        return self.control_tensor[1]

    @property
    def tail_failed(self) -> torch.Tensor:
        return self.control_tensor[2]


@dataclass
class MingTTSRequestState:
    prefill_input_embeds: torch.Tensor | None = None
    feedback_embeddings: list[torch.Tensor] = field(default_factory=list)
    latent_history: torch.Tensor | None = None
    generated_latents: list[torch.Tensor] = field(default_factory=list)
    stop_step: int | None = None


def tail_history_rows(batch: torch.Tensor) -> list[torch.Tensor]:
    """Give each request its own storage so its history cannot retain other rows."""
    if len(batch) == 1:
        return [batch[0]]
    else:
        rows = [batch.new_empty(batch.shape[1:]) for _ in range(len(batch))]
        torch.split_with_sizes_copy(
            batch.contiguous(),
            [1] * len(batch),
            dim=0,
            out=[row.unsqueeze(0) for row in rows],
        )
        return rows


class MingTTSModelRunner(ModelRunner):
    """Runs Ming-Omni-TTS AR steps and samples continuous acoustic latents."""

    model: MingTTSSGLangModel

    def __init__(
        self, tp_worker: ModelWorker, output_processor: SGLangOutputProcessor
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.tp_rank = int(tp_worker.tp_rank)
        self.tp_size = int(get_parallel().tp_size)
        self.request_states: dict[str, MingTTSRequestState] = {}
        if self.device.type == "cpu":
            self.stop_prob_event: torch.Event | None = None
        else:
            self.stop_prob_event = torch.Event(device=self.device)

    def reset_request(self, request_id: str) -> None:
        self.request_states.pop(request_id, None)

    def before_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        del forward_batch, schedule_batch
        for sched_req in requests:
            self.materialize_request_state(sched_req)

    def materialize_request_state(self, sched_req: SchedulerRequest) -> None:
        request_id = sched_req.request_id
        if request_id in self.request_states:
            return
        else:
            pass

        data: MingTTSSGLangRequestData = sched_req.data
        state = data.state
        weight = self.model.decode_input_embedding.weight
        device = weight.device
        dtype = weight.dtype
        speaker_embedding = state.spk_emb
        if speaker_embedding is not None:
            speaker_embedding = speaker_embedding.to(device=device, dtype=dtype)
        else:
            pass
        prompt_latent = state.prompt_latent
        if prompt_latent is not None:
            prompt_latent = prompt_latent.to(device=device, dtype=torch.float32)
        else:
            pass
        if prompt_latent is not None and prompt_latent.ndim == 2:
            prompt_latent = prompt_latent.unsqueeze(0)
        else:
            pass

        prefill_input_embeds = None
        if speaker_embedding is not None or prompt_latent is not None:
            with torch.no_grad():
                prefill_input_embeds = self.model.get_input_embeddings()(
                    data.input_ids.to(device=device)
                ).to(dtype=dtype)

                if speaker_embedding is not None:
                    projected_speaker = self.model.spk_head(speaker_embedding)
                    for row, position in enumerate(state.spk_injection_positions):
                        prefill_input_embeds[int(position)] = projected_speaker[row].to(
                            dtype=prefill_input_embeds.dtype
                        )
                else:
                    pass

                if prompt_latent is not None:
                    start = state.prompt_latent_start_position
                    token_count = int(state.prompt_latent_token_count)
                    projected_prompt = self.model.project_reference_latents(
                        prompt_latent
                    )
                    prefill_input_embeds[int(start) : int(start) + token_count] = (
                        projected_prompt.to(dtype=prefill_input_embeds.dtype)
                    )
                else:
                    pass

                prefill_input_embeds = prefill_input_embeds.detach()
        else:
            pass

        latent_history = None
        if self.is_entry_rank:
            latent_history = torch.zeros(
                1,
                int(self.model.history_patch_size),
                int(self.model.latent_dim),
                device=device,
                dtype=torch.float32,
            )
            if prompt_latent is not None:
                history_len = int(latent_history.shape[1])
                prompt_len = int(prompt_latent.shape[1])
                if prompt_len >= history_len:
                    latent_history.copy_(prompt_latent[:, -history_len:, :])
                else:
                    latent_history[:, -prompt_len:, :].copy_(prompt_latent)
            else:
                pass
        else:
            pass

        self.request_states[request_id] = MingTTSRequestState(
            prefill_input_embeds=prefill_input_embeds,
            latent_history=latent_history,
        )

    def custom_prefill_forward(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult | None:
        del schedule_batch
        input_embeds = self.build_prefill_input_embeds(forward_batch, requests)
        if current_platform.is_cuda():
            # note (Dayuxiaoshui): Returning None leaves the prefill to the standard
            # forward, which replays the transformer body from its token-bucket graph.
            attach_omni_prefill_inputs(
                forward_batch, OmniPrefillInputs(input_embeds=input_embeds)
            )
            return None
        else:
            return self.forward_with_input_embeds(forward_batch, input_embeds)

    def build_prefill_input_embeds(
        self,
        forward_batch: ForwardBatch,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        batch_parts: list[torch.Tensor] = []
        dtype = self.model.decode_input_embedding.weight.dtype
        device = forward_batch.input_ids.device
        input_embedding = self.model.get_input_embeddings()
        for sched_req in requests:
            data: MingTTSSGLangRequestData = sched_req.data
            request_state = self.request_states[sched_req.request_id]
            req = data.req
            prefix_len = req.prefix_len
            extend_len = req.extend_len
            end = prefix_len + extend_len
            prompt_ids = data.input_ids
            prompt_len = int(prompt_ids.shape[0])
            request_parts: list[torch.Tensor] = []

            prompt_start = min(prefix_len, prompt_len)
            prompt_stop = min(end, prompt_len)
            if prompt_stop > prompt_start:
                if request_state.prefill_input_embeds is None:
                    prompt_rows = input_embedding(
                        prompt_ids[prompt_start:prompt_stop].to(device=device)
                    ).to(dtype=dtype)
                else:
                    prompt_rows = request_state.prefill_input_embeds[
                        prompt_start:prompt_stop
                    ].to(device=device, dtype=dtype)
                request_parts.append(prompt_rows)
            else:
                pass

            # Note (yzxiao): Retraction may re-prefill generated audio tokens,
            # whose rows live in feedback embeddings rather than token embeds.
            gen_start = max(prefix_len, prompt_len) - prompt_len
            gen_end = max(end - prompt_len, 0)
            if gen_end > gen_start:
                feedback_rows = [
                    feedback.to(device=device, dtype=dtype)
                    for feedback in request_state.feedback_embeddings[gen_start:gen_end]
                ]
                request_parts.append(torch.stack(feedback_rows, dim=0))
            else:
                pass

            request_embeds = torch.cat(request_parts, dim=0)
            batch_parts.append(request_embeds)
        return torch.cat(batch_parts, dim=0)

    def forward_with_input_embeds(
        self,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor,
    ) -> GenerationBatchResult:
        model_runner = self.tp_worker.model_runner
        model_runner.attn_backend.init_forward_metadata(forward_batch)
        positions = forward_batch.positions
        if forward_batch.mrope_positions is not None:
            positions = forward_batch.mrope_positions
        else:
            pass
        with attn_forward_context(model_runner.attn_backend):
            logits_output = self.model(
                input_ids=forward_batch.input_ids,
                positions=positions,
                forward_batch=forward_batch,
                input_embeds=input_embeds,
            )
        return GenerationBatchResult(
            logits_output=logits_output,
            can_run_cuda_graph=False,
        )

    def before_decode(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
        *,
        is_lookahead: bool = False,
    ) -> None:
        del schedule_batch
        if is_lookahead:
            raise RuntimeError("Ming TTS async lookahead is currently unsupported")
        else:
            pass
        batch_size = len(requests)
        if batch_size == 0:
            return
        else:
            pass

        rows: list[torch.Tensor] = []
        weight = self.model.decode_input_embedding.weight
        for sched_req in requests:
            rows.append(
                self.request_states[sched_req.request_id]
                .feedback_embeddings[-1]
                .to(
                    device=weight.device,
                    dtype=weight.dtype,
                )
            )

        row_ids = self.model.stage_decode_feedback(torch.stack(rows, dim=0))
        forward_batch.input_ids[:batch_size].copy_(row_ids)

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
        self.collect_ming_tts_step(
            result, forward_batch, schedule_batch, requests, is_prefill=True
        )

    def post_decode(
        self,
        result: GenerationBatchResult | None,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        self.collect_ming_tts_step(
            result, forward_batch, schedule_batch, requests, is_prefill=False
        )

    def finalize_skip_rids(self, scheduler_output: SchedulerOutput | None) -> set[str]:
        batch = getattr(scheduler_output, "batch_data", None)
        if bool(getattr(batch, "is_prefill_only", False)):
            return {sched_req.request_id for sched_req in scheduler_output.requests}
        else:
            pass
        return set()

    def collect_ming_tts_step(
        self,
        result: GenerationBatchResult | None,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
        *,
        is_prefill: bool,
    ) -> None:
        del forward_batch
        if not requests:
            return
        else:
            pass

        hidden = result.logits_output.hidden_states
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(1)
        else:
            pass
        hidden_states = hidden

        weight = self.model.decode_input_embedding.weight
        step_update = MingTTSTPStepUpdate.empty_for_broadcast(
            batch_size=len(requests),
            hidden_size=int(weight.shape[1]),
            device=hidden_states.device,
            feedback_dtype=weight.dtype,
        )
        if self.is_entry_rank:
            try:
                host_token_ids = self.run_entry_tail_step(
                    hidden_states, requests, step_update, is_prefill=is_prefill
                )
                self.stage_token_ids(result, host_token_ids)
            except Exception:
                step_update.control_tensor.zero_()
                step_update.tail_failed.fill_(1)
                step_update.feedback_embeddings.zero_()
                raise
            finally:
                self.broadcast_tp_step_update(step_update)
        else:
            self.broadcast_tp_step_update(step_update)
            self.apply_follower_step_update(step_update, requests)

        next_token_ids = step_update.next_token_ids
        result.next_token_ids = next_token_ids

    def run_entry_tail_step(
        self,
        hidden_states: torch.Tensor,
        requests: list[SchedulerRequest],
        step_update: MingTTSTPStepUpdate,
        *,
        is_prefill: bool,
    ) -> torch.Tensor:
        device = hidden_states.device
        pin_memory = is_pin_memory_available(device)
        next_ids: list[int] = []

        request_states = [self.request_states[req.request_id] for req in requests]
        steps = [int(req.data.generation_steps) for req in requests]
        max_steps = [int(req.data.max_new_tokens) for req in requests]
        histories = [state.latent_history for state in request_states]
        history_batch = torch.cat(histories, dim=0)
        sampling_parameters = torch.tensor(
            [
                [float(req.data.state.cfg) for req in requests],
                [float(req.data.state.sigma) for req in requests],
                [float(req.data.state.temperature) for req in requests],
            ],
            dtype=torch.float32,
            pin_memory=pin_memory,
        ).to(device=device, non_blocking=True)

        stop_prob = self.model.compute_stop_prob(hidden_states)
        stop_prob_host = stop_prob.to(device="cpu", non_blocking=True)
        if self.stop_prob_event is None:
            pass
        else:
            self.stop_prob_event.record()

        tail_outputs = self.model.run_tail_step(
            MingTTSTailInputs(
                hidden_states=hidden_states,
                latent_history=history_batch,
                cfg=sampling_parameters[0],
                sigma=sampling_parameters[1],
                temperature=sampling_parameters[2],
            )
        )
        sampled = tail_outputs.sampled
        is_streaming_step = any(req.data.is_streaming for req in requests)
        if is_streaming_step:
            sampled_host = sampled.to(device="cpu", non_blocking=True)
        else:
            sampled_host = None
        if is_streaming_step and self.stop_prob_event is not None:
            sampled_ready = torch.Event(device=device)
            sampled_ready.record()
        else:
            sampled_ready = None
        if self.stop_prob_event is None:
            pass
        else:
            # note (Dayuxiaoshui): Recorded before the tail launch, so this waits
            # for the stop head only; the decisions below overlap the running tail.
            self.stop_prob_event.synchronize()
        stop_list = [
            probability > 0.5 and step > 3
            for probability, step in zip(stop_prob_host.tolist(), steps)
        ]
        length_list = [step + 1 >= max_step for step, max_step in zip(steps, max_steps)]
        feedback_mask = [
            int(not (stop or length)) for stop, length in zip(stop_list, length_list)
        ]
        feedback_rows = (
            tail_history_rows(tail_outputs.feedback_embeddings.detach())
            if any(feedback_mask)
            else []
        )
        latent_rows = (
            tail_history_rows(sampled)
            if any(not request.data.is_streaming for request in requests)
            else []
        )
        for row_idx, request_state in enumerate(request_states):
            data: MingTTSSGLangRequestData = requests[row_idx].data
            step = steps[row_idx]
            sampled_row = sampled[row_idx : row_idx + 1]

            stop = stop_list[row_idx]
            length = length_list[row_idx]
            is_last = stop or length
            if data.is_streaming:
                data.pending_stream_patches.append(
                    MingTTSLatentPatch(
                        latent=sampled_host[row_idx],
                        is_last=is_last,
                        ready=None if is_prefill else sampled_ready,
                    )
                )
            else:
                request_state.generated_latents.append(latent_rows[row_idx])
            if stop:
                request_state.stop_step = step
                next_ids.append(int(data.audio_eos_token_id))
                continue
            else:
                pass

            self.advance_latent_history(
                request_state.latent_history,
                sampled_row,
            )
            next_ids.append(int(data.audio_patch_token_id))
            if not length:
                feedback = feedback_rows[row_idx]
                request_state.feedback_embeddings.append(feedback)
                step_update.feedback_embeddings[row_idx].copy_(
                    feedback.to(
                        device=step_update.feedback_embeddings.device,
                        dtype=step_update.feedback_embeddings.dtype,
                    )
                )
            else:
                pass

        for row_idx, (stop, length) in enumerate(zip(stop_list, length_list)):
            if not (stop or length):
                continue
            else:
                pass
            request_state = request_states[row_idx]
            data: MingTTSSGLangRequestData = requests[row_idx].data
            data.stop_step = request_state.stop_step
            if data.is_streaming:
                continue
            else:
                pass
            data.generated_latents = torch.stack(
                request_state.generated_latents,
                dim=0,
            ).to(device="cpu", dtype=torch.float32)

        control_rows = torch.tensor(
            [next_ids, feedback_mask], dtype=torch.long, pin_memory=pin_memory
        )
        step_update.control_tensor[:2].copy_(control_rows, non_blocking=True)
        # note (Dayuxiaoshui): A prefill patch must not wait for the next batch,
        # which can sit behind other prefills and delay this request's first audio.
        if is_prefill and sampled_ready is not None:
            sampled_ready.synchronize()
        else:
            pass
        return control_rows[0]

    @staticmethod
    def advance_latent_history(
        latent_history: torch.Tensor,
        sampled_row: torch.Tensor,
    ) -> None:
        patch = int(sampled_row.shape[1])
        history_len = int(latent_history.shape[1])
        sampled_row = sampled_row.to(
            device=latent_history.device,
            dtype=latent_history.dtype,
        )
        if patch >= history_len:
            latent_history.copy_(sampled_row[:, -history_len:, :])
            return
        else:
            pass
        latent_history[:, :-patch, :].copy_(latent_history[:, patch:, :].clone())
        latent_history[:, -patch:, :].copy_(sampled_row)

    def apply_follower_step_update(
        self,
        step_update: MingTTSTPStepUpdate,
        requests: list[SchedulerRequest],
    ) -> None:
        feedback_list, tail_failure_list = step_update.control_tensor[1:].cpu().tolist()
        if tail_failure_list[0]:
            raise RuntimeError("Ming TTS acoustic tail failed on the entry rank")
        else:
            pass
        for row_idx, sched_req in enumerate(requests):
            request_state = self.request_states[sched_req.request_id]
            if feedback_list[row_idx]:
                feedback = step_update.feedback_embeddings[row_idx].detach().clone()
                request_state.feedback_embeddings.append(feedback)
            else:
                pass

    @property
    def is_entry_rank(self) -> bool:
        # Note (yzxiao): FlowLoss is not tensor-parallel, so rank 0 owns
        # acoustic sampling while followers only mirror the next AR input.
        return self.tp_rank == 0

    def broadcast_tp_step_update(self, step_update: MingTTSTPStepUpdate) -> None:
        if self.tp_size <= 1:
            return
        else:
            pass
        for tensor in (
            step_update.control_tensor,
            step_update.feedback_embeddings,
        ):
            self.broadcast_tensor_from_entry(tensor)

    def broadcast_tensor_from_entry(self, tensor: torch.Tensor) -> None:
        import torch.distributed as dist

        tp_group = self.get_tp_group()
        dist.broadcast(tensor, src=tp_group.first_rank, group=tp_group.device_group)

    def get_tp_group(self) -> GroupCoordinator:
        return self.tp_worker.get_tp_group()
