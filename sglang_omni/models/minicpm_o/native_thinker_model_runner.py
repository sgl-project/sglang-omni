# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o thinker model runner."""

from __future__ import annotations

from itertools import accumulate

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.minicpm_o.duplex_sampler import (
    build_forbidden_token_index,
    duplex_sample_batch,
)
from sglang_omni.models.minicpm_o.special_tokens import (
    MiniCPMOSpecialTokenIds,
    resolve_special_token_ids,
)
from sglang_omni.models.minicpm_o.thinker_model_runner import (
    MiniCPMOThinkerModelRunner as OfflineThinkerModelRunner,
)
from sglang_omni.models.minicpm_o.thinker_state import DuplexUnitRequestData
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import session_prefill_rows
from sglang_omni.scheduling.types import (
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)


def suppress_per_request_hidden(request: SchedulerRequest) -> bool:
    del request
    return False


def extract_active_hidden_rows(
    result: GenerationBatchResult,
    scheduler_output: SchedulerOutput,
    outputs: dict[str, RequestOutput],
    active_rows: list[tuple[int, str, DuplexUnitRequestData, int, bool]],
) -> torch.Tensor:
    logits_output = result.logits_output
    raw_hidden = logits_output.hidden_states if logits_output is not None else None
    if raw_hidden is None:
        fallback_rows: list[torch.Tensor] = []
        for _, request_id, _, _, _ in active_rows:
            hidden_state = outputs[request_id].extra["hidden_states"]
            fallback_rows.append(hidden_state.reshape(-1, hidden_state.shape[-1])[-1])
        return torch.stack(fallback_rows, dim=0)
    else:
        pass
    hidden_dim = raw_hidden.shape[-1]
    batch_data = scheduler_output.batch_data
    num_requests = (
        len(batch_data.reqs)
        if batch_data is not None
        else len(scheduler_output.requests)
    )
    if raw_hidden.ndim >= 2 and raw_hidden.shape[0] == num_requests:
        per_request = raw_hidden.reshape(num_requests, -1, hidden_dim)[:, -1, :]
        if len(active_rows) == 1:
            first_index = active_rows[0][0]
            return per_request[first_index : first_index + 1]
        else:
            row_index = torch.tensor(
                [row[0] for row in active_rows],
                dtype=torch.long,
                device=raw_hidden.device,
            )
            return per_request.index_select(0, row_index)
    else:
        pass
    is_extend = (
        bool(batch_data.forward_mode.is_extend()) if batch_data is not None else False
    )
    lengths = batch_data.extend_lens if is_extend else None
    if (
        lengths is not None
        and raw_hidden.ndim >= 2
        and raw_hidden.shape[0] == sum(lengths)
        and all(lengths[row[0]] > 0 for row in active_rows)
    ):
        flat_tokens = raw_hidden.reshape(raw_hidden.shape[0], -1, hidden_dim)[:, -1, :]
        end_offsets = list(accumulate(lengths))
        last_positions = [end_offsets[row[0]] - 1 for row in active_rows]
        if len(last_positions) == 1:
            pos = last_positions[0]
            return flat_tokens[pos : pos + 1]
        else:
            pos_index = torch.tensor(
                last_positions,
                dtype=torch.long,
                device=raw_hidden.device,
            )
            return flat_tokens.index_select(0, pos_index)
    else:
        sliced_rows = [
            SGLangOutputProcessor.slice_per_request_tensor(
                raw_hidden,
                request_index=row[0],
                scheduler_output=scheduler_output,
            ).reshape(-1, hidden_dim)[-1]
            for row in active_rows
        ]
        return torch.stack(sliced_rows, dim=0)


class MiniCPMOThinkerModelRunner(OfflineThinkerModelRunner):
    """Run duplex units on the shared MiniCPM-o runner with media history."""

    sampled_host_token_ids: torch.Tensor | None = None

    def __init__(
        self, tp_worker: ModelWorker, output_processor: SGLangOutputProcessor
    ) -> None:
        # note (ruinique): duplex_sample_batch owns the native runner's termination tokens.
        super().__init__(tp_worker, output_processor, eos_token_ids=[])
        if output_processor.should_emit_hidden is None:
            output_processor.should_emit_hidden = suppress_per_request_hidden
        else:
            pass
        self.special_tokens: MiniCPMOSpecialTokenIds | None = None
        self.forbidden_token_index: torch.Tensor | None = None
        self.sampled_host_token_ids = None

    def custom_prefill_forward(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult | None:
        embed_tokens = self.embed_tokens
        last_token_id = embed_tokens.num_embeddings - 1
        rows = [
            session_prefill_rows(
                request.data,
                lambda token_ids: embed_tokens(token_ids.clamp(0, last_token_id)),
                forward_batch.input_ids.device,
                prefix_len=prefix_len,
                extend_len=extend_len,
            )
            for request, prefix_len, extend_len in zip(
                requests,
                forward_batch.extend_prefix_lens_cpu,
                forward_batch.extend_seq_lens_cpu,
                strict=True,
            )
        ]
        attach_omni_prefill_inputs(
            forward_batch,
            OmniPrefillInputs(input_embeds=torch.cat(rows, dim=0)),
        )
        return None

    def sample_before_post_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> bool:
        return True

    def sample_before_post_decode(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> bool:
        return True

    def lookahead_eligible(self, batch: ScheduleBatch) -> bool:
        # note (Junnan Li): Lookahead would sample before repetition history advances.
        return False

    def resolve_special_tokens(
        self, data: DuplexUnitRequestData
    ) -> MiniCPMOSpecialTokenIds:
        if self.special_tokens is None:
            self.special_tokens = resolve_special_token_ids(
                data.req.tokenizer,
                bad_token_ids=tuple(data.req.tokenizer.bad_token_ids),
            )
        else:
            pass
        return self.special_tokens

    def sample_next_token_ids(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        logits = logits_output.next_token_logits
        special_tokens = self.resolve_special_tokens(requests[0].data)
        if self.forbidden_token_index is None:
            self.forbidden_token_index = build_forbidden_token_index(
                special_tokens, logits.shape[-1], logits.device
            )
        else:
            pass
        token_ids = duplex_sample_batch(
            logits,
            [request.data.thinker_state for request in requests],
            special_tokens=special_tokens,
            forbidden_token_index=self.forbidden_token_index,
            generation_steps=[request.data.generation_steps for request in requests],
            listen_forced_flags=[request.data.is_listen_forced for request in requests],
        )
        for request in requests:
            data = request.data
            if data.is_listen_forced and data.generation_steps == 0:
                data.thinker_state.force_listen_counter += 1
            else:
                pass
        host_token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.sampled_host_token_ids = host_token_ids
        if logits.device.type == "cpu":
            return host_token_ids.clone()
        else:
            return host_token_ids.to(device=logits.device)

    def consume_sampled_host_token_ids(self, result: GenerationBatchResult) -> None:
        host_token_ids = self.sampled_host_token_ids
        self.sampled_host_token_ids = None
        if host_token_ids is not None:
            self.stage_token_ids(result, host_token_ids)
        else:
            pass

    def post_prefill(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        super().post_prefill(result, forward_batch, schedule_batch, requests)
        self.consume_sampled_host_token_ids(result)

    def post_decode(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        super().post_decode(result, forward_batch, schedule_batch, requests)
        self.consume_sampled_host_token_ids(result)

    def ensure_next_token_ids(
        self,
        batch_result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        scheduler_output: SchedulerOutput,
    ) -> None:
        super().ensure_next_token_ids(
            batch_result, forward_batch, schedule_batch, scheduler_output
        )
        self.consume_sampled_host_token_ids(batch_result)

    # note (Junnan Li): FULL capture must match decode graphs and retain talker conditioning.
    def requested_capture_hidden_mode_prefill(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        return CaptureHiddenMode.FULL

    def requested_capture_hidden_mode_decode(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        return CaptureHiddenMode.FULL

    def post_process_outputs(
        self,
        result: GenerationBatchResult,
        scheduler_output: SchedulerOutput,
        outputs: dict[str, RequestOutput],
    ) -> None:
        """Pair generated tokens with their next-step hidden states for the talker."""
        active_rows: list[tuple[int, str, DuplexUnitRequestData, int, bool]] = []
        for request_index, scheduler_request in enumerate(scheduler_output.requests):
            request_output = outputs[scheduler_request.request_id]
            data = scheduler_request.data
            sampled_token_id = int(request_output.data)
            special_tokens = self.resolve_special_tokens(data)
            pending_token_id = data.pending_unit_token
            if pending_token_id is not None and data.generation_steps >= 2:
                active_rows.append(
                    (
                        request_index,
                        scheduler_request.request_id,
                        data,
                        pending_token_id,
                        pending_token_id == special_tokens.turn_eos,
                    )
                )
            else:
                pass
            if sampled_token_id in special_tokens.chunk_terminators:
                data.pending_unit_token = None
            else:
                if data.generation_steps > 0:
                    data.generated_unit_ids.append(sampled_token_id)
                else:
                    pass
                data.pending_unit_token = sampled_token_id

        if not active_rows:
            return
        else:
            pass
        batch_cpu = (
            extract_active_hidden_rows(result, scheduler_output, outputs, active_rows)
            .detach()
            .to("cpu")
        )
        for position, (_, _, data, pending_token_id, ends_turn) in enumerate(
            active_rows
        ):
            data.talker_conditions.append(
                (
                    pending_token_id,
                    batch_cpu[position].clone(),
                    ends_turn,
                )
            )


__all__ = [
    "MiniCPMOThinkerModelRunner",
    "extract_active_hidden_rows",
    "suppress_per_request_hidden",
]
