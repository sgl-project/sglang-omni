# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o thinker model runner."""

from __future__ import annotations

from collections import deque
from itertools import accumulate
from typing import TYPE_CHECKING

import torch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.model_runner.thinker_model_runner import ThinkerModelRunner
from sglang_omni.models.minicpm_o.payload_types import MiniCPMOPipelineState
from sglang_omni.models.minicpm_o.routing import (
    THINKER_STAGE,
    should_generate_audio_output,
)
from sglang_omni.scheduling.types import (
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
    )

    from sglang_omni.model_runner.model_worker import ModelWorker
    from sglang_omni.scheduling.sglang_backend.output_processor import (
        SGLangOutputProcessor,
    )
    from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
else:
    pass


def thinker_length_penalty(sched_req: SchedulerRequest) -> float:
    params = sched_req.data.stage_payload.request.params or {}
    thinker_params = (params.get("stage_params") or {}).get(THINKER_STAGE) or {}
    return thinker_params.get("length_penalty", 1.0)


def tokens_over_thinking_budget(sched_req: SchedulerRequest, end_id: int) -> int | None:
    """How far an unfinished thought is past its budget, negative before it; None without a budget or once the thought has ended."""
    params = sched_req.data.stage_payload.request.params or {}
    budget = params.get("thinking_budget")
    if budget is None or not params.get("enable_thinking"):
        return None
    else:
        output_ids = sched_req.data.req.output_ids
    if len(output_ids) >= budget - 2 and end_id in output_ids:
        return None
    else:
        return len(output_ids) - budget


class MiniCPMOThinkerModelRunner(ThinkerModelRunner):
    """Run the thinker and accumulate hidden states for speech conditioning."""

    speculative_verify_takes_logits_hooks = True
    speculative_ignores_request_seed = True
    # The newline and </think> that end a thought at its budget; unknown to a runner without budgets.
    thought_end_ids: tuple[int, int] = (-1, -1)

    def __init__(
        self,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        eos_token_ids: list[int],
    ) -> None:
        from sglang.srt.model_executor.forward_batch_info import (
            CaptureHiddenMode,
            get_server_return_hidden_states_mode,
        )

        # note (MayDomine): the thinker initializer requires a nested Qwen config.
        ModelRunner.__init__(self, tp_worker, output_processor)

        # note (MayDomine): parent embedding injection reads these names.
        model = self.model
        self.outer_model = model.thinker
        self.text_model = self.outer_model.model
        self.embed_tokens = self.text_model.embed_tokens
        self.th_host_bufs = None
        self.th_slot = 0
        # note (MayDomine): bound-based injection needs no modality token ids.
        self.image_token_id = -1
        self.video_token_id = -1
        self.audio_token_id = -1
        self.eos_token_ids = eos_token_ids
        self.eos_token_id_cache: torch.Tensor | None = None

        self.capture_hidden_mode = (
            CaptureHiddenMode.FULL
            if output_processor.capture_hidden
            else get_server_return_hidden_states_mode()
        )
        self.pending_hidden: dict[str, list[torch.Tensor]] = {}
        self.hands_hidden_to_talker = output_processor.capture_hidden
        self.speculative_hidden_queue: dict[str, deque[torch.Tensor]] = {}

    def custom_prefill_forward(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult | None:
        result = super().custom_prefill_forward(forward_batch, schedule_batch, requests)
        input_embeds = forward_batch.input_embeds
        if input_embeds is not None and self.tp_worker.enable_prefill_input_embeds:
            # note (Jiaxuan Huang): SGLang never replays a prefill graph for a batch that carries input_embeds.
            forward_batch.input_embeds = None
            attach_omni_prefill_inputs(
                forward_batch, OmniPrefillInputs(input_embeds=input_embeds)
            )
        else:
            pass
        return result

    def requested_capture_hidden_mode_prefill(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        """Use deployment-wide capture; batch arguments follow the runner interface."""
        return self.capture_hidden_mode

    def requested_capture_hidden_mode_decode(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        """Use deployment-wide capture; batch arguments follow the runner interface."""
        return self.capture_hidden_mode

    def process_sampling_logits(
        self,
        logits_output: LogitsProcessorOutput,
        requests: list[SchedulerRequest],
    ) -> None:
        """Scale end-of-sequence logits by each request's length_penalty, and end a thought at its budget."""
        logits = logits_output.next_token_logits
        newline_id, end_id = self.thought_end_ids
        for row_idx, sched_req in enumerate(requests):
            over = tokens_over_thinking_budget(sched_req, end_id)
            if over is not None and over >= 0:
                logits[row_idx, :] = float("-inf")
                logits[row_idx, newline_id if over == 0 else end_id] = 0.0
            else:
                pass
            length_penalty = thinker_length_penalty(sched_req)
            if length_penalty == 1.0:
                continue
            else:
                eos_ids = self.eos_token_id_tensor(logits.device)
                eos_logits = logits[row_idx, eos_ids]
                logits[row_idx, eos_ids] = torch.where(
                    eos_logits > 0,
                    eos_logits / length_penalty,
                    eos_logits * length_penalty,
                )

    def verify_rows_take_logits_hooks(self, requests: list[SchedulerRequest]) -> bool:
        """Only a length_penalty or a codec suppress set changes a thinker verify row."""
        return super().verify_rows_take_logits_hooks(requests) or any(
            thinker_length_penalty(sched_req) != 1.0 for sched_req in requests
        )

    def eos_token_id_tensor(self, device: torch.device) -> torch.Tensor:
        """Keep the EOS ids on the logits device so indexing needs no H2D copy."""
        if self.eos_token_id_cache is None:
            self.eos_token_id_cache = torch.tensor(self.eos_token_ids, device=device)
        else:
            pass
        return self.eos_token_id_cache

    def lookahead_eligible(self, batch: ScheduleBatch) -> bool:
        """Decode in step near a thought's budget, where the choice depends on the tokens so far."""
        for req in batch.reqs:
            over = tokens_over_thinking_budget(
                SchedulerRequest(request_id=req.rid, data=req.omni_data),
                self.thought_end_ids[1],
            )
            if over is not None and over >= -2:
                return False
            else:
                pass
        return super().lookahead_eligible(batch)

    def sample_lookahead(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        """Apply length_penalty before the parent's lookahead sampling.

        The penalty reads only the current logits and a per-request constant,
        not output history, so the one-step-early lookahead sample matches sync.
        """
        self.process_sampling_logits(logits_output, requests)
        return super().sample_lookahead(logits_output, forward_batch, requests)

    def post_process_outputs(
        self,
        result: GenerationBatchResult,
        scheduler_output: SchedulerOutput,
        outputs: dict[str, RequestOutput],
    ) -> None:
        """Collect request outputs; the raw result is part of the runner interface."""
        chunked_request = scheduler_output.chunked_request
        for sched_req in scheduler_output.requests:
            req_output = outputs.get(sched_req.request_id)
            if req_output is None or req_output.extra is None:
                continue
            else:
                pass
            hidden = req_output.extra.pop("hidden_states", None)
            if hidden is None:
                continue
            else:
                pass
            prompt = (sched_req.data.stage_payload.data or {}).get("prompt") or {}
            known_tts = prompt.get("known_tts_output_ids") is not None
            if sched_req.data.req is chunked_request and not known_tts:
                continue
            else:
                pass
            seq = self.pending_hidden.setdefault(sched_req.request_id, [])
            hidden_rows = hidden.reshape(-1, hidden.shape[-1])
            if known_tts:
                seq.extend(hidden_rows.detach().clone().unbind(0))
            else:
                # note (MayDomine): CUDA graph replay overwrites the original hidden buffer.
                seq.append(hidden_rows[-1].detach().clone())

    def after_speculative_step(
        self,
        batch: ScheduleBatch,
        *,
        is_prefill: bool,
        num_draft_tokens: int,
        verify_layout: RaggedVerifyLayout | None = None,
    ) -> None:
        """Queue each request's hidden rows for the tokens this step commits.

        A prefill commits one token, generated from the last prompt row. A chain
        verify commits the leading rows of a request's block, the rows plain decode
        would have produced; emission trims the block to its committed tokens. A
        compact verify packs each request's block at its own start row.
        """
        model = self.outer_model
        if not self.hands_hidden_to_talker:
            return
        elif is_prefill:
            end_rows = list(accumulate(batch.extend_lens))
            last_rows = torch.tensor(
                end_rows,
                device=model.prefill_hidden_rows.device,
            )
            rows = model.prefill_hidden_rows[last_rows - 1]
            start = 0
            for index, (request, end) in enumerate(zip(batch.reqs, end_rows)):
                payload = request.omni_data.stage_payload
                prompt = (payload.data or {}).get("prompt") or {}
                if not should_generate_audio_output(payload.request):
                    pass
                elif prompt.get("known_tts_output_ids") is not None:
                    hidden = model.prefill_hidden_rows[start:end].detach().clone()
                    self.pending_hidden.setdefault(request.rid, []).extend(
                        hidden.unbind(0)
                    )
                elif request is batch.chunked_req:
                    pass
                else:
                    self.speculative_hidden_queue.setdefault(
                        request.rid, deque()
                    ).append(rows[index : index + 1])
                start = end
        else:
            speaking = [
                index
                for index, request in enumerate(batch.reqs)
                if should_generate_audio_output(request.omni_data.stage_payload.request)
            ]
            if not speaking:
                return
            else:
                pass
            hidden_rows = model.speculative_hidden_rows
            if verify_layout is None:
                starts = (
                    torch.arange(len(batch.reqs), device=hidden_rows.device)
                    * num_draft_tokens
                )
            else:
                # note (0xtoward): the starts stay on the device; rows gathered past a request's
                # own block are never emitted, since it commits at most the rows it verified.
                starts = verify_layout.extend_start_loc[: len(batch.reqs)].to(
                    torch.long
                )
            offsets = torch.arange(num_draft_tokens, device=hidden_rows.device)
            rows_index = (starts[:, None] + offsets[None, :]).clamp_(
                max=hidden_rows.shape[0] - 1
            )
            blocks = hidden_rows.index_select(0, rows_index.reshape(-1)).view(
                len(batch.reqs), num_draft_tokens, -1
            )
            for index in speaking:
                request = batch.reqs[index]
                self.speculative_hidden_queue.setdefault(request.rid, deque()).append(
                    blocks[index]
                )

    def on_speculative_tokens(
        self, scheduler_request: SchedulerRequest, token_ids: list[int]
    ) -> None:
        """Append the queued rows of the committed tokens, which end at the stop."""
        queue = self.speculative_hidden_queue.get(scheduler_request.request_id)
        rows = queue.popleft() if queue else None
        if queue is not None and not queue:
            self.speculative_hidden_queue.pop(scheduler_request.request_id, None)
        else:
            pass
        if rows is None or not token_ids:
            return
        else:
            pass
        sequence = self.pending_hidden.setdefault(scheduler_request.request_id, [])
        # Row views would keep this step's whole block alive until the request ends.
        sequence.extend(rows[: len(token_ids)].clone().unbind(0))

    def on_request_retracted(self, request_id: str) -> None:
        """Drop queued speculative hidden rows when a request is retracted."""
        self.speculative_hidden_queue.pop(request_id, None)

    def finalize_skip_rids(self, scheduler_output: SchedulerOutput) -> set[str]:
        """Do not advance generation state for non-final prefill chunks."""
        chunked_request = scheduler_output.chunked_request
        return {
            sched_req.request_id
            for sched_req in scheduler_output.requests
            if sched_req.data.req is chunked_request
        }

    def on_request_finished(
        self, request_id: str, req_data: SGLangARRequestData
    ) -> None:
        """Flush the request's hidden accumulator with a single D2H copy."""
        self.speculative_hidden_queue.pop(request_id, None)
        seq = self.pending_hidden.pop(request_id, None)
        if not seq:
            return
        else:
            pass
        payload = req_data.stage_payload
        prompt = MiniCPMOPipelineState.from_dict(payload.data).prompt or {}
        known_tts_output_ids = prompt.get("known_tts_output_ids")
        if known_tts_output_ids is not None:
            # Keep only the text rows, excluding <|tts_eos|>.
            seq = seq[-len(known_tts_output_ids) - 1 : -1]
        else:
            pass
        req_data.extra_model_outputs["hidden_states_seq"] = torch.stack(seq).to("cpu")

    def reset_request(self, request_id: str) -> None:
        """Drop accumulated hidden states on abort (no terminal flush runs)."""
        self.speculative_hidden_queue.pop(request_id, None)
        self.pending_hidden.pop(request_id, None)
