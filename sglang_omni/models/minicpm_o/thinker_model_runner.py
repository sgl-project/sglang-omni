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
from sglang_omni.model_runner.thinker_model_runner import ThinkerModelRunner
from sglang_omni.models.minicpm_o.payload_types import MiniCPMOPipelineState
from sglang_omni.models.minicpm_o.request_builders import build_thinker_stream_output
from sglang_omni.models.minicpm_o.routing import (
    TALKER_STAGE,
    THINKER_STAGE,
    should_generate_audio_output,
    uses_streaming_speech,
)
from sglang_omni.scheduling.message import OutgoingMessage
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


# note (goldenfox2025): chunking bounds per-request CUDA IPC handles while streaming conditioning incrementally.
STREAM_CONDITION_BLOCK_ROWS = 32


def thinker_length_penalty(sched_req: SchedulerRequest) -> float:
    params = sched_req.data.stage_payload.request.params or {}
    thinker_params = (params.get("stage_params") or {}).get(THINKER_STAGE) or {}
    return thinker_params.get("length_penalty", 1.0)


class MiniCPMOThinkerModelRunner(ThinkerModelRunner):
    """Run the thinker and accumulate hidden states for speech conditioning."""

    speculative_verify_takes_logits_hooks = True
    speculative_ignores_request_seed = True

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
        """Scale end-of-sequence logits by each request's length_penalty."""
        logits = logits_output.next_token_logits
        for row_idx, sched_req in enumerate(requests):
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
        if rows.is_cuda:
            # note (goldenfox2025): rows originate on forward_stream while clone runs on current_stream.
            rows.record_stream(torch.cuda.current_stream(rows.device))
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

    def emit_condition_message(
        self,
        request_id: str,
        request_data: SGLangARRequestData,
        *,
        flush: bool,
    ) -> list[OutgoingMessage]:
        """Emit a bounded conditioning block during decode or flush the remaining tail."""
        payload = request_data.stage_payload
        prompt = (payload.data or {}).get("prompt") or {}
        known_tts_output_ids = prompt.get("known_tts_output_ids")
        buffered_hidden = self.pending_hidden.get(request_id)
        if not buffered_hidden:
            if flush:
                request_data.extra_model_outputs.setdefault("condition_rows", 0)
            else:
                pass
            return []
        else:
            pass
        if (
            not flush
            and known_tts_output_ids is None
            and len(buffered_hidden) < STREAM_CONDITION_BLOCK_ROWS
        ):
            return []
        else:
            pass
        hidden_sequence = self.pending_hidden.pop(request_id)
        condition_rows = self.condition_rows(hidden_sequence, known_tts_output_ids)
        if condition_rows.shape[0] == 0:
            if flush:
                request_data.extra_model_outputs.setdefault("condition_rows", 0)
            else:
                pass
            return []
        else:
            pass
        start_row = int(request_data.extra_model_outputs.get("condition_rows", 0))
        request_data.extra_model_outputs["condition_rows"] = (
            start_row + condition_rows.shape[0]
        )
        metadata: dict[str, int | str | torch.Event] = {
            "start": start_row,
            "modality": "speech_condition",
        }
        if condition_rows.is_cuda:
            metadata["producer_ready"] = torch.cuda.current_stream(
                condition_rows.device
            ).record_event()
        else:
            pass
        return [
            OutgoingMessage(
                request_id=request_id,
                type="stream",
                target=TALKER_STAGE,
                data=condition_rows,
                metadata=metadata,
            )
        ]

    def stream_output(
        self,
        request_id: str,
        request_data: SGLangARRequestData,
        output: RequestOutput,
    ) -> list[OutgoingMessage]:
        payload = request_data.stage_payload
        if not self.hands_hidden_to_talker or not uses_streaming_speech(payload):
            return build_thinker_stream_output(request_id, request_data, output)
        else:
            pass
        known_tts_output_ids = ((payload.data or {}).get("prompt") or {}).get(
            "known_tts_output_ids"
        )
        messages = (
            []
            if known_tts_output_ids is not None
            else build_thinker_stream_output(request_id, request_data, output)
        )
        messages.extend(
            self.emit_condition_message(request_id, request_data, flush=False)
        )
        return messages

    def flush_stream_output(
        self, request_id: str, request_data: SGLangARRequestData
    ) -> list[OutgoingMessage]:
        """Flush any remaining buffered speech conditioning rows before terminal result."""
        payload = request_data.stage_payload
        if not self.hands_hidden_to_talker or not uses_streaming_speech(payload):
            return []
        else:
            return self.emit_condition_message(request_id, request_data, flush=True)

    @staticmethod
    def condition_rows(
        hidden_sequence: list[torch.Tensor],
        known_tts_output_ids: list[int] | None,
    ) -> torch.Tensor:
        if known_tts_output_ids is not None:
            hidden_sequence = hidden_sequence[-len(known_tts_output_ids) - 1 : -1]
        else:
            pass
        if not hidden_sequence:
            return torch.empty((0, 0))
        else:
            pass
        for hidden_row in hidden_sequence:
            if hidden_row.is_cuda:
                # note (goldenfox2025): rows may originate on forward_stream while stack reads on current_stream.
                hidden_row.record_stream(torch.cuda.current_stream(hidden_row.device))
            else:
                pass
        return torch.stack(hidden_sequence)

    def on_request_finished(
        self, request_id: str, request_data: SGLangARRequestData
    ) -> None:
        """Publish the whole conditioning span for an offline request."""
        self.speculative_hidden_queue.pop(request_id, None)
        payload = request_data.stage_payload
        if uses_streaming_speech(payload) and self.hands_hidden_to_talker:
            # note (goldenfox2025): leave buffered tail rows for flush_stream_output and record 0 when empty.
            request_data.extra_model_outputs.setdefault("condition_rows", 0)
            return
        else:
            pass
        hidden_sequence = self.pending_hidden.pop(request_id, None)
        if not hidden_sequence:
            return
        else:
            pass
        prompt = MiniCPMOPipelineState.from_dict(payload.data).prompt or {}
        known_tts_output_ids = prompt.get("known_tts_output_ids")
        # note (goldenfox2025): buffered speech hands the Talker a complete CPU tensor.
        request_data.extra_model_outputs["hidden_states_seq"] = self.condition_rows(
            hidden_sequence, known_tts_output_ids
        ).cpu()

    def reset_request(self, request_id: str) -> None:
        """Drop accumulated hidden states on abort (no terminal flush runs)."""
        self.speculative_hidden_queue.pop(request_id, None)
        self.pending_hidden.pop(request_id, None)


class ThinkerSpeechStreamOutput:
    """Forward text tokens per step and flush buffered speech conditioning rows on finish."""

    def __init__(self, runner: MiniCPMOThinkerModelRunner) -> None:
        self.runner = runner

    def __call__(
        self,
        request_id: str,
        request_data: SGLangARRequestData,
        output: RequestOutput,
    ) -> list[OutgoingMessage]:
        return self.runner.stream_output(request_id, request_data, output)

    def flush(
        self, request_id: str, request_data: SGLangARRequestData
    ) -> list[OutgoingMessage]:
        return self.runner.flush_stream_output(request_id, request_data)
