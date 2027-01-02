# SPDX-License-Identifier: Apache-2.0
"""Voxtral-TTS model runner for OmniScheduler."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.voxtral_tts.acoustic_transformer import AudioSpecialTokens
from sglang_omni.models.voxtral_tts.request_builders import VoxtralSGLangRequestData
from sglang_omni.models.voxtral_tts.sglang_model import VoxtralSGLangTTSModel
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import (
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)


@dataclass(kw_only=True)
class VoxtralDecodeStep:
    """Device codes, feedback embeddings, and pinned host rows for one unresolved decode step."""

    audio_codes: torch.Tensor
    audio_embeddings: torch.Tensor
    host_audio_codes: torch.Tensor


class VoxtralTTSModelRunner(ModelRunner):
    model: VoxtralSGLangTTSModel
    pending_host_audio_codes: torch.Tensor | None = None
    pending_resolved_audio_embeds: torch.Tensor | None = None
    pending_skip_request_ids: frozenset[str] = frozenset()

    def __init__(
        self, tp_worker: ModelWorker, output_processor: SGLangOutputProcessor
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.pending_audio_codes: torch.Tensor | None = None
        self.pending_audio_embeds: torch.Tensor | None = None

    def before_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        del schedule_batch
        forward_batch.input_embeds = self.build_prefill_input_embeds(
            forward_batch, requests
        )

    def before_decode(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
        *,
        is_lookahead: bool = False,
    ) -> None:
        del is_lookahead
        del forward_batch, schedule_batch
        self.write_decode_input_embed_buffer(requests)

    def write_decode_input_embed_buffer(self, requests: list[SchedulerRequest]) -> None:
        batch_size = len(requests)
        if batch_size == 0:
            return
        else:
            pass
        buffer = self.model.decode_input_embed_buffer
        rows: list[torch.Tensor] = []
        for sched_req in requests:
            queue = sched_req.data.pending_feedback_queue
            if not queue:
                rows.append(torch.zeros(self.model.hidden_size, device=buffer.device))
                continue
            else:
                pass
            rows.append(queue.popleft())
        stacked = torch.stack(rows, dim=0).to(
            device=buffer.device,
            dtype=buffer.dtype,
        )
        buffer[:batch_size].copy_(stacked)

    def post_prefill(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        del forward_batch
        # note (0xtoward): Prefill-only requests do not generate audio.
        if schedule_batch is not None and schedule_batch.is_prefill_only:
            return
        else:
            pass
        self.collect_audio_step(result, schedule_batch, requests)

    def post_decode(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        del forward_batch
        self.collect_audio_step(result, schedule_batch, requests)

    def post_decode_launch(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> VoxtralDecodeStep | None:
        """Publish feedback before host collection so the next forward can launch."""
        self.collect_audio_step(result, None, requests)
        audio_codes = self.pending_audio_codes
        audio_embeddings = self.pending_audio_embeds
        self.pending_audio_codes = None
        self.pending_audio_embeds = None
        if audio_codes is None or audio_embeddings is None:
            return None
        else:
            pass
        for row_index, request in enumerate(requests):
            request.data.pending_feedback_queue.append(
                audio_embeddings[row_index, 0].detach().clone()
            )
        host_audio_codes = self.next_host_staging(audio_codes.shape, audio_codes.dtype)
        host_audio_codes = host_audio_codes[: len(requests)]
        host_audio_codes.copy_(audio_codes, non_blocking=True)
        return VoxtralDecodeStep(
            audio_codes=audio_codes,
            audio_embeddings=audio_embeddings,
            host_audio_codes=host_audio_codes,
        )

    def post_decode_resolve(
        self,
        launch_buf: VoxtralDecodeStep | None,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        if launch_buf is None:
            self.pending_audio_codes = None
            self.pending_audio_embeds = None
            self.pending_resolved_audio_embeds = None
            self.pending_host_audio_codes = None
            self.pending_skip_request_ids = frozenset()
            return
        else:
            pass
        self.pending_audio_codes = launch_buf.audio_codes
        self.pending_audio_embeds = None
        self.pending_resolved_audio_embeds = launch_buf.audio_embeddings
        # note (wirybeaver): streaming rows must outlive the reused pinned host buffer.
        self.pending_host_audio_codes = launch_buf.host_audio_codes.clone()
        result.next_token_ids = self.pending_host_audio_codes[:, 0]
        self.pending_skip_request_ids = frozenset(
            request.request_id
            for request in requests
            if request.data.req.finished() or self.req_is_retracted(request.data.req)
        )
        for request in requests:
            if request.request_id in self.pending_skip_request_ids:
                request.data.pending_feedback_queue.clear()
            else:
                pass

    def build_prefill_input_embeds(
        self,
        forward_batch: ForwardBatch,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        input_ids = forward_batch.input_ids
        input_embeds = self.model.get_input_embeddings()(input_ids)
        offset = 0
        for sched_req in requests:
            data: VoxtralSGLangRequestData = sched_req.data
            req = data.req
            req_len = req.extend_len
            prefix_len = req.prefix_len
            end = prefix_len + req_len
            full_ids = data.input_ids
            prompt_len = len(full_ids)
            if end > prompt_len:
                start = max(prefix_len, prompt_len)
                history_end = end - prompt_len
                assert history_end <= len(
                    data.generated_input_embeds
                ), "Voxtral re-prefill is missing generated feedback"
                history = torch.stack(
                    data.generated_input_embeds[start - prompt_len : history_end]
                ).to(device=input_embeds.device, dtype=input_embeds.dtype)
                input_embeds[offset + start - prefix_len : offset + req_len] = history
                # note (0xtoward): the replayed history already holds this queued row.
                data.pending_feedback_queue.clear()
            else:
                pass
            current_ids = full_ids[prefix_len:end]
            audio_positions = (current_ids == int(data.audio_token_id)).nonzero(
                as_tuple=True
            )[0]
            if audio_positions.numel() == 0 or data.voice_embedding is None:
                offset += req_len
                continue
            else:
                pass
            previous_audio = int(
                (full_ids[:prefix_len] == int(data.audio_token_id)).sum()
            )
            voice = data.voice_embedding.to(
                device=input_embeds.device,
                dtype=input_embeds.dtype,
            )
            n_frames = min(
                int(audio_positions.numel()), voice.shape[0] - previous_audio
            )
            if n_frames > 0:
                rows = (
                    audio_positions[:n_frames].to(device=input_embeds.device) + offset
                )
                input_embeds[rows] = voice[previous_audio : previous_audio + n_frames]
            else:
                pass
            offset += req_len
        return input_embeds

    def collect_audio_step(
        self,
        result: GenerationBatchResult,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        hidden = result.logits_output.hidden_states
        if hidden.ndim == 3:
            hidden = hidden[:, -1, :]
        else:
            pass
        chunked_request = (
            None
            if schedule_batch is None
            else getattr(schedule_batch, "chunked_req", None)
        )
        # note (0xtoward): Middle or discarded rows must not consume acoustic noise.
        active_rows = [
            index
            for index, request in enumerate(requests)
            if request.data.req is not chunked_request
            and not self.req_is_retracted(request.data.req)
            and not request.data.req.finished()
        ]
        if not active_rows:
            result.next_token_ids = torch.zeros(
                len(requests), dtype=torch.long, device=hidden.device
            )
            self.pending_audio_codes = None
            self.pending_audio_embeds = None
            return
        else:
            pass
        if len(active_rows) != len(requests):
            hidden = hidden[active_rows]
        else:
            pass
        codes = self.model.run_acoustic_transformer(hidden)
        embeds = self.model.audio_token_embedding(codes.unsqueeze(2)).sum(dim=1)
        if len(active_rows) != len(requests):
            batch_codes = codes.new_zeros((len(requests), *codes.shape[1:]))
            batch_embeds = embeds.new_zeros((len(requests), *embeds.shape[1:]))
            batch_codes[active_rows] = codes
            batch_embeds[active_rows] = embeds
            codes, embeds = batch_codes, batch_embeds
        else:
            pass
        result.next_token_ids = codes[:, 0].to(dtype=torch.long)
        self.pending_audio_codes = codes
        self.pending_audio_embeds = embeds

    def post_process_outputs(
        self,
        result: GenerationBatchResult,
        scheduler_output: SchedulerOutput,
        outputs: dict[str, RequestOutput],
    ) -> None:
        del result
        codes = self.pending_audio_codes
        embeds = self.pending_audio_embeds
        resolved_embeds = self.pending_resolved_audio_embeds
        host_codes = self.pending_host_audio_codes
        skip_request_ids = self.pending_skip_request_ids
        self.pending_audio_codes = None
        self.pending_audio_embeds = None
        self.pending_resolved_audio_embeds = None
        self.pending_host_audio_codes = None
        self.pending_skip_request_ids = frozenset()
        if codes is None:
            return
        else:
            pass

        eos_id = AudioSpecialTokens.id(AudioSpecialTokens.end_audio)
        if host_codes is None and any(
            request.data.stream for request in scheduler_output.requests
        ):
            host_codes = codes.to("cpu")
        else:
            pass
        skip_request_ids = skip_request_ids | self.finalize_skip_rids(scheduler_output)
        for row_idx, sched_req in enumerate(scheduler_output.requests):
            # note (0xtoward): Discarded and middle-chunk rows have no committed frame.
            if sched_req.request_id in skip_request_ids:
                continue
            else:
                pass
            req_output = outputs[sched_req.request_id]
            if req_output.data is None or int(req_output.data) == eos_id:
                continue
            else:
                pass
            sched_req.data.output_codes.append(codes[row_idx].detach().clone())
            if host_codes is not None and sched_req.data.stream:
                sched_req.data.stream_pending_rows.append(host_codes[row_idx])
            else:
                pass
            if embeds is not None:
                feedback = embeds[row_idx, 0].detach().clone()
                sched_req.data.pending_feedback_queue.append(feedback)
                sched_req.data.generated_input_embeds.append(feedback)
            elif resolved_embeds is not None:
                sched_req.data.generated_input_embeds.append(
                    resolved_embeds[row_idx, 0].detach().clone()
                )
            else:
                pass

    def finalize_skip_rids(self, scheduler_output: SchedulerOutput) -> set[str]:
        chunked_request = getattr(scheduler_output, "chunked_request", None)
        return {
            sr.request_id
            for sr in scheduler_output.requests
            if sr.data.req is chunked_request
            or self.req_is_retracted(sr.data.req)
            or sr.data.req.finished()
        }
