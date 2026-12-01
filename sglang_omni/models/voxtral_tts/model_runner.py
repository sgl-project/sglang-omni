# SPDX-License-Identifier: Apache-2.0
"""Voxtral-TTS model runner for OmniScheduler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import torch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.voxtral_tts.acoustic_transformer import AudioSpecialTokens
from sglang_omni.scheduling.types import (
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import GenerationBatchResult
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    from sglang_omni.models.voxtral_tts.request_builders import VoxtralSGLangRequestData
    from sglang_omni.models.voxtral_tts.sglang_model import VoxtralSGLangTTSModel
    from sglang_omni.scheduling.sglang_backend.output_processor import (
        SGLangOutputProcessor,
    )
else:
    pass


@dataclass(kw_only=True)
class VoxtralStepCodes:
    """Codes of one decode step, owned by that step's result."""

    codes: torch.Tensor
    host_codes: torch.Tensor | None = None

    @property
    def semantic_ids(self) -> torch.Tensor:
        return self.codes[:, 0]


class VoxtralAsyncDecodeInfo(TypedDict):
    enabled: bool
    query_hit: int
    query_miss: int


class VoxtralTTSModelInfo(TypedDict):
    async_decode: VoxtralAsyncDecodeInfo


class VoxtralTTSModelRunner(ModelRunner):
    model: VoxtralSGLangTTSModel

    def __init__(
        self, tp_worker: ModelWorker, output_processor: SGLangOutputProcessor
    ) -> None:
        super().__init__(tp_worker, output_processor)
        # note (rongwen): req_pool_idx addresses a request's feedback row for its life.
        decode_buffer = self.model.decode_input_embed_buffer
        pool_row_count = tp_worker.model_runner.req_to_token_pool.req_to_token.shape[0]
        self.feedback_embeds = torch.zeros(
            pool_row_count,
            self.model.hidden_size,
            dtype=decode_buffer.dtype,
            device=decode_buffer.device,
        )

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
        del schedule_batch
        self.write_decode_input_embed_buffer(forward_batch, len(requests))

    def write_feedback(self, embeds: torch.Tensor, pool_rows: torch.Tensor) -> None:
        self.feedback_embeds.index_copy_(
            0, pool_rows, embeds.to(dtype=self.feedback_embeds.dtype)
        )

    def write_decode_input_embed_buffer(
        self, forward_batch: ForwardBatch, batch_size: int
    ) -> None:
        if batch_size == 0:
            return
        else:
            pass
        # note (rongwen): a pool row is never read before its own prefill writes it. sglang caps
        # the prefix match at input_len - 1, so even a full cache hit extends one token, and
        # post_prefill collects on every prefill forward, re-prefill after retraction included.
        torch.index_select(
            self.feedback_embeds,
            0,
            forward_batch.req_pool_indices[:batch_size],
            out=self.model.decode_input_embed_buffer[:batch_size],
        )

    def post_prefill(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        self.collect_audio_step(result, forward_batch)

    def post_decode(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        self.collect_audio_step(result, forward_batch)

    def post_decode_launch(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> VoxtralStepCodes | None:
        """Collect on the GPU and stage the host copies resolve reads."""
        if not requests:
            return None
        else:
            pass
        # note (rongwen): a lookahead prefill already collected in post_prefill on this result.
        if forward_batch.forward_mode.is_extend():
            pass
        else:
            self.collect_audio_step(result, forward_batch)
        step_codes: VoxtralStepCodes = result.voxtral_codes
        codes = step_codes.codes
        self.stage_token_ids(result, step_codes.semantic_ids)
        if any(sched_req.data.stream for sched_req in requests):
            batch_size, codebook_count = codes.shape
            step_codes.host_codes = self.next_host_staging(
                (batch_size, codebook_count), torch.long
            )[:batch_size].copy_(codes, non_blocking=True)
        else:
            pass
        return step_codes

    def post_decode_resolve(
        self,
        launch_buf: VoxtralStepCodes | None,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        """Restore the launched step's codes, which later launches overwrite on the shared buffers."""
        del forward_batch, schedule_batch, requests
        if launch_buf is None:
            return
        else:
            pass
        if launch_buf.host_codes is not None:
            # note (rongwen): the launch after the next one rewrites this staging buffer.
            launch_buf.host_codes = launch_buf.host_codes.clone()
        else:
            pass
        result.voxtral_codes = launch_buf
        result.next_token_ids = launch_buf.semantic_ids

    def model_info(self) -> VoxtralTTSModelInfo:
        return {
            "async_decode": {
                "enabled": self.async_enabled,
                "query_hit": self.async_query_hit,
                "query_miss": self.async_query_miss,
            }
        }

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
            request = data.req
            req_len = request.extend_len
            prefix_len = request.prefix_len
            full_ids = data.input_ids
            current_ids = full_ids[prefix_len : prefix_len + req_len]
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
        forward_batch: ForwardBatch,
    ) -> None:
        hidden = result.logits_output.hidden_states
        if hidden.ndim == 3:
            hidden = hidden[:, -1, :]
        else:
            pass
        codes = self.model.run_acoustic_transformer(hidden)
        result.next_token_ids = codes[:, 0]
        result.voxtral_codes = VoxtralStepCodes(codes=codes.clone())
        embeds = self.model.audio_token_embedding(codes.unsqueeze(2)).sum(dim=1)[:, 0]
        self.write_feedback(embeds, forward_batch.req_pool_indices[: codes.shape[0]])

    def post_process_outputs(
        self,
        result: GenerationBatchResult,
        scheduler_output: SchedulerOutput,
        outputs: dict[str, RequestOutput],
    ) -> None:
        # note (rongwen): an empty launch returns before collecting, so its result has no codes.
        if not scheduler_output.requests:
            return
        else:
            pass
        step_codes = result.voxtral_codes
        result.voxtral_codes = None
        codes = step_codes.codes
        host_codes = step_codes.host_codes
        if host_codes is None and any(
            sched_req.data.stream for sched_req in scheduler_output.requests
        ):
            host_codes = codes.to("cpu")
        else:
            pass
        eos_id = AudioSpecialTokens.id(AudioSpecialTokens.end_audio)
        for row_idx, sched_req in enumerate(scheduler_output.requests):
            req_output = outputs[sched_req.request_id]
            request = sched_req.data.req
            # note (rongwen): finished() and retracted mean finished before this step, so this is
            # a lookahead overrun row (the rows finalize's skip_rids drops). A row that reaches
            # max_new_tokens on this step is marked finished only after finalize, so it keeps its frame.
            if (
                req_output.data is None
                or int(req_output.data) == eos_id
                or request.finished()
                or self.req_is_retracted(request)
            ):
                continue
            else:
                pass
            sched_req.data.output_codes.append(codes[row_idx].detach().clone())
            if host_codes is not None and sched_req.data.stream:
                sched_req.data.stream_pending_rows.append(host_codes[row_idx])
            else:
                pass
