# SPDX-License-Identifier: Apache-2.0
"""Compose request-local media embeddings before SGLang prefill."""

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.sampling.penaltylib.repetition_penalty import apply_scaling_penalties

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.index_translate.frontend import IndexFrontend
from sglang_omni.models.index_translate.loop_guard import (
    VerifyLoopGuard,
    loop_continuation,
)
from sglang_omni.models.index_translate.requests import TranslationRequest
from sglang_omni.scheduling.types import SchedulerRequest


class TranslationRunner(ModelRunner[TranslationRequest]):
    frontend: IndexFrontend
    # Media enters only at prefill, and the loop guard reads the tokens a verify leaves on the device.
    supports_speculative_async_decode = True
    speculative_repetition_penalty_owner = "verify_logits"
    verify_loop_guard: VerifyLoopGuard | None = None

    def before_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        assert forward_batch is not None
        batch = [request.data for request in requests]
        clips = [clip for row in batch for clip in row.audio_features]
        pictures = [row for row in batch if row.image_pixels is not None]
        if (
            not clips
            and not pictures
            and not any(row.audio_embeddings for row in batch)
        ):
            return
        else:
            encoded = iter(self.frontend.encode_clips(clips) if clips else [])
        if pictures:
            pixels = torch.cat([row.image_pixels for row in pictures])
            grid = torch.cat([row.image_grid for row in pictures])
            lengths = [len(row.image_positions) for row in pictures]
            images = iter(self.frontend.image(pixels, grid).split(lengths))
        else:
            images = iter(())
        model = self.tp_worker.model_runner.model
        embeddings = model.get_input_embeddings()(forward_batch.input_ids)
        offset = 0
        for translation, count in zip(
            batch, forward_batch.extend_seq_lens_cpu, strict=True
        ):
            assert isinstance(translation, TranslationRequest)
            rows = embeddings[offset : offset + count]
            if translation.audio_features:
                translation.audio_embeddings = [
                    next(encoded) for _ in translation.audio_features
                ]
            else:
                pass
            for start, audio in zip(
                translation.audio_starts, translation.audio_embeddings, strict=True
            ):
                start -= int(self.frontend.audio_rows is not None)
                rows[start : start + len(audio)] = audio
            if translation.image_pixels is not None:
                assert translation.image_positions is not None
                rows[translation.image_positions.to(rows.device)] = next(images)
            else:
                pass
            offset += count
        attach_omni_prefill_inputs(
            forward_batch, OmniPrefillInputs(input_embeds=embeddings)
        )

    def lookahead_eligible(self, batch: ScheduleBatch) -> bool:
        # Async sampling sees one fewer committed token. Drain only if that token can complete a loop.
        return super().lookahead_eligible(batch) and not any(
            isinstance(req.omni_data, TranslationRequest)
            and req.omni_data.guard_repetition
            and loop_continuation(
                req.output_ids, pending=True, digit_ids=req.omni_data.digit_ids
            )
            is not None
            for req in batch.reqs
        )

    def sample_next_token_ids(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        # Keep output history on the sampling stream. The last token may
        # still be in flight when the CPU launches the next decode step.
        # A runner serves one checkpoint. Only its default Chinese ASR
        # requests carry an automatic penalty, including in a mixed batch.
        penalty = next(
            (r.data.asr_penalty for r in requests if r.data.asr_penalty is not None),
            None,
        )
        if penalty is None:
            return super().sample_next_token_ids(
                logits_output, forward_batch, schedule_batch, requests
            )
        else:
            rows = [r.data for r in requests]
            logits = logits_output.next_token_logits
        if any(r.asr_factors is not None for r in rows):
            neutral = torch.ones_like(logits[0], dtype=torch.float32)
            factors = torch.stack(
                [r.asr_factors if r.asr_factors is not None else neutral for r in rows]
            )
            apply_scaling_penalties(logits, factors)
        else:
            factors = torch.ones_like(logits, dtype=torch.float32)
        ids = super().sample_next_token_ids(
            logits_output, forward_batch, schedule_batch, requests
        )
        factors.scatter_(1, ids.long().view(-1, 1), penalty)
        for r, history in zip(rows, factors.unbind(), strict=True):
            if r.asr_penalty is not None:
                r.asr_factors = history
            else:
                pass
        return ids

    def process_sampling_logits(
        self, logits_output: LogitsProcessorOutput, requests: list[SchedulerRequest]
    ) -> None:
        for index, request in enumerate(requests):
            translation = request.data
            if (
                isinstance(translation, TranslationRequest)
                and translation.guard_repetition
            ):
                assert translation.req is not None
                generated = translation.req.output_ids
                if generated:
                    token = loop_continuation(
                        generated, digit_ids=translation.digit_ids
                    )
                else:
                    token = translation.timestamp_start_id
                    translation.timestamp_start_id = None
                if token is not None:
                    logits_output.next_token_logits[index, token] = -torch.inf
                else:
                    pass
            else:
                pass

    def speculative_penalized_rows(self, requests: list[Req]) -> list[int]:
        # The scheduler hands a verify its requests only when one of them is penalized.
        penalized = super().speculative_penalized_rows(requests)
        guarded = [
            index
            for index, request in enumerate(requests)
            if request.omni_data.guard_repetition
        ]
        return sorted({*penalized, *guarded})

    def apply_speculative_output_penalties(
        self,
        verify_logits: torch.Tensor,
        verify_batch: ForwardBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        super().apply_speculative_output_penalties(
            verify_logits, verify_batch, requests
        )
        guarded = [request.data.guard_repetition for request in requests]
        if any(guarded):
            assert self.verify_loop_guard is not None
            self.verify_loop_guard.block_loops(
                verify_logits,
                verify_batch.req_pool_indices,
                verify_batch.input_ids.view(len(requests), -1),
                torch.tensor(guarded, pin_memory=True).to(
                    self.device, non_blocking=True
                ),
            )
        else:
            pass

    def record_speculative_output(
        self, batch: ScheduleBatch, result: GenerationBatchResult, *, is_prefill: bool
    ) -> None:
        super().record_speculative_output(batch, result, is_prefill=is_prefill)
        guarded = [r.omni_data for r in batch.reqs if r.omni_data.guard_repetition]
        if not guarded:
            return
        elif self.verify_loop_guard is None:
            pool = self.tp_worker.model_runner.req_to_token_pool
            self.verify_loop_guard = VerifyLoopGuard(
                len(pool.req_to_token), guarded[0].digit_ids, self.device
            )
        else:
            pass
        if is_prefill:
            self.verify_loop_guard.restart(
                batch.req_pool_indices,
                [request.output_ids for request in batch.reqs],
                result.next_token_ids,
            )
        else:
            self.verify_loop_guard.commit(
                batch.req_pool_indices,
                result.next_token_ids.view(len(batch.reqs), -1),
                result.accept_lens,
            )
