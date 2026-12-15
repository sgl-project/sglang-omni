# SPDX-License-Identifier: Apache-2.0
"""Compose request-local media embeddings before SGLang prefill."""

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.sampling.penaltylib.repetition_penalty import apply_scaling_penalties

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.index_translate.frontend import IndexFrontend
from sglang_omni.models.index_translate.requests import TranslationRequest
from sglang_omni.scheduling.types import SchedulerRequest


def loop_continuation(
    generated: list[int],
    *,
    pending: bool = False,
    digit_ids: frozenset[int] = frozenset(),
) -> int | None:
    """Detect a periodic suffix, optionally allowing one unresolved final token."""
    missing = int(pending)
    size = len(generated)
    stall = 4 - missing
    # Qwen emits one token per digit. Allow 100000 and use the longer
    # periodic suffix check below to catch sustained numeric loops.
    if (
        size >= stall
        and generated[-stall:] == generated[-1:] * stall
        and generated[-1] not in digit_ids
    ):
        return generated[-1]
    elif size + missing < 12 or generated[-1] not in generated[-17:-2]:
        return None
    else:
        pass
    for width in range(2, min((size + missing) // 3, 16) + 1):
        if generated[-1] != generated[-1 - width]:
            continue
        else:
            length = width * max(3, (12 + width - 1) // width) - missing
        if size >= length and generated[-length:-width] == generated[width - length :]:
            return generated[-width]
        else:
            continue
    return None


class TranslationRunner(ModelRunner[TranslationRequest]):
    frontend: IndexFrontend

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
