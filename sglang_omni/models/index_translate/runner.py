# SPDX-License-Identifier: Apache-2.0
"""Compose request-local media embeddings before SGLang prefill."""

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.index_translate.frontend import IndexFrontend
from sglang_omni.models.index_translate.requests import TranslationRequest
from sglang_omni.scheduling.types import SchedulerRequest


def loop_continuation(generated: list[int]) -> int | None:
    """Catch single-token stalls earlier than repeated multi-token phrases."""
    if len(generated) >= 4 and generated[-4:] == generated[-1:] * 4:
        return generated[-1]
    elif len(generated) < 12:
        return None
    else:
        pass
    for width in range(2, min(len(generated) // 3, 16) + 1):
        copies = max(3, (12 + width - 1) // width)
        block = generated[-width:]
        if generated[-width * copies :] == block * copies:
            return block[0]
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

    def process_sampling_logits(
        self, logits_output: LogitsProcessorOutput, requests: list[SchedulerRequest]
    ) -> None:
        for index, request in enumerate(requests):
            translation = request.data
            if (
                isinstance(translation, TranslationRequest)
                and translation.is_default_asr
            ):
                assert translation.req is not None
                token = loop_continuation(translation.req.output_ids)
                if token is not None:
                    # Mask one continuation for this step, leaving every other word eligible.
                    logits_output.next_token_logits[index, token] = -torch.inf
                else:
                    pass
            else:
                pass
