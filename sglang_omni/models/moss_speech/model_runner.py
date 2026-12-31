# SPDX-License-Identifier: Apache-2.0
"""Runner hooks composing dual-channel embeddings and committing sampled rows."""

from __future__ import annotations

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.moss_speech.fsm import MODE_AUDIO, next_mode
from sglang_omni.models.moss_speech.request_builders import MossSpeechSGLangRequestData
from sglang_omni.models.moss_speech.sampling import sample_tokens
from sglang_omni.models.moss_speech.sglang_model import (
    MossSpeechModelOutput,
    MossSpeechSGLangModel,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerRequest


def moss_request_data(request: SchedulerRequest) -> MossSpeechSGLangRequestData:
    assert isinstance(request.data, MossSpeechSGLangRequestData)
    return request.data


class MossSpeechModelRunner(ModelRunner[MossSpeechSGLangRequestData]):
    def __init__(
        self, tp_worker: ModelWorker, output_processor: SGLangOutputProcessor
    ) -> None:
        super().__init__(tp_worker, output_processor)
        assert isinstance(self.model, MossSpeechSGLangModel)

    def custom_prefill_forward(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        assert forward_batch is not None
        assert forward_batch.extend_seq_lens_cpu is not None
        assert forward_batch.extend_prefix_lens_cpu is not None
        assert len(requests) == len(forward_batch.extend_seq_lens_cpu)
        embeddings = []
        for request, prefix_length, extend_length in zip(
            requests,
            forward_batch.extend_prefix_lens_cpu,
            forward_batch.extend_seq_lens_cpu,
        ):
            request_data = moss_request_data(request)
            assert request_data.prompt_rows is not None
            rows = request_data.prompt_rows
            if request_data.output_rows:
                generated_rows = torch.tensor(
                    request_data.output_rows, dtype=torch.long
                )
                rows = torch.cat([rows, generated_rows], dim=0)
            else:
                pass
            current_rows = rows[prefix_length : prefix_length + extend_length]
            if current_rows.shape[0] != extend_length:
                raise RuntimeError(
                    f"MOSS-Speech prefill row mismatch for {request.request_id}"
                )
            else:
                embeddings.append(self.model.rows_to_embeddings(current_rows))
        if embeddings:
            packed_embeddings = torch.cat(embeddings, dim=0)
        else:
            packed_embeddings = self.model.embed_tokens.weight.new_empty(
                (0, self.model.hidden_size)
            )
        attach_omni_prefill_inputs(
            forward_batch,
            OmniPrefillInputs(
                input_embeds=packed_embeddings.to(
                    device=forward_batch.input_ids.device, dtype=self.model.dtype
                )
            ),
        )
        return None

    def before_decode(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
        *,
        is_lookahead: bool = False,
    ) -> None:
        assert forward_batch is not None
        batch_size = len(requests)
        if batch_size == 0:
            return
        else:
            pass
        if forward_batch.input_ids.numel() != batch_size:
            raise RuntimeError("MOSS-Speech decode requires one row per request")
        else:
            pass
        # note (BraveBeter): Pack both channels into SG's native graph input buffer.
        rows = [moss_request_data(request).output_rows[-1] for request in requests]
        forward_batch.input_ids.copy_(
            torch.tensor(
                [text * self.model.audio_vocab_size + audio for text, audio in rows],
                dtype=torch.long,
                device=forward_batch.input_ids.device,
            )
        )

    @staticmethod
    def generator_for(
        request_data: MossSpeechSGLangRequestData, device: torch.device
    ) -> torch.Generator:
        if request_data.rng_generator is None:
            request_data.rng_generator = torch.Generator(device=device)
            request_data.rng_generator.manual_seed(request_data.effective_seed)
        else:
            pass
        return request_data.rng_generator

    def sample_next_token_ids(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        assert isinstance(logits_output, MossSpeechModelOutput)
        assert (
            logits_output.text_logits is not None
            and logits_output.audio_logits is not None
        )
        config = self.model.config
        # note (XXXXRT666): the decode graph pads its batch, so only the leading rows belong to requests.
        text_logits = logits_output.text_logits[: len(requests)].float()
        audio_logits = logits_output.audio_logits[: len(requests)].float()
        audio_logits[:, config.eosp_token_id + 1 :] = float("-inf")
        device = text_logits.device
        channel_sizes = [text_logits.shape[1], audio_logits.shape[1]]
        requests_data = [moss_request_data(request) for request in requests]
        for request_data in requests_data:
            prompt_rows = request_data.prompt_rows
            assert prompt_rows is not None
            last_row = (
                request_data.output_rows[-1]
                if request_data.output_rows
                else prompt_rows[-1]
            )
            request_data.mode = next_mode(last_row, request_data.mode, config)
            if request_data.seen_tokens is None:
                rows = prompt_rows.to(device)
                request_data.seen_tokens = torch.zeros(
                    sum(channel_sizes), dtype=torch.bool, device=device
                )
                request_data.seen_tokens[rows[:, 0]] = True
                request_data.seen_tokens[channel_sizes[0] + rows[:, 1]] = True
            else:
                pass
        seen_tokens = torch.stack(
            [request_data.seen_tokens for request_data in requests_data]
        )
        seen_text, seen_audio = seen_tokens.split(channel_sizes, dim=1)
        parameters = [request_data.params for request_data in requests_data]
        if any(row.do_sample for row in parameters):
            noise = torch.ones(seen_tokens.shape, device=device)
            for request_noise, request_data in zip(noise, requests_data):
                if request_data.params.do_sample:
                    request_noise.exponential_(
                        generator=self.generator_for(request_data, device)
                    )
                else:
                    pass
            text_noise, audio_noise = noise.split(channel_sizes, dim=1)
        else:
            text_noise = audio_noise = None
        audio_tokens = sample_tokens(audio_logits, seen_audio, parameters, audio_noise)
        text_tokens = sample_tokens(
            text_logits, seen_text, parameters, text_noise
        ).masked_fill(
            torch.tensor(
                [[request_data.mode == MODE_AUDIO] for request_data in requests_data],
                device=device,
            ),
            config.modality_pad_token_id,
        )
        seen_text.scatter_(1, text_tokens, True)
        seen_audio.scatter_(1, audio_tokens, True)
        rows = torch.cat([text_tokens, audio_tokens], dim=1)
        for request_data, request_seen_tokens, (text_token, audio_token) in zip(
            requests_data, seen_tokens, rows.tolist()
        ):
            request_data.seen_tokens = request_seen_tokens
            request_data.output_rows.append((text_token, audio_token))
        return torch.where(
            text_tokens == config.modality_pad_token_id, audio_tokens, text_tokens
        ).squeeze(1)

    def lookahead_eligible(self, batch: ScheduleBatch) -> bool:
        """Dual-channel history must be committed before the following step."""
        return False
