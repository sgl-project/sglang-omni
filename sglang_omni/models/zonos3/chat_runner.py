# SPDX-License-Identifier: Apache-2.0
"""Zonos3 chat-layout generation: each step appends one row, a sampled text token or one row of a delayed audio span.

The row a request was fed decides which head reads its hidden state: the audio token and the rows of an open span read the audio head, every other row the text head. Scripted text rows, such as the next chunk of a streamed synthesis, are fed in place of sampled ones.

A guided request decodes beside its twins (the same prompt without the voice references, without the instructions, or without the text's expressive tags), which enter the waiting queue right behind it. While a twin sits in the same step at the same row, the request draws from full + (scale - 1) * (full - twin) of the soft-capped logits, summed over its twins, and the twin is fed the row the request drew. A twin that comes apart (admitted in a different prefill, or finished) stays apart: the request goes on without that guidance and the twin stops.
"""

from __future__ import annotations

import hashlib
import logging

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.zonos3.chat_feedback import (
    ChatEmbeddingTables,
    store_chat_embeddings,
)
from sglang_omni.models.zonos3.chat_format import ChatVocabulary
from sglang_omni.models.zonos3.chat_requests import Zonos3ChatRequestData
from sglang_omni.models.zonos3.request_builders import (
    CONTINUE_TOKEN_ID,
    REPETITION_CODEBOOKS,
    REPETITION_WINDOW_ROWS,
    SEED_BITS,
    STOP_TOKEN_ID,
)
from sglang_omni.models.zonos3.sampling_kernels import NO_CODE, sample_code_rows
from sglang_omni.models.zonos3.sglang_model import Zonos3SGLangModel
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerOutput, SchedulerRequest

# A raw logit this low leaves the soft cap far below every sampled candidate.
EXCLUDED_LOGIT = -1.0e4

logger = logging.getLogger(__name__)


class Zonos3ChatModelRunner(ModelRunner[Zonos3ChatRequestData]):
    """Samples on the device and advances each request's row state on the host every step."""

    # A drafted request's verify embeds the text ids the previous round left on the device, so the next round can launch before the host records them.
    supports_speculative_async_decode: bool = True

    def __init__(
        self,
        model_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        *,
        model: Zonos3SGLangModel,
        vocabulary: ChatVocabulary,
    ) -> None:
        super().__init__(model_worker, output_processor)
        self.zonos3_model = model
        self.audio_token_id = vocabulary.control("audio")
        config = model.config
        self.config = config
        decode_buffer = model.decode_input_embedding.weight
        device = decode_buffer.device
        self.device = device
        self.decode_capacity = decode_buffer.shape[0]
        # A request's req_pool_idx addresses its sampling state for its whole life.
        pool_row_count = model_worker.model_runner.req_to_token_pool.req_to_token.shape[
            0
        ]
        self.generated_row_counts = torch.zeros(
            pool_row_count, dtype=torch.int64, device=device
        )
        # Reuse the increments across batches, including prefills larger than the decode buffer.
        self.row_increments = torch.ones_like(self.generated_row_counts)
        self.repetition_windows = torch.full(
            (pool_row_count, REPETITION_CODEBOOKS, REPETITION_WINDOW_ROWS),
            NO_CODE,
            dtype=torch.int64,
            device=device,
        )
        self.repetition_window_counts = torch.zeros(
            (pool_row_count, REPETITION_CODEBOOKS, config.codebook_size),
            dtype=torch.int32,
            device=device,
        )
        self.feedback_embeddings = torch.zeros(
            (pool_row_count, decode_buffer.shape[1]),
            dtype=decode_buffer.dtype,
            device=device,
        )
        self.embedding_tables: ChatEmbeddingTables | None = self.bind_embedding_tables(
            None
        )
        logger.info(f"Chat feedback fusion: {self.embedding_tables is not None}")
        self.decode_row_ids = torch.arange(
            self.decode_capacity, dtype=torch.int64, device=device
        )
        self.continue_token_ids = torch.full(
            (self.decode_capacity,), CONTINUE_TOKEN_ID, dtype=torch.int64, device=device
        )
        # Each request's temperature, top-p and repetition penalty, its top-k and its seed, written once at prefill.
        self.sampling_knobs = torch.ones(
            (3, pool_row_count), dtype=torch.float32, device=device
        )
        self.top_ks = torch.ones(pool_row_count, dtype=torch.int64, device=device)
        self.seeds = torch.zeros(pool_row_count, dtype=torch.int64, device=device)
        self.prefill_next_token_ids: torch.Tensor | None = None

    def bind_embedding_tables(
        self, previous: ChatEmbeddingTables | None
    ) -> ChatEmbeddingTables | None:
        """Refresh the binding after a reload, or use eager embedding for unsupported layouts."""
        output = self.feedback_embeddings
        if (
            not output.is_cuda
            or not current_platform.is_cuda()
            or output.dtype != torch.bfloat16
            # PyTorch exposes no public query for hooks bypassed by direct table reads.
            or torch.nn.modules.module._global_forward_hooks  # noqa: leading-underscore
            or torch.nn.modules.module._global_forward_pre_hooks  # noqa: leading-underscore
        ):
            return None
        elif any(
            type(embedder) is not torch.nn.Embedding
            or "forward" in vars(embedder)
            or embedder.max_norm is not None
            or embedder._forward_hooks  # noqa: leading-underscore
            or embedder._forward_pre_hooks  # noqa: leading-underscore
            for embedder in self.zonos3_model.embedders
        ):
            return None
        else:
            weights = tuple(embedder.weight for embedder in self.zonos3_model.embedders)
        if len(weights) <= 1 or len(weights) != self.config.context_codebook_count + 1:
            return None
        elif any(
            weight.dtype != torch.bfloat16
            or weight.device != output.device
            or weight.is_neg()
            or not weight.is_contiguous()
            or weight.ndim != 2
            or weight.shape[0] == 0
            or weight.shape[1] != output.shape[1]
            for weight in weights
        ):
            return None
        elif any(weight.shape != weights[0].shape for weight in weights[1:-1]):
            return None
        elif previous is not None and all(
            weight.data_ptr() == pointer and weight.shape == bound.shape
            for weight, bound, pointer in zip(
                weights, previous.weights, previous.pointers, strict=True
            )
        ):
            return previous
        else:
            return ChatEmbeddingTables(weights)

    def custom_prefill_forward(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult | None:
        assert forward_batch is not None
        model = self.zonos3_model
        embeddings = model.embed_rows(
            torch.cat(
                [request.data.generation_input.prompt_rows for request in requests]
            ).to(self.device, non_blocking=True)
        )
        row_offset = 0
        for request in requests:
            generation_input = request.data.generation_input
            for segment in generation_input.context_segments:
                first_row = row_offset + segment.first_row
                embeddings[first_row : first_row + segment.row_count] = (
                    model.embed_context(segment).float()
                )
            row_offset += generation_input.prompt_rows.shape[0]
        attach_omni_prefill_inputs(
            forward_batch,
            OmniPrefillInputs(
                input_embeds=embeddings.to(model.multi_output.weight.dtype)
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
        assert forward_batch is not None and not is_lookahead
        batch_size = int(forward_batch.batch_size)
        torch.index_select(
            self.feedback_embeddings,
            0,
            forward_batch.req_pool_indices[:batch_size],
            out=self.zonos3_model.decode_input_embedding.weight[:batch_size],
        )
        forward_batch.input_ids = self.decode_row_ids[:batch_size]
        forward_batch.input_embeds = None

    def next_input_token_ids(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor | None:
        return self.continue_token_ids[: len(requests)]

    def post_prefill(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        assert forward_batch is not None
        hidden_states = result.logits_output.hidden_states
        last_token_indices = (
            torch.cumsum(forward_batch.extend_seq_lens.to(hidden_states.device), dim=0)
            - 1
        )
        pool_rows = forward_batch.req_pool_indices[: len(requests)]
        self.generated_row_counts.index_fill_(0, pool_rows, 0)
        self.repetition_windows.index_fill_(0, pool_rows, NO_CODE)
        self.repetition_window_counts.index_fill_(0, pool_rows, 0)
        generation_inputs = [request.data.generation_input for request in requests]
        # note (Gabriel Clark): tensor-parallel ranks sample the same rows only from the same seeds, so an unseeded request derives its seed from its id.
        seeds = [
            (
                int.from_bytes(
                    hashlib.sha256(request.data.req.rid.encode()).digest()[:8], "little"
                )
                % 2**SEED_BITS
                if generation_input.seed is None
                else generation_input.seed
            )
            for request, generation_input in zip(
                requests, generation_inputs, strict=True
            )
        ]
        for request, seed in zip(requests, seeds, strict=True):
            request.data.text_generator = torch.Generator(device=self.device)
            request.data.text_generator.manual_seed(seed)
        self.sampling_knobs[:, pool_rows] = torch.tensor(
            [
                [
                    generation_input.temperature
                    for generation_input in generation_inputs
                ],
                [generation_input.top_p for generation_input in generation_inputs],
                [
                    generation_input.repetition_penalty
                    for generation_input in generation_inputs
                ],
            ],
            dtype=torch.float32,
            device=self.device,
        )
        self.top_ks[pool_rows] = torch.tensor(
            [generation_input.top_k for generation_input in generation_inputs],
            device=self.device,
        )
        self.seeds[pool_rows] = torch.tensor(seeds, device=self.device)
        self.prefill_next_token_ids = self.advance_rows(
            hidden_states[last_token_indices], pool_rows, requests
        )

    def ensure_next_token_ids(
        self,
        batch_result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        scheduler_output: SchedulerOutput,
    ) -> None:
        """A prefill's first rows were sampled in post_prefill."""
        if self.prefill_next_token_ids is None:
            super().ensure_next_token_ids(
                batch_result, forward_batch, schedule_batch, scheduler_output
            )
        else:
            batch_result.next_token_ids = self.prefill_next_token_ids
            self.prefill_next_token_ids = None

    def post_decode(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        assert forward_batch is not None
        request_count = len(requests)
        result.next_token_ids = self.advance_rows(
            result.logits_output.hidden_states[:request_count],
            forward_batch.req_pool_indices[:request_count],
            requests,
        )

    def advance_rows(
        self,
        hidden_states: torch.Tensor,
        pool_rows: torch.Tensor,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        """Samples each request's next row from hidden_states [requests, hidden], stages its embedding as the next decode input, and returns the scheduler's continue or stop token per request."""
        model = self.zonos3_model
        config = self.config
        # note (zhaochenyang20): Sampling and feedback kernels both read pool rows with unit stride.
        pool_rows = pool_rows.contiguous()
        twins_of = self.guidance_pairs(requests)
        guided_of = {
            twin: guided for guided, twins in twins_of.items() for twin in twins
        }
        # A twin whose request is gone stops; a paired twin is fed its request's row.
        audio_indices = [
            index
            for index, request in enumerate(requests)
            if request.data.is_in_audio_span
            and (request.data.guided is None or index in guided_of)
        ]
        sampled_text_indices = [
            index
            for index, request in enumerate(requests)
            if not request.data.is_in_audio_span
            and not request.data.is_script_pending
            and request.data.guided is None
        ]
        sampled_code_rows: dict[int, list[int]] = {}
        if audio_indices:
            if len(audio_indices) == len(requests):
                audio_hidden_states = hidden_states
                audio_pool_rows = pool_rows
            else:
                audio_index_tensor = torch.tensor(audio_indices, device=self.device)
                audio_hidden_states = hidden_states[audio_index_tensor]
                audio_pool_rows = pool_rows[audio_index_tensor]
            logits = model.compute_logits(audio_hidden_states)
            # Only the first codebook ends a span; the others follow it by the delay.
            logits[:, 1:, config.end_of_audio_id].fill_(EXCLUDED_LOGIT)
            too_early = [
                row
                for row, index in enumerate(audio_indices)
                if not self.may_end_span(requests[index].data)
            ]
            if too_early:
                logits[:, 0, config.end_of_audio_id].index_fill_(
                    0, torch.tensor(too_early, device=self.device), EXCLUDED_LOGIT
                )
            else:
                pass
            row_of = {index: row for row, index in enumerate(audio_indices)}
            guided_indices = [index for index in audio_indices if index in twins_of]
            plain_indices = [
                index
                for index in audio_indices
                if index not in twins_of and index not in guided_of
            ]
            if plain_indices:
                if len(plain_indices) == len(audio_indices):
                    plain_logits = logits
                    plain_pool_rows = audio_pool_rows
                else:
                    plain_rows = torch.tensor(
                        [row_of[index] for index in plain_indices], device=self.device
                    )
                    plain_logits = logits[plain_rows]
                    plain_pool_rows = audio_pool_rows[plain_rows]
                sampled_code_rows.update(
                    zip(
                        plain_indices,
                        self.sample_codes(
                            plain_logits,
                            plain_pool_rows,
                            plain_indices,
                            requests,
                            softcap=config.logit_softcap,
                        ),
                        strict=True,
                    )
                )
            else:
                pass
            if guided_indices:
                # Each (guided position, twin) pair adds (scale - 1) * (full - twin) to the guided request's logits.
                pairs = [
                    (position, twin)
                    for position, index in enumerate(guided_indices)
                    for twin in twins_of[index]
                ]
                full_logits = logits[[row_of[index] for index in guided_indices]]
                full, twin_capped = (
                    config.logit_softcap
                    * torch.tanh(head_logits.float() / config.logit_softcap)
                    for head_logits in (
                        full_logits,
                        logits[[row_of[twin] for _, twin in pairs]],
                    )
                )
                positions = torch.tensor(
                    [position for position, _ in pairs], device=self.device
                )
                weights = torch.tensor(
                    [requests[twin].data.guidance_scale - 1.0 for _, twin in pairs],
                    device=self.device,
                )[:, None, None]
                mixed = full.index_add(
                    0, positions, weights * (full[positions] - twin_capped)
                )
                sampled_code_rows.update(
                    zip(
                        guided_indices,
                        self.sample_codes(
                            # The guided mix can fall below a capped excluded logit, so exclusions stay out by name.
                            mixed.masked_fill(
                                full_logits <= EXCLUDED_LOGIT / 2, float("-inf")
                            ),
                            pool_rows[torch.tensor(guided_indices, device=self.device)],
                            guided_indices,
                            requests,
                            softcap=None,
                        ),
                        strict=True,
                    )
                )
                for twin, guided in guided_of.items():
                    if guided in sampled_code_rows:
                        sampled_code_rows[twin] = sampled_code_rows[guided]
                    else:
                        pass
            else:
                pass
            self.generated_row_counts.index_add_(
                0, audio_pool_rows, self.row_increments[: len(audio_indices)]
            )
        else:
            pass
        sampled_text_ids: list[int] = []
        if sampled_text_indices:
            text_logits = model.compute_text_logits(
                hidden_states[torch.tensor(sampled_text_indices, device=self.device)]
            ).float()
            # The text head is trained through the same soft cap as the audio head.
            text_logits = config.logit_softcap * torch.tanh(
                text_logits / config.logit_softcap
            )
            sampled_text_ids = [
                self.sample_text_id(text_logits[row_index], requests[index].data)
                for row_index, index in enumerate(sampled_text_indices)
            ]
            text_logprob_entries = dict(
                zip(
                    sampled_text_indices,
                    self.text_logprob_entries(
                        text_logits,
                        [requests[index].data for index in sampled_text_indices],
                        sampled_text_ids,
                    ),
                    strict=True,
                )
            )
        else:
            text_logprob_entries = {}
        sampled_text = dict(zip(sampled_text_indices, sampled_text_ids, strict=True))
        for twin_index, guided_index in guided_of.items():
            if guided_index in sampled_text:
                sampled_text[twin_index] = sampled_text[guided_index]
            else:
                pass
        next_rows: list[list[int]] = []
        next_token_ids: list[int] = []
        for index, request in enumerate(requests):
            request_data = request.data
            if (
                request_data.req.finished()
                or self.req_is_retracted(request_data.req)
                or (request_data.guided is not None and index not in guided_of)
            ):
                next_rows.append(
                    [config.audio_pad_id] * config.codebook_count + [config.text_pad_id]
                )
                next_token_ids.append(STOP_TOKEN_ID)
            elif request_data.is_in_audio_span:
                row, is_finished = self.append_audio_row(
                    request_data, sampled_code_rows[index]
                )
                next_rows.append(row + [config.text_pad_id])
                next_token_ids.append(
                    STOP_TOKEN_ID if is_finished else CONTINUE_TOKEN_ID
                )
            else:
                logprob_entry = (
                    None
                    if request_data.is_script_pending
                    else text_logprob_entries.get(index)
                )
                token_id, is_finished = self.append_text_token(
                    request_data, sampled_text.get(index)
                )
                if logprob_entry is not None:
                    request_data.text_logprobs.append(logprob_entry)
                else:
                    pass
                next_rows.append(
                    [config.audio_pad_id] * config.codebook_count + [token_id]
                )
                next_token_ids.append(
                    STOP_TOKEN_ID if is_finished else CONTINUE_TOKEN_ID
                )
        next_row_tensor = torch.tensor(next_rows, dtype=torch.int64, device=self.device)
        self.embedding_tables = self.bind_embedding_tables(self.embedding_tables)
        if self.embedding_tables is not None:
            store_chat_embeddings(
                next_row_tensor,
                self.embedding_tables,
                pool_rows=pool_rows,
                output=self.feedback_embeddings,
            )
        else:
            self.feedback_embeddings[pool_rows] = model.embed_rows(next_row_tensor).to(
                self.feedback_embeddings.dtype
            )
        return torch.tensor(next_token_ids, dtype=torch.int64)

    def guidance_pairs(self, requests: list[SchedulerRequest]) -> dict[int, list[int]]:
        """The indices of each guided request's twins that sit at its row in this step; a twin found apart is parted for good.

        A twin that is not in the result (parted, or its request gone) stops at this step.
        """
        index_of = {id(request.data): index for index, request in enumerate(requests)}
        twins_of: dict[int, list[int]] = {}
        for index, request in enumerate(requests):
            request_data = request.data
            in_step = []
            for twin in list(request_data.twins):
                twin_index = index_of.get(id(twin))
                if (
                    twin_index is not None
                    and not twin.req.finished()
                    and not request_data.req.finished()
                    and len(twin.req.output_ids) == len(request_data.req.output_ids)
                    and twin.is_in_audio_span == request_data.is_in_audio_span
                ):
                    in_step.append(twin_index)
                else:
                    if not request_data.req.finished():
                        logger.warning(
                            "Zonos3 request %s goes on without its %s guidance: that "
                            "twin is not in step with it",
                            request_data.req.rid,
                            twin.req.rid.rsplit(":without_", 1)[-1],
                        )
                    else:
                        pass
                    # The twin keeps its guided link, which marks it parted: it stops at its next step.
                    request_data.twins.remove(twin)
            if in_step:
                twins_of[index] = in_step
            else:
                pass
        return twins_of

    def sample_codes(
        self,
        logits: torch.Tensor,
        pool_rows: torch.Tensor,
        indices: list[int],
        requests: list[SchedulerRequest],
        *,
        softcap: float | None,
    ) -> list[list[int]]:
        """Sample in the order of indices, with logits and pool rows already selected in that order."""
        return sample_code_rows(
            logits,
            pool_rows,
            self.sampling_knobs,
            self.top_ks,
            self.seeds,
            self.generated_row_counts,
            self.repetition_windows,
            self.repetition_window_counts,
            max_top_k=max(
                requests[index].data.generation_input.top_k for index in indices
            ),
            pad_id=self.config.audio_pad_id,
            codebook_size=self.config.codebook_size,
            softcap=softcap,
            use_chat_short_keys=current_platform.is_cuda(),
        ).tolist()

    def sample_text_id(
        self, logits: torch.Tensor, request_data: Zonos3ChatRequestData
    ) -> int:
        """One text id from float32 logits [text vocab]: greedy at temperature 0, else top-k and top-p sampling from the request's generator."""
        generation_input = request_data.generation_input
        if generation_input.text_temperature == 0.0:
            return int(logits.argmax())
        else:
            top_logits, top_ids = torch.topk(
                logits / generation_input.text_temperature, generation_input.text_top_k
            )
            probabilities = torch.softmax(top_logits, dim=0)
            # A candidate stays while the probability mass before it is below top_p.
            probabilities[
                probabilities.cumsum(0) - probabilities >= generation_input.text_top_p
            ] = 0.0
            return int(
                top_ids[
                    torch.multinomial(
                        probabilities, 1, generator=request_data.text_generator
                    )
                ]
            )

    @staticmethod
    def text_logprob_entries(
        text_logits: torch.Tensor,
        requests_data: list[Zonos3ChatRequestData],
        sampled_text_ids: list[int],
    ) -> list[tuple[float, list[tuple[int, float]]] | None]:
        """Per row of soft-capped logits [requests, text vocab]: the sampled token's log-probability at temperature 1 and the request's top_logprobs likeliest (id, log-probability) pairs, or None when the request asked for none."""
        asking_rows = [
            row
            for row, request_data in enumerate(requests_data)
            if request_data.generation_input.top_logprobs > 0
        ]
        entries: list[tuple[float, list[tuple[int, float]]] | None] = [None] * len(
            requests_data
        )
        if not asking_rows:
            return entries
        else:
            pass
        text_logprobs = torch.log_softmax(
            text_logits[torch.tensor(asking_rows, device=text_logits.device)], dim=-1
        )
        max_alternative_count = max(
            requests_data[row].generation_input.top_logprobs for row in asking_rows
        )
        top_logprobs, top_ids = (
            tensor.tolist()
            for tensor in torch.topk(text_logprobs, max_alternative_count, dim=-1)
        )
        sampled_logprobs = text_logprobs.gather(
            1,
            torch.tensor(
                [[sampled_text_ids[row]] for row in asking_rows],
                device=text_logits.device,
            ),
        )[:, 0].tolist()
        for position, row in enumerate(asking_rows):
            alternative_count = requests_data[row].generation_input.top_logprobs
            entries[row] = (
                sampled_logprobs[position],
                list(
                    zip(
                        top_ids[position][:alternative_count],
                        top_logprobs[position][:alternative_count],
                        strict=True,
                    )
                ),
            )
        return entries

    @staticmethod
    def may_end_span(request_data: Zonos3ChatRequestData) -> bool:
        """Whether the open span's next first-codebook sample may be end-of-audio: the first span reaches min_new_frames frames past its prefix first."""
        generation_input = request_data.generation_input
        if (
            request_data.completed_span_count > 0
            or request_data.span_frame_count is not None
        ):
            return True
        else:
            # The next row's first codebook carries frame len(span_rows).
            new_frame_count = (
                len(request_data.span_rows)
                - generation_input.span_prefix_codes.shape[0]
            )
            return new_frame_count >= generation_input.min_new_frames

    def append_audio_row(
        self, request_data: Zonos3ChatRequestData, sampled_codes: list[int]
    ) -> tuple[list[int], bool]:
        """The open span's next delayed row from the step's sampled codes, and whether the request ends with it.

        Codebook c carries frame row - c: padding before its first frame, the given code of a prefix frame, end-of-audio at the span's frame count, padding after.
        """
        config = self.config
        prefix_codes = request_data.generation_input.span_prefix_codes
        row_index = len(request_data.span_rows)
        if (
            request_data.span_frame_count is None
            and sampled_codes[0] == config.end_of_audio_id
        ):
            request_data.span_frame_count = row_index
        else:
            pass
        frame_count = request_data.span_frame_count
        codebook_count = config.codebook_count
        prefix_frame_count = prefix_codes.shape[0]
        last_frame_index = row_index - codebook_count + 1
        if (
            frame_count is None
            and last_frame_index >= prefix_frame_count
            and len(sampled_codes) == codebook_count
            and max(sampled_codes) < config.codebook_size
        ):
            # note (zhaochenyang20): Guidance twins share the sampled codes but each span owns its delayed rows.
            row: list[int] = sampled_codes.copy()
        else:
            row = []
            last_code = config.codebook_size - 1
            for codebook_index in range(codebook_count):
                frame_index = row_index - codebook_index
                if frame_index < 0 or (
                    frame_count is not None and frame_index > frame_count
                ):
                    row.append(config.audio_pad_id)
                elif frame_index < prefix_frame_count:
                    row.append(int(prefix_codes[frame_index, codebook_index]))
                elif frame_index == frame_count:
                    row.append(config.end_of_audio_id)
                else:
                    row.append(min(sampled_codes[codebook_index], last_code))
        request_data.span_rows.append(row)
        if last_frame_index >= prefix_frame_count and (
            frame_count is None or last_frame_index < frame_count
        ):
            request_data.complete_frames.append(
                [
                    request_data.span_rows[last_frame_index + codebook_index][
                        codebook_index
                    ]
                    for codebook_index in range(codebook_count)
                ]
            )
        else:
            pass
        if frame_count is None or last_frame_index < frame_count:
            return row, False
        else:
            # The row that carries the last codebook's end-of-audio closes the span.
            scripted_text_ids = request_data.generation_input.scripted_text_ids
            request_data.is_in_audio_span = False
            request_data.span_rows = []
            request_data.span_frame_count = None
            request_data.is_script_pending = request_data.completed_span_count < len(
                scripted_text_ids
            )
            request_data.completed_span_count += 1
            request_data.scripted_position = 0
            return row, not request_data.is_script_pending

    def on_speculative_tokens(
        self, scheduler_request: SchedulerRequest, token_ids: list[int]
    ) -> None:
        """A drafted request's committed text ids, its stop included, as post_decode would record them."""
        for token_id in token_ids:
            self.append_text_token(scheduler_request.data, token_id)

    def append_text_token(
        self, request_data: Zonos3ChatRequestData, sampled_token_id: int | None
    ) -> tuple[int, bool]:
        """The next text row's id, scripted or sampled, and whether the request ends with it."""
        generation_input = request_data.generation_input
        if request_data.is_script_pending:
            script = generation_input.scripted_text_ids[
                request_data.completed_span_count - 1
            ]
            token_id = script[request_data.scripted_position]
            request_data.scripted_position += 1
            request_data.is_script_pending = request_data.scripted_position < len(
                script
            )
            is_finished = False
        else:
            assert sampled_token_id is not None
            token_id = sampled_token_id
            request_data.text_token_ids.append(token_id)
            is_finished = token_id in generation_input.stop_token_ids
        request_data.is_in_audio_span = token_id == self.audio_token_id
        return token_id, is_finished
