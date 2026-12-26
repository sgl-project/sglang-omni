# SPDX-License-Identifier: Apache-2.0
"""Native SGLang requests of the LLaVA-OneVision-2.5 language model."""

from __future__ import annotations

from array import array
from dataclasses import dataclass

import torch
from sglang.srt.managers.schedule_batch import MultimodalInputs, Req
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.llava_onevision2_5.constants import INVALID_REQUEST_PREFIX
from sglang_omni.models.llava_onevision2_5.hf_config import STOP_TOKEN_IDS
from sglang_omni.models.llava_onevision2_5.rope_positions import (
    RopePositions,
    visual_span_starts,
)
from sglang_omni.scheduling.sglang_backend.request_data import (
    EmbeddingSpan,
    SGLangARRequestData,
)


@dataclass(kw_only=True)
class LlavaOnevision25RequestData(SGLangARRequestData):
    """allowed_token_ids limits what every step of the request can sample; empty means no limit."""

    allowed_token_ids: tuple[int, ...] = ()


class LlavaOnevision25Request(Req):
    """A request that keeps one position per token. SGLang appends those of all generated tokens at every attempt to admit a retracted request, so what an earlier attempt appended has to go first."""

    def init_next_round_input(
        self,
        tree_cache: BasePrefixCache | None = None,
        cow_mamba: bool | None = None,
        *,
        defer_cow_slot: bool = False,
    ) -> None:
        if self.multimodal_inputs is None:
            pass
        else:
            prompt_length = len(self.origin_input_ids)
            self.multimodal_inputs.mrope_positions = (
                self.multimodal_inputs.mrope_positions[:, :prompt_length]
            )
        super().init_next_round_input(
            tree_cache, cow_mamba, defer_cow_slot=defer_cow_slot
        )


def set_rope_positions(request: Req, positions: RopePositions) -> None:
    """Place the prompt of a native request; its generated tokens continue from the text cursor."""
    request.multimodal_inputs = MultimodalInputs(
        mm_items=[],
        mrope_positions=positions.axes,
        mrope_position_delta=torch.tensor([[positions.delta]]),
    )


def place_embeddings(
    span_starts: list[int], embeddings: list[torch.Tensor]
) -> list[EmbeddingSpan]:
    return [
        EmbeddingSpan(
            start=span_start,
            end=span_start + len(frame_embeddings),
            input_embeds=frame_embeddings,
        )
        for span_start, frame_embeddings in zip(span_starts, embeddings, strict=True)
    ]


def visual_embedding_spans(
    input_ids: list[int], embeddings: list[torch.Tensor]
) -> list[EmbeddingSpan]:
    """Put each frame's embeddings on its run of image pads, in prompt order."""
    return place_embeddings(
        visual_span_starts(input_ids, list(map(len, embeddings))), embeddings
    )


def build_sampling_params(
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    vocab_size: int,
    tokenizer: PreTrainedTokenizerBase,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    stop: list[str] | None = None,
    seed: int | None = None,
) -> SamplingParams:
    """Checked sampling values as the engine takes them; temperature 0 is greedy."""
    sampling_params = SamplingParams(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        stop=stop,
        sampling_seed=seed,
        # note (Yanchuan): the generation config of the 9B names one of the two only, and following it never ends an answer.
        stop_token_ids=set(STOP_TOKEN_IDS),
    )
    try:
        sampling_params.normalize(tokenizer)
        sampling_params.verify(vocab_size)
    except ValueError as error:
        raise ValueError(f"{INVALID_REQUEST_PREFIX} {error}") from error
    return sampling_params


def assemble_request(
    *,
    request_id: str,
    input_ids: list[int],
    positions: RopePositions | None,
    embedding_spans: list[EmbeddingSpan],
    sampling_params: SamplingParams,
    vocab_size: int,
    tokenizer: PreTrainedTokenizerBase,
) -> LlavaOnevision25RequestData:
    """A request over input_ids from finished parts. A step of a session has no positions yet, because they cover the history that the session puts ahead of its ids."""
    request = LlavaOnevision25Request(
        rid=request_id,
        origin_input_text="",
        origin_input_ids=array("q", input_ids),
        sampling_params=sampling_params,
        vocab_size=vocab_size,
    )
    request.tokenizer = tokenizer
    if positions is None:
        pass
    else:
        set_rope_positions(request, positions)
    return LlavaOnevision25RequestData(
        req=request,
        input_ids=torch.tensor(input_ids, dtype=torch.int64),
        max_new_tokens=sampling_params.max_new_tokens,
        enforce_request_limits=True,
        # note (Yanchuan): a prefill reads the spans here for every request; the session bridge fills the field for a session step.
        session_embedding_spans=embedding_spans,
    )


def build_generation_request(
    *,
    request_id: str,
    input_ids: list[int],
    positions: RopePositions | None,
    embedding_spans: list[EmbeddingSpan],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    vocab_size: int,
    tokenizer: PreTrainedTokenizerBase,
) -> LlavaOnevision25RequestData:
    """A request over input_ids with its own sampling values; temperature 0 is greedy."""
    return assemble_request(
        request_id=request_id,
        input_ids=input_ids,
        positions=positions,
        embedding_spans=embedding_spans,
        sampling_params=build_sampling_params(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            vocab_size=vocab_size,
            tokenizer=tokenizer,
        ),
        vocab_size=vocab_size,
        tokenizer=tokenizer,
    )
