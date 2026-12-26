# SPDX-License-Identifier: Apache-2.0
"""Zonos3 chat-layout generation requests: prompt rows and the generation plan in, audio codes and text out."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field, replace

import torch
from sglang.srt.managers.req import Req
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.models.zonos3.chat_format import ChatVocabulary, audio_span_rows
from sglang_omni.models.zonos3.components.codec import BOUNDARY_HOLDBACK_FRAMES
from sglang_omni.models.zonos3.hf_config import Zonos3Config
from sglang_omni.models.zonos3.reference_compression import ContextSegment
from sglang_omni.models.zonos3.request_builders import (
    CONTINUE_TOKEN_ID,
    FRAME_TOKEN_VOCAB_SIZE,
    REQUEST_ERROR_PREFIX,
    SEED_BITS,
    STOP_TOKEN_ID,
    Zonos3GenerationResult,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.streaming_vocoder import (
    INITIAL_CODEC_CHUNK_FRAMES_PARAM,
    resolve_initial_codec_chunk_frames,
)
from sglang_omni.scheduling.types import RequestOutput

# Classifier-free guidance scales above this were never measured on any Zonos checkpoint.
MAX_GUIDANCE_SCALE = 5.0
# What a speech request can be guided toward, each by its own preprocessing option: the voice references, the style descriptions and instructions, and the expressive bracket tags of the text.
GUIDANCE_OPTIONS = {
    "reference": "reference_cfg",
    "instruction": "instruction_cfg",
    "tag": "tag_cfg",
}


@dataclass(frozen=True)
class GuidanceTwin:
    """The prompt rows [rows, frame_width] and context clips of a request without one condition, and the guidance scale toward that condition."""

    condition: str
    scale: float
    prompt_rows: torch.Tensor
    context_segments: tuple[ContextSegment, ...]


@dataclass(frozen=True, kw_only=True)
class Zonos3ChatGenerationInput:
    """Prompt rows [rows, frame_width] with their compressed context clips, and how generation proceeds after them.

    starts_in_audio_span: the prompt's last row opens an audio span, or ends the first span_prefix_codes [frames, codebooks] frames of one, whose later codebooks generation keeps. scripted_text_ids: after the audio span of the same index completes, these text rows are fed instead of sampled ones; a group that ends with the audio token opens the next span. stop_token_ids: sampled text ids that end the request. A request also ends when an audio span completes and no scripted group follows it. min_new_frames: the first span cannot end before it holds this many frames after its prefix. top_logprobs: with N > 0, each sampled text token records its log-probability and the N likeliest ids under the soft-capped text head at temperature 1. guidance: classifier-free guidance, one twin per condition; each twin request decodes its prompt in step with this one, and each audio row is drawn from full + sum over twins of (scale - 1) * (full - twin) of the soft-capped logits, which is twin + scale * (full - twin) for one twin.
    """

    prompt_rows: torch.Tensor
    context_segments: tuple[ContextSegment, ...]
    starts_in_audio_span: bool
    span_prefix_codes: torch.Tensor
    scripted_text_ids: tuple[tuple[int, ...], ...]
    stop_token_ids: frozenset[int]
    max_new_tokens: int
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    text_temperature: float
    text_top_k: int
    text_top_p: float
    seed: int | None
    min_new_frames: int = 0
    # A text task can request guidance even though only speech builds twins.
    guidance_requested: bool = False
    guidance: tuple[GuidanceTwin, ...] = ()
    top_logprobs: int = 0


@dataclass
class Zonos3ChatRequestData(SGLangARRequestData):
    """Host state of one request: the open span's delayed rows, every complete frame [codebooks], and the sampled text ids.

    A guided request holds its twins while they decode in step with it; a twin holds the request it guides (guided) and its guidance scale, and is fed the rows that request draws.
    """

    generation_input: Zonos3ChatGenerationInput | None = None
    is_in_audio_span: bool = False
    span_rows: list[list[int]] = field(default_factory=list)
    span_frame_count: int | None = None
    completed_span_count: int = 0
    scripted_position: int = 0
    is_script_pending: bool = False
    complete_frames: list[list[int]] = field(default_factory=list)
    text_token_ids: list[int] = field(default_factory=list)
    # Per sampled text token when top_logprobs > 0: its log-probability and the likeliest (id, log-probability) pairs.
    text_logprobs: list[tuple[float, list[tuple[int, float]]]] = field(
        default_factory=list
    )
    text_generator: torch.Generator | None = None
    streamed_frame_count: int = 0
    initial_chunk_frames: int | None = None
    streamed_text_token_count: int = 0
    streamed_text: str = ""
    twins: list["Zonos3ChatRequestData"] = field(default_factory=list)
    guided: "Zonos3ChatRequestData | None" = None
    guidance_scale: float = 1.0


class Zonos3ChatRequestBuilder:
    """Validates a Zonos3ChatGenerationInput payload and builds its SGLang request."""

    def __init__(
        self,
        *,
        config: Zonos3Config,
        context_length: int,
        draft_stop_token_ids: frozenset[int] | None = None,
    ) -> None:
        """draft_stop_token_ids is set under a DFlash draft: the text ids that end a drafted request besides its own stops."""
        self.config = config
        self.context_length = context_length
        self.draft_stop_token_ids = draft_stop_token_ids

    def __call__(self, payload: StagePayload) -> Zonos3ChatRequestData:
        generation_input = payload.data
        assert isinstance(generation_input, Zonos3ChatGenerationInput)
        prompt_row_count = generation_input.prompt_rows.shape[0]
        if generation_input.max_new_tokens < 1:
            raise ValueError(f"{REQUEST_ERROR_PREFIX} max_new_tokens must be >= 1")
        elif prompt_row_count + generation_input.max_new_tokens > self.context_length:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} {prompt_row_count} prompt rows plus "
                f"max_new_tokens={generation_input.max_new_tokens} exceed the context "
                f"length {self.context_length}"
            )
        elif min(generation_input.temperature, generation_input.text_temperature) < 0:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} temperatures must be >= 0 (0 decodes greedily)"
            )
        elif not 1 <= generation_input.top_k <= self.config.audio_vocab_size:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} top_k must be in "
                f"[1, {self.config.audio_vocab_size}]"
            )
        elif not 1 <= generation_input.text_top_k <= self.config.text_pad_id:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} text_top_k must be in "
                f"[1, {self.config.text_pad_id}]"
            )
        elif not (
            0.0 < generation_input.top_p <= 1.0
            and 0.0 < generation_input.text_top_p <= 1.0
        ):
            raise ValueError(f"{REQUEST_ERROR_PREFIX} top_p must be in (0, 1]")
        elif not 0 <= generation_input.min_new_frames < generation_input.max_new_tokens:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} min_seconds must be at least 0 and shorter than "
                f"the max_new_tokens frame budget ({generation_input.max_new_tokens} frames)"
            )
        elif generation_input.repetition_penalty < 1.0:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} repetition_penalty must be >= 1 (1 disables it)"
            )
        elif generation_input.seed is not None and not (
            0 <= generation_input.seed < 2**SEED_BITS
        ):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} seed must be in [0, 2**{SEED_BITS})"
            )
        elif not all(
            1.0 < twin.scale <= MAX_GUIDANCE_SCALE for twin in generation_input.guidance
        ):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} {', '.join(GUIDANCE_OPTIONS.values())} must be "
                f"in [1, {MAX_GUIDANCE_SCALE}] (1 turns guidance off)"
            )
        else:
            pass
        if self.draft_stop_token_ids is not None and (
            generation_input.starts_in_audio_span
            or generation_input.scripted_text_ids
            or generation_input.guidance_requested
            or generation_input.top_logprobs > 0
            or generation_input.text_temperature != 0.0
        ):
            # note (wilsonzheng0327): the draft proposes greedy text rows only, and verify keeps no per-token log-probabilities.
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} under a DFlash draft a request decodes "
                "greedy text only: set temperature to 0 and omit speech, guidance, "
                "scripted text and top_logprobs"
            )
        else:
            pass
        request_data = self.request_data(payload, payload.request_id, generation_input)
        for guidance in generation_input.guidance:
            # A twin follows its request's rows, scripted ones included, so only its prompt differs.
            twin = self.request_data(
                payload,
                f"{payload.request_id}:without_{guidance.condition}",
                replace(
                    generation_input,
                    prompt_rows=guidance.prompt_rows,
                    context_segments=guidance.context_segments,
                    guidance=(),
                ),
            )
            twin.is_companion_row = True
            twin.guided = request_data
            twin.guidance_scale = guidance.scale
            request_data.twins.append(twin)
        request_data.companion_rows = tuple(request_data.twins)
        return request_data

    def request_data(
        self,
        payload: StagePayload,
        request_id: str,
        generation_input: Zonos3ChatGenerationInput,
    ) -> Zonos3ChatRequestData:
        prompt_row_count = generation_input.prompt_rows.shape[0]
        if self.draft_stop_token_ids is None:
            stop_token_ids = {STOP_TOKEN_ID}
            vocab_size = FRAME_TOKEN_VOCAB_SIZE
            temperature = 1.0
        else:
            # A drafted request's tokens are its text ids, which verify samples greedily.
            stop_token_ids = set(
                generation_input.stop_token_ids | self.draft_stop_token_ids
            )
            vocab_size = self.config.text_pad_id + 1
            temperature = 0.0
        sampling_params = SamplingParams(
            max_new_tokens=generation_input.max_new_tokens,
            stop_token_ids=sorted(stop_token_ids),
            temperature=temperature,
        )
        sampling_params.normalize(None)
        sampling_params.verify(vocab_size)
        prefix_frame_count = generation_input.span_prefix_codes.shape[0]
        return Zonos3ChatRequestData(
            req=Req(
                rid=request_id,
                origin_input_text="",
                origin_input_ids=array("q", [CONTINUE_TOKEN_ID]) * prompt_row_count,
                sampling_params=sampling_params,
                vocab_size=vocab_size,
                eos_token_ids=stop_token_ids,
            ),
            input_ids=torch.full((prompt_row_count,), CONTINUE_TOKEN_ID),
            stage_payload=payload,
            max_new_tokens=generation_input.max_new_tokens,
            temperature=generation_input.temperature,
            generation_input=generation_input,
            is_in_audio_span=generation_input.starts_in_audio_span,
            # The prompt's last rows are the prefix's delayed rows; the rows after them finish its frames.
            span_rows=audio_span_rows(generation_input.span_prefix_codes, self.config)[
                :prefix_frame_count
            ].tolist(),
        )


def complete_codes(
    request_data: Zonos3ChatRequestData, first_frame: int
) -> torch.Tensor:
    """Codes [codebooks, frames] of the request's complete frames from first_frame on."""
    frames = request_data.complete_frames[first_frame:]
    codebook_count = request_data.generation_input.prompt_rows.shape[1] - 1
    if frames:
        return torch.tensor(frames, dtype=torch.int64).t().contiguous()
    else:
        return torch.empty((codebook_count, 0), dtype=torch.int64)


class Zonos3ChatResultAdapter:
    """Puts a finished request's audio codes and decoded text into its stage payload."""

    def __init__(self, *, vocabulary: ChatVocabulary) -> None:
        self.vocabulary = vocabulary

    def __call__(self, request_data: Zonos3ChatRequestData) -> StagePayload:
        payload = request_data.stage_payload
        generation_input = request_data.generation_input
        assert payload is not None and generation_input is not None
        payload.data = Zonos3GenerationResult(
            codes=complete_codes(request_data, 0),
            prompt_row_count=generation_input.prompt_rows.shape[0],
            finish_reason=request_data.finish_reason,
            # Speech requests feed only scripted text rows; their results carry audio alone.
            text=(
                None
                if generation_input.starts_in_audio_span
                else self.vocabulary.decode(request_data.text_token_ids)
            ),
            text_token_ids=tuple(request_data.text_token_ids),
            text_logprobs=(
                [
                    {
                        "token": self.vocabulary.decode([token_id]),
                        "token_id": token_id,
                        "logprob": logprob,
                        "top_logprobs": [
                            {
                                "token": self.vocabulary.decode([top_id]),
                                "token_id": top_id,
                                "logprob": top_logprob,
                            }
                            for top_id, top_logprob in alternatives
                        ],
                    }
                    for token_id, (logprob, alternatives) in zip(
                        request_data.text_token_ids,
                        request_data.text_logprobs,
                        strict=True,
                    )
                ]
                if generation_input.top_logprobs > 0
                else None
            ),
        )
        return payload


class Zonos3ChatStreamOutputBuilder:
    """Streams sampled text immediately and complete audio frames when the vocoder can emit its next chunk.

    Stage streams carry tensors, so a text delta rides the metadata of an empty one; the vocoder passes it on to the client.
    """

    def __init__(
        self,
        *,
        initial_chunk_frames: int,
        steady_chunk_frames: int,
        vocabulary: ChatVocabulary,
    ) -> None:
        self.initial_chunk_frames = initial_chunk_frames
        self.steady_chunk_frames = steady_chunk_frames
        self.vocabulary = vocabulary

    def __call__(
        self,
        request_id: str,
        request_data: Zonos3ChatRequestData,
        request_output: RequestOutput,
    ) -> list[OutgoingMessage]:
        """request_output is the step's frame token; the step's row is already in request_data."""
        return self.stream_messages(request_id, request_data, is_final=False)

    def flush(
        self, request_id: str, request_data: Zonos3ChatRequestData
    ) -> list[OutgoingMessage]:
        return self.stream_messages(request_id, request_data, is_final=True)

    def stream_messages(
        self, request_id: str, request_data: Zonos3ChatRequestData, *, is_final: bool
    ) -> list[OutgoingMessage]:
        payload = request_data.stage_payload
        assert payload is not None
        if payload.request.params.get("stream", False):
            # Text sampled before an audio span reaches the client ahead of it.
            return self.text_messages(
                request_id, request_data, is_final=is_final
            ) + self.audio_messages(request_id, request_data, is_final=is_final)
        else:
            return []

    def text_messages(
        self, request_id: str, request_data: Zonos3ChatRequestData, *, is_final: bool
    ) -> list[OutgoingMessage]:
        token_ids = request_data.text_token_ids
        if (
            request_data.generation_input.starts_in_audio_span
            or len(token_ids) == request_data.streamed_text_token_count
        ):
            return []
        else:
            pass
        request_data.streamed_text_token_count = len(token_ids)
        text = self.vocabulary.decode(token_ids)
        # A trailing replacement character is a multi-byte character whose remaining bytes are still to be sampled.
        if (text.endswith("�") and not is_final) or not text.startswith(
            request_data.streamed_text
        ):
            return []
        else:
            pass
        delta = text[len(request_data.streamed_text) :]
        request_data.streamed_text = text
        if delta:
            return [
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    data=torch.empty(0, dtype=torch.int64),
                    metadata={"modality": "text", "stream": True, "text": delta},
                )
            ]
        else:
            return []

    def audio_messages(
        self, request_id: str, request_data: Zonos3ChatRequestData, *, is_final: bool
    ) -> list[OutgoingMessage]:
        new_frame_count = (
            len(request_data.complete_frames) - request_data.streamed_frame_count
        )
        if new_frame_count == 0:
            return []
        elif request_data.initial_chunk_frames is None:
            payload = request_data.stage_payload
            assert payload is not None
            request_data.initial_chunk_frames = (
                resolve_initial_codec_chunk_frames(
                    payload.request.params,
                    steady_chunk_frames=self.steady_chunk_frames,
                    default_frames=self.initial_chunk_frames,
                )
                or self.steady_chunk_frames
            )
        else:
            pass
        if request_data.streamed_frame_count > 0:
            required_frame_count = self.steady_chunk_frames
        else:
            # note (zhaochenyang20): Only the first chunk needs an extra frame because later chunks inherit the previous boundary.
            required_frame_count = (
                request_data.initial_chunk_frames + BOUNDARY_HOLDBACK_FRAMES
            )
        if new_frame_count < required_frame_count and not is_final:
            return []
        else:
            codes = complete_codes(request_data, request_data.streamed_frame_count)
            request_data.streamed_frame_count = len(request_data.complete_frames)
            return [
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    data=codes,
                    metadata={
                        "modality": "audio_codes",
                        "stream": True,
                        INITIAL_CODEC_CHUNK_FRAMES_PARAM: request_data.initial_chunk_frames,
                    },
                )
            ]
