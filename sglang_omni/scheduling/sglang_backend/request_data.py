# SPDX-License-Identifier: Apache-2.0
"""SGLang per-request data — bridges StagePayload and SGLang Req."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Protocol

import torch
from sglang.srt.managers.schedule_batch import Req

from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.pending_text_queue import PendingTextTensorQueue
from sglang_omni.scheduling.types import ARRequestData

# ARRequestData.finish_reason of SGLang's FINISH_LENGTH: the request used up its token budget.
FINISH_LENGTH_KIND = "length"


@dataclass(frozen=True, kw_only=True)
class EmbeddingSpan:
    """Model-space rows that replace the token embeddings on [start, end)."""

    start: int
    end: int
    input_embeds: torch.Tensor

    def __post_init__(self) -> None:
        # note (Junnan Li): Negative starts cover retained tokens re-fed before this unit.
        if self.end <= self.start:
            raise ValueError(f"invalid embedding span [{self.start}, {self.end})")
        else:
            pass
        if (
            self.input_embeds.ndim != 2
            or self.input_embeds.shape[0] != self.end - self.start
        ):
            raise ValueError(
                f"embedding span [{self.start}, {self.end}) needs "
                f"{self.end - self.start} rows, got {tuple(self.input_embeds.shape)}"
            )
        else:
            pass


def splice_embedding_spans(
    embeddings: torch.Tensor, start: int, spans: list[EmbeddingSpan]
) -> torch.Tensor:
    """Overwrite the rows of the extend window starting at start that spans cover."""
    end = start + embeddings.shape[0]
    for span in spans:
        left, right = max(start, span.start), min(end, span.end)
        if left < right:
            embeddings[left - start : right - start] = span.input_embeds[
                left - span.start : right - span.start
            ].to(embeddings)
        else:
            continue
    return embeddings


class TokenEmbedding(Protocol):
    def __call__(self, token_ids: torch.Tensor) -> torch.Tensor:
        pass


def validate_prompt_token_ids(input_ids: torch.Tensor, vocab_size: int) -> None:
    """Reject prompt token ids outside [0, vocab_size) before the embedding lookup.

    Call it before multimodal pad remapping, which writes ids at or above vocab_size.
    """
    flat_input_ids = input_ids.reshape(-1)
    out_of_vocabulary = (flat_input_ids < 0) | (flat_input_ids >= vocab_size)
    if bool(out_of_vocabulary.any()):
        position = int(out_of_vocabulary.nonzero()[0])
        raise ValueError(
            "prompt contains out-of-vocabulary token id "
            f"{int(flat_input_ids[position])} at position {position}. "
            f"Valid token ids are in [0, {vocab_size})."
        )
    else:
        pass


@dataclass
class SGLangARRequestData(ARRequestData):
    """Per-request state for SGLang-backed AR stages."""

    req: Req | None = None
    # note (Junnan Li): The bridge binds unit-relative spans to retained session history.
    unit_embedding_spans: list[EmbeddingSpan] = field(default_factory=list)
    session_embedding_spans: list[EmbeddingSpan] = field(default_factory=list)
    session_history_length: int = 0
    # Note (Junnan Li): Set by SessionPrefillAdder on each admission attempt of a session unit or a session's answer.
    kv_admission_refused: bool = False
    is_session_answer: bool = False
    # note (Yanchuan): Whether the answer started on its session's own KV. It is then never prefilled from its first token, because it may lack the embeddings for that.
    is_sharing_history: bool = False
    synced: bool = False
    generation_steps: int = 0
    # Output tokens already handed to the runner and stream builder under
    # speculative decoding, where one step commits several.
    emitted_token_count: int = 0
    # Logprobs of the tokens this step's verify accepted, in order, held until
    # emission pairs them with the committed tokens, which a stop can cut short.
    verify_token_logprobs: list[float] = field(default_factory=list)
    suppress_tokens: list[int] | None = None
    top_p: float = 1.0
    top_k: int = -1
    repetition_penalty: float = 1.0
    input_embeds_are_projected: bool = False
    code_predictor_do_sample: bool = True
    stage_payload: StagePayload | None = None
    talker_model_inputs: dict[str, object] = field(default_factory=dict)
    pending_feedback_queue: collections.deque[torch.Tensor] = field(
        default_factory=collections.deque
    )
    pending_text_queue: (
        collections.deque[int]
        | collections.deque[torch.Tensor]
        | list[torch.Tensor]
        | PendingTextTensorQueue
        | None
    ) = field(default_factory=collections.deque)
    pending_codec_rows: list["torch.Tensor"] = field(default_factory=list)
    codec_first_flush_done: bool = False
    codec_frames_seen: int = 0
    tts_pad_embed: torch.Tensor | None = None
    tts_eos_embed: torch.Tensor | None = None
    thinker_chunks_done: bool = True
    # Rows that enter the waiting queue right behind this request, such as a guidance twin. A companion row only serves the request it follows: it streams nothing and sends no result.
    companion_rows: tuple["SGLangARRequestData", ...] = ()
    is_companion_row: bool = False


class ThinkerRequest(Req):
    """A thinker request whose re-prefill after retraction gets back the multimodal inputs its first prefill consumed."""

    omni_data: SGLangARRequestData | None

    def reset_for_retract(self) -> None:
        super().reset_for_retract()
        assert self.omni_data is not None, "a retracted request still owns its data"
        self.omni_model_inputs = self.omni_data.model_inputs or None
        self._omni_consumed = None  # noqa: leading-underscore  # model runner contract


class DllmRequest(Req):
    """SGLang request with explicit CFG grouping and padding state."""

    _uncond_input_ids: list[int] | None = (
        None  # noqa: leading-underscore  # DLLM protocol
    )
    _uncond_img_input_ids: list[int] | None = (
        None  # noqa: leading-underscore  # DLLM protocol
    )
    _uncond_left_pad_len: int = 0  # noqa: leading-underscore  # DLLM protocol
    _uncond_img_left_pad_len: int = 0  # noqa: leading-underscore  # DLLM protocol
    _dllm_left_pad_len: int = 0  # noqa: leading-underscore  # DLLM protocol
    _is_uncond: bool = False  # noqa: leading-underscore  # DLLM protocol
    _is_uncond_img: bool = False  # noqa: leading-underscore  # DLLM protocol
    _cfg_group_rid: str | None = None  # noqa: leading-underscore  # DLLM protocol


@dataclass
class SGLangDLLMRequestData:
    """Per-request state for SGLang-backed dLLM stages."""

    output_ids: list[int] = field(default_factory=list)
    req: DllmRequest | None = None
    stage_payload: StagePayload | None = None
    finish_reason: str | None = None


def session_prefill_rows(
    request_data: SGLangARRequestData,
    embed_tokens: TokenEmbedding,
    device: torch.device,
    *,
    prefix_len: int,
    extend_len: int,
) -> torch.Tensor:
    """Embed the row's extend window of a native session request with its spans spliced in.

    prefix_len and extend_len are the row's batch values: a decode tail mixed into a
    prefill batch keeps Req.prefix_len at its last prefill while its row extends one token.
    """
    start, end = prefix_len, prefix_len + extend_len
    token_ids = torch.tensor(
        request_data.req.get_fill_ids()[start:end], dtype=torch.long, device=device
    )
    return splice_embedding_spans(
        embed_tokens(token_ids), start, request_data.session_embedding_spans
    )


def session_projected_prefill_rows(
    request_data: SGLangARRequestData,
    embed_tokens: TokenEmbedding,
    device: torch.device,
    dtype: torch.dtype,
    *,
    prefix_len: int,
    extend_len: int,
) -> torch.Tensor:
    """The row's extend window of a projected native session request: the spans' rows, and the token embedding of each generated token that no decode step fed back. prefix_len and extend_len are the row's batch values, as in session_prefill_rows."""
    session_request = request_data.req
    start, end = prefix_len, prefix_len + extend_len
    spans = request_data.session_embedding_spans
    rows = torch.zeros(
        end - start, spans[0].input_embeds.shape[1], device=device, dtype=dtype
    )
    covered = torch.zeros(end - start, dtype=torch.bool, device=device)
    for span in spans:
        left, right = max(start, span.start), min(end, span.end)
        if left < right:
            covered[left - start : right - start] = True
        else:
            pass
    if bool(covered.all()):
        pass
    else:
        token_ids = torch.tensor(
            session_request.get_fill_ids()[start:end], dtype=torch.long, device=device
        )
        rows[~covered] = embed_tokens(token_ids[~covered]).to(dtype)
    return splice_embedding_spans(rows, start, spans)
