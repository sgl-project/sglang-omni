# SPDX-License-Identifier: Apache-2.0
"""Utilities shared by the explicit Prefill and Decode schedulers."""

from __future__ import annotations

import dataclasses
import inspect
import queue
import threading
from array import array
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import ClassVar, Literal

import msgspec
import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.memory_pool import KVCache, MHATokenToKVPool, ReqToTokenPool
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.comm import KVBufferRegion, KVPool
from sglang_omni.comm.kv_transfer import KVReservation
from sglang_omni.proto import StagePayload
from sglang_omni.proto.session import find_session_operation
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData

CONTINUATION_VERSION = 1


@dataclasses.dataclass(frozen=True)
class DecodeContinuation:
    """Serializable request state needed after the Prefill KV has arrived."""

    request_id: str
    transfer_id: str
    origin_input_ids: list[int]
    output_ids: list[int]
    vocab_size: int
    sampling_params: dict[str, object]
    stage_payload: dict[str, object]
    origin_input_ids_unpadded: list[int] | None = None
    eos_token_ids: list[int] | None = None
    cached_tokens: int = 0
    cached_tokens_device: int = 0
    cached_tokens_host: int = 0
    cached_tokens_storage: int = 0
    mm_image_tokens: int = 0
    mm_audio_tokens: int = 0
    mm_video_tokens: int = 0
    return_logprob: bool = False
    output_token_logprobs: list[list[float | int]] = dataclasses.field(
        default_factory=list
    )
    top_logprobs_num: int = 0
    token_ids_logprob: list[int] | None = None
    logprob_start_len: int = -1
    return_hidden_states: bool | Literal["last"] = False
    return_sampling_mask: bool = False
    return_routed_experts: bool = False
    return_indexer_topk: bool = False
    multimodal_resume: dict[str, object] | None = None
    priority: int | None = None
    version: int = CONTINUATION_VERSION

    def __post_init__(self) -> None:
        if self.version != CONTINUATION_VERSION:
            raise ValueError(f"unsupported decode continuation version {self.version}")
        else:
            pass
        if not self.request_id or not self.transfer_id:
            raise ValueError("decode continuation ids must be non-empty")
        else:
            pass
        if not self.output_ids:
            raise ValueError("decode continuation requires the Prefill token")
        else:
            pass
        if self.vocab_size <= 0:
            raise ValueError("decode continuation vocab_size must be positive")
        else:
            pass
        if self.priority is not None and type(self.priority) is not int:
            raise ValueError("decode continuation priority must be an integer or None")
        else:
            pass
        for name in ("sampling_params", "stage_payload"):
            if not isinstance(getattr(self, name), dict):
                raise TypeError(f"decode continuation {name} must be a mapping")
            else:
                pass
        if self.multimodal_resume is not None and not isinstance(
            self.multimodal_resume, dict
        ):
            raise TypeError("decode continuation multimodal_resume must be a mapping")
        else:
            pass
        hidden_states = self.return_hidden_states
        if not isinstance(hidden_states, bool) and hidden_states != "last":
            raise ValueError(
                f"unsupported decode continuation "
                f"return_hidden_states {hidden_states!r}"
            )
        else:
            pass

    def encode(self) -> bytes:
        return msgspec.msgpack.encode(dataclasses.asdict(self))

    @classmethod
    def decode(cls, value: bytes) -> DecodeContinuation:
        try:
            decoded = msgspec.msgpack.decode(value)
        except Exception as exc:
            raise ValueError("invalid decode continuation encoding") from exc
        if not isinstance(decoded, dict):
            raise TypeError("decode continuation must contain a mapping")
        else:
            pass
        expected = {field.name for field in dataclasses.fields(cls)}
        unknown = set(decoded) - expected
        if unknown:
            raise ValueError(f"unknown decode continuation fields: {unknown}")
        else:
            pass
        try:
            return cls(**decoded)
        except TypeError as exc:
            raise ValueError(f"invalid decode continuation: {exc}") from exc


@dataclasses.dataclass(frozen=True)
class DecodeAdmission:
    # Every queued Prepare already carries the metadata needed for preallocation.
    waiting_for_input: ClassVar[bool] = True

    req: Req
    reservation: KVReservation
    multimodal_resume: dict[str, object] | None


def peak_pages(req: Req) -> int:
    # Prefill sampled the first token without writing another KV page.
    return len(req.origin_input_ids) + req.sampling_params.max_new_tokens - 1


StateBuilder = Callable[
    [Req], tuple[dict[str, object], dict[str, object] | None, list[int]]
]
StateRestorer = Callable[[Req, SGLangARRequestData, dict[str, object] | None], None]


def continuation_from_req(
    req: Req,
    transfer_id: str,
    state_builder: StateBuilder,
) -> DecodeContinuation:
    """Snapshot a completed Prefill request without serializing runtime tensors."""

    if not req.output_ids:
        raise ValueError(f"Prefill request {req.rid!r} produced no token")
    else:
        pass
    if req.custom_logit_processor:
        raise NotImplementedError("PD does not support custom logit processors")
    else:
        pass
    data = (
        req.omni_data
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    if (
        req.session is not None
        or find_session_operation(data.stage_payload.request.metadata) is not None
    ):
        raise NotImplementedError(
            "PD does not transfer retained streaming-session state"
        )
    else:
        pass
    if data.input_embeds_are_projected or getattr(
        req,
        "_input_embeds_are_projected",
        False,  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    ):
        raise NotImplementedError("PD does not support projected input embeddings")
    else:
        pass
    sampling = sampling_params_to_dict(req.sampling_params)
    if any(
        sampling.get(key) for key in ("json_schema", "regex", "ebnf", "structural_tag")
    ):
        raise NotImplementedError("PD does not support structured-output sampling")
    else:
        pass

    payload, multimodal_resume, origin_input_ids = state_builder(req)
    return DecodeContinuation(
        request_id=req.rid,
        priority=req.priority,
        transfer_id=transfer_id,
        origin_input_ids=origin_input_ids,
        origin_input_ids_unpadded=(
            list(req.origin_input_ids_unpadded)
            if req.origin_input_ids_unpadded is not None
            else None
        ),
        output_ids=list(req.output_ids),
        vocab_size=int(req.vocab_size),
        sampling_params=sampling,
        stage_payload=payload,
        eos_token_ids=list(req.eos_token_ids) if req.eos_token_ids else None,
        cached_tokens=int(req.cached_tokens),
        cached_tokens_device=int(req.cached_tokens_device),
        cached_tokens_host=int(req.cached_tokens_host),
        cached_tokens_storage=int(req.cached_tokens_storage),
        mm_image_tokens=int(req.mm_image_tokens),
        mm_audio_tokens=int(req.mm_audio_tokens),
        mm_video_tokens=int(req.mm_video_tokens),
        return_logprob=bool(data.return_logprob),
        output_token_logprobs=list(data.output_token_logprobs),
        top_logprobs_num=int(req.logprob.top_logprobs_num),
        token_ids_logprob=(
            list(req.logprob.token_ids_logprob)
            if req.logprob.token_ids_logprob is not None
            else None
        ),
        logprob_start_len=int(req.logprob_start_len),
        return_hidden_states=req.return_hidden_states,
        return_sampling_mask=bool(req.return_sampling_mask),
        return_routed_experts=bool(req.return_routed_experts),
        return_indexer_topk=bool(req.return_indexer_topk),
        multimodal_resume=multimodal_resume,
    )


def decode_admission(reservation: KVReservation, resume_schema: str) -> DecodeAdmission:
    request = reservation.request
    raw = request.metadata.get("decode_continuation")
    if not isinstance(raw, bytes):
        raise TypeError("KV transfer is missing decode continuation bytes")
    else:
        pass
    continuation = DecodeContinuation.decode(raw)
    if (
        continuation.request_id != request.request_id
        or continuation.transfer_id != request.transfer_id
    ):
        raise ValueError("KV transfer and decode continuation ids differ")
    else:
        pass
    resume = continuation.multimodal_resume
    if resume is not None and resume.get("schema") != resume_schema:
        raise ValueError(
            f"unsupported multimodal resume schema {resume.get('schema')!r}"
        )
    else:
        pass
    if not continuation.origin_input_ids or len(continuation.origin_input_ids) != len(
        request.source_page_indices
    ):
        raise ValueError("PD requires one transferred page per prompt token")
    else:
        pass
    return DecodeAdmission(req_from_continuation(continuation), reservation, resume)


def req_from_continuation(continuation: DecodeContinuation) -> Req:
    """Build the request before reserving a row or restoring model state."""
    limit = continuation.sampling_params.get("max_new_tokens")
    if type(limit) is not int or limit < 1 or len(continuation.output_ids) != 1:
        raise ValueError("PD requires one sampled token and a positive output limit")
    else:
        pass
    sampling_values = dict(continuation.sampling_params)
    if isinstance(sampling_values.get("stop_token_ids"), list):
        sampling_values["stop_token_ids"] = set(sampling_values["stop_token_ids"])
    else:
        pass
    sampling_params = SamplingParams(**sampling_values)
    req = Req(
        rid=continuation.request_id,
        priority=continuation.priority,
        origin_input_text="",
        origin_input_ids=array("q", continuation.origin_input_ids),
        origin_input_ids_unpadded=(
            array("q", continuation.origin_input_ids_unpadded)
            if continuation.origin_input_ids_unpadded is not None
            else None
        ),
        sampling_params=sampling_params,
        # Prefill logprobs are already retained by Omni request data.
        return_logprob=False,
        top_logprobs_num=continuation.top_logprobs_num,
        token_ids_logprob=continuation.token_ids_logprob,
        return_sampling_mask=continuation.return_sampling_mask,
        return_hidden_states=continuation.return_hidden_states,
        return_routed_experts=continuation.return_routed_experts,
        return_indexer_topk=continuation.return_indexer_topk,
        eos_token_ids=(
            set(continuation.eos_token_ids)
            if continuation.eos_token_ids is not None
            else None
        ),
        vocab_size=continuation.vocab_size,
    )
    req.output_ids.extend(continuation.output_ids)
    req.cached_tokens = continuation.cached_tokens
    req.already_computed = continuation.cached_tokens
    req.cached_tokens_device = continuation.cached_tokens_device
    req.cached_tokens_host = continuation.cached_tokens_host
    req.cached_tokens_storage = continuation.cached_tokens_storage
    req.mm_image_tokens = continuation.mm_image_tokens
    req.mm_audio_tokens = continuation.mm_audio_tokens
    req.mm_video_tokens = continuation.mm_video_tokens
    req.logprob_start_len = continuation.logprob_start_len

    payload = StagePayload.from_dict(continuation.stage_payload)
    data = SGLangARRequestData(
        input_ids=torch.tensor(continuation.origin_input_ids, dtype=torch.long),
        output_ids=req.output_ids,
        req=req,
        stage_payload=payload,
        max_new_tokens=int(sampling_params.max_new_tokens),
        temperature=float(sampling_params.temperature),
        top_p=float(sampling_params.top_p),
        top_k=int(sampling_params.top_k),
        repetition_penalty=float(sampling_params.repetition_penalty),
        return_logprob=continuation.return_logprob,
        output_token_logprobs=list(continuation.output_token_logprobs),
    )
    req.omni_data = data  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    req._omni_terminal_claimed = False  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    req._coalesce_enqueue_t = 0.0  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    return req


def sampling_params_to_dict(params: SamplingParams) -> dict[str, object]:
    allowed = inspect.signature(type(params)).parameters
    values = {name: getattr(params, name) for name in allowed if hasattr(params, name)}
    custom = values.get("custom_params")
    if isinstance(custom, dict):
        # note (Yue Yin): Legacy custom parameters can retain a live Req; it must not cross the PD transport.
        values["custom_params"] = {
            key: value for key, value in custom.items() if key != "__req__"
        }
    else:
        pass
    return values


@contextmanager
def defer_first_token_finish(reqs: list[Req]) -> Generator[None, None, None]:
    """Let normal Prefill accounting run while Decode owns stop decisions."""

    saved = []
    for req in reqs:
        params = req.sampling_params
        values = (
            params.max_new_tokens,
            params.ignore_eos,
            params.stop_strs,
            params.stop_regex_strs,
        )
        saved.append((params, values))
        params.max_new_tokens = max(int(params.max_new_tokens), len(req.output_ids) + 2)
        params.ignore_eos = True
        params.stop_strs = []
        params.stop_regex_strs = []
    try:
        yield
    finally:
        for params, values in saved:
            (
                params.max_new_tokens,
                params.ignore_eos,
                params.stop_strs,
                params.stop_regex_strs,
            ) = values


def build_kv_pool(token_to_kv_pool: KVCache, *, pool_id: str) -> KVPool:
    if (
        not isinstance(token_to_kv_pool, MHATokenToKVPool)
        or token_to_kv_pool.is_quantized_kv_cache
        or token_to_kv_pool.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or token_to_kv_pool.store_dtype != token_to_kv_pool.dtype
    ):
        raise ValueError("PD requires unquantized MHA KV storage")
    else:
        pass
    # SGLang registers all K layers, then all V layers. Check this independently
    # against its transport pointers before attaching semantic buffer names.
    tensors = (*token_to_kv_pool.k_buffer, *token_to_kv_pool.v_buffer)
    names = [
        f"{kind}.{layer}"
        for kind in ("k", "v")
        for layer in token_to_kv_pool.model_layer_ids
    ]
    pointers, _, item_lens = token_to_kv_pool.get_contiguous_buf_infos()
    if (
        not tensors
        or len(tensors) != len(names)
        or len(tensors) != len(item_lens)
        or list(pointers) != [tensor.data_ptr() for tensor in tensors]
    ):
        raise ValueError("SGLang KV pool exposed incompatible buffer metadata")
    else:
        pass
    layout = tuple((str(t.dtype), tuple(t.shape[1:]), t.stride()) for t in tensors)
    return KVPool(
        pool_id=pool_id,
        layout_id=(
            f"{type(token_to_kv_pool).__module__}."
            f"{type(token_to_kv_pool).__qualname__}:page_size=1:"
            f"{token_to_kv_pool.dtype}:{token_to_kv_pool.store_dtype}:{layout}"
        ),
        page_size=1,
        buffers=tuple(
            KVBufferRegion(
                name=name,
                tensor=tensor,
                bytes_per_page=int(item_len),
            )
            for name, tensor, item_len in zip(names, tensors, item_lens)
        ),
    )


def request_page_indices(
    req_to_token_pool: ReqToTokenPool, req: Req
) -> tuple[int, ...]:
    if req.kv.req_pool_idx is None:
        raise RuntimeError(f"request {req.rid!r} has no KV mapping")
    else:
        pass
    seq_len = len(req.origin_input_ids)
    if seq_len <= 0:
        raise ValueError("PD cannot transfer an empty prompt")
    else:
        pass
    return tuple(
        int(slot)
        for slot in req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, :seq_len
        ].tolist()
    )


class SGLangKVLease:
    """Keep source pages owned until the receiver ACKs the copy."""

    def __init__(
        self,
        req: Req,
        due_releases: queue.SimpleQueue[Req],
        inbox: queue.Queue[IncomingMessage],
    ) -> None:
        self.req: Req | None = req
        self.due_releases = due_releases
        self.inbox = inbox
        self.lock = threading.Lock()

    def release(self) -> None:
        with self.lock:
            req = self.req
            self.req = None
        if req is None:
            return
        else:
            pass
        # The comm thread acknowledges ownership; only the scheduler thread
        # may mutate its request table and prefix cache.
        self.due_releases.put(req)
        self.inbox.put(IncomingMessage("", "wakeup"))
