# SPDX-License-Identifier: Apache-2.0
"""Utilities shared by the explicit Prefill and Decode schedulers."""

from __future__ import annotations

import _thread
import dataclasses
import inspect
import logging
import queue
import threading
import types
from array import array
from collections.abc import Generator
from contextlib import contextmanager
from functools import wraps
from typing import Literal, Protocol

import msgspec
import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import KVCache, ReqToTokenPool
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.comm.kv_transfer import KVBufferRegion, KVPool
from sglang_omni.proto import StagePayload
from sglang_omni.proto.session import find_session_operation
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData

logger = logging.getLogger(__name__)

CONTINUATION_VERSION = 1
HOST_ONLY_ALLOCATOR_METHODS = frozenset(
    {"available_size", "get_kvcache", "debug_print"}
)


class ReleaseCallback(Protocol):
    """Callback invoked when a PD reservation or lease releases ownership."""

    def __call__(self) -> None: ...


class StateBuilder(Protocol):
    """Build serializable continuation payloads from a prefilled request."""

    def __call__(
        self, req: Req
    ) -> tuple[dict[str, object], dict[str, object] | None, list[int]]: ...


class StateRestorer(Protocol):
    """Restore model-specific request state on the decode scheduler."""

    def __call__(
        self,
        req: Req,
        request_data: SGLangARRequestData,
        multimodal_resume: dict[str, object] | None,
    ) -> None: ...


def resolve_allocator_device(
    allocator: BaseTokenToKVPoolAllocator,
    explicit_device: torch.device | str | None,
) -> torch.device | None:
    """Resolve a concrete device (with CUDA index) for an SGLang KV allocator."""
    fallback_device: torch.device | None = None
    if explicit_device is not None:
        candidate = torch.device(explicit_device)
        if candidate.type != "cuda" or candidate.index is not None:
            return candidate
        else:
            fallback_device = candidate
    else:
        pass

    for tensor_attr in ("free_pages", "release_pages"):
        tensor = getattr(allocator, tensor_attr, None)
        if isinstance(tensor, torch.Tensor):
            if tensor.device.type != "cuda" or tensor.device.index is not None:
                return tensor.device
            else:
                fallback_device = fallback_device or tensor.device
        else:
            pass

    allocator_device = getattr(allocator, "device", None)
    if allocator_device is not None:
        candidate = torch.device(allocator_device)
        if candidate.type != "cuda" or candidate.index is not None:
            return candidate
        else:
            fallback_device = fallback_device or candidate
    else:
        pass

    if (
        fallback_device is not None
        and fallback_device.type == "cuda"
        and fallback_device.index is None
        and torch.cuda.is_available()
    ):
        return torch.device("cuda", torch.cuda.current_device())
    else:
        return fallback_device


def serialize_kv_allocator(
    allocator: BaseTokenToKVPoolAllocator,
    *,
    lock: _thread.RLock | None = None,
    sync_cuda_streams: bool = False,
    device: torch.device | str | None = None,
) -> _thread.RLock:
    """Synchronize the existing allocator across threads and CUDA streams.

    Wrap bound methods in place so concrete types and existing aliases survive.
    An RLock covers nested calls such as free_group_end -> free and alloc ->
    merge_and_sort_free, while free_group_owner_tid prevents off-thread frees
    from entering another thread's open free_group. When sync_cuda_streams is
    enabled on a CUDA device, GPU-touching methods execute on the concrete GPU
    device and order cross-stream free_pages mutations via one shared event.
    """
    if lock is None:
        lock = threading.RLock()
    else:
        pass

    concrete_device = (
        resolve_allocator_device(allocator, device) if sync_cuda_streams else None
    )
    use_cuda_sync = (
        sync_cuda_streams
        and concrete_device is not None
        and concrete_device.type == "cuda"
    )
    sync_event: torch.cuda.Event | None = None
    if use_cuda_sync:
        assert concrete_device is not None
        with torch.cuda.device(concrete_device):
            sync_event = torch.cuda.Event()
            sync_event.record(torch.cuda.current_stream(concrete_device))
    else:
        pass

    event_sync_depth = 0
    free_group_owner_tid: int | None = None

    def wrap_method(
        method_name: str,
        bound_method: types.MethodType,
    ) -> types.FunctionType:
        is_host_only = method_name in HOST_ONLY_ALLOCATOR_METHODS

        def invoke_isolated(*args, **kwargs):
            nonlocal free_group_owner_tid
            if method_name == "free_group_begin":
                result = bound_method(*args, **kwargs)
                free_group_owner_tid = threading.get_ident()
                return result
            elif method_name in ("free_group_end", "clear"):
                try:
                    return bound_method(*args, **kwargs)
                finally:
                    free_group_owner_tid = None
            elif (
                method_name == "free"
                and free_group_owner_tid is not None
                and free_group_owner_tid != threading.get_ident()
                and allocator.free_group is not None
            ):
                saved_free_group = allocator.free_group
                allocator.free_group = None
                try:
                    return bound_method(*args, **kwargs)
                finally:
                    allocator.free_group = saved_free_group
            else:
                return bound_method(*args, **kwargs)

        @wraps(bound_method)
        def call(*args, **kwargs):
            nonlocal event_sync_depth
            with lock:
                if use_cuda_sync and not is_host_only:
                    assert concrete_device is not None
                    assert sync_event is not None
                    with torch.cuda.device(concrete_device):
                        stream = torch.cuda.current_stream(concrete_device)
                        is_outermost = event_sync_depth == 0
                        if is_outermost:
                            stream.wait_event(sync_event)
                        else:
                            pass
                        event_sync_depth += 1
                        try:
                            return invoke_isolated(*args, **kwargs)
                        finally:
                            event_sync_depth -= 1
                            if is_outermost:
                                sync_event.record(stream)
                            else:
                                pass
                else:
                    return invoke_isolated(*args, **kwargs)

        return call

    for name in dir(allocator):
        method = getattr(allocator, name)
        if not name.startswith("_") and inspect.ismethod(method):
            setattr(allocator, name, wrap_method(name, method))
        else:
            pass
    return lock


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
class ReservedKV:
    slots: torch.Tensor
    page_indices: tuple[int, ...]
    seq_len: int
    row_credit_releaser: ReleaseCallback | None = dataclasses.field(
        default=None, repr=False, compare=False
    )

    def release_row_credit(self) -> None:
        if self.row_credit_releaser is not None:
            self.row_credit_releaser()
        else:
            pass


@dataclasses.dataclass(frozen=True)
class DecodeAdmission:
    continuation: DecodeContinuation
    allocation: ReservedKV
    replica_bindings: dict[str, int] = dataclasses.field(default_factory=dict)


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


def req_from_continuation(
    continuation: DecodeContinuation,
    allocation: ReservedKV,
    *,
    req_to_token_pool: ReqToTokenPool,
    state_restorer: StateRestorer,
) -> Req:
    """Install a transferred request as SGLang's existing PREBUILT input."""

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
    state_restorer(req, data, continuation.multimodal_resume)
    if req.tokenizer is None and (
        sampling_params.stop_strs or sampling_params.stop_regex_strs
    ):
        raise ValueError("PD state_restorer must provide a tokenizer for stop strings")
    else:
        pass

    if req_to_token_pool.alloc([req]) is None:
        raise RuntimeError("decode request pool is exhausted")
    else:
        pass
    try:
        req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(0, allocation.seq_len)), allocation.slots
        )
    except Exception:
        req_to_token_pool.free(req)
        raise
    req.prefix_len = allocation.seq_len
    req.kv.kv_committed_len = allocation.seq_len
    req.kv.kv_allocated_len = allocation.seq_len
    req.extend_end = allocation.seq_len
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
    getter = getattr(
        token_to_kv_pool, "_pd_registerable_tensors", None
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    if callable(getter):
        tensors = tuple(getter())
    else:
        tensors = tuple(
            tensor
            for layer_id in range(int(token_to_kv_pool.layer_num))
            for tensor in (
                token_to_kv_pool.get_key_buffer(layer_id),
                token_to_kv_pool.get_value_buffer(layer_id),
            )
        )
    _, _, item_lens = token_to_kv_pool.get_contiguous_buf_infos()
    if not tensors or len(tensors) != len(item_lens):
        raise ValueError("SGLang KV pool exposed incompatible buffer metadata")
    else:
        pass
    return KVPool(
        pool_id=pool_id,
        layout_id=(
            f"{type(token_to_kv_pool).__module__}."
            f"{type(token_to_kv_pool).__qualname__}:page_size=1"
        ),
        page_size=1,
        buffers=tuple(
            KVBufferRegion(
                name=f"kv_buffer.{index}",
                tensor=tensor,
                bytes_per_page=int(item_len),
            )
            for index, (tensor, item_len) in enumerate(zip(tensors, item_lens))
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
        req: Req | None,
        due_releases: queue.SimpleQueue[Req],
        on_release: ReleaseCallback | None = None,
    ) -> None:
        self.req: Req | None = req
        self.due_releases = due_releases
        self.on_release = on_release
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
        if self.on_release is not None:
            self.on_release()
        else:
            pass
