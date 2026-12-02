# SPDX-License-Identifier: Apache-2.0
"""Adapters between stage objects and data-plane refs."""

from __future__ import annotations

import io
import pickle
from dataclasses import dataclass, fields, is_dataclass
from multiprocessing.reduction import ForkingPickler
from typing import Protocol, overload

import torch

from sglang_omni.comm.data_ref import (
    BackendRef,
    DataKind,
    DataLayout,
    DataRef,
    MetadataTensorRef,
    TensorMeta,
    TransportKind,
)
from sglang_omni.proto import DataReadyMessage, StagePayload
from sglang_omni.proto.messages import (
    DirectCudaIpcPayloadRef,
    DirectCudaIpcStreamChunkRef,
    StageDataRef,
    StreamChunkBatchMessage,
)
from sglang_omni.relay.base import Relay, RelayOperation
from sglang_omni.relay.shm import ShmRelay


class StageMessageSender(Protocol):
    """Control-plane operation used to publish stage data references."""

    async def send_to_stage(
        self,
        next_stage: str,
        next_stage_endpoint: str,
        msg: DataReadyMessage,
        /,
    ) -> None: ...


_TORCH_DTYPES: dict[str, torch.dtype] = {
    "torch.bool": torch.bool,
    "torch.uint8": torch.uint8,
    "torch.int8": torch.int8,
    "torch.int16": torch.int16,
    "torch.int32": torch.int32,
    "torch.int64": torch.int64,
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "torch.float32": torch.float32,
    "torch.float64": torch.float64,
    "torch.complex64": torch.complex64,
    "torch.complex128": torch.complex128,
}

_DIRECT_CUDA_IPC_STREAM_CHUNK_TYPE = "TorchCudaIpcStreamChunk"
_DIRECT_CUDA_IPC_PAYLOAD_TYPE = "TorchCudaIpcPayload"
_DIRECT_CUDA_IPC_STREAM_INLINE_BYTES_LIMIT = 64 * 1024
INLINE_HOST_PAYLOAD_BYTES_LIMIT = 64 * 1024


def relay_device(relay: Relay) -> str:
    device = relay.device
    if not isinstance(device, str):
        raise TypeError(
            f"{type(relay).__name__}.device must be str, got {type(device).__name__}"
        )
    else:
        pass
    return device


@overload
def extract_tensors(
    obj: dict[str, object], path: str = ""
) -> tuple[dict[str, object], dict[str, torch.Tensor]]: ...


@overload
def extract_tensors(
    obj: object, path: str = ""
) -> tuple[object, dict[str, torch.Tensor]]: ...


def extract_tensors(
    obj: object, path: str = ""
) -> tuple[object, dict[str, torch.Tensor]]:
    if isinstance(obj, torch.Tensor):
        return {
            "_tensor_placeholder": path,
            "shape": list(obj.shape),
            "dtype": str(obj.dtype),
            "device": str(obj.device),
        }, {path: obj}
    else:
        pass
    if isinstance(obj, dict):
        out, tensors = {}, {}
        for key, value in obj.items():
            child_path = f"{path}.{key}" if path else key
            out[key], child_tensors = extract_tensors(value, child_path)
            tensors.update(child_tensors)
        return out, tensors
    else:
        pass
    if isinstance(obj, (list, tuple)):
        out, tensors = [], {}
        for idx, value in enumerate(obj):
            child, child_tensors = extract_tensors(value, f"{path}[{idx}]")
            out.append(child)
            tensors.update(child_tensors)
        return type(obj)(out), tensors
    else:
        pass
    return obj, {}


def extract_cuda_tensors(
    obj: object, path: str = ""
) -> tuple[object, dict[str, torch.Tensor]]:
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            return {
                "_tensor_placeholder": path,
                "shape": list(obj.shape),
                "dtype": str(obj.dtype),
                "device": str(obj.device),
            }, {path: obj}
        else:
            pass
        # note (ratish): pickle writes a CPU tensor's whole storage and the receiver keeps all of it, so a view of a larger storage is sent as a copy of its own bytes.
        if obj.untyped_storage().nbytes() > obj.numel() * obj.element_size():
            return obj.clone(), {}
        else:
            return obj, {}
    else:
        pass
    if isinstance(obj, dict):
        out, tensors = {}, {}
        for key, value in obj.items():
            child_path = f"{path}.{key}" if path else key
            out[key], child_tensors = extract_cuda_tensors(value, child_path)
            tensors.update(child_tensors)
        return out, tensors
    else:
        pass
    if isinstance(obj, (list, tuple)):
        out, tensors = [], {}
        for idx, value in enumerate(obj):
            child, child_tensors = extract_cuda_tensors(value, f"{path}[{idx}]")
            out.append(child)
            tensors.update(child_tensors)
        return type(obj)(out), tensors
    else:
        pass
    return obj, {}


def restore_tensors(obj: object, tensors: dict[str, torch.Tensor]) -> object:
    if isinstance(obj, dict):
        if "_tensor_placeholder" in obj:
            path = obj["_tensor_placeholder"]
            if path not in tensors:
                raise KeyError(f"missing tensor payload for placeholder {path!r}")
            else:
                pass
            return tensors[path]
        else:
            pass
        return {key: restore_tensors(value, tensors) for key, value in obj.items()}
    else:
        pass
    if isinstance(obj, (list, tuple)):
        return type(obj)(restore_tensors(value, tensors) for value in obj)
    else:
        pass
    return obj


def strip_process_local_metadata(
    metadata: dict[str, object] | None,
) -> dict[str, object] | None:
    """Drop values that only mean something inside the sending process.

    A device event orders a same-process consumer after the producer's stream;
    across a process boundary the transport establishes readiness itself.
    """
    if metadata is None:
        return None
    else:
        pass
    return {
        key: value
        for key, value in metadata.items()
        if not isinstance(value, torch.Event)
    }


def should_use_direct_cuda_ipc_stream_chunk(
    data: object, metadata: dict[str, object] | None
) -> bool:
    if not contains_cuda_tensor(data):
        return False
    else:
        pass
    if contains_cpu_tensor(data) or contains_cpu_tensor(metadata):
        return False
    else:
        pass
    inline_size = inline_cpu_pickle_size(data) + inline_cpu_pickle_size(metadata)
    return inline_size <= _DIRECT_CUDA_IPC_STREAM_INLINE_BYTES_LIMIT


def payload_has_cuda_tensor(payload: StagePayload) -> bool:
    return contains_cuda_tensor(payload)


def serialize_direct_cuda_ipc_payload(
    payload: StagePayload,
) -> DirectCudaIpcPayloadRef:
    if not isinstance(payload, StagePayload):
        raise TypeError(
            f"direct CUDA IPC payload requires StagePayload, got "
            f"{type(payload).__name__}"
        )
    else:
        pass
    if contains_cuda_tensor(payload.request) or contains_cpu_tensor(payload.request):
        raise ValueError("direct CUDA IPC payload does not support request tensors")
    else:
        pass
    data_without_tensors, tensors = extract_cuda_tensors(payload.data)
    if not tensors:
        raise ValueError("direct CUDA IPC payload requires at least one CUDA tensor")
    else:
        pass
    header = StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=data_without_tensors,
    )
    header_bytes = pickle.dumps(header)
    return {
        "_type": _DIRECT_CUDA_IPC_PAYLOAD_TYPE,
        "version": 1,
        "header": header_bytes,
        "tensors": [
            {"path": path, "tensor_bytes": ipc_pickle(tensor)}
            for path, tensor in tensors.items()
        ],
    }


def is_direct_cuda_ipc_payload_ref(value: object) -> bool:
    return (
        isinstance(value, dict) and value.get("_type") == _DIRECT_CUDA_IPC_PAYLOAD_TYPE
    )


def deserialize_direct_cuda_ipc_payload(
    data_ref: dict[str, object] | StageDataRef,
) -> StagePayload:
    if data_ref.get("_type") != _DIRECT_CUDA_IPC_PAYLOAD_TYPE:
        raise ValueError("data_ref is not a direct CUDA IPC payload")
    else:
        pass
    if data_ref.get("version") != 1:
        raise ValueError(
            f"unsupported direct CUDA IPC payload version {data_ref.get('version')!r}"
        )
    else:
        pass
    header_bytes = data_ref.get("header")
    if not isinstance(header_bytes, bytes):
        raise TypeError(
            "direct CUDA IPC payload header must be bytes, got "
            f"{type(header_bytes).__name__}"
        )
    else:
        pass
    header = pickle.loads(header_bytes)
    if not isinstance(header, StagePayload):
        raise TypeError(
            "direct CUDA IPC payload header must decode to StagePayload, got "
            f"{type(header).__name__}"
        )
    else:
        pass
    raw_tensors = data_ref.get("tensors")
    if not isinstance(raw_tensors, list):
        raise TypeError(
            "direct CUDA IPC payload tensors must be list, got "
            f"{type(raw_tensors).__name__}"
        )
    else:
        pass
    tensors: dict[str, torch.Tensor] = {}
    for item in raw_tensors:
        if not isinstance(item, dict):
            raise TypeError(
                "direct CUDA IPC payload tensor entry must be dict, got "
                f"{type(item).__name__}"
            )
        else:
            pass
        path = item.get("path")
        if not isinstance(path, str):
            raise TypeError(
                "direct CUDA IPC payload tensor path must be str, got "
                f"{type(path).__name__}"
            )
        else:
            pass
        tensor_bytes = item.get("tensor_bytes")
        if not isinstance(tensor_bytes, bytes):
            raise TypeError(
                "direct CUDA IPC payload tensor_bytes must be bytes, got "
                f"{type(tensor_bytes).__name__}"
            )
        else:
            pass
        tensor = pickle.loads(tensor_bytes)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                "direct CUDA IPC payload tensor entry must decode to Tensor, got "
                f"{type(tensor).__name__}"
            )
        else:
            pass
        if not tensor.is_cuda:
            raise ValueError("direct CUDA IPC payload tensor decoded as non-CUDA")
        else:
            pass
        if path in tensors:
            raise ValueError(f"duplicate direct CUDA IPC tensor path {path!r}")
        else:
            pass
        tensors[path] = tensor
    return StagePayload(
        request_id=header.request_id,
        request=header.request,
        data=restore_tensors(header.data, tensors),
    )


def serialize_direct_cuda_ipc_stream_chunk(
    data: object,
    metadata: dict[str, object] | None,
) -> DirectCudaIpcStreamChunkRef:
    if not should_use_direct_cuda_ipc_stream_chunk(data, metadata):
        raise ValueError("same-GPU CUDA stream chunk is not direct-IPC eligible")
    else:
        pass
    ref: DirectCudaIpcStreamChunkRef = {
        "_type": _DIRECT_CUDA_IPC_STREAM_CHUNK_TYPE,
        "version": 1,
        "tensor_bytes": ipc_pickle(data),
    }
    if metadata is not None:
        ref["metadata"] = serialize_direct_ipc_metadata_value(metadata)
    else:
        pass
    return ref


@dataclass(frozen=True, kw_only=True)
class BatchedStreamChunk:
    """One small CPU stream chunk carried in its target's packed batch."""

    request_id: str
    chunk_id: int
    data: torch.Tensor
    metadata: dict[str, object] | None


def pack_stream_chunk_batch(
    chunks: list[BatchedStreamChunk],
    *,
    from_stage: str,
    to_stage: str,
    replica_bindings: dict[str, dict[str, int]],
) -> StreamChunkBatchMessage:
    tensor_bytes: list[bytes] = []
    for chunk in chunks:
        # note (ratish): flattening first lets a 0-dim tensor take the byte view, which needs stride 1 and no lazy conjugate or negative bit, and contiguous() keeps both bits and any stride on a tensor of at most one element.
        flat = chunk.data.contiguous().reshape(-1)
        if flat.stride(0) != 1 or flat.is_conj() or flat.is_neg():
            flat = flat.clone(memory_format=torch.contiguous_format)
        else:
            pass
        tensor_bytes.append(flat.view(torch.uint8).numpy().tobytes())
    return StreamChunkBatchMessage(
        from_stage=from_stage,
        to_stage=to_stage,
        request_ids=[chunk.request_id for chunk in chunks],
        chunk_ids=[chunk.chunk_id for chunk in chunks],
        dtypes=[str(chunk.data.dtype) for chunk in chunks],
        shapes=[list(chunk.data.shape) for chunk in chunks],
        tensor_bytes=tensor_bytes,
        pickled_metadata=pickle.dumps([chunk.metadata for chunk in chunks]),
        replica_bindings=replica_bindings,
    )


def unpack_stream_chunk_batch(
    message: StreamChunkBatchMessage,
) -> list[BatchedStreamChunk]:
    chunks: list[BatchedStreamChunk] = []
    for request_id, chunk_id, dtype_name, shape, chunk_bytes, metadata in zip(
        message.request_ids,
        message.chunk_ids,
        message.dtypes,
        message.shapes,
        message.tensor_bytes,
        pickle.loads(message.pickled_metadata),
        strict=True,
    ):
        if type(chunk_bytes) is not bytes:
            raise TypeError(
                f"stream chunk batch tensor bytes must be bytes, got {type(chunk_bytes).__name__}"
            )
        elif metadata is not None and not isinstance(metadata, dict):
            raise TypeError(
                f"stream chunk batch metadata must be dict or None, got {type(metadata).__name__}"
            )
        else:
            pass
        dtype = torch_dtype(dtype_name)
        if chunk_bytes:
            data = torch.frombuffer(bytearray(chunk_bytes), dtype=dtype).reshape(shape)
        else:
            data = torch.empty(shape, dtype=dtype)
        chunks.append(
            BatchedStreamChunk(
                request_id=request_id, chunk_id=chunk_id, data=data, metadata=metadata
            )
        )
    return chunks


def is_direct_cuda_ipc_stream_chunk_ref(value: object) -> bool:
    return (
        isinstance(value, dict)
        and value.get("_type") == _DIRECT_CUDA_IPC_STREAM_CHUNK_TYPE
    )


def deserialize_direct_cuda_ipc_stream_chunk(
    data_ref: dict[str, object] | StageDataRef,
) -> tuple[object, dict[str, object] | None]:
    if data_ref.get("_type") != _DIRECT_CUDA_IPC_STREAM_CHUNK_TYPE:
        raise ValueError("data_ref is not a direct CUDA IPC stream chunk")
    else:
        pass
    if data_ref.get("version") != 1:
        raise ValueError(
            f"unsupported direct CUDA IPC version {data_ref.get('version')!r}"
        )
    else:
        pass
    tensor_bytes = data_ref.get("tensor_bytes")
    if not isinstance(tensor_bytes, bytes):
        raise TypeError(
            "direct CUDA IPC data_ref tensor_bytes must be bytes, got "
            f"{type(tensor_bytes).__name__}"
        )
    else:
        pass
    data = pickle.loads(tensor_bytes)
    raw_metadata = data_ref.get("metadata")
    if raw_metadata is None:
        return data, None
    else:
        pass
    if not isinstance(raw_metadata, dict):
        raise TypeError(
            f"direct CUDA IPC metadata must be dict, got {type(raw_metadata).__name__}"
        )
    else:
        pass
    metadata = deserialize_direct_ipc_metadata(raw_metadata)
    if not isinstance(metadata, dict):
        raise TypeError(
            "direct CUDA IPC decoded metadata must be dict, got "
            f"{type(metadata).__name__}"
        )
    else:
        pass
    return data, metadata


def pack_cpu_tensor_bytes(
    tensors: dict[str, torch.Tensor],
    *,
    max_bytes: int,
) -> tuple[bytes, list[TensorMeta]] | None:
    entries: list[TensorMeta] = []
    parts: list[bytes] = []
    offset = 0
    for path, tensor in tensors.items():
        if tensor.device.type != "cpu":
            return None
        else:
            pass
        byte_count = int(tensor.numel()) * int(tensor.element_size())
        padding = pad_offset(offset, dtype_alignment(tensor.dtype))
        if offset + padding + byte_count > max_bytes:
            return None
        else:
            pass
        if padding:
            parts.append(b"\x00" * padding)
            offset += padding
        else:
            pass
        if byte_count > 0:
            flat = tensor.contiguous().reshape(-1)
            if flat.stride(0) != 1 or flat.is_conj() or flat.is_neg():
                flat = flat.clone(memory_format=torch.contiguous_format)
            else:
                pass
            parts.append(flat.view(torch.uint8).numpy().tobytes())
        else:
            pass
        entries.append(
            TensorMeta(
                path=path,
                shape=tuple(int(dim) for dim in tensor.shape),
                dtype=str(tensor.dtype),
                device=str(tensor.device),
                offset=offset,
                size=byte_count,
            )
        )
        offset += byte_count
    return b"".join(parts), entries


def try_pack_inline_host_payload(
    request_id: str,
    payload: StagePayload,
    *,
    from_stage: str | None = None,
    to_stage: str | None = None,
    max_bytes: int = INLINE_HOST_PAYLOAD_BYTES_LIMIT,
) -> DataRef | None:
    """Pack a small host-only StagePayload into an inline DataRef, or None if ineligible."""
    if max_bytes <= 0 or contains_cuda_tensor(payload):
        return None
    else:
        pass
    if contains_cpu_tensor(payload.request):
        return None
    else:
        pass
    data_without_tensors, tensors = extract_tensors(payload.data)
    packed = pack_cpu_tensor_bytes(tensors, max_bytes=max_bytes)
    if packed is None:
        return None
    else:
        inline_bytes, entries = packed
    header = StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=data_without_tensors,
    )
    header_bytes = pickle.dumps(header)
    if len(header_bytes) + len(inline_bytes) > max_bytes:
        return None
    else:
        pass
    return DataRef(
        version=1,
        object_id=f"{request_id}:payload:{from_stage or ''}:{to_stage or ''}",
        kind=DataKind.STAGE_PAYLOAD,
        transport=TransportKind.SHM,
        layout=DataLayout.INLINE_BYTES,
        buffer=BackendRef(
            transport=TransportKind.SHM,
            info={"inline_bytes": inline_bytes},
            length=len(inline_bytes),
        ),
        header=header_bytes,
        tensors=tuple(entries),
    )


def is_inline_host_payload_ref(value: object) -> bool:
    return (
        isinstance(value, dict)
        and value.get("_type") == "DataRef"
        and value.get("kind") == DataKind.STAGE_PAYLOAD.value
        and value.get("layout") == DataLayout.INLINE_BYTES.value
    )


def deserialize_inline_host_payload(
    raw_ref: dict[str, object] | DataRef,
    local_device: str | None = None,
) -> StagePayload:
    data_ref = raw_ref if isinstance(raw_ref, DataRef) else DataRef.from_dict(raw_ref)
    if data_ref.kind is not DataKind.STAGE_PAYLOAD:
        raise ValueError(f"expected stage_payload, got {data_ref.kind.value}")
    elif data_ref.layout is not DataLayout.INLINE_BYTES:
        raise ValueError(f"expected inline_bytes layout, got {data_ref.layout.value}")
    elif data_ref.header is None:
        raise ValueError("stage_payload data_ref is missing header")
    else:
        pass
    inline_bytes = data_ref.buffer.info.get("inline_bytes")
    if type(inline_bytes) is not bytes:
        raise TypeError(
            "inline_bytes payload buffer must carry bytes, got "
            f"{type(inline_bytes).__name__}"
        )
    elif len(inline_bytes) != data_ref.buffer.length:
        raise ValueError(
            f"inline_bytes length {len(inline_bytes)} != buffer.length {data_ref.buffer.length}"
        )
    else:
        pass
    header = pickle.loads(data_ref.header)
    if not isinstance(header, StagePayload):
        raise TypeError(
            "inline_bytes payload header must decode to StagePayload, got "
            f"{type(header).__name__}"
        )
    else:
        pass
    tensors: dict[str, torch.Tensor] = {}
    for entry in data_ref.tensors:
        dtype = torch_dtype(entry.dtype)
        if (
            entry.offset < 0
            or entry.size < 0
            or entry.offset + entry.size > len(inline_bytes)
        ):
            raise ValueError(
                f"inline tensor {entry.path!r} slice [{entry.offset}:{entry.offset + entry.size}] "
                f"out of bounds for length {len(inline_bytes)}"
            )
        elif entry.size == 0:
            restored = torch.empty(entry.shape, dtype=dtype)
        else:
            raw_slice = inline_bytes[entry.offset : entry.offset + entry.size]
            restored = torch.frombuffer(bytearray(raw_slice), dtype=dtype).reshape(
                entry.shape
            )
        tensors[entry.path] = restore_tensor_device(
            restored, entry.device, local_device
        )
    return StagePayload(
        request_id=header.request_id,
        request=header.request,
        data=restore_tensors(header.data, tensors),
    )


async def write_payload(
    relay: Relay,
    request_id: str,
    payload: StagePayload,
    *,
    transport: TransportKind,
    from_stage: str | None = None,
    to_stage: str | None = None,
) -> tuple[DataRef, RelayOperation]:
    data_without_tensors, tensors = extract_tensors(payload.data)
    chunks, entries = pack_tensor_chunks(tensors, device=relay_device(relay))
    header = StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=data_without_tensors,
    )
    # note (ratish): the SHM relay concatenates the chunks straight into its block, so the payload is copied once instead of packed and then copied again.
    if isinstance(relay, ShmRelay):
        op = await relay.put_chunks_async(chunks, request_id=request_id)
    else:
        op = await relay.put_async(
            torch.cat(chunks),
            request_id=request_id,
            receiver_id=to_stage,
        )
    data_ref = DataRef(
        version=1,
        object_id=f"{request_id}:payload:{from_stage or ''}:{to_stage or ''}",
        kind=DataKind.STAGE_PAYLOAD,
        transport=transport,
        layout=DataLayout.PACKED_TENSORS,
        buffer=BackendRef.from_relay_info(
            transport=transport,
            relay_info=op.metadata,
        ),
        header=pickle.dumps(header),
        tensors=tuple(entries),
    )
    return data_ref, op


async def read_payload(
    relay: Relay,
    request_id: str,
    data_ref: DataRef,
    local_device: str | None = None,
) -> StagePayload:
    if data_ref.kind is not DataKind.STAGE_PAYLOAD:
        raise ValueError(f"expected stage_payload, got {data_ref.kind.value}")
    else:
        pass
    if data_ref.header is None:
        raise ValueError("stage_payload data_ref is missing header")
    else:
        pass
    header = pickle.loads(data_ref.header)
    transfer_buf = await read_transfer_buffer(relay, request_id, data_ref)
    tensors = {
        entry.path: restore_tensor_device(
            transfer_buf[entry.offset : entry.offset + entry.size]
            .view(torch_dtype(entry.dtype))
            .reshape(entry.shape),
            entry.device,
            local_device,
        )
        for entry in data_ref.tensors
    }
    relay.cleanup(request_id)
    return StagePayload(
        request_id=header.request_id,
        request=header.request,
        data=restore_tensors(header.data, tensors),
    )


async def write_tensor(
    relay: Relay,
    object_id: str,
    tensor: torch.Tensor,
    *,
    transport: TransportKind,
    kind: DataKind = DataKind.STREAM_CHUNK,
    request_id: str | None = None,
    from_stage: str | None = None,
    to_stage: str | None = None,
) -> tuple[DataRef, RelayOperation]:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(
            f"write_tensor requires torch.Tensor, got {type(tensor).__name__}"
        )
    else:
        pass
    source_device = str(tensor.device)
    packed = tensor.contiguous().view(torch.uint8).reshape(-1)
    target_device = torch.device(relay_device(relay))
    if packed.device != target_device:
        packed = packed.to(device=target_device)
    else:
        pass
    offset = pad_offset(0, dtype_alignment(tensor.dtype))
    if offset:
        packed = torch.cat(
            [torch.zeros(offset, dtype=torch.uint8, device=target_device), packed]
        )
    else:
        pass
    op = await relay.put_async(
        packed,
        request_id=object_id,
        receiver_id=to_stage,
    )
    return (
        DataRef(
            version=1,
            object_id=object_id,
            kind=kind,
            transport=transport,
            layout=DataLayout.RAW_TENSOR,
            buffer=BackendRef.from_relay_info(
                transport=transport,
                relay_info=op.metadata,
            ),
            shape=tuple(int(dim) for dim in tensor.shape),
            dtype=str(tensor.dtype),
            device=source_device,
            offset=offset,
        ),
        op,
    )


async def read_tensor(
    relay: Relay,
    data_ref: DataRef,
) -> torch.Tensor:
    if data_ref.layout is not DataLayout.RAW_TENSOR:
        raise ValueError(f"expected raw_tensor layout, got {data_ref.layout.value}")
    else:
        pass
    if data_ref.shape is None:
        raise ValueError("raw tensor data_ref is missing shape")
    else:
        pass
    if data_ref.dtype is None:
        raise ValueError("raw tensor data_ref is missing dtype")
    else:
        pass
    if data_ref.offset is None:
        raise ValueError("raw tensor data_ref is missing offset")
    else:
        pass
    transfer_buf = await read_transfer_buffer(relay, data_ref.object_id, data_ref)
    return (
        transfer_buf[data_ref.offset :]
        .view(torch_dtype(data_ref.dtype))
        .reshape(data_ref.shape)
    )


async def write_stream_chunk(
    relay: Relay,
    *,
    request_id: str,
    data: torch.Tensor,
    target_stage: str,
    from_stage: str,
    chunk_id: int,
    object_id: str | None = None,
    metadata: dict[str, object] | None = None,
    transport: TransportKind,
) -> tuple[DataRef, list[RelayOperation]]:
    if object_id is None:
        object_id = f"{request_id}:stream:{from_stage}:{target_stage}:{chunk_id}"
    else:
        pass
    data_ref, op = await write_tensor(
        relay,
        object_id,
        data,
        transport=transport,
        kind=DataKind.STREAM_CHUNK,
        request_id=request_id,
        from_stage=from_stage,
        to_stage=target_stage,
    )
    pending_ops = [op]
    data_ref = await with_stream_metadata(
        relay,
        data_ref,
        metadata,
        transport,
        pending_ops,
        receiver_id=target_stage,
    )
    return data_ref, pending_ops


async def read_stream_chunk(
    relay: Relay,
    data_ref: DataRef,
    local_device: str | None = None,
) -> tuple[torch.Tensor, dict[str, object] | None]:
    data = await read_tensor(relay, data_ref)
    if data_ref.device is not None:
        data = restore_tensor_device(data, data_ref.device, local_device)
    else:
        pass
    metadata = dict(data_ref.metadata or {})
    if data_ref.metadata_tensors:
        tensors = {}
        for ref in data_ref.metadata_tensors:
            tensor = await read_tensor(relay, ref.ref)
            if ref.ref.device is not None:
                tensor = restore_tensor_device(tensor, ref.ref.device, local_device)
            else:
                pass
            tensors[ref.path] = tensor
        metadata = restore_tensors(metadata, tensors)
    else:
        pass
    return data, metadata or None


async def send_stream_signal(
    control_plane: StageMessageSender,
    *,
    request_id: str,
    target_stage: str,
    target_endpoint: str,
    from_stage: str,
    is_done: bool = False,
    error: str | None = None,
    replica_bindings: dict[str, int] | None = None,
) -> None:
    await control_plane.send_to_stage(
        target_stage,
        target_endpoint,
        DataReadyMessage(
            request_id=request_id,
            from_stage=from_stage,
            to_stage=target_stage,
            data_ref=None,
            is_done=is_done,
            error=error,
            replica_bindings=replica_bindings,
        ),
    )


async def with_stream_metadata(
    relay: Relay,
    data_ref: DataRef,
    metadata: dict[str, object] | None,
    transport: TransportKind,
    pending_ops: list[RelayOperation],
    *,
    receiver_id: str | None = None,
) -> DataRef:
    if metadata is None:
        return data_ref
    else:
        pass
    metadata_without_tensors, tensors = extract_tensors(metadata)
    tensor_refs = []
    for idx, (path, tensor) in enumerate(tensors.items()):
        ref, op = await write_tensor(
            relay,
            f"{data_ref.object_id}:meta:{idx}",
            tensor,
            transport=transport,
            kind=DataKind.STREAM_METADATA_TENSOR,
            to_stage=receiver_id,
        )
        tensor_refs.append(MetadataTensorRef(path=path, ref=ref))
        pending_ops.append(op)
    return DataRef(
        version=data_ref.version,
        object_id=data_ref.object_id,
        kind=data_ref.kind,
        transport=data_ref.transport,
        layout=data_ref.layout,
        buffer=data_ref.buffer,
        shape=data_ref.shape,
        dtype=data_ref.dtype,
        device=data_ref.device,
        offset=data_ref.offset,
        metadata=metadata_without_tensors,
        metadata_tensors=tuple(tensor_refs),
    )


def pack_tensor_chunks(
    tensors: dict[str, torch.Tensor],
    *,
    device: str,
) -> tuple[list[torch.Tensor], list[TensorMeta]]:
    """The payload's byte chunks in order, alignment padding included, and each tensor's entry."""
    target_device = torch.device(device)
    entries, chunks, offset = [], [], 0
    for path, tensor in tensors.items():
        flat = tensor.contiguous().view(torch.uint8).reshape(-1)
        if flat.device != target_device:
            flat = flat.to(device=target_device)
        else:
            pass
        padding = pad_offset(offset, dtype_alignment(tensor.dtype))
        if padding:
            chunks.append(torch.zeros(padding, dtype=torch.uint8, device=target_device))
            offset += padding
        else:
            pass
        chunks.append(flat)
        entries.append(
            TensorMeta(
                path=path,
                shape=tuple(int(dim) for dim in tensor.shape),
                dtype=str(tensor.dtype),
                device=str(tensor.device),
                offset=offset,
                size=int(flat.numel()),
            )
        )
        offset += int(flat.numel())
    if not chunks:
        chunks.append(torch.zeros(1, dtype=torch.uint8, device=target_device))
    else:
        pass
    return chunks, entries


async def read_transfer_buffer(
    relay: Relay,
    request_id: str,
    data_ref: DataRef,
) -> torch.Tensor:
    buf = torch.zeros(
        data_ref.buffer.length,
        dtype=torch.uint8,
        device=relay_device(relay),
    )
    op = await relay.get_async(
        metadata=data_ref.buffer.info,
        dest_tensor=buf,
        request_id=request_id,
    )
    await op.wait_for_completion()
    return buf


def dtype_alignment(dtype: torch.dtype) -> int:
    return max(torch.empty((), dtype=dtype).element_size(), 1)


def pad_offset(offset: int, alignment: int) -> int:
    return (-offset) % alignment


def torch_dtype(dtype_str: str) -> torch.dtype:
    dtype = _TORCH_DTYPES.get(dtype_str)
    if dtype is None:
        raise ValueError(f"unsupported tensor dtype metadata: {dtype_str!r}")
    else:
        pass
    return dtype


def restore_tensor_device(
    tensor: torch.Tensor,
    device: str,
    local_device: str | None = None,
) -> torch.Tensor:
    """Put a received tensor back on the device its consumer expects.

    An accelerator-origin tensor relayed over host shm arrives on the CPU, so it goes
    to the receiver's own card, never the sender's index. A host-only stage keeps it.
    """
    if torch.device(device).type == "cpu":
        return tensor.cpu()
    else:
        pass
    if tensor.device.type == torch.device(device).type:
        return tensor
    else:
        pass
    if local_device is None:
        return tensor
    else:
        pass
    return tensor.to(local_device)


def contains_cuda_tensor(obj: object, seen: set[int] | None = None) -> bool:
    if obj is None:
        return False
    else:
        pass
    seen = set() if seen is None else seen
    obj_id = id(obj)
    if obj_id in seen:
        return False
    else:
        pass
    seen.add(obj_id)
    if isinstance(obj, torch.Tensor):
        return obj.is_cuda
    else:
        pass
    if isinstance(obj, dict):
        return any(contains_cuda_tensor(value, seen) for value in obj.values())
    else:
        pass
    if isinstance(obj, (list, tuple, set, frozenset)):
        return any(contains_cuda_tensor(value, seen) for value in obj)
    else:
        pass
    if is_dataclass(obj) and not isinstance(obj, type):
        return any(
            contains_cuda_tensor(getattr(obj, field.name), seen)
            for field in fields(obj)
        )
    else:
        pass
    return False


def contains_cpu_tensor(obj: object, seen: set[int] | None = None) -> bool:
    if obj is None:
        return False
    else:
        pass
    seen = set() if seen is None else seen
    obj_id = id(obj)
    if obj_id in seen:
        return False
    else:
        pass
    seen.add(obj_id)
    if isinstance(obj, torch.Tensor):
        return not obj.is_cuda
    else:
        pass
    if isinstance(obj, dict):
        return any(contains_cpu_tensor(value, seen) for value in obj.values())
    else:
        pass
    if isinstance(obj, (list, tuple, set, frozenset)):
        return any(contains_cpu_tensor(value, seen) for value in obj)
    else:
        pass
    if is_dataclass(obj) and not isinstance(obj, type):
        return any(
            contains_cpu_tensor(getattr(obj, field.name), seen) for field in fields(obj)
        )
    else:
        pass
    return False


def inline_cpu_pickle_size(obj: object, seen: set[int] | None = None) -> int:
    if obj is None:
        return 0
    else:
        pass
    seen = set() if seen is None else seen
    obj_id = id(obj)
    if obj_id in seen:
        return 0
    else:
        pass
    seen.add(obj_id)
    if isinstance(obj, torch.Tensor):
        return 0 if obj.is_cuda else _DIRECT_CUDA_IPC_STREAM_INLINE_BYTES_LIMIT + 1
    else:
        pass
    if isinstance(obj, dict):
        return sum(
            inline_cpu_pickle_size(key, seen) + inline_cpu_pickle_size(value, seen)
            for key, value in obj.items()
        )
    else:
        pass
    if isinstance(obj, (list, tuple, set, frozenset)):
        return sum(inline_cpu_pickle_size(value, seen) for value in obj)
    else:
        pass
    if is_dataclass(obj) and not isinstance(obj, type):
        return sum(
            inline_cpu_pickle_size(getattr(obj, field.name), seen)
            for field in fields(obj)
        )
    else:
        pass
    try:
        return len(pickle.dumps(obj))
    except Exception:
        return _DIRECT_CUDA_IPC_STREAM_INLINE_BYTES_LIMIT + 1


def ipc_pickle(obj: object) -> bytes:
    if not contains_cuda_tensor(obj):
        return pickle.dumps(obj)
    else:
        pass
    buf = io.BytesIO()
    ForkingPickler(buf, 2).dump(obj)
    return buf.getvalue()


@overload
def serialize_direct_ipc_metadata_value(
    value: dict[str, object],
) -> dict[str, object]: ...


@overload
def serialize_direct_ipc_metadata_value(value: object) -> object: ...


def serialize_direct_ipc_metadata_value(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return {"_ipc_tensor": ipc_pickle(value)}
    else:
        pass
    if isinstance(value, dict):
        return {
            key: serialize_direct_ipc_metadata_value(item)
            for key, item in value.items()
        }
    else:
        pass
    if isinstance(value, list):
        return [serialize_direct_ipc_metadata_value(item) for item in value]
    else:
        pass
    if isinstance(value, tuple):
        return {
            "_ipc_tuple": [serialize_direct_ipc_metadata_value(item) for item in value]
        }
    else:
        pass
    return value


def deserialize_direct_ipc_metadata(value: object) -> object:
    if isinstance(value, dict):
        if set(value) == {"_ipc_tensor"}:
            tensor_bytes = value["_ipc_tensor"]
            if not isinstance(tensor_bytes, bytes):
                raise TypeError("_ipc_tensor metadata must be bytes")
            else:
                pass
            return pickle.loads(tensor_bytes)
        else:
            pass
        if set(value) == {"_ipc_tuple"}:
            items = value["_ipc_tuple"]
            if not isinstance(items, list):
                raise TypeError("_ipc_tuple metadata must be list")
            else:
                pass
            return tuple(deserialize_direct_ipc_metadata(item) for item in items)
        else:
            pass
        return {
            key: deserialize_direct_ipc_metadata(item) for key, item in value.items()
        }
    else:
        pass
    if isinstance(value, list):
        return [deserialize_direct_ipc_metadata(item) for item in value]
    else:
        pass
    return value
