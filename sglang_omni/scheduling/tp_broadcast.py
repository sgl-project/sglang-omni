# SPDX-License-Identifier: Apache-2.0
"""Carries a new request's large tensors from the TP entry rank to its followers in shared memory, as SGLang carries multimodal features."""

from __future__ import annotations

import copy
import dataclasses

import torch
from sglang.srt.managers.mm_utils import (  # noqa: leading-underscore  # SGLang's own fallback for a full /dev/shm
    ShmPointerMMData,
    _wrap_shm_or_inline,
)

from sglang_omni.comm.stage_io import (
    extract_tensors,
    restore_tensor_device,
    restore_tensors,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import IncomingMessage

# Smaller tensors are pickled with the message, at the size where SGLang moves a request's model data to shared memory.
SHARED_TENSOR_MIN_BYTES = 1 << 20


@dataclasses.dataclass(kw_only=True)
class SharedTensorPayload:
    """A stage payload as it crosses the broadcast: placeholders in its data, and the tensors they name."""

    payload: StagePayload
    tensors: dict[str, torch.Tensor | ShmPointerMMData]
    devices: dict[str, str]


def share_payload_tensors(message: IncomingMessage) -> IncomingMessage:
    """The message to broadcast for a new request; the entry rank keeps the original, whose tensors stay where they are."""
    payload = message.data
    if message.type != "new_request" or not isinstance(payload, StagePayload):
        return message
    else:
        pass
    header, tensors = extract_tensors(payload.data)
    if not tensors:
        return message
    else:
        pass
    carried: dict[int, torch.Tensor | ShmPointerMMData] = {}
    for tensor in tensors.values():
        if id(tensor) in carried:
            pass
        elif tensor.nbytes >= SHARED_TENSOR_MIN_BYTES:
            carried[id(tensor)] = _wrap_shm_or_inline(tensor.cpu())
        else:
            # note (ratish): pickle writes a tensor's whole storage, so a view is sent as a copy of its own bytes.
            carried[id(tensor)] = tensor.cpu().clone()
    header_payload = copy.copy(payload)
    header_payload.data = header
    return dataclasses.replace(
        message,
        data=SharedTensorPayload(
            payload=header_payload,
            tensors={path: carried[id(tensor)] for path, tensor in tensors.items()},
            devices={path: str(tensor.device) for path, tensor in tensors.items()},
        ),
    )


def shared_tensor_pointers(messages: list[IncomingMessage]) -> list[ShmPointerMMData]:
    pointers = {
        id(tensor): tensor
        for message in messages
        if isinstance(message.data, SharedTensorPayload)
        for tensor in message.data.tensors.values()
        if isinstance(tensor, ShmPointerMMData)
    }
    return list(pointers.values())


def restore_payload_tensors(
    message: IncomingMessage, local_device: str
) -> IncomingMessage:
    """The broadcast message with its tensors back in the payload, each on the kind of device it left."""
    shared = message.data
    if not isinstance(shared, SharedTensorPayload):
        return message
    else:
        pass
    restored: dict[int, torch.Tensor] = {}
    for path, tensor in shared.tensors.items():
        if id(tensor) in restored:
            pass
        else:
            host_tensor = (
                tensor.materialize() if isinstance(tensor, ShmPointerMMData) else tensor
            )
            restored[id(tensor)] = restore_tensor_device(
                host_tensor, shared.devices[path], local_device
            )
    payload = shared.payload
    payload.data = restore_tensors(
        payload.data,
        {path: restored[id(tensor)] for path, tensor in shared.tensors.items()},
    )
    return dataclasses.replace(message, data=payload)
