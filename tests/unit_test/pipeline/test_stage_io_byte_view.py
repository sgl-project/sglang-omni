# SPDX-License-Identifier: Apache-2.0
"""Byte packing of tensors whose size-1 dims carry a non-unit stride.

A one-frame feature attention mask is a [1, 1] tensor taken every 160
samples, so its size-1 dims carry stride 160. Torch treats size-1 dims as
contiguous whatever their stride, so contiguous() leaves the tensor alone
and the dtype view view(torch.uint8) rejects it. That error used to crash
the preprocessing stage, and with it the whole pipeline, on a 201-319 sample
clip.
"""

from __future__ import annotations

import asyncio

import torch

from sglang_omni.comm import stage_io
from sglang_omni.comm.data_ref import TransportKind
from sglang_omni.relay.shm import ShmRelay


def strided_attention_mask(samples: int = 160) -> torch.Tensor:
    """A one-frame attention mask: shape [1, 1], last stride samples."""
    base = torch.zeros(2, samples, dtype=torch.int32)
    base[0, 0] = 7
    mask = base[:, ::samples][:1]
    assert mask.shape == (1, 1)
    assert mask.stride(-1) == samples
    assert mask.is_contiguous()
    return mask


def test_flat_byte_view_keeps_a_strided_size_one_tensor_intact() -> None:
    mask = strided_attention_mask()

    flat = stage_io.flat_byte_view(mask)

    assert flat.dtype == torch.uint8
    assert flat.shape == (mask.numel() * mask.element_size(),)
    assert torch.equal(flat.view(mask.dtype).reshape(mask.shape), mask)


def test_flat_byte_view_leaves_a_contiguous_tensor_uncopied() -> None:
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    flat = stage_io.flat_byte_view(tensor)

    assert flat.data_ptr() == tensor.data_ptr()
    assert torch.equal(flat.view(tensor.dtype).reshape(tensor.shape), tensor)


def test_flat_byte_view_takes_a_zero_dim_tensor() -> None:
    tensor = torch.tensor(3.5, dtype=torch.float32)

    flat = stage_io.flat_byte_view(tensor)

    assert flat.shape == (tensor.element_size(),)
    assert torch.equal(flat.view(tensor.dtype).reshape(()), tensor)


def test_pack_tensor_chunks_packs_a_strided_size_one_tensor() -> None:
    mask = strided_attention_mask()
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    chunks, entries = stage_io.pack_tensor_chunks(
        {"mask": mask, "tensor": tensor}, device="cpu"
    )

    data = torch.cat(chunks)
    restored = {
        entry.path: data[entry.offset : entry.offset + entry.size]
        .view(stage_io.torch_dtype(entry.dtype))
        .reshape(entry.shape)
        for entry in entries
    }
    assert torch.equal(restored["mask"], mask)
    assert torch.equal(restored["tensor"], tensor)


def test_write_tensor_round_trips_a_strided_size_one_tensor() -> None:
    async def run() -> None:
        relay = ShmRelay(engine_id="e", device="cpu")
        mask = strided_attention_mask()

        data_ref, op = await stage_io.write_tensor(
            relay, "mask", mask, transport=TransportKind.SHM
        )
        restored = await stage_io.read_tensor(relay, data_ref)

        assert torch.equal(restored, mask)
        op.mark_receiver_done()
        await op.wait_for_completion(timeout=1.0)

    asyncio.run(run())
