# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the batched window attention in WindowMergeBlock."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang_omni.models.minicpm_o.components.vision_insert_merger import (
    image_patch_offsets,
    merge_window_patches,
    window_attention_layout,
)


class FakeAttention(nn.Module):
    """Scaled-dot-product attention over packed sequences, recording each call."""

    def __init__(self, embed_dim: int, num_heads: int, **_: object) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.calls: list[tuple[tuple[int, ...], list[int], int]] = []

    def forward(
        self,
        x: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        forward_metadata: object,
    ) -> torch.Tensor:
        offline = cu_seqlens.tolist()
        self.calls.append(
            (
                tuple(x.shape),
                offline,
                int(forward_metadata.max_seqlen),  # type: ignore[attr-defined]
            )
        )
        q, k, v = self.qkv(x).split(self.embed_dim, dim=-1)
        outputs = []
        for start, end in zip(offline[:-1], offline[1:], strict=True):
            qs = q[:, start:end, :].view(1, -1, self.num_heads, self.head_dim)
            ks = k[:, start:end, :].view(1, -1, self.num_heads, self.head_dim)
            vs = v[:, start:end, :].view(1, -1, self.num_heads, self.head_dim)
            qs, ks, vs = (t.transpose(1, 2) for t in (qs, ks, vs))
            scores = qs @ ks.transpose(-1, -2) / math.sqrt(self.head_dim)
            attended = torch.softmax(scores, dim=-1) @ vs
            outputs.append(attended.transpose(1, 2).reshape(1, end - start, -1))
        return self.proj(torch.cat(outputs, dim=1))


def loop_forward(
    block: object,
    hidden_states: torch.Tensor,
    tgt_sizes: torch.Tensor,
    image_offsets: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The previous per-window loop, kept here as the batching reference."""
    import sglang_omni.models.minicpm_o.components.canvas_vision as canvas_vision

    residual = hidden_states
    normalized = block.layer_norm1(hidden_states)
    window_index, window_lengths, _ = window_attention_layout(
        tgt_sizes, block.merge_kernel
    )
    windowed = normalized[:, window_index, :]
    attended_windows = []
    start = 0
    for length in window_lengths.tolist():
        end = start + length
        cu_seqlens = torch.tensor([0, length], dtype=torch.int32, device=device)
        attended_windows.append(
            block.self_attn(
                windowed[:, start:end, :],
                cu_seqlens=cu_seqlens,
                forward_metadata=canvas_vision.prepare_vision_attention_metadata(
                    cu_seqlens, device=device, max_seqlen=length
                ),
            )
        )
        start = end
    attended = torch.cat(attended_windows, dim=1)
    hidden_states = residual + attended[:, torch.argsort(window_index), :]
    merged_rows, new_tgt_sizes = merge_window_patches(
        hidden_states, tgt_sizes, image_offsets, block.merge_kernel
    )
    outputs = [
        block.linear_2(block.act(block.linear_1(block.pre_norm(flat)))) + mean
        for flat, mean in merged_rows
    ]
    return (
        torch.cat(outputs, dim=0).unsqueeze(0),
        new_tgt_sizes,
        image_patch_offsets(new_tgt_sizes),
    )


def test_window_merge_block_batches_multi_image_windows_like_the_loop(
    monkeypatch,
) -> None:
    pytest.importorskip("sglang")
    import sglang_omni.models.minicpm_o.components.canvas_vision as canvas_vision

    monkeypatch.setattr(canvas_vision, "VisionAttention", FakeAttention)
    config = SimpleNamespace(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        attention_dropout=0.0,
        layer_norm_eps=1e-6,
        window_kernel_size=[2, 2],
    )
    torch.manual_seed(0)
    block = canvas_vision.WindowMergeBlock(config)
    assert not hasattr(block, "mlp")
    assert not hasattr(block, "layer_norm2")
    assert block.merge_kernel == (2, 2)
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.normal_(0, 0.05)
    tgt_sizes = torch.tensor([[4, 4], [2, 6]])
    offsets = image_patch_offsets(tgt_sizes)
    hidden = torch.randn(1, 28, config.hidden_size)
    device = torch.device("cpu")

    outputs = block(hidden, tgt_sizes, offsets, device)

    # Two images: four 2x2 windows each from the 4x4 image and three from the 2x6 one.
    assert len(block.self_attn.calls) == 1
    shape, cu_seqlens, max_seqlen = block.self_attn.calls[0]
    assert shape == (1, 28, config.hidden_size)
    assert cu_seqlens == [0, 4, 8, 12, 16, 20, 24, 28]
    assert max_seqlen == 4
    assert outputs[1].tolist() == [[2, 2], [1, 3]]
    assert outputs[2].tolist() == [0, 4, 7]

    block.self_attn.calls.clear()
    reference = loop_forward(block, hidden, tgt_sizes, offsets, device)
    assert len(block.self_attn.calls) == 7
    torch.testing.assert_close(outputs[0], reference[0])
    assert torch.equal(outputs[1], reference[1])
    assert torch.equal(outputs[2], reference[2])
