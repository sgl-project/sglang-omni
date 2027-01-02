# SPDX-License-Identifier: Apache-2.0

import threading

import numpy as np
import torch

from sglang_omni.models.liveavatar.model import (
    HEAD_DIM,
    ROPE_POSITIONS,
    FramePacker,
    RopeTable,
    Shard,
    quantize_fp8,
    rope_apply,
    rope_params,
)


def reference_rope(grid_sizes, freqs, channels):
    # Note (Junnan Li): rope_precompute of Live Avatar's s2v_utils.py, which writes the table into a complex half tensor.
    c = channels // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    rows = []
    for (f_o, h_o, w_o), (f, h, w), (t_f, t_h, t_w) in grid_sizes:
        seq_f, seq_h, seq_w = f - f_o, h - h_o, w - w_o
        if f_o >= 0:
            f_sam = np.linspace(f_o, t_f + f_o - 1, seq_f).astype(int).tolist()
            freqs_0 = freqs[0][f_sam]
        else:
            f_sam = np.linspace(-f_o, -t_f - f_o + 1, seq_f).astype(int).tolist()
            freqs_0 = freqs[0][f_sam].conj()
        h_sam = np.linspace(h_o, t_h + h_o - 1, seq_h).astype(int).tolist()
        w_sam = np.linspace(w_o, t_w + w_o - 1, seq_w).astype(int).tolist()
        rows.append(
            torch.cat(
                [
                    freqs_0.view(seq_f, 1, 1, -1).expand(seq_f, seq_h, seq_w, -1),
                    freqs[1][h_sam]
                    .view(1, seq_h, 1, -1)
                    .expand(seq_f, seq_h, seq_w, -1),
                    freqs[2][w_sam]
                    .view(1, 1, seq_w, -1)
                    .expand(seq_f, seq_h, seq_w, -1),
                ],
                dim=-1,
            ).reshape(seq_f * seq_h * seq_w, -1)
        )
    return torch.cat(rows).to(torch.complex32)


def reference_freqs():
    d = HEAD_DIM
    return torch.cat(
        [
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
        ],
        dim=1,
    )


def test_the_rope_of_a_block_and_of_the_sink_match_live_avatars_tables():
    rope = RopeTable(torch.device("cpu"))
    rows, cols = 44, 24
    sink = [((37, 0, 0), (38, rows, cols), (1, rows, cols))] + FramePacker.groups(
        rows, cols
    )
    block = [((9, 0, 0), (12, rows, cols), (3, rows, cols))]
    for groups in (sink, block):
        cos, sin = rope.rotation([rope.group(*group) for group in groups])
        expected = reference_rope(groups, reference_freqs(), HEAD_DIM)
        assert torch.equal(cos, expected.real.float())
        assert torch.equal(sin, expected.imag.float())


def test_the_motion_frames_are_packed_at_the_authors_positions():
    assert FramePacker.groups(44, 24) == [
        ((-1, 0, 0), (0, 44, 24), (1, 44, 24)),
        ((-3, 0, 0), (-2, 22, 12), (2, 44, 24)),
        ((-19, 0, 0), (-15, 11, 6), (16, 44, 24)),
    ]
    tokens = sum(
        (f - f_o) * (h - h_o) * (w - w_o)
        for (f_o, h_o, w_o), (f, h, w), _ in FramePacker.groups(44, 24)
    )
    with torch.device("meta"):
        packed = FramePacker()(torch.empty(16, 19, 88, 48))
    assert packed.shape[1] == tokens


def test_the_rotation_is_live_avatars_complex_product():
    rng = torch.Generator().manual_seed(0)
    x = torch.randn(1, 6, 2, HEAD_DIM, generator=rng)
    angles = torch.rand(6, HEAD_DIM // 2, generator=rng) * 6
    freqs = torch.polar(torch.ones_like(angles), angles)
    expected = torch.view_as_real(
        torch.view_as_complex(x.double().unflatten(-1, (-1, 2)))
        * freqs[None, :, None].to(torch.complex128)
    ).flatten(-2)
    out = rope_apply(x, freqs.real.float(), freqs.imag.float())
    assert torch.allclose(out.double(), expected, atol=1e-5)


def test_fp8_quantization_scales_by_the_tensors_largest_value():
    x = torch.tensor([[0.5, -2.0], [1.0, 0.25]], dtype=torch.bfloat16)
    quantized, inverse = quantize_fp8(x)
    assert quantized.dtype == torch.float8_e4m3fn
    assert torch.isclose(inverse, torch.tensor(2.0 / 448.0))
    assert torch.allclose(quantized.float() * inverse, x.float(), rtol=0.07)


class ThreadShard(Shard):
    def exchange(self, x: torch.Tensor) -> torch.Tensor:
        sends, barrier = self.group
        sends[self.rank] = x
        barrier.wait()
        received = torch.stack([send[self.rank] for send in sends])
        barrier.wait()
        return received


def test_the_ulysses_exchange_gives_each_gpu_every_token_of_its_heads_and_back():
    size, heads, tokens = 4, 8, 10
    full = torch.randn(1, tokens, heads, 3)
    group = ([None] * size, threading.Barrier(size))
    results = {}

    def run(rank: int) -> None:
        shard = ThreadShard(group, size, rank)
        per_head = shard.to_heads(shard.split(full, 1))
        results[rank] = (per_head, shard.to_tokens(per_head))

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    width = heads // size
    for rank in range(size):
        per_head, _ = results[rank]
        assert torch.equal(
            per_head[:, :tokens], full[:, :, rank * width : (rank + 1) * width]
        )
        assert not per_head[:, tokens:].any()
    back = torch.cat([results[rank][1] for rank in range(size)], dim=1)
    assert torch.equal(back[:, :tokens], full)


def test_a_frame_position_past_the_rope_table_wraps_to_its_start_as_live_avatar_does():
    rope = RopeTable(torch.device("cpu"))
    cos, sin = rope.axis(0, 2 * ROPE_POSITIONS - 1, 3, 3)
    table_cos, table_sin = rope.parts[0]
    assert torch.equal(cos, table_cos[[ROPE_POSITIONS - 1, 0, 1]])
    assert torch.equal(sin, table_sin[[ROPE_POSITIONS - 1, 0, 1]])
