# SPDX-License-Identifier: Apache-2.0
"""Ascend regressions for Nemotron Transcribe's request-local SSM state."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Cache:
    conv: list[torch.Tensor]
    temporal: torch.Tensor


def require_npu():
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires Ascend")
    return torch.device("npu")


def test_native_conv_view_preserves_pool_alias():
    require_npu()
    from sglang_omni.models.nemotron_transcribe.ascend_mamba import native_conv_cache

    pool = torch.zeros(2, 3, 32)
    original = Cache(conv=[pool], temporal=torch.zeros(2))
    native = native_conv_cache(original, channels=32, window=3)

    assert native.conv[0].shape == (2, 32, 3)
    assert native.conv[0].stride(-2) == 1
    native.conv[0][1, 5, 2] = 7
    assert pool[1, 2, 5] == 7
    assert native.temporal is original.temporal
    assert native_conv_cache(native, channels=32, window=3) is native


def test_prefill_updates_only_selected_cache_slots():
    device = require_npu()
    from sglang.srt.layers.attention.mamba.mamba2_metadata import Mamba2Metadata

    from sglang_omni.models.nemotron_transcribe.ascend_mamba import (
        NemotronTranscribeAscendMamba2,
    )

    generator = torch.Generator().manual_seed(891)
    heads, head_dim, dstate = 2, 64, 128
    inner = heads * head_dim
    channels = inner + 2 * dstate

    def rand(*shape, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=generator) * 0.1).to(device, dtype)

    mixer = SimpleNamespace(
        tp_size=1,
        num_heads=heads,
        n_groups=1,
        head_dim=head_dim,
        intermediate_size=inner,
        groups_ssm_state_size=dstate,
        ssm_state_size=dstate,
        conv_dim=channels,
        conv1d=SimpleNamespace(weight=rand(channels, 1, 4), bias=rand(channels)),
        activation="silu",
        in_proj=lambda x: (x, None),
        norm=lambda x, gate: x * F.silu(gate),
        out_proj=lambda x: (x, None),
        A=-rand(heads, dtype=torch.float32).abs() - 0.2,
        D=rand(heads, dtype=torch.float32),
        dt_bias=rand(heads, dtype=torch.float32),
    )
    original = Cache(
        conv=[rand(6, 3, channels)],
        temporal=rand(6, heads, head_dim, dstate, dtype=torch.float32),
    )
    lengths = (73, 123)
    hidden = rand(sum(lengths), inner + channels + heads)

    def run(cache, sections, row_slots, inputs):
        sizes = torch.tensor(sections, dtype=torch.int32, device=device)
        boundaries = F.pad(sizes.cumsum(0, dtype=torch.int32), (1, 0))
        backend = object.__new__(NemotronTranscribeAscendMamba2)
        backend.state_layer_cache = lambda layer_id: cache
        backend.forward_metadata = Mamba2Metadata(
            query_start_loc=boundaries,
            mamba_cache_indices=torch.tensor(
                row_slots, dtype=torch.int32, device=device
            ),
            num_prefills=len(sections),
            num_prefill_tokens=sum(sections),
            num_decodes=0,
            mixed_metadata=Mamba2Metadata.MixedMetadata(
                has_initial_states=torch.ones(
                    len(sections), dtype=torch.bool, device=device
                ),
                prep_initial_states=True,
                chunk_size=128,
                seq_idx=torch.repeat_interleave(
                    torch.arange(len(sections), device=device, dtype=torch.int32),
                    sizes,
                    output_size=sum(sections),
                ).unsqueeze(0),
                chunk_indices=None,
                chunk_offsets=None,
                extend_seq_lens_cpu=list(sections),
            ),
        )
        output = torch.empty_like(inputs[:, :inner])
        result = backend.forward(
            mixer, inputs, output, 0, SimpleNamespace(mamba_track_mask=None)
        )
        torch.testing.assert_close(output, result, atol=0, rtol=0)
        return result

    grouped = Cache(conv=[original.conv[0].clone()], temporal=original.temporal.clone())
    separate = Cache(
        conv=[original.conv[0].clone()], temporal=original.temporal.clone()
    )
    packed = run(grouped, lengths, (4, 1), hidden)
    singles = torch.cat(
        (
            run(separate, (lengths[0],), (4,), hidden[: lengths[0]]),
            run(separate, (lengths[1],), (1,), hidden[lengths[0] :]),
        )
    )
    torch.testing.assert_close(packed, singles, atol=0.001, rtol=0.02)
    torch.testing.assert_close(
        grouped.temporal, separate.temporal, atol=0.001, rtol=0.02
    )
    torch.testing.assert_close(grouped.conv[0], separate.conv[0], atol=0.001, rtol=0.02)
    untouched = [0, 2, 3, 5]
    torch.testing.assert_close(
        grouped.temporal[untouched], original.temporal[untouched], atol=0, rtol=0
    )
    torch.testing.assert_close(
        grouped.conv[0][untouched], original.conv[0][untouched], atol=0, rtol=0
    )


def reference_recurrence(x, dt, a, b, c, d, bias, initial, lengths):
    x, dt, a, b, c, d, bias, initial = (
        value.float() for value in (x, dt, a, b, c, d, bias, initial)
    )
    dt = F.softplus(dt + bias)
    heads_per_group = x.shape[1] // b.shape[1]
    b = b.repeat_interleave(heads_per_group, dim=1)
    c = c.repeat_interleave(heads_per_group, dim=1)
    offset = 0
    states = []
    output = []
    for row, length in enumerate(lengths):
        state = initial[row]
        for token in range(offset, offset + length):
            step = dt[token]
            state = (a * step).exp()[:, None, None] * state + (
                step[:, None] * x[token]
            )[:, :, None] * b[token, :, None, :]
            output.append(
                (state * c[token, :, None, :]).sum(dim=-1) + d[:, None] * x[token]
            )
        offset += length
        states.append(state)
    return torch.stack(output), torch.stack(states)


@pytest.mark.parametrize(
    ("lengths", "warm", "head_dim", "state_dtype"),
    [
        ((129,), False, 16, torch.bfloat16),
        ((73, 123), False, 16, torch.bfloat16),
        ((129,), True, 16, torch.bfloat16),
        ((73, 123, 129), True, 16, torch.bfloat16),
        ((73, 123, 129), True, 64, torch.float32),
    ],
)
def test_packed_ssd_matches_recurrence(lengths, warm, head_dim, state_dtype):
    device = require_npu()
    from sglang_omni.models.nemotron_transcribe.ascend_mamba_ssd import (
        scan_packed_prefill,
    )

    generator = torch.Generator().manual_seed(4237)
    heads, groups, dstate = 32, 4, 128
    total = sum(lengths)

    def rand(*shape):
        return (torch.randn(*shape, generator=generator) * 0.1).to(torch.bfloat16)

    # Reproduce the feature-major convolution result with an unaligned stride.
    x = rand(heads * head_dim, total).to(device).transpose(0, 1)
    x = x.unflatten(-1, (heads, head_dim))
    dt = rand(total, heads)
    a = (-rand(heads).float().abs() - 0.2).contiguous()
    b, c = (rand(total, groups, dstate) for _ in range(2))
    d, bias = rand(heads).float(), rand(heads).float()
    initial = (
        torch.randn(len(lengths), heads, head_dim, dstate, generator=generator) * 0.1
    ).to(state_dtype)
    if not warm:
        initial.zero_()
    elif len(lengths) > 1:
        # A zero-initial-state request is interleaved with two unrelated histories.
        initial[1].zero_()

    expected_output, expected_final = reference_recurrence(
        x.cpu(), dt, a, b, c, d, bias, initial, lengths
    )
    sizes = torch.tensor(lengths, device=device, dtype=torch.int32)
    cu_seqlens = F.pad(sizes.cumsum(0, dtype=torch.int32), (1, 0))
    seq_idx = torch.repeat_interleave(
        torch.arange(len(lengths), device=device, dtype=torch.int32),
        sizes,
        output_size=total,
    ).unsqueeze(0)
    actual_output, actual_final = scan_packed_prefill(
        x,
        dt.to(device),
        a.to(device),
        b.to(device),
        c.to(device),
        d=d.to(device),
        dt_bias=bias.to(device),
        chunk_size=128,
        seq_idx=seq_idx,
        cu_seqlens=cu_seqlens,
        lengths=lengths,
        initial_states=initial.to(device) if warm else None,
        state_dtype=state_dtype,
    )
    assert actual_final.dtype == state_dtype
    torch.testing.assert_close(
        actual_output.float().cpu(), expected_output, atol=0.004, rtol=0.02
    )
    torch.testing.assert_close(
        actual_final.float().cpu(), expected_final, atol=0.001, rtol=0.02
    )
