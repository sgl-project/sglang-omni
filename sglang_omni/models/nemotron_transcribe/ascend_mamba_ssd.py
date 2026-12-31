# SPDX-License-Identifier: Apache-2.0
"""Ascend SSD entry points for Nemotron Transcribe prefill."""

from collections import defaultdict

import torch
from sglang.kernels.ops.mamba.triton_ops.ssd_bmm import _bmm_chunk_fwd
from sglang.kernels.ops.mamba.triton_ops.ssd_chunk_scan import _chunk_scan_fwd
from sglang.kernels.ops.mamba.triton_ops.ssd_chunk_state import (
    _chunk_cumsum_fwd,
    _chunk_state_fwd,
)
from sglang.kernels.ops.mamba.triton_ops.ssd_combined import mamba_chunk_scan_combined
from sglang.kernels.ops.mamba.triton_ops.ssd_state_passing import _state_passing_fwd
from torch.nn.utils.rnn import pad_sequence


def scan_packed_prefill(
    x,
    dt,
    a,
    b,
    c,
    *,
    d,
    dt_bias,
    chunk_size,
    seq_idx,
    cu_seqlens,
    lengths,
    initial_states,
    state_dtype,
):
    """Return token outputs in packed order and one final state per request."""
    x = x.contiguous()
    if initial_states is None:
        output = torch.empty_like(x)
        final = mamba_chunk_scan_combined(
            x.unsqueeze(0),
            dt.unsqueeze(0),
            a,
            b.unsqueeze(0),
            c.unsqueeze(0),
            chunk_size,
            D=d,
            dt_bias=dt_bias,
            seq_idx=seq_idx,
            cu_seqlens=cu_seqlens,
            dt_softplus=True,
            out=output.unsqueeze(0),
            return_varlen_states=True,
            state_dtype=state_dtype,
        )
        return output, final
    else:
        # Keep requests in separate rows in the warm path. With no sequence-id
        # changes inside a row, state passing can seed each row with its previous
        # SSM state without having the scan select pointers across allocations.
        output = torch.empty_like(x)
        final = torch.empty_like(initial_states, dtype=state_dtype)
        buckets = defaultdict(list)
        offset = 0
        for row, length in enumerate(lengths):
            # Group by physical chunk count to avoid launching once per request.
            buckets[(length - 1) // chunk_size].append(
                (row, slice(offset, offset + length))
            )
            offset += length
        for items in buckets.values():
            rows, segments = zip(*items, strict=True)
            if len(items) == 1:
                row, tokens = items[0]
                state_rows = slice(row, row + 1)
                xb, tb, bb, cb = (
                    t[tokens].unsqueeze(0).contiguous() for t in (x, dt, b, c)
                )
            else:
                state_rows = torch.tensor(rows, dtype=torch.long, device=x.device)
                # A padded token has softplus(-inf + dt_bias) == 0.
                # Its transition is identity, so the final state is unchanged.
                xb, tb, bb, cb = (
                    pad_sequence(
                        [tensor[segment] for segment in segments],
                        batch_first=True,
                        padding_value=padding,
                    )
                    for tensor, padding in (
                        (x, 0.0),
                        (dt, float("-inf")),
                        (b, 0.0),
                        (c, 0.0),
                    )
                )
            y, state = scan_batched_prefill(
                xb,
                tb,
                a,
                bb,
                cb,
                d=d,
                dt_bias=dt_bias,
                chunk_size=chunk_size,
                initial_states=initial_states[state_rows],
                state_dtype=state_dtype,
            )
            for values, segment in zip(y, segments, strict=True):
                output[segment] = values[: segment.stop - segment.start]
            final[state_rows] = state.to(state_dtype)
        return output, final


def scan_batched_prefill(
    x, dt, a, b, c, *, d, dt_bias, chunk_size, initial_states, state_dtype
):
    # The stock combined wrapper also forwards initial_states to its scan
    # even without seq_idx. Its scan kernel then expects non-null chunk tables.
    # Split at state passing so the scan receives only the prepared chunk states.
    decay, dt = _chunk_cumsum_fwd(
        dt,
        a,
        chunk_size,
        dt_bias=dt_bias,
        dt_softplus=True,
    )
    chunk_states = _chunk_state_fwd(b, x, dt, decay, states_in_fp32=True)
    starts, final = _state_passing_fwd(
        chunk_states.flatten(-2),
        decay,
        initial_states=initial_states.flatten(-2),
        chunk_size=chunk_size,
        out_dtype=state_dtype,
    )
    cb = _bmm_chunk_fwd(c, b, chunk_size, output_dtype=torch.float32)
    output = torch.empty_like(x)
    _chunk_scan_fwd(
        cb,
        x,
        dt,
        decay,
        c,
        starts.unflatten(-1, x.shape[-1:] + b.shape[-1:]),
        D=d,
        out=output,
    )
    return output, final.unflatten(-1, initial_states.shape[-2:])
