# SPDX-License-Identifier: Apache-2.0
"""The fused Irodori-TTS kernels match the PyTorch expressions they replace."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.irodori_tts import kernels
from sglang_omni.models.irodori_tts.attention import (
    FlashKernels,
    PagedContext,
    flash_kernels,
    varlen_attention_reference,
    varlen_layout,
)
from sglang_omni.models.irodori_tts.checkpoint import parse_config
from sglang_omni.models.irodori_tts.layers import rotary_tables
from sglang_omni.models.irodori_tts.model import JointAttention
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.irodori_tts.tiny import tiny_config_fields

pytestmark = pytest.mark.accelerator
EPS = 1e-6


@pytest.fixture(scope="module", autouse=True)
def require_cuda_for_kernel_tests() -> None:
    require_cuda()


def test_modulated_rms_norm() -> None:
    token_rows = torch.tensor(
        [0] * 11 + [1] * 29 + [2] * 7, device="cuda", dtype=torch.int32
    )
    hidden = torch.randn(token_rows.numel(), 1280, device="cuda", dtype=torch.bfloat16)
    modulation = torch.randn(3, 6, 1280, device="cuda", dtype=torch.bfloat16)
    expected = torch.addcmul(
        modulation[token_rows.long(), 3],
        F.rms_norm(hidden, (1280,), None, EPS),
        modulation[token_rows.long(), 4],
    )
    actual = kernels.modulated_rms_norm(hidden, modulation, 3, 4, EPS, token_rows)
    torch.testing.assert_close(actual, expected, atol=0.07, rtol=0.02)


def test_modulated_rms_norm_adds_a_pending_residual_first() -> None:
    token_rows = torch.tensor(
        [0] * 13 + [1] * 5 + [2] * 19, device="cuda", dtype=torch.int32
    )
    hidden = torch.randn(token_rows.numel(), 1280, device="cuda", dtype=torch.bfloat16)
    update = torch.randn_like(hidden)
    gates = torch.randn(3, 6, 1280, device="cuda", dtype=torch.bfloat16)
    modulation = torch.randn(3, 6, 1280, device="cuda", dtype=torch.bfloat16)
    expected_hidden = torch.addcmul(hidden, gates[token_rows.long(), 5], update)
    expected = kernels.modulated_rms_norm(
        expected_hidden, modulation, 0, 1, EPS, token_rows
    )
    actual = kernels.modulated_rms_norm(
        hidden,
        modulation,
        0,
        1,
        EPS,
        token_rows,
        kernels.GatedResidual(update, gates, 5),
    )
    torch.testing.assert_close(hidden, expected_hidden, atol=0.07, rtol=0.02)
    torch.testing.assert_close(actual, expected, atol=0.07, rtol=0.02)


def test_sigmoid_gate() -> None:
    states = torch.randn(2, 29, 1280, device="cuda", dtype=torch.bfloat16)
    projection = torch.randn(2, 29, 4 * 1280, device="cuda", dtype=torch.bfloat16)
    expected = states * torch.sigmoid(projection[..., 3 * 1280 :])
    kernels.sigmoid_gate_(states, projection, 3 * 1280)
    torch.testing.assert_close(states, expected, atol=0.07, rtol=0.02)


def test_channels_last_snakes_with_bias_and_residual() -> None:
    update = torch.randn(2, 5000, 96, device="cuda")
    residual = torch.randn_like(update)
    bias = torch.randn(96, device="cuda")
    alpha = torch.rand(96, device="cuda") + 0.5
    total = residual + update + bias
    expected = kernels.snake_expression(total, alpha)
    kept, snaked = kernels.channels_last_sum_snake_(
        update.clone(), bias, alpha, residual
    )
    torch.testing.assert_close(kept, total, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(snaked, expected, atol=1e-5, rtol=1e-5)
    written = update.clone()
    snaked = kernels.channels_last_snake_(written, bias, alpha, residual)
    assert snaked is written
    torch.testing.assert_close(snaked, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        kernels.channels_last_snake_(update.clone(), bias, alpha),
        kernels.snake_expression(update + bias, alpha),
        atol=1e-5,
        rtol=1e-5,
    )


def test_query_key_norm_rotary() -> None:
    heads, head_dim = 20, 64
    token_frames = torch.tensor(
        list(range(17)) + list(range(29)), device="cuda", dtype=torch.int32
    )
    projection = torch.randn(
        token_frames.numel(), 4 * heads * head_dim, device="cuda", dtype=torch.bfloat16
    )
    query_weight = (
        torch.rand(heads, head_dim, device="cuda", dtype=torch.bfloat16) + 0.5
    )
    key_weight = torch.rand(heads, head_dim, device="cuda", dtype=torch.bfloat16) + 0.5
    cos, sin = rotary_tables(29, heads, head_dim, torch.bfloat16, torch.device("cuda"))
    values = projection.new_empty(token_frames.numel(), heads, head_dim)
    fused = kernels.query_key_norm_rotary(
        projection,
        query_weight,
        key_weight,
        cos,
        sin,
        EPS,
        token_frames,
        value_out=values,
    )
    eager = kernels.query_key_norm_rotary(
        projection.transpose(0, 1).contiguous().transpose(0, 1),
        query_weight,
        key_weight,
        cos,
        sin,
        EPS,
        token_frames,
    )
    for actual, expected in zip(fused, eager, strict=True):
        torch.testing.assert_close(actual, expected, atol=0.07, rtol=0.02)
    torch.testing.assert_close(
        values,
        projection[:, 2 * heads * head_dim : 3 * heads * head_dim].view_as(values),
    )


def test_silu_and_mul_at_aligned_and_unaligned_widths() -> None:
    for width in (3680, 1996):
        gate_and_up = torch.randn(2, 11, 2 * width, device="cuda", dtype=torch.bfloat16)
        expected = F.silu(gate_and_up[..., :width]) * gate_and_up[..., width:]
        torch.testing.assert_close(
            kernels.silu_and_mul(gate_and_up), expected, atol=0.07, rtol=0.02
        )


def test_gelu_and_mul() -> None:
    input_and_gate = torch.randn(37, 2 * 3072, device="cuda", dtype=torch.bfloat16)
    expected = F.gelu(input_and_gate[:, :3072]) * input_and_gate[:, 3072:]
    torch.testing.assert_close(
        kernels.gelu_and_mul(input_and_gate), expected, atol=0.07, rtol=0.02
    )


def test_half_rotary_matches_its_fallback_on_a_projection_view() -> None:
    heads, head_dim = 12, 64
    dim = heads * head_dim
    # note (XXXXRT666): the positions reach past 128, where the angles wrap many turns
    positions = torch.cat((torch.arange(300), torch.arange(57))).cuda()
    for theta in (10000.0, 160000.0):
        projection = torch.randn(
            positions.shape[0], 3 * dim, device="cuda", dtype=torch.bfloat16
        )
        expected = projection.clone().cpu().float()
        kernels.half_rotary_(expected, positions.cpu(), heads, head_dim, theta)
        kernels.half_rotary_(projection, positions, heads, head_dim, theta)
        torch.testing.assert_close(
            projection.float().cpu(), expected, atol=0.02, rtol=0.01
        )


def test_fp8_rows_from_the_fused_kernels() -> None:
    if not kernels.fp8_supported(torch.device("cuda")):
        pytest.skip("needs FP8 tensor cores and sgl_kernel")
    torch.manual_seed(0)
    tokens, dim, hidden = 1024, 1280, 3680

    def assert_rows(rows: kernels.Fp8Rows, expected: torch.Tensor) -> None:
        assert rows.values.dtype == kernels.FP8_DTYPE
        restored = rows.values.float() * rows.scales
        error = (restored - expected.float()).norm() / expected.float().norm()
        assert error < 0.05

    states = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16)
    projection = torch.randn(tokens, 4 * dim, device="cuda", dtype=torch.bfloat16)
    gated = states * torch.sigmoid(projection[:, 3 * dim :])
    assert_rows(kernels.sigmoid_gate_fp8(states, projection, 3 * dim), gated)
    gate_and_up = torch.randn(tokens, 2 * hidden, device="cuda", dtype=torch.bfloat16)
    assert_rows(
        kernels.silu_and_mul_fp8(gate_and_up),
        F.silu(gate_and_up[:, :hidden]) * gate_and_up[:, hidden:],
    )
    modulation = torch.randn(3, 6, dim, device="cuda", dtype=torch.bfloat16)
    token_rows = torch.randint(0, 3, (tokens,), device="cuda", dtype=torch.int32)
    hidden_states = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16)
    expected = kernels.modulated_rms_norm(
        hidden_states.clone(), modulation, 0, 1, 1e-6, token_rows
    )
    assert_rows(
        kernels.modulated_rms_norm(
            hidden_states, modulation, 0, 1, 1e-6, token_rows, quantize=True
        ),
        expected,
    )
    weight = torch.randn(1280, dim, device="cuda", dtype=torch.bfloat16) * 0.02
    reference = F.linear(gated, weight).float()
    projected = kernels.project(
        kernels.Fp8Rows.quantize(gated), weight, kernels.Fp8Weight.quantize(weight)
    )
    assert projected.dtype == torch.bfloat16
    assert (projected.float() - reference).norm() / reference.norm() < 0.06


def test_snake() -> None:
    hidden = torch.randn(2, 96, 5000, device="cuda")
    alpha = torch.rand(1, 96, 1, device="cuda") + 0.5
    expected = (
        hidden
        + (alpha + kernels.SNAKE_EPSILON).reciprocal()
        * torch.sin(alpha * hidden).square()
    )
    torch.testing.assert_close(
        kernels.snake(hidden, alpha), expected, atol=1e-5, rtol=1e-5
    )


@pytest.fixture
def cuda_flash_kernels() -> FlashKernels:
    selected = flash_kernels(torch.device("cuda"), torch.bfloat16)
    if selected is None:
        pytest.skip("needs FlashAttention on this GPU")
    else:
        return selected


def test_paged_flash_attention_matches_the_gathered_reference(
    cuda_flash_kernels: FlashKernels,
) -> None:
    torch.manual_seed(0)
    config = parse_config({**tiny_config_fields(), "model_dim": 128, "num_heads": 2})
    attention = JointAttention(config).to("cuda", torch.bfloat16)
    attention.fuse()
    row_specs = [(9, list(range(1, 8))), (5, [1, 3, 5]), (7, []), (0, [])]
    rows, heads, head_dim, layers, bank = len(row_specs), 2, 64, 2, 8
    total_tokens = sum(valid for valid, _ in row_specs)
    max_frames = max(valid for valid, _ in row_specs)
    frames_start = layers * bank
    pool = torch.randn(
        frames_start + total_tokens,
        1,
        heads,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    pool[0].zero_()
    # note (XXXXRT666): packed rows of 9, 5, 7 and 0 frames keep all, some and none of the layer-1 condition tokens
    tables = torch.zeros(layers, rows, max_frames + bank, dtype=torch.int32)
    counts = []
    starts = [0]
    token_rows = []
    token_frames = []
    for row, (valid, tokens) in enumerate(row_specs):
        start = starts[-1]
        entries = [frames_start + start + frame for frame in range(valid)]
        entries += [bank + token for token in tokens]
        tables[1, row, : len(entries)] = torch.tensor(entries, dtype=torch.int32)
        counts.append(len(entries))
        starts.append(start + valid)
        token_rows.extend([row] * valid)
        token_frames.extend(range(valid))
    hidden = torch.randn(total_tokens, 128, device="cuda", dtype=torch.bfloat16)
    rotary = rotary_tables(
        max_frames, heads, head_dim, torch.bfloat16, torch.device("cuda")
    )
    outputs = []
    for paged_kernels in (cuda_flash_kernels, None):
        context = PagedContext(
            key_pool=pool.clone(),
            value_pool=pool.flip(0).contiguous(),
            page_tables=tables.cuda(),
            page_counts=torch.tensor(counts, dtype=torch.int32, device="cuda"),
            query_starts=torch.tensor(starts, dtype=torch.int32, device="cuda"),
            token_rows=torch.tensor(token_rows, dtype=torch.int32, device="cuda"),
            token_frames=torch.tensor(token_frames, dtype=torch.int32, device="cuda"),
            token_positions=torch.tensor(
                token_frames, dtype=torch.int32, device="cuda"
            ),
            max_query_length=max_frames,
            frames_start=frames_start,
            kernels=paged_kernels,
        )
        outputs.append(attention(hidden, rotary, context, 1))
    torch.testing.assert_close(outputs[0], outputs[1], atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("window", [None, 3])
def test_varlen_flash_attention_matches_the_masked_reference(
    window: int | None,
    cuda_flash_kernels: FlashKernels,
) -> None:
    torch.manual_seed(0)
    lengths = [5, 0, 12, 1]
    layout = varlen_layout(lengths, 12, torch.device("cuda"))
    queries, keys, values = torch.randn(
        3, sum(lengths), 2, 64, device="cuda", dtype=torch.bfloat16
    ).unbind(0)
    assert cuda_flash_kernels is not None
    actual = cuda_flash_kernels.varlen(
        q=queries,
        k=keys,
        v=values,
        cu_seqlens_q=layout.cu_seqlens,
        cu_seqlens_k=layout.cu_seqlens,
        max_seqlen_q=layout.max_length,
        max_seqlen_k=layout.max_length,
        causal=False,
        window_size=(-1, -1) if window is None else (window, window),
        num_splits=cuda_flash_kernels.num_splits,
    )
    expected = varlen_attention_reference(queries, keys, values, layout, window, None)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
