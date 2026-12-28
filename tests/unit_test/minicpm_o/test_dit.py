# SPDX-License-Identifier: Apache-2.0
"""Tests for MiniCPM-o DiT timestep embedding and variable-length execution."""

from __future__ import annotations

import copy
import gc
import math
import weakref
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.minicpm_o.components.token2wav import dit as dit_module
from sglang_omni.models.minicpm_o.components.token2wav.conformer_state import (
    AttentionState,
)
from sglang_omni.models.minicpm_o.components.token2wav.dit import (
    Attention,
    CausalConvBlock,
    ConvBlockState,
    DiT,
    TimestepEmbedder,
)
from tests.unit_test.fixtures.accelerator import require_cuda

TIMESTEP_MAX_PERIOD = 10000
TIMESTEP_SCALE = 1000
PACKED_MAX_RELATIVE_RMS_ERROR = 5e-2


def reference_timestep_embedding(
    timesteps: torch.Tensor, frequency_embedding_size: int
) -> torch.Tensor:
    half = frequency_embedding_size // 2
    frequencies = torch.exp(-math.log(TIMESTEP_MAX_PERIOD) * torch.arange(half) / half)
    angles = (timesteps * TIMESTEP_SCALE)[:, None] * frequencies.to(timesteps)[None]
    embedding = torch.cat([angles.cos(), angles.sin()], dim=-1)
    if frequency_embedding_size % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    else:
        pass
    return embedding


def relative_rms_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (
        ((actual - expected).square().mean() / expected.square().mean()).sqrt().item()
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("frequency_embedding_size", [255, 256])
def test_timestep_embedding_matches_reference(
    dtype: torch.dtype, frequency_embedding_size: int
) -> None:
    embedder = TimestepEmbedder(16, frequency_embedding_size).to(dtype).eval()
    timesteps = torch.linspace(0, 1, 11, dtype=dtype)
    expected = embedder.mlp(
        reference_timestep_embedding(timesteps, frequency_embedding_size)
    )
    torch.testing.assert_close(embedder(timesteps), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.bfloat16])
def test_timestep_embedding_autocast_keeps_fp32_frequencies(
    weight_dtype: torch.dtype,
) -> None:
    embedder = TimestepEmbedder(16).to(device="cuda", dtype=weight_dtype).eval()
    timesteps = torch.linspace(0, 1, 11, device="cuda", dtype=torch.float32)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=weight_dtype):
        expected = embedder.mlp(reference_timestep_embedding(timesteps, 256))
        torch.testing.assert_close(embedder(timesteps), expected, rtol=0, atol=0)


class RecordedFrequencies:
    """Delegate frequency conversions to the real tensor while recording weak references."""

    def __init__(self, frequencies: torch.Tensor) -> None:
        self.frequencies = frequencies
        self.conversions: list[
            tuple[torch.dtype, weakref.ReferenceType[torch.Tensor]]
        ] = []

    def to(self, target: torch.Tensor) -> torch.Tensor:
        converted = self.frequencies.to(target)
        self.conversions.append((target.dtype, weakref.ref(converted)))
        return converted


def test_timestep_embedding_frequency_cache_preserves_per_dtype_tensors() -> None:
    """Mixed-dtype calls keep each converted frequency tensor alive instead of overwriting one slot."""
    embedder = TimestepEmbedder(16).to(torch.bfloat16).eval()
    recorded = RecordedFrequencies(embedder.frequencies)
    embedder.frequencies = recorded
    timesteps_bf16 = torch.linspace(0, 1, 11, dtype=torch.bfloat16)
    timesteps_fp32 = torch.linspace(0, 1, 11, dtype=torch.float32)

    out_bf16 = embedder(timesteps_bf16)
    assert len(recorded.conversions) == 1
    bf16_dtype, bf16_ref = recorded.conversions[0]
    assert bf16_dtype == torch.bfloat16
    assert bf16_ref() is not None

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_fp32 = embedder(timesteps_fp32)
    gc.collect()

    assert bf16_ref() is not None
    torch.testing.assert_close(embedder(timesteps_bf16), out_bf16, rtol=0, atol=0)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(embedder(timesteps_fp32), out_fp32, rtol=0, atol=0)
    assert len(recorded.conversions) == 2


@pytest.mark.accelerator
def test_timestep_embedding_cuda_graph_survives_mixed_dtype_call() -> None:
    """A mixed-dtype call must not evict a frequency tensor captured inside a CUDA graph."""
    require_cuda()
    embedder = TimestepEmbedder(16).to(device="cuda", dtype=torch.float16).eval()
    eager_reference = copy.deepcopy(embedder)
    recorded = RecordedFrequencies(embedder.frequencies)
    embedder.frequencies = recorded
    static_t = torch.linspace(0, 1, 11, device="cuda", dtype=torch.float32)
    stream_t = static_t.to(torch.float16)
    capture_stream = torch.cuda.Stream()

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        expected_stream = eager_reference(stream_t).clone()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            expected = embedder(static_t).clone()
        capture_stream.synchronize()
        assert len(recorded.conversions) == 1
        fp32_dtype, fp32_ref = recorded.conversions[0]
        assert fp32_dtype == torch.float32
        assert fp32_ref() is not None

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            graph_out = embedder(static_t)
        capture_stream.synchronize()

        stream_out = embedder(stream_t).clone()
        gc.collect()
        assert fp32_ref() is not None
        assert len(recorded.conversions) == 2

        with torch.cuda.stream(capture_stream):
            graph.replay()
        capture_stream.synchronize()

    torch.testing.assert_close(graph_out, expected, rtol=0, atol=0)
    torch.testing.assert_close(stream_out, expected_stream, rtol=0, atol=0)


def test_packed_causal_conv_preserves_sequence_boundaries() -> None:
    torch.manual_seed(0)
    block = CausalConvBlock(4, 4).eval()
    causal_padding_frames = block.kernel_size - 1
    rows = [torch.randn(length, 4) for length in (3, 5, 2)]
    expected = torch.cat([block(row.unsqueeze(0))[0].squeeze(0) for row in rows])
    sequence_lengths = torch.tensor([len(row) for row in rows])
    frame_count = int(sequence_lengths.sum())
    sequence_ids = torch.repeat_interleave(torch.arange(len(rows)), sequence_lengths)
    real_frame_positions = (
        torch.arange(frame_count) + (sequence_ids + 1) * causal_padding_frames
    )
    real_frame_mask = torch.zeros(
        frame_count + len(rows) * causal_padding_frames, dtype=torch.bool
    )
    real_frame_mask[real_frame_positions] = True
    actual = block.forward_packed(
        torch.cat(rows), real_frame_positions, real_frame_mask
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("frame_count", [9, 16, 33])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_channels_last_causal_conv_matches_channel_first(
    frame_count: int, dtype: torch.dtype
) -> None:
    torch.manual_seed(0)
    channel_first = CausalConvBlock(64, 64).to("cuda", dtype).eval()
    channels_last = copy.deepcopy(channel_first)
    channels_last.use_channels_last()
    frames = torch.randn(frame_count, 64, device="cuda", dtype=dtype)
    causal_padding_frames = channel_first.kernel_size - 1
    real_frame_positions = (
        torch.arange(frame_count, device="cuda") + causal_padding_frames
    )
    real_frame_mask = torch.zeros(
        frame_count + causal_padding_frames, dtype=torch.bool, device="cuda"
    )
    real_frame_mask[real_frame_positions] = True
    with torch.inference_mode():
        torch.testing.assert_close(
            channels_last(frames.unsqueeze(0))[0],
            channel_first(frames.unsqueeze(0))[0],
        )
        torch.testing.assert_close(
            channels_last.forward_packed(frames, real_frame_positions, real_frame_mask),
            channel_first.forward_packed(frames, real_frame_positions, real_frame_mask),
        )
        # The streaming path carries a two-frame history between chunks.
        state_first, state_last = ConvBlockState(), ConvBlockState()
        for chunk in frames.unsqueeze(0).split(4, dim=1):
            expected, state_first = channel_first(chunk, state=state_first)
            actual, state_last = channels_last(chunk, state=state_last)
            torch.testing.assert_close(actual, expected)
        # The history also keeps the channel-first path's contiguous layout.
        torch.testing.assert_close(
            state_last.first.history, state_first.first.history, check_stride=True
        )
        torch.testing.assert_close(
            state_last.second.history, state_first.second.history, check_stride=True
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_dit_matches_padded_dit_on_valid_frames() -> None:
    torch.manual_seed(0)
    channels = 8
    lengths = [5, 9, 3]
    batch_size, padded_length = len(lengths), max(lengths)
    model = DiT(
        in_channels=4 * channels,
        out_channels=channels,
        depth=2,
        num_heads=2,
        head_dim=32,
        hidden_size=64,
    )
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    model = model.cuda().eval()
    frame_indices = torch.arange(padded_length).unsqueeze(0)
    mask = (frame_indices < torch.tensor(lengths).unsqueeze(1)).unsqueeze(1)
    mask = mask.float().cuda()
    noisy_mel, mu, cond = (
        torch.randn(batch_size, channels, padded_length, device="cuda")
        for _ in range(3)
    )
    speaker_embeddings = torch.randn(batch_size, channels, device="cuda")
    timesteps = torch.rand(batch_size, device="cuda")
    with torch.inference_mode():
        padded = model(noisy_mel, mask, mu, timesteps, speaker_embeddings, cond)
        model.enable_variable_length = True
        packed = model(noisy_mel, mask, mu, timesteps, speaker_embeddings, cond)
    for row, length in enumerate(lengths):
        error = relative_rms_error(
            packed[row, :, :length].float(), padded[row, :, :length]
        )
        assert error < PACKED_MAX_RELATIVE_RMS_ERROR, f"row {row}"


def test_variable_length_stays_padded_off_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    channels = 8
    lengths = [5, 9, 3]
    batch_size, padded_length = len(lengths), max(lengths)
    model = DiT(
        in_channels=4 * channels,
        out_channels=channels,
        depth=2,
        num_heads=2,
        head_dim=32,
        hidden_size=64,
    ).eval()
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    frame_indices = torch.arange(padded_length).unsqueeze(0)
    mask = (frame_indices < torch.tensor(lengths).unsqueeze(1)).unsqueeze(1).float()
    noisy_mel, mu, cond = (
        torch.randn(batch_size, channels, padded_length) for _ in range(3)
    )
    speaker_embeddings = torch.randn(batch_size, channels)
    timesteps = torch.rand(batch_size)

    def reject_packed_forward(
        hidden: torch.Tensor,
        conditioning: torch.Tensor,
        sequence_lengths: torch.Tensor,
    ) -> torch.Tensor:
        raise AssertionError(
            "packed attention is unavailable off CUDA, "
            f"hidden={tuple(hidden.shape)} conditioning={tuple(conditioning.shape)} "
            f"sequence_lengths={tuple(sequence_lengths.shape)}"
        )

    monkeypatch.setattr(model, "forward_packed", reject_packed_forward)
    model.enable_variable_length = True
    with torch.inference_mode():
        variable_length = model(
            noisy_mel, mask, mu, timesteps, speaker_embeddings, cond
        )
        model.enable_variable_length = False
        padded = model(noisy_mel, mask, mu, timesteps, speaker_embeddings, cond)
    torch.testing.assert_close(variable_length, padded)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_streaming_attention_keeps_its_key_value_history_in_the_flow_dtype(
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    attention = Attention(dim=64, num_heads=2, head_dim=32, qk_norm=True)
    attention = attention.to("cuda", dtype).eval()
    first_chunk, second_chunk = torch.randn(1, 6, 64, device="cuda", dtype=dtype).split(
        3, dim=1
    )

    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        _, state = attention(first_chunk, None, state=AttentionState())
        _, state = attention(second_chunk, None, state=state)

    assert state.history.dtype == dtype, "the streaming history keeps the flow dtype"
    assert state.history.shape[2] == 6, "the history holds both chunks"


@pytest.mark.parametrize("batch_rows", [1, 4])
@pytest.mark.parametrize("qkv_bias", [False, True])
def test_fused_streaming_qkv_preserves_attention_and_cache(
    batch_rows: int, qkv_bias: bool
) -> None:
    torch.manual_seed(0)
    separate = Attention(
        dim=64, num_heads=2, head_dim=32, qkv_bias=qkv_bias, qk_norm=True
    )
    separate.eval()
    fused = copy.deepcopy(separate)
    fused.enable_fused_qkv()
    fused.to_q.forward = Mock(wraps=fused.to_q.forward)
    assert fused.state_dict().keys() == separate.state_dict().keys()
    prompt = torch.randn(batch_rows, 7, 64)
    chunk = torch.randn(batch_rows, 5, 64)

    with torch.inference_mode():
        expected_prompt, separate_state = separate(prompt, None, state=AttentionState())
        actual_prompt, fused_state = fused(prompt, None, state=AttentionState())
        fused.to_q.forward.assert_not_called()
        torch.testing.assert_close(actual_prompt, expected_prompt)
        assert separate_state is not None and fused_state is not None
        assert separate_state.history is not None and fused_state.history is not None
        torch.testing.assert_close(fused_state.history, separate_state.history)

        separate_window = torch.cat(
            (
                separate_state.history.new_zeros(batch_rows, 2, 5, 64),
                separate_state.history,
            ),
            dim=2,
        )
        fused_window = separate_window.clone()
        mask = torch.ones(batch_rows, 5, 12, dtype=torch.bool)
        mask[0, :, -2:] = False
        expected, _ = separate(chunk, mask, window=separate_window)
        actual, _ = fused(chunk, mask, window=fused_window)
        fused.to_q.forward.assert_not_called()

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(fused_window, separate_window)


@pytest.mark.parametrize("qkv_bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fused_streaming_qkv_shares_storage_and_reload(
    qkv_bias: bool, dtype: torch.dtype
) -> None:
    attention = Attention(dim=64, num_heads=2, head_dim=32, qkv_bias=qkv_bias)
    attention = attention.to(dtype=dtype).eval()
    checkpoint_keys = attention.state_dict().keys()
    with torch.inference_mode():
        attention.enable_fused_qkv()
    packed_weight = attention.fused_qkv_weight
    packed_bias = attention.fused_qkv_bias
    assert packed_weight is not None
    projections = (attention.to_q, attention.to_k, attention.to_v)
    for index, projection in enumerate(projections):
        assert projection.weight.untyped_storage().data_ptr() == (
            packed_weight.untyped_storage().data_ptr()
        )
        assert projection.weight.storage_offset() == index * projection.weight.numel()
        if qkv_bias:
            assert packed_bias is not None and projection.bias is not None
            assert projection.bias.untyped_storage().data_ptr() == (
                packed_bias.untyped_storage().data_ptr()
            )
            assert projection.bias.storage_offset() == index * projection.bias.numel()
        else:
            assert packed_bias is None and projection.bias is None
    assert attention.state_dict().keys() == checkpoint_keys

    replacement = Attention(dim=64, num_heads=2, head_dim=32, qkv_bias=qkv_bias)
    replacement = replacement.to(dtype=dtype).eval()
    attention.load_state_dict(replacement.state_dict(), strict=True)
    expected_weight = torch.cat(
        [
            projection.weight
            for projection in (replacement.to_q, replacement.to_k, replacement.to_v)
        ]
    )
    torch.testing.assert_close(packed_weight, expected_weight, rtol=0, atol=0)
    if qkv_bias:
        expected_bias = torch.cat(
            [
                projection.bias
                for projection in (replacement.to_q, replacement.to_k, replacement.to_v)
            ]
        )
        torch.testing.assert_close(packed_bias, expected_bias, rtol=0, atol=0)
    else:
        pass

    attention.enable_fused_qkv()
    assert attention.fused_qkv_weight is packed_weight
    assert attention.fused_qkv_bias is packed_bias
    assert attention.state_dict().keys() == replacement.state_dict().keys()
    prompt = torch.randn(1, 5, 64, dtype=dtype)
    with torch.inference_mode():
        expected, expected_state = replacement(prompt, None, state=AttentionState())
        actual, actual_state = attention(prompt, None, state=AttentionState())
    assert actual_state is not None and expected_state is not None
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_state.history, expected_state.history)


KEY_PADDING_HEADS = 2
KEY_PADDING_HEAD_DIM = 16


def right_padding_mask(lengths: list[int], padded_length: int) -> torch.Tensor:
    return torch.arange(padded_length)[None, :] < torch.tensor(lengths)[:, None]


class RecordedSdpa:
    """Records whether each SDPA call carries a mask, then runs the real kernel."""

    def __init__(self) -> None:
        self.masked: list[bool] = []
        self.original = F.scaled_dot_product_attention

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
    ) -> torch.Tensor:
        self.masked.append(attn_mask is not None)
        return self.original(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p
        )


@pytest.mark.parametrize(
    ("lengths", "calls"), [([7, 7, 7], 1), ([7, 3, 5, 1], 4), ([2, 9], 2)]
)
def test_key_lengths_attention_matches_the_mask_on_every_row(
    monkeypatch: pytest.MonkeyPatch, lengths: list[int], calls: int
) -> None:
    torch.manual_seed(0)
    padded_length = max(lengths) + 2
    width = KEY_PADDING_HEADS * KEY_PADDING_HEAD_DIM
    attention = Attention(
        width, KEY_PADDING_HEADS, KEY_PADDING_HEAD_DIM, qkv_bias=True, qk_norm=True
    )
    attention = attention.double().eval()
    hidden = torch.randn(len(lengths), padded_length, width, dtype=torch.float64)
    mask = right_padding_mask(lengths, padded_length)[:, None, :]
    recorded = RecordedSdpa()
    monkeypatch.setattr(dit_module.F, "scaled_dot_product_attention", recorded)
    with torch.inference_mode():
        expected, _ = attention(hidden, mask)
        actual, _ = attention(hidden, mask, key_lengths=lengths)
    assert recorded.masked == [True] + [False] * calls
    # Padded query rows are compared too: they attend to the valid keys as with the mask.
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def small_padded_dit(channels: int) -> DiT:
    model = DiT(
        in_channels=4 * channels,
        out_channels=channels,
        depth=2,
        num_heads=KEY_PADDING_HEADS,
        head_dim=KEY_PADDING_HEAD_DIM,
        hidden_size=KEY_PADDING_HEADS * KEY_PADDING_HEAD_DIM,
    )
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    return model.double()


def padded_dit_inputs(lengths: list[int], channels: int) -> tuple[torch.Tensor, ...]:
    batch_size, padded_length = len(lengths), max(lengths)
    mask = right_padding_mask(lengths, padded_length).unsqueeze(1).double()
    noisy_mel, mu, conditioning = (
        torch.randn(batch_size, channels, padded_length, dtype=torch.float64)
        for _ in range(3)
    )
    speaker_embeddings = torch.randn(batch_size, channels, dtype=torch.float64)
    timesteps = torch.rand(batch_size, dtype=torch.float64)
    return noisy_mel, mask, mu, timesteps, speaker_embeddings, conditioning


@pytest.mark.parametrize("lengths", [[5, 9, 3, 5, 9, 3], [9, 9]])
def test_padded_dit_runs_key_lengths_unmasked_with_the_masked_result(
    monkeypatch: pytest.MonkeyPatch, lengths: list[int]
) -> None:
    torch.manual_seed(0)
    model = small_padded_dit(8).eval()
    inputs = padded_dit_inputs(lengths, 8)
    recorded = RecordedSdpa()
    monkeypatch.setattr(dit_module.F, "scaled_dot_product_attention", recorded)
    preference = {"unmasked": False}
    monkeypatch.setattr(
        dit_module.current_platform,
        "prefers_unmasked_attention",
        lambda: preference["unmasked"],
    )
    with torch.inference_mode():
        masked = model(*inputs)
        ignored = model(*inputs, key_lengths=lengths)
        assert all(recorded.masked)
        recorded.masked.clear()
        preference["unmasked"] = True
        unmasked = model(*inputs, key_lengths=lengths)
    assert recorded.masked and not any(recorded.masked)
    torch.testing.assert_close(ignored, masked, rtol=0, atol=0)
    # Every frame, padded ones included, matches the masked computation.
    torch.testing.assert_close(unmasked, masked, rtol=1e-10, atol=1e-10)
