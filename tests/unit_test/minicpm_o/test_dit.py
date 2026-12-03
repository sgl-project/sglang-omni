# SPDX-License-Identifier: Apache-2.0
"""Tests for MiniCPM-o DiT timestep embedding and variable-length execution."""

from __future__ import annotations

import copy
import math
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.minicpm_o.components.token2wav.conformer_state import (
    AttentionState,
)
from sglang_omni.models.minicpm_o.components.token2wav.dit import (
    Attention,
    CausalConvBlock,
    ConvBlockState,
    DiT,
    DiTState,
    TimestepEmbedder,
)
from sglang_omni.models.minicpm_o.components.token2wav.flow import CausalConditionalCFM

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


@pytest.mark.parametrize("batch_rows", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_precomputed_step_modulations_match_dynamic_euler_and_skip_adaln(
    batch_rows: int, dtype: torch.dtype
) -> None:
    torch.manual_seed(0)
    channels = 8
    steps = 5
    dit = DiT(
        in_channels=4 * channels,
        out_channels=channels,
        depth=2,
        num_heads=2,
        head_dim=16,
        hidden_size=32,
    )
    for parameter in dit.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    decoder = CausalConditionalCFM(dit).to(dtype=dtype).eval()
    mu = torch.randn(batch_rows, channels, 6, dtype=dtype)
    mask = torch.ones(batch_rows, 1, 6, dtype=dtype)
    speakers = torch.randn(batch_rows, channels, dtype=dtype)
    conditioning = torch.randn_like(mu)
    atol = 1e-5 if dtype == torch.float32 else 1e-2
    rtol = 1e-5 if dtype == torch.float32 else 1e-2

    with torch.inference_mode():
        dynamic_decoder = copy.deepcopy(decoder)
        noise = decoder.draw_noise([0] * batch_rows, 6, 1.0)
        t_span = decoder.time_span(steps, mu.device, mu.dtype)
        expected_dense, _ = decoder.solve_euler(
            noise.clone(),
            t_span,
            mu,
            mask,
            speakers,
            conditioning,
            step_modulations=None,
        )
        actual_dense, _ = decoder(
            mu, mask, speakers, conditioning, n_timesteps=steps
        )
        torch.testing.assert_close(actual_dense, expected_dense, rtol=rtol, atol=atol)

        expected_chunk, expected_conv, expected_attn = decoder.forward_chunk(
            mu, speakers, conditioning, n_timesteps=steps
        )
        # Warm cache already populated; subsequent chunk solves must not invoke t_embedder or adaLN_modulation.
        dit.t_embedder.forward = Mock(wraps=dit.t_embedder.forward)
        for block in dit.blocks:
            block.adaLN_modulation.forward = Mock(
                wraps=block.adaLN_modulation.forward
            )
        dit.final_layer.adaLN_modulation.forward = Mock(
            wraps=dit.final_layer.adaLN_modulation.forward
        )
        actual_chunk, actual_conv, actual_attn = decoder.forward_chunk(
            mu, speakers, conditioning, n_timesteps=steps
        )
        dit.t_embedder.forward.assert_not_called()
        for block in dit.blocks:
            block.adaLN_modulation.forward.assert_not_called()
        dit.final_layer.adaLN_modulation.forward.assert_not_called()
        cached_entries = next(iter(dit.step_modulation_cache.values()))
        for entry in cached_entries:
            assert type(entry.final) is torch.Tensor and entry.final.is_contiguous()
            for block_mod in entry.blocks:
                assert type(block_mod) is torch.Tensor and block_mod.is_contiguous()

        # Verify dynamic reference equivalence on streaming chunk.
        dynamic_noise = dynamic_decoder.draw_noise([0] * batch_rows, 6, 1.0)
        ref_mel, ref_states = dynamic_decoder.solve_euler(
            dynamic_noise,
            t_span,
            mu,
            torch.ones_like(mu[:, :1]),
            speakers,
            conditioning,
            [DiTState() for _ in range(steps)],
            step_modulations=None,
        )
        assert ref_states is not None
        torch.testing.assert_close(actual_chunk, ref_mel, rtol=rtol, atol=atol)
        torch.testing.assert_close(
            actual_conv,
            torch.stack([state.convolution for state in ref_states]),
            rtol=rtol,
            atol=atol,
        )
        torch.testing.assert_close(
            actual_attn,
            torch.stack([state.attention for state in ref_states]),
            rtol=rtol,
            atol=atol,
        )

    # Verify load_state_dict invalidates cached modulations.
    reloaded = DiT(
        in_channels=4 * channels,
        out_channels=channels,
        depth=2,
        num_heads=2,
        head_dim=16,
        hidden_size=32,
    )
    for parameter in reloaded.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    reloaded = reloaded.to(dtype=dtype).eval()
    fresh_decoder = CausalConditionalCFM(copy.deepcopy(reloaded)).to(dtype=dtype).eval()
    fresh_decoder.rand_noise.copy_(decoder.rand_noise)
    decoder.estimator.load_state_dict(reloaded.state_dict(), strict=True)
    with torch.inference_mode():
        reloaded_actual, _ = decoder(
            mu, mask, speakers, conditioning, n_timesteps=steps
        )
        reloaded_expected, _ = fresh_decoder.solve_euler(
            fresh_decoder.draw_noise([0] * batch_rows, 6, 1.0),
            fresh_decoder.time_span(steps, mu.device, mu.dtype),
            mu,
            mask,
            speakers,
            conditioning,
            step_modulations=None,
        )
    torch.testing.assert_close(
        reloaded_actual, reloaded_expected, rtol=rtol, atol=atol
    )
