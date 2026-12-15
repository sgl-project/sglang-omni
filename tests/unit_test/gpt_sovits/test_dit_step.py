# SPDX-License-Identifier: Apache-2.0
"""The V5 DiT step with precomputed modulations, fused projections and a shared guidance input matches the per-step math it replaces."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.gpt_sovits.sovits.config import SoVITSVersion
from sglang_omni.models.gpt_sovits.sovits.synthesizer import VoiceReference
from sglang_omni.models.gpt_sovits.sovits_v5 import chunking, dit, synthesizer
from sglang_omni.models.gpt_sovits.sovits_v5.block_cache import (
    BlockCache,
    BlockCacheConfig,
    BlockCacheMode,
)
from sglang_omni.models.gpt_sovits.sovits_v5.vocoder import VocoderConfig

HIDDEN_CHANNELS = 64
BLOCK_COUNT = 3
FRAMES = 20
SEED = 11
NVIDIA_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="NVIDIA CUDA required",
)


def rotate(projected: torch.Tensor, rotary_phases: torch.Tensor) -> torch.Tensor:
    rotary_channels = 2 * rotary_phases.shape[-1]
    pairs = torch.view_as_complex(
        projected[..., :rotary_channels].float().unflatten(-1, (-1, 2))
    )
    projected = projected.clone()
    projected[..., :rotary_channels] = torch.view_as_real(
        pairs * rotary_phases
    ).flatten(-2)
    return projected


def reference_velocity(
    model: dit.DiffusionTransformer,
    noisy_mel: torch.Tensor,
    flow_time: float,
    projected_condition: torch.Tensor,
    rotary_phases: torch.Tensor,
) -> torch.Tensor:
    """One unguided-then-guided step as the timestep embedding, AdaLN and attention were computed per step before."""
    rows = projected_condition.shape[0]
    noisy_mel = noisy_mel.repeat(rows // noisy_mel.shape[0], 1, 1)
    timestep_embedding = model.time_embed(torch.full((rows,), flow_time))
    embedding = model.input_embed
    hidden_states = (
        F.linear(noisy_mel, embedding.proj.weight[:, : embedding.mel_channels])
        + projected_condition
    )
    hidden_states = (
        embedding.conv_pos_embed.conv1d(hidden_states.transpose(1, 2)).transpose(1, 2)
        + hidden_states
    )
    for block in model.transformer_blocks:
        shift, scale, gate, ff_shift, ff_scale, ff_gate = block.attn_norm(
            timestep_embedding
        ).chunk(6, dim=1)
        normalized = F.layer_norm(hidden_states, (HIDDEN_CHANNELS,), eps=1e-6)
        normalized = normalized * (1 + scale[:, None]) + shift[:, None]
        attention = block.attn
        query = rotate(attention.to_q(normalized), rotary_phases)
        key = rotate(attention.to_k(normalized), rotary_phases)
        value = attention.to_v(normalized)
        query, key, value = (
            projected.unflatten(-1, (dit.HEAD_COUNT, dit.HEAD_CHANNELS)).transpose(1, 2)
            for projected in (query, key, value)
        )
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = attention.to_out[0](attended.transpose(1, 2).flatten(-2))
        hidden_states = hidden_states + gate[:, None] * attended
        normalized = F.layer_norm(hidden_states, (HIDDEN_CHANNELS,), eps=1e-6)
        normalized = normalized * (1 + ff_scale[:, None]) + ff_shift[:, None]
        hidden_states = hidden_states + ff_gate[:, None] * block.ff(normalized)
    scale, shift = model.norm_out(timestep_embedding).chunk(2, dim=1)
    normalized = F.layer_norm(hidden_states, (HIDDEN_CHANNELS,), eps=1e-6)
    return model.proj_out(normalized * (1 + scale[:, None]) + shift[:, None])


@pytest.mark.parametrize("rows", [1, 2])
@torch.no_grad()
def test_a_step_matches_the_per_step_reference(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    monkeypatch.setattr(dit, "HIDDEN_CHANNELS", HIDDEN_CHANNELS)
    monkeypatch.setattr(dit, "BLOCK_COUNT", BLOCK_COUNT)
    torch.manual_seed(SEED)
    model = dit.DiffusionTransformer().eval()
    for parameter in model.parameters():
        parameter.normal_(std=0.05)
    model.fuse_projections()
    noisy_mel = torch.randn(1, FRAMES, dit.MEL_CHANNELS)
    projected_condition = torch.randn(rows, FRAMES, HIDDEN_CHANNELS)
    rotary_phases = dit.compute_rotary_phases(FRAMES, torch.device("cpu"))
    flow_steps = 4
    modulations = model.step_modulations(flow_steps, torch.device("cpu"))

    for step in range(flow_steps):
        velocity = model(
            noisy_mel,
            modulations.blocks[step],
            modulations.final[step],
            projected_condition,
            rotary_phases,
        )

        expected = reference_velocity(
            model, noisy_mel, step / flow_steps, projected_condition, rotary_phases
        )
        torch.testing.assert_close(velocity, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.accelerator
@NVIDIA_ONLY
@torch.inference_mode()
@pytest.mark.parametrize("frames", [1, 17, 896, 1000])
def test_rotary_kernel_changes_only_the_leading_query_and_key(frames: int) -> None:
    torch.manual_seed(SEED)
    phases = dit.compute_rotary_phases(frames, torch.device("cuda"))
    actual = torch.randn(
        2, frames, 3 * dit.HIDDEN_CHANNELS, device="cuda", dtype=torch.float16
    )
    expected = actual.clone()
    dit.apply_rotary(expected, phases)
    tile = dit.ROTARY_TILE_FRAMES
    dit.rotary_kernel[((frames + tile - 1) // tile, 2)](
        actual,
        torch.view_as_real(phases),
        frames,
        dit.HIDDEN_CHANNELS,
        dit.HEAD_CHANNELS,
        tile,
    )
    torch.testing.assert_close(actual, expected, rtol=0.001, atol=0.00001)
    assert torch.equal(
        actual.unflatten(-1, (3, -1))[..., dit.HEAD_CHANNELS :],
        expected.unflatten(-1, (3, -1))[..., dit.HEAD_CHANNELS :],
    )
    assert torch.equal(
        actual[..., 2 * dit.HIDDEN_CHANNELS :], expected[..., 2 * dit.HIDDEN_CHANNELS :]
    )


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or (
        torch.cuda.get_device_capability() != (8, 9)
        and torch.cuda.get_device_capability()[0] != 9
    ),
    reason="Ada or Hopper FP8 projections required",
)
@torch.inference_mode()
def test_fp8_projection_is_limited_to_the_middle_graph_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dit, "BLOCK_COUNT", 5)
    torch.manual_seed(SEED)
    model = dit.DiffusionTransformer().cuda().half().eval()
    model.fuse_projections()
    width = dit.HIDDEN_CHANNELS
    hidden = torch.randn(2, 64, width, device="cuda", dtype=torch.float16)
    phases = dit.compute_rotary_phases(64, hidden.device)
    block = model.transformer_blocks[2]
    expected = block.attn(hidden, phases)
    model.fuse_projections(fp8=True)
    assert [
        i
        for i, layer in enumerate(model.transformer_blocks)
        if layer.attn.fp8_projection is not None
    ] == [2]
    assert torch.equal(block.attn(hidden, phases), expected)
    gate = hidden.new_ones(width)
    skip, normalized = dit.gated_layer_norm(
        hidden, torch.zeros_like(hidden), gate, gate, torch.zeros_like(gate), fp8=True
    )
    assert torch.equal(skip, hidden)
    assert normalized.dtype == dit.FP8_DTYPE
    layout = (
        torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32),
        torch.tensor([64, 64], device="cuda", dtype=torch.int32),
    )
    actual = block.attn(normalized, phases, layout)
    reference = block.attn(normalized.half(), phases, layout)
    assert actual.dtype == torch.float16 and actual.isfinite().all()
    assert (
        F.cosine_similarity(
            reference.float().flatten(), actual.float().flatten(), dim=0
        )
        > 0.995
    )


@pytest.mark.accelerator
@NVIDIA_ONLY
@torch.inference_mode()
def test_gated_layer_norm_preserves_the_rounded_residual() -> None:
    torch.manual_seed(SEED)
    residual = torch.randn(
        2, 33, dit.HIDDEN_CHANNELS, device="cuda", dtype=torch.float16
    )
    update = torch.randn_like(residual)
    gate, scale, shift = torch.randn(
        3, dit.HIDDEN_CHANNELS, device="cuda", dtype=torch.float16
    ).unbind()
    expected = torch.addcmul(residual, gate, update)
    actual, normalized = dit.gated_layer_norm(residual, update, gate, scale, shift)
    assert torch.equal(actual, expected)
    torch.testing.assert_close(
        normalized,
        dit.modulated_layer_norm(expected, scale, shift),
        atol=0.002,
        rtol=0.002,
    )


@pytest.mark.accelerator
@NVIDIA_ONLY
@torch.inference_mode()
def test_graph_replay_tracks_frame_count_guidance_and_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dit, "HIDDEN_CHANNELS", HIDDEN_CHANNELS)
    monkeypatch.setattr(dit, "HEAD_COUNT", 1)
    monkeypatch.setattr(dit, "BLOCK_COUNT", BLOCK_COUNT)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    model = dit.DiffusionTransformer().to(device, torch.float16).eval()
    model.fuse_projections()
    capacity = 64
    phases = dit.compute_rotary_phases(capacity, device)
    modulations = model.step_modulations(4, device)
    stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()
    workspace = model.proj_out.weight.new_zeros(6, capacity, HIDDEN_CHANNELS)
    graphs = {
        rows: dit.DiTBlockGraph(model, workspace[:rows], stream=stream, pool=pool)
        for rows in (1, 2, 6)
    }
    for step, frames in enumerate((capacity, 17, capacity - 1, 32)):
        for rows in (6, 1, 2):
            inputs = (
                torch.randn(
                    max(1, rows // 2),
                    frames,
                    dit.MEL_CHANNELS,
                    device=device,
                    dtype=torch.float16,
                ),
                modulations.blocks[step],
                modulations.final[step],
                torch.randn(
                    rows, frames, HIDDEN_CHANNELS, device=device, dtype=torch.float16
                ),
                phases[:frames],
            )
            expected = model(*inputs)
            with monkeypatch.context() as check:
                check.setattr(
                    model,
                    "run_blocks",
                    lambda *args: pytest.fail("unexpected eager execution"),
                )
                actual = model(*inputs, block_graph=graphs[rows])
            torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.002)


@pytest.mark.parametrize(
    "device_type,version,speed,guidance_rate,expected_graph_rows",
    [
        ("cpu", "v5turbo", 1.0, 0.0, []),
        ("cpu", "v5dev", 1.2, 1.3, []),
        pytest.param(
            "cuda",
            "v5dev",
            1.2,
            1.3,
            [6, 4, 2],
            marks=[pytest.mark.accelerator, NVIDIA_ONLY],
        ),
        pytest.param(
            "cuda",
            "v5dev",
            1.0,
            0.0,
            [4, 2, 1],
            marks=[pytest.mark.accelerator, NVIDIA_ONLY],
        ),
        pytest.param(
            "cuda",
            "v5turbo",
            1.2,
            1.3,
            [6, 4, 2],
            marks=[pytest.mark.accelerator, NVIDIA_ONLY],
        ),
        pytest.param(
            "cuda",
            "v5turbo",
            1.0,
            0.0,
            [3, 2, 1],
            marks=[pytest.mark.accelerator, NVIDIA_ONLY],
        ),
    ],
)
@torch.inference_mode()
def test_batched_waveforms_match_independent_sentences_across_chunks(
    monkeypatch: pytest.MonkeyPatch,
    device_type: str,
    version: SoVITSVersion,
    speed: float,
    guidance_rate: float,
    expected_graph_rows: list[int],
) -> None:
    """One, three and two chunks, with a shared reference and independent noise and rolling tails."""
    monkeypatch.setattr(dit, "HIDDEN_CHANNELS", HIDDEN_CHANNELS)
    monkeypatch.setattr(dit, "HEAD_COUNT", 1)
    monkeypatch.setattr(dit, "BLOCK_COUNT", BLOCK_COUNT)
    monkeypatch.setattr(dit, "TEXT_CHANNELS", HIDDEN_CHANNELS)
    monkeypatch.setattr(synthesizer, "TEXT_CHANNELS", HIDDEN_CHANNELS)
    monkeypatch.setattr(synthesizer, "GRAPH_FRAME_CAPACITIES", (18, 22, 64))
    monkeypatch.setattr(chunking, "MAX_TARGET_CHUNK_FRAMES", 16)
    torch.manual_seed(SEED)
    device = torch.device(device_type)
    config = synthesizer.SoVITSV5Config(
        version=version,
        sampling_rate=32000,
        filter_length=2048,
        hop_length=640,
        win_length=2048,
        inter_channels=16,
        hidden_channels=16,
        filter_channels=32,
        n_heads=2,
        n_layers=2,
        kernel_size=3,
        gin_channels=512,
    )
    vocoder = VocoderConfig(
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1, 3, 5]],
        upsample_rates=[2],
        upsample_initial_channel=16,
        upsample_kernel_sizes=[4],
    )
    model = synthesizer.SoVITSV5Synthesizer(config, vocoder).to(device).eval()
    model.quantizer.codebook.normal_()
    estimator = model.cfm.estimator
    for block in estimator.text_embed.text_blocks:
        block.grn.gamma.normal_()
    if device.type == "cuda":
        model.cfm.half()
    else:
        pass
    estimator.fuse_projections()
    semantics = [torch.randint(1024, (length,), device=device) for length in (4, 11, 7)]
    phones = [torch.randint(20, (length,), device=device) for length in (9, 4, 5)]
    prompt = torch.randint(1024, (1, 1, 2), device=device)
    transcript = torch.randint(20, (1, 3), device=device)
    reference = torch.randn(1, 1025, 12, device=device)
    reference_mel = torch.randn(1, dit.MEL_CHANNELS, 10, device=device)

    def decode(
        rows: list[int], reference_key: str | None, *, mixed: bool = False
    ) -> list[torch.Tensor]:
        voice = VoiceReference(
            key=reference_key,
            spectrogram=reference,
            prompt_semantic_ids=prompt.view(-1),
            prompt_phone_ids=transcript.view(-1),
            mel=reference_mel,
        )
        other = VoiceReference(
            key="other",
            spectrogram=-reference,
            prompt_semantic_ids=prompt.view(-1).flip(0),
            prompt_phone_ids=transcript.view(-1),
            mel=-reference_mel,
        )
        return model.decode(
            [semantics[row] for row in rows],
            [phones[row] for row in rows],
            [other if mixed and row == 1 else voice for row in rows],
            speed=speed,
            flow_steps=2,
            guidance_rate=guidance_rate,
            generators=[
                torch.Generator(device).manual_seed(SEED + row) for row in rows
            ],
            block_cache_config=BlockCacheConfig(
                mode="off", threshold=0.0, warmup_steps=0, downsample=1
            ),
        )

    expected = [decode([row], None)[0] for row in range(2)]
    assert len(model.reference_cache) == 0
    expected.append(decode([2], "voice")[0])
    assert len(model.reference_cache) == 1
    other_waveform = decode([1], "voice", mixed=True)[0]
    model.ref_enc.register_forward_pre_hook(
        lambda module, inputs: pytest.fail("a repeated reference was re-encoded")
    )
    graph_shapes: list[tuple[int, int]] = []
    if device.type == "cuda":
        model.capture_block_graphs(max_batch_size=8)
        if version == "v5dev":
            assert set(model.cfm.block_graphs) == {1, 2, 4, 6, 8, 10, 12, 16}
        else:
            assert set(model.cfm.block_graphs) == {*range(1, 9), 16}
        estimator.register_forward_pre_hook(
            lambda module, inputs: graph_shapes.append(
                inputs[6].hidden_states.shape[:2]
            )
        )
        monkeypatch.setattr(
            estimator,
            "run_blocks",
            lambda *args: pytest.fail("unexpected eager execution"),
        )
    else:
        pass
    flow_rows: list[int] = []
    vocoder_rows: list[int] = []
    estimator.register_forward_pre_hook(
        lambda module, inputs: flow_rows.append(inputs[3].shape[0])
    )
    model.vocoder.register_forward_pre_hook(
        lambda module, inputs: vocoder_rows.append(inputs[0].shape[0])
    )
    actual = decode([0, 1, 2], "voice")
    assert flow_rows == ([6, 6, 4, 4, 2, 2] if guidance_rate else [3, 3, 2, 2, 1, 1])
    last_capacity = 18 if speed == 1.2 else 22
    assert graph_shapes == [
        (rows, frames)
        for rows, frames in zip(expected_graph_rows, (64, 64, last_capacity))
        for _ in range(2)
    ]
    assert vocoder_rows == [3]
    tolerance = 0.002 if device.type == "cuda" else 1e-5
    for waveform, single in zip(actual, expected, strict=True):
        torch.testing.assert_close(waveform, single, atol=tolerance, rtol=tolerance)
    mixed = decode([0, 1, 2], "voice", mixed=True)
    for waveform, single in zip(
        mixed, [expected[0], other_waveform, expected[2]], strict=True
    ):
        torch.testing.assert_close(waveform, single, atol=tolerance, rtol=tolerance)


@pytest.mark.accelerator
@NVIDIA_ONLY
@pytest.mark.parametrize("mode", ["f1", "f2"])
@torch.inference_mode()
def test_split_graph_replays_only_missed_rows_and_keeps_padded_keys_masked(
    monkeypatch: pytest.MonkeyPatch,
    mode: BlockCacheMode,
) -> None:
    monkeypatch.setattr(dit, "HIDDEN_CHANNELS", HIDDEN_CHANNELS)
    monkeypatch.setattr(dit, "HEAD_COUNT", 1)
    monkeypatch.setattr(dit, "BLOCK_COUNT", BLOCK_COUNT)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    model = dit.DiffusionTransformer().to(device, torch.float16).eval()
    model.fuse_projections()
    stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()
    frames = 53
    lengths = torch.tensor([15, 31, 53, 28], device=device, dtype=torch.int32)
    mask = (torch.arange(frames, device=device) < lengths[:, None]).unsqueeze(-1)
    phases = dit.compute_rotary_phases(frames, device)
    modulation = model.step_modulations(4, device).blocks[2]
    workspace = model.proj_out.weight.new_zeros(4, 64, HIDDEN_CHANNELS)
    config = BlockCacheConfig(mode=mode, threshold=0.05, warmup_steps=1, downsample=2)
    front_count = config.front_block_count(32)
    middle = {
        size: dit.DiTBlockGraph(
            model,
            workspace[:size],
            stream=stream,
            pool=pool,
            block_range=slice(front_count, None),
        )
        for size in (1, 2, 4)
    }
    front = dit.DiTBlockGraph(
        model,
        torch.zeros_like(workspace),
        stream=stream,
        pool=pool,
        block_range=slice(front_count),
    )
    cache = BlockCache(
        config,
        front_block_count=front_count,
        branch_count=4,
        front_replay=front.replay,
        middle_replays=tuple((size, graph.replay) for size, graph in middle.items()),
    )
    inputs = torch.randn(4, frames, HIDDEN_CHANNELS, device=device, dtype=torch.float16)
    for rows in ([], [1, 3], [0], []):
        inputs = torch.where(mask, inputs, torch.randn_like(inputs))
        if rows:
            inputs[rows] = torch.randn_like(inputs[rows])
        else:
            pass
        expected = model.run_blocks(inputs, modulation, phases, mask)
        actual = cache.run_blocks(
            model.transformer_blocks, inputs, modulation, phases, mask, lengths
        )
        torch.testing.assert_close(
            actual[mask[..., 0]], expected[mask[..., 0]], atol=0.002, rtol=0.002
        )
    assert middle[2].valid_frames.tolist() == [31, 28]
    assert middle[1].valid_frames.tolist() == [15]
    assert cache.computed_steps == [2, 2, 1, 2]
    assert cache.reused_steps == [2, 2, 3, 2]
