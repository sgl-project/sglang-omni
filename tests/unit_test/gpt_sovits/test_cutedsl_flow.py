# SPDX-License-Identifier: Apache-2.0
"""The CuTe DSL flow sampler against the PyTorch sampler, which runs the reference with every target."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.gpt_sovits.cutedsl.runtime import (
    HAS_CUTE_DSL,
    supports_cute_dsl,
)
from sglang_omni.models.gpt_sovits.sovits.synthesizer import VoiceReference
from sglang_omni.models.gpt_sovits.sovits_v5 import cfm
from sglang_omni.models.gpt_sovits.sovits_v5.block_cache import BlockCacheConfig
from sglang_omni.models.gpt_sovits.sovits_v5.chunking import NOISE_TEMPERATURE
from sglang_omni.models.gpt_sovits.sovits_v5.dit import TEXT_CHANNELS
from sglang_omni.models.gpt_sovits.sovits_v5.mel import MEL_CHANNELS
from sglang_omni.models.gpt_sovits.sovits_v5.synthesizer import (
    SoVITSV5Config,
    SoVITSV5Synthesizer,
)
from sglang_omni.models.gpt_sovits.sovits_v5.vocoder import VocoderConfig

if HAS_CUTE_DSL:
    from sglang_omni.models.gpt_sovits.cutedsl import flow_sampler
else:
    pass

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not supports_cute_dsl(torch.device("cuda", 0)),
        reason="CuTe DSL and an Ampere or newer GPU required",
    ),
    pytest.mark.usefixtures("each_kernel_target"),
]

SEED = 5
NO_CACHE = BlockCacheConfig(mode="off", threshold=0.0, warmup_steps=0, downsample=4)


@pytest.fixture(scope="module")
def flow() -> cfm.ConditionalFlowMatching:
    torch.manual_seed(SEED)
    with torch.device("cuda"):
        flow = cfm.ConditionalFlowMatching()
    # note (XXXXRT666): a conversion after the fusion would leave the fused weights in float32, and the next PyTorch step would fuse them again without FP8.
    flow.half()
    flow.estimator.fuse_projections(fp8=True)
    return flow.eval().requires_grad_(False)


def noise_ratio(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Signal to noise in dB."""
    error = (actual.float() - expected.float()).square().sum()
    return float(10 * torch.log10(expected.float().square().sum() / error))


def make_reference(frames: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Features and normalized mel of a voice."""
    features = 0.3 * torch.randn(1, TEXT_CHANNELS, frames, device="cuda")
    return features, 0.5 * torch.randn(1, MEL_CHANNELS, frames, device="cuda")


@pytest.mark.parametrize("guidance_rate", [0.0, 1.3])
@torch.inference_mode()
def test_one_step_matches_a_joint_run_of_reference_and_target(
    flow: cfm.ConditionalFlowMatching,
    monkeypatch: pytest.MonkeyPatch,
    guidance_rate: float,
) -> None:
    """A target that equals the noised copy a voice is prepared with sees the same keys and values as next to its reference."""
    torch.manual_seed(SEED)
    counts = [150, 97]
    references = [make_reference(count) for count in counts]
    noises = [
        torch.randn(
            (1, count, MEL_CHANNELS),
            device="cuda",
            generator=torch.Generator("cuda").manual_seed(0),
        ).mT
        for count in counts
    ]
    expected = []
    for (features, mel), noise in zip(references, noises, strict=True):
        monkeypatch.setattr(
            cfm, "sample_noise", lambda *_, noise=noise: noise.repeat(1, 1, 2)
        )
        joint = flow.sample(
            features.repeat(1, 1, 2).mT,
            mel,
            flow_steps=1,
            guidance_rate=guidance_rate,
            temperature=NOISE_TEMPERATURE,
            frame_lengths=[2 * mel.shape[-1]],
            generators=[None],
            block_cache_config=NO_CACHE,
        )
        expected.append(joint[0, :, mel.shape[-1] :])
    sampler = flow_sampler.FlowSampler(flow.estimator, max_rows=4, block_cache=NO_CACHE)
    schedule = sampler.schedule(1, guidance_rate)
    voices = [sampler.prepare_voice(schedule, *reference) for reference in references]
    target = torch.zeros(2, TEXT_CHANNELS, counts[0], device="cuda")
    drawn = torch.zeros(2, MEL_CHANNELS, counts[0], device="cuda")
    for row, count in enumerate(counts):
        target[row, :, :count] = references[row][0]
        drawn[row, :, :count] = noises[row]
    monkeypatch.setattr(flow_sampler, "sample_noise", lambda *_: drawn)
    actual = sampler.synthesize(
        schedule, voices, target, lengths=counts, generators=[None, None]
    )
    for row, count in enumerate(counts):
        # note (XXXXRT666): most blocks project their queries, keys and values in FP8.
        assert noise_ratio(actual[row, :, :count], expected[row]) > 25


@torch.inference_mode()
def test_captured_steps_match_the_launches_over_two_chunks(
    flow: cfm.ConditionalFlowMatching,
) -> None:
    torch.manual_seed(SEED)
    sampler = flow_sampler.FlowSampler(flow.estimator, max_rows=2, block_cache=NO_CACHE)
    lengths = [flow_sampler.CHUNK_FRAMES + 90, 70]
    features = torch.randn(2, TEXT_CHANNELS, lengths[0], device="cuda")
    reference = make_reference(flow_sampler.REFERENCE_FRAMES)

    def run() -> list[torch.Tensor]:
        schedule = sampler.schedule(2, 0.0)
        voice = sampler.prepare_voice(schedule, *reference)
        mel = sampler.synthesize(
            schedule,
            [voice] * 2,
            features,
            lengths=lengths,
            generators=[torch.Generator("cuda").manual_seed(row) for row in range(2)],
        )
        return [mel[row, :, :length] for row, length in enumerate(lengths)]

    expected = run()
    sampler.capture(2, 0.0)
    assert sampler.schedule(2, 0.0).graphs
    for actual, launched in zip(run(), expected, strict=True):
        assert torch.isfinite(launched).all()
        assert torch.equal(actual, launched)


@pytest.mark.parametrize("threshold,skips", [(1e-9, False), (1e9, True)])
@torch.inference_mode()
def test_block_cache_reuses_what_the_middle_blocks_added(
    flow: cfm.ConditionalFlowMatching, threshold: float, skips: bool
) -> None:
    torch.manual_seed(SEED)
    features = torch.randn(1, TEXT_CHANNELS, 200, device="cuda")
    reference = make_reference(120)
    results = []
    for block_cache in (
        NO_CACHE,
        BlockCacheConfig(mode="f2", threshold=threshold, warmup_steps=1, downsample=4),
    ):
        sampler = flow_sampler.FlowSampler(
            flow.estimator, max_rows=2, block_cache=block_cache
        )
        schedule = sampler.schedule(16, 1.3)
        results.append(
            sampler.synthesize(
                schedule,
                [sampler.prepare_voice(schedule, *reference)],
                features,
                lengths=[200],
                generators=[torch.Generator("cuda").manual_seed(SEED)],
            )
        )
    expected, actual = results
    ran = int(sampler.work_list[0])
    if skips:
        assert ran == 0
        # note (XXXXRT666): the first tile of a row is the end of its reference.
        row = slice(1, 1 + 200 // flow_sampler.TILE_TOKENS)
        added = sampler.front[row] + sampler.middle_added[row]
        assert noise_ratio(sampler.hidden[row], added) > 50
    else:
        assert ran == int(sampler.tile_list[0])
        assert noise_ratio(actual, expected) > 40


@pytest.mark.parametrize("stride", [4, 5, 48, 64, 128, 200])
@torch.inference_mode()
def test_block_cache_samples_every_stride_th_frame_of_a_row(stride: int) -> None:
    """Each row changes in another frame. Only the rows where that frame is sampled run again, and they keep new residuals of the sampled frames."""
    device, tile_tokens = torch.device("cuda"), flow_sampler.TILE_TOKENS
    frames, row_tiles = 2 * tile_tokens + 30, 4
    capacity = frames * (row_tiles - 1)

    def states(value: float) -> torch.Tensor:
        filled = torch.full((frames, frames, flow_sampler.WIDTH), value, device=device)
        tiles = flow_sampler.to_tiles(filled.half(), row_tiles - 1)
        return F.pad(tiles, (0, 0, 0, 0, 0, 0, 1, 0)).flatten(0, 1).contiguous()

    entered, front_added, added, hidden = (states(value) for value in (0, 1, 0, 9))
    changed = torch.ones(frames, frames, flow_sampler.WIDTH, device=device).half()
    changed[torch.arange(frames), torch.arange(frames)] = 5
    front = F.pad(
        flow_sampler.to_tiles(changed, row_tiles - 1), (0, 0, 0, 0, 0, 0, 1, 0)
    )
    front = front.flatten(0, 1).contiguous()
    rows = torch.zeros(frames, flow_sampler.ROW_WORDS, dtype=torch.int32, device=device)
    rows[:, 0] = frames
    listed = torch.arange(frames * row_tiles, device=device).view(frames, -1)[:, 1:]
    count = torch.tensor([capacity], device=device)
    tiles = torch.cat((count, listed.flatten())).int()
    work = torch.zeros_like(tiles)
    flow_sampler.compile_choose()(
        entered,
        front,
        front_added,
        torch.zeros(frames * row_tiles, 2, device=device),
        work,
        tiles,
        rows.flatten(),
        frames,
        row_tiles,
        capacity,
        stride,
        0,
        0.05,
        flow_sampler.current_stream(),
    )
    sampled = torch.arange(frames, device=device) % stride == 0
    assert torch.equal(rows[:, 3] == 0, sampled)
    assert torch.equal(work[1 : 1 + work[0]], listed[sampled].flatten().int())
    flow_sampler.compile_settle()(
        entered,
        states(3),
        hidden,
        added,
        front_added,
        torch.zeros(
            frames * row_tiles, flow_sampler.MOST_PARTS, tile_tokens, 2, device=device
        ),
        tiles,
        rows.flatten(),
        row_tiles,
        capacity,
        stride,
        flow_sampler.current_stream(),
    )
    kept = front_added.view(frames, row_tiles, -1, tile_tokens, 8)[:, 1:]
    kept = kept.transpose(2, 3).reshape(frames, -1, flow_sampler.WIDTH)[:, :frames]
    expected = torch.where(sampled[:, None] & sampled, 3.0, 1.0)
    assert torch.equal(kept.float(), expected[..., None].expand_as(kept))


@torch.inference_mode()
def test_synthesizer_keeps_voices_and_splits_guided_turbo_batches() -> None:
    """Guidance doubles the rows of V5turbo, so a full batch takes two rounds. Each sentence comes out as it does alone."""
    torch.manual_seed(SEED)
    config = SoVITSV5Config(
        version="v5turbo",
        sampling_rate=32000,
        filter_length=2048,
        hop_length=640,
        win_length=2048,
        inter_channels=192,
        hidden_channels=192,
        filter_channels=768,
        n_heads=2,
        n_layers=2,
        kernel_size=3,
        gin_channels=512,
    )
    vocoder = VocoderConfig(
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5]] * 3,
        upsample_rates=[2],
        upsample_initial_channel=64,
        upsample_kernel_sizes=[4],
    )
    with torch.device("cuda"):
        model = SoVITSV5Synthesizer(config, vocoder)
    model.quantizer.codebook.normal_()
    model.cfm.half()
    model.cfm.estimator.fuse_projections(fp8=True)
    model.eval().requires_grad_(False)
    model.use_kernels(2, 0.0, NO_CACHE)
    assert not hasattr(model.cfm.estimator.transformer_blocks[0], "attn")
    references = [
        VoiceReference(
            key=key,
            spectrogram=torch.rand(1, 1025, 60, device="cuda"),
            prompt_semantic_ids=torch.randint(1024, (30,), device="cuda"),
            prompt_phone_ids=torch.randint(1, 300, (20,), device="cuda"),
            mel=torch.rand(1, MEL_CHANNELS, 110, device="cuda") - 0.5,
        )
        for key in ("voice", None)
    ]
    codes = [torch.randint(1024, (count,), device="cuda") for count in (23, 40)]
    phones = [torch.randint(1, 300, (count,), device="cuda") for count in (9, 21)]

    def decode(rows: list[int], guidance_rate: float) -> list[torch.Tensor]:
        return model.decode(
            [codes[row] for row in rows],
            [phones[row] for row in rows],
            [references[row] for row in rows],
            speed=1.0,
            flow_steps=4,
            guidance_rate=guidance_rate,
            generators=[torch.Generator("cuda").manual_seed(row) for row in rows],
            block_cache_config=NO_CACHE,
        )

    for guidance_rate in (0.0, 1.5):
        together = decode([0, 1], guidance_rate)
        for row in range(2):
            alone = decode([row], guidance_rate)[0]
            assert together[row].shape == (len(codes[row]) * 4 * 2,)
            assert noise_ratio(together[row], alone) > 30
    # note (XXXXRT666): the voice without a key is made again each time, the other once for each number of branches.
    assert model.voice_cache is not None and len(model.voice_cache.cache) == 2
