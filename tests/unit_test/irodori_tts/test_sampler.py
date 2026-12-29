# SPDX-License-Identifier: Apache-2.0
"""Continuous batching of the Irodori-TTS Euler sampler with a tiny random model on CPU."""

from __future__ import annotations

import dataclasses
import gc
import math
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang_omni.models.irodori_tts import sampler
from sglang_omni.models.irodori_tts.attention import PagedContext
from sglang_omni.models.irodori_tts.generator import LatentGenerator
from sglang_omni.models.irodori_tts.model import IrodoriModel
from sglang_omni.models.irodori_tts.request import (
    CODEC_SAMPLE_RATE,
    DEFAULT_MEANFLOW_STEPS,
    MIN_SECONDS,
    GenerationParameters,
    IrodoriRequest,
)
from sglang_omni.models.irodori_tts.sampler import (
    FlowBatcher,
    FlowRequest,
    GuidanceSettings,
)
from tests.unit_test.irodori_tts.tiny import VOCAB_SIZE, request, run, tiny_model

CPU = torch.device("cpu")
WHISPER_OPEN = VOCAB_SIZE
WHISPER_CLOSE = VOCAB_SIZE + 1


def generator_for(model: IrodoriModel) -> LatentGenerator:
    # note (XXXXRT666): requests without references only read the codec's frame geometry
    codec = SimpleNamespace(hop_length=1920, sample_rate=48000)
    return LatentGenerator(model, codec, model.config, pad_id=3, device=CPU)


@pytest.mark.parametrize("flow_parameterization", ["rf_velocity", "meanflow"])
def test_a_request_samples_the_same_alone_and_joining_a_running_batch(
    flow_parameterization: str,
) -> None:
    model = tiny_model(flow_parameterization)
    generator = generator_for(model)
    tagged = request(
        [1, WHISPER_OPEN, 10, 11, 12, WHISPER_CLOSE, 13],
        untagged_ids=(
            [1, 10, 11, 12, 13] if flow_parameterization == "rf_velocity" else None
        ),
        seconds=1.0,
        seed=7,
    )
    captioned = request(
        [1, 20, 21, 22, 23, 24, 25, 26, 27],
        voice_ids=[1, 30, 31] if flow_parameterization == "rf_velocity" else None,
        style_ids=[1, 40, 41, 42],
        seconds=2.0,
        seed=8,
        num_steps=16,
    )

    def prepared(item: IrodoriRequest, request_id: str) -> FlowRequest:
        return generator.prepare([item], [request_id])[0].flow

    alone = run(
        FlowBatcher(model=model, max_requests=4, device=CPU, graph_max_row_frames=0),
        {0: [prepared(tagged, "tagged")]},
    )
    mixed = run(
        FlowBatcher(model=model, max_requests=4, device=CPU, graph_max_row_frames=0),
        {0: [prepared(captioned, "captioned")], 5: [prepared(tagged, "tagged")]},
    )
    assert alone["tagged"].shape == (25, model.config.latent_dim)
    assert mixed["captioned"].shape == (50, model.config.latent_dim)
    torch.testing.assert_close(mixed["tagged"], alone["tagged"], atol=1e-4, rtol=1e-4)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    ("flow_parameterization", "num_steps"),
    [
        ("rf_velocity", 12),
        ("rf_velocity", 40),
        pytest.param(
            "meanflow",
            DEFAULT_MEANFLOW_STEPS,
            marks=pytest.mark.skipif(
                torch.version.cuda is None, reason="MeanFlow capture needs NVIDIA CUDA"
            ),
        ),
    ],
)
def test_a_request_replaying_another_requests_captured_steps_matches_eager(
    flow_parameterization: str, num_steps: int
) -> None:
    device = torch.device("cuda")
    model = tiny_model(flow_parameterization).to(device)
    # note (XXXXRT666): the fused projection weights are plain tensors, so they are rebuilt on the device
    model.fuse()
    codec = SimpleNamespace(hop_length=1920, sample_rate=48000)
    generator = LatentGenerator(model, codec, model.config, pad_id=3, device=device)
    first = request(
        [1, 20, 21, 22, 23],
        style_ids=[1, 40, 41],
        seconds=1.0,
        seed=7,
        num_steps=num_steps,
    )
    # note (XXXXRT666): 22 and 25 frames and 5 and 7 text tokens round to the same graph key
    second = request(
        [1, 30, 31, 32, 33, 34, 35],
        style_ids=[1, 42, 43],
        seconds=0.9,
        seed=8,
        num_steps=num_steps,
    )

    def prepared(item: IrodoriRequest, request_id: str) -> FlowRequest:
        return generator.prepare([item], [request_id])[0].flow

    graphs = FlowBatcher(
        model=model, max_requests=2, device=device, graph_max_row_frames=4096
    )
    admissions = {0: [prepared(first, "first")]}
    if model.config.is_meanflow:
        # note (XXXXRT666): the single-row shape lasts only one step before the second request joins and returns for its last step
        admissions[1] = [prepared(second, "joining")]
    else:
        pass
    initial = run(graphs, admissions)
    captured = len(graphs.captures)
    replayed = run(graphs, {0: [prepared(second, "second")]})
    eager = run(
        FlowBatcher(model=model, max_requests=2, device=device, graph_max_row_frames=0),
        {0: [prepared(second, "second")]},
    )
    assert captured > 0
    assert len(graphs.captures) == captured
    if model.config.is_meanflow:
        torch.testing.assert_close(
            initial["joining"], eager["second"], atol=1e-4, rtol=1e-4
        )
    else:
        pass
    torch.testing.assert_close(
        replayed["second"], eager["second"], atol=1e-4, rtol=1e-4
    )


@pytest.mark.accelerator
@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="needs NVIDIA CUDA",
)
def test_mixed_rf_schedules_integrate_velocity_per_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A late admission and a graph replay must use the right timestep and weight for each row."""
    device = torch.device("cuda")
    model = tiny_model().to(device)
    model.fuse()
    codec = SimpleNamespace(hop_length=1920, sample_rate=48000)
    generator = LatentGenerator(model, codec, model.config, pad_id=3, device=device)
    automatic = request([1, 20, 21, 22], seconds=0.8, seed=7, num_steps=40)
    explicit = dataclasses.replace(
        automatic, parameters=GenerationParameters(seconds=0.8, num_steps=40)
    )
    custom = dataclasses.replace(
        automatic, parameters=GenerationParameters(seconds=0.8, cfg_min_t=0.6)
    )
    flows = [
        item.flow
        for item in generator.prepare(
            [automatic, explicit, custom], ["automatic", "explicit", "custom"]
        )
    ]

    # note (XXXXRT666): a velocity of t squared gives an independent weighted sum for each Euler grid
    def velocity(
        noisy_latents: torch.Tensor, modulation: torch.Tensor, context: PagedContext
    ) -> torch.Tensor:
        return modulation[0, context.token_rows, None].square().expand_as(noisy_latents)

    monkeypatch.setattr(model, "step_modulations", lambda times, intervals: times[None])
    monkeypatch.setattr(model, "velocity", velocity)
    batcher = FlowBatcher(
        model=model, max_requests=3, device=device, graph_max_row_frames=4096
    )
    batcher.admit(flows[:2])
    finished = {}
    for update in range(45):
        if update == 5:
            batcher.admit(flows[2:])
        else:
            pass
        for result in batcher.step():
            finished[result.request.request_id] = (update + 1, result.latents)
    for flow, updates in zip(flows, [24, 40, 45], strict=True):
        count, latents = finished[flow.request_id]
        assert count == updates
        widths = [1] * 14 + [3] * 8 + [1] * 2 if updates == 24 else [1] * 40
        time = sampler.RECTIFIED_FLOW_START
        displacement = 0.0
        for width in widths:
            interval = width * sampler.RECTIFIED_FLOW_START / 40
            displacement -= interval * time**2
            time -= interval
        torch.testing.assert_close(
            latents, flow.noise + displacement, atol=1e-5, rtol=1e-5
        )


def test_guidance_branches_follow_the_default_intervals() -> None:
    settings = GuidanceSettings(
        scales={"text": 3.0, "speaker": 5.0, "voice": 3.0, "style": 5.0},
        start_times={"text": 0.5, "speaker": 0.5, "voice": 0.7, "style": 0.7},
        end_time=1.0,
        tag_scale=5.0,
        tag_start_time=0.7,
        present={
            "text": True,
            "speaker": False,
            "voice": True,
            "style": True,
            "untagged": True,
        },
        has_tag_branch=True,
    )
    assert settings.branches(0.9) == (
        ("text", 3.0),
        ("voice", 3.0),
        ("style", 5.0),
        ("tag", 2.0),
    )
    assert settings.branches(0.6) == (("text", 3.0), ("tag", -3.0))
    assert settings.branches(0.3) == ()


def test_requests_of_very_different_lengths_pack_without_padding() -> None:
    model = tiny_model()
    generator = generator_for(model)
    short = request([1, 20, 21, 22], seconds=0.6, seed=1, num_steps=4)
    long = request(
        [1, 30, 31, 32, 33, 34, 35],
        style_ids=[1, 40, 41],
        seconds=2.4,
        seed=2,
        num_steps=4,
    )
    short_flow = generator.prepare([short], ["short"])[0].flow
    long_flow = generator.prepare([long], ["long"])[0].flow
    batcher = FlowBatcher(
        model=model, max_requests=2, device=CPU, graph_max_row_frames=0
    )
    batcher.admit([short_flow, long_flow])
    batcher.step()
    assert batcher.layout is not None
    # note (XXXXRT666): short has 2 rows (text CFG) and long has 3 rows (text + style CFG) at step 0
    expected_tokens = short_flow.frames * 2 + long_flow.frames * 3
    assert batcher.layout.context.token_rows.shape[0] == expected_tokens
    finished: dict[str, torch.Tensor] = {}
    while batcher.active:
        for item in batcher.step():
            finished[item.request.request_id] = item.latents
    assert batcher.free_spans == [(1, batcher.condition_capacity - 1)]
    alone = run(
        FlowBatcher(model=model, max_requests=2, device=CPU, graph_max_row_frames=0),
        {0: [generator.prepare([short], ["short"])[0].flow]},
    )
    torch.testing.assert_close(finished["short"], alone["short"], atol=1e-4, rtol=1e-4)


def test_persistent_pool_growth_preserves_active_request_outputs() -> None:
    model = tiny_model()
    generator = generator_for(model)
    first = request([1, 20, 21, 22, 23, 24], style_ids=[1, 40, 41], seconds=1.0, seed=3)
    second = request([1, 30, 31, 32, 33, 34, 35, 36], seconds=1.0, seed=4)
    first_flow = generator.prepare([first], ["first"])[0].flow
    second_flow = generator.prepare([second], ["second"])[0].flow
    batcher = FlowBatcher(
        model=model, max_requests=2, device=CPU, graph_max_row_frames=0
    )
    batcher.admit([first_flow])
    batcher.step()
    # note (XXXXRT666): shrink condition capacity via an explicit grow call while first is active to verify span relocation
    previous_pool = batcher.key_pool
    batcher.grow_pool(
        first_flow.keys.dtype,
        batcher.condition_capacity * 2,
        batcher.frame_capacity * 2,
    )
    assert batcher.key_pool is not previous_pool
    assert first_flow.condition_start == 1
    batcher.admit([second_flow])
    finished: dict[str, torch.Tensor] = {}
    while batcher.active:
        for item in batcher.step():
            finished[item.request.request_id] = item.latents
    assert batcher.free_spans == [(1, batcher.condition_capacity - 1)]
    alone = run(
        FlowBatcher(model=model, max_requests=2, device=CPU, graph_max_row_frames=0),
        {0: [generator.prepare([first], ["first"])[0].flow]},
    )
    torch.testing.assert_close(finished["first"], alone["first"], atol=1e-4, rtol=1e-4)


def test_admit_after_step_triggered_pool_growth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sampler, "INITIAL_FRAME_TOKENS_PER_REQUEST", 1)
    monkeypatch.setattr(sampler, "MIN_FRAME_CAPACITY", 1)
    model = tiny_model()
    generator = generator_for(model)
    first = request([1, 20, 21, 22, 23, 24], style_ids=[1, 40, 41], seconds=1.0, seed=5)
    second = request([1, 30, 31, 32, 33, 34, 35, 36], seconds=1.0, seed=6)
    first_flow = generator.prepare([first], ["first"])[0].flow
    second_flow = generator.prepare([second], ["second"])[0].flow
    batcher = FlowBatcher(
        model=model, max_requests=2, device=CPU, graph_max_row_frames=0
    )
    batcher.admit([first_flow])
    previous_pool = batcher.key_pool
    # note (XXXXRT666): CFG rows exceed the single-row initial capacity so step grows the pool inside inference_mode
    batcher.step()
    assert batcher.key_pool is not previous_pool
    batcher.admit([second_flow])
    assert len(batcher.active) == 2
    while batcher.active:
        batcher.step()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_recapturing_after_pool_growth_and_gc_matches_eager() -> None:
    device = torch.device("cuda")
    model = tiny_model().to(device)
    model.fuse()
    codec = SimpleNamespace(hop_length=1920, sample_rate=48000)
    generator = LatentGenerator(model, codec, model.config, pad_id=3, device=device)
    first = request([1, 20, 21, 22, 23], style_ids=[1, 40, 41], seconds=1.0, seed=9)
    second = request([1, 30, 31, 32, 33], style_ids=[1, 42, 43], seconds=1.0, seed=10)
    graphs = FlowBatcher(
        model=model, max_requests=2, device=device, graph_max_row_frames=4096
    )
    run(graphs, {0: [generator.prepare([first], ["first"])[0].flow]})
    assert graphs.captures
    previous_pool = graphs.graph_pool
    old_layout_ref = weakref.ref(next(iter(graphs.captures.values())))
    assert graphs.key_pool is not None
    # note (XXXXRT666): verify cleared layouts drop immediately without cyclic GC and the next capture opens a new graph pool
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        graphs.grow_pool(
            graphs.key_pool.dtype,
            graphs.condition_capacity * 2,
            graphs.frame_capacity * 2,
        )
        assert old_layout_ref() is None
    finally:
        if gc_was_enabled:
            gc.enable()
        else:
            pass
    gc.collect()
    replayed = run(graphs, {0: [generator.prepare([second], ["second"])[0].flow]})
    eager = run(
        FlowBatcher(model=model, max_requests=2, device=device, graph_max_row_frames=0),
        {0: [generator.prepare([second], ["second"])[0].flow]},
    )
    assert graphs.graph_pool != previous_pool
    torch.testing.assert_close(
        replayed["second"], eager["second"], atol=1e-4, rtol=1e-4
    )


class FrameCodec:
    """Codec stand-in whose latents of a waveform are fixed random frames, one per hop."""

    hop_length = 1920
    sample_rate = 48000

    def __init__(self, latent_dim: int) -> None:
        self.latents = torch.randn(
            512, latent_dim, generator=torch.Generator().manual_seed(3)
        )

    def encode(self, waveforms: torch.Tensor) -> torch.Tensor:
        frames = waveforms.shape[-1] // self.hop_length
        return self.latents[None, :frames]


def test_shared_reference_is_encoded_once_in_a_cold_batch() -> None:
    """Chunks sharing a new voice used to send duplicate rows through the speaker encoder."""
    model = tiny_model()
    codec = FrameCodec(model.config.latent_dim)
    generator = LatentGenerator(model, codec, model.config, pad_id=3, device=CPU)
    plain = request([1, 20, 21], seconds=0.6, seed=7)
    voiced = dataclasses.replace(
        plain,
        reference_waveforms=[torch.zeros(4 * codec.hop_length)],
        reference_fingerprints=["voice"],
    )
    anchored = dataclasses.replace(voiced, reference_latents=codec.latents[5:7])
    batch = [voiced, plain, anchored, dataclasses.replace(voiced, seed=8)]

    with patch.object(model, "encode_speaker", wraps=model.encode_speaker) as encode:
        states, mask, lengths = generator.encode_speakers(batch)
        assert encode.call_count == 1
        assert encode.call_args.args[0].shape[0] == 2
        cached, cached_mask, cached_lengths = generator.encode_speakers([voiced])
        assert encode.call_count == 1

    assert states is not None and mask is not None
    assert lengths == [3, 0, 4, 3] and cached_lengths == [3]
    torch.testing.assert_close(states[0], states[3])
    torch.testing.assert_close(states[:1, :3], cached)
    torch.testing.assert_close(mask[:1, :3], cached_mask)
    assert mask.sum(dim=1).tolist() == lengths


def continuation(
    original_ids: list[int],
    new_ids: list[int],
    *,
    frames: int,
    seconds: float | None,
    seed: int,
) -> IrodoriRequest:
    return dataclasses.replace(
        request(original_ids + new_ids[1:], seconds=1.0, seed=seed),
        parameters=GenerationParameters(seconds=seconds),
        duration_ids=new_ids,
        continuation_waveform=torch.zeros(frames * FrameCodec.hop_length),
        continuation_fingerprint=f"continuation-{frames}",
    )


def test_a_continuation_attends_to_its_cropped_history_and_starts_after_it() -> None:
    model = tiny_model()
    config = model.config
    codec = FrameCodec(config.latent_dim)
    generator = LatentGenerator(model, codec, config, pad_id=3, device=CPU)
    item = continuation([1, 10, 11], [1, 12, 13, 14], frames=50, seconds=1.0, seed=7)
    prepared = generator.prepare([item], ["continued"])[0]
    history_frames = config.max_clip_frames - 25
    assert prepared.flow.frames == 25 and prepared.flow.target_start == history_frames
    patches = -(-history_frames // config.prefix_patch_size)
    assert (prepared.flow.segments == sampler.SEGMENT_IDS["latent"]).sum() == patches
    assert prepared.decode_context is not None
    torch.testing.assert_close(prepared.decode_context, codec.latents[25:50])

    def sampled(
        flow: FlowRequest, others: dict[int, list[FlowRequest]]
    ) -> torch.Tensor:
        batcher = FlowBatcher(
            model=model, max_requests=4, device=CPU, graph_max_row_frames=0
        )
        admissions = {**others, 0: [*others.get(0, []), flow]}
        return run(batcher, admissions)[flow.request_id]

    alone = sampled(prepared.flow, {})
    plain = generator.prepare(
        [request([1, 20, 21, 22], seconds=2.0, seed=8)], ["plain"]
    )[0].flow
    joined = sampled(generator.prepare([item], ["continued"])[0].flow, {0: [plain]})
    torch.testing.assert_close(joined, alone, atol=1e-4, rtol=1e-4)
    batcher = FlowBatcher(
        model=model, max_requests=4, device=CPU, graph_max_row_frames=0
    )
    batcher.admit(
        [
            generator.prepare([item], ["continued"])[0].flow,
            generator.prepare(
                [request([1, 20, 21, 22], seconds=2.0, seed=8)], ["plain"]
            )[0].flow,
        ]
    )
    layout = batcher.prepare_layout(
        [batcher.request_branches(flow) for flow in batcher.active]
    )
    # note (XXXXRT666): the conditioned rows come first, in admission order
    assert layout.context.token_positions[:75].tolist() == [
        *range(history_frames, history_frames + 25),
        *range(50),
    ]
    assert layout.context.token_frames[:75].tolist() == [*range(25), *range(50)]


def test_the_duration_predictor_reads_only_the_new_text_of_a_continuation() -> None:
    model = tiny_model()
    config = model.config
    generator = LatentGenerator(
        model, FrameCodec(config.latent_dim), config, pad_id=3, device=CPU
    )
    new_ids = [1, 12, 13, 14, 15, 16]
    plain = request(new_ids, seconds=1.0, seed=7)
    plain = dataclasses.replace(plain, parameters=GenerationParameters())
    continued = continuation(
        [1, 30, 31, 32, 33, 34, 35, 36], new_ids, frames=10, seconds=None, seed=7
    )
    batch = [plain, continued]
    frames, _ = generator.target_lengths(batch, generator.conditions(batch))
    assert frames[1] == min(frames[0], config.max_clip_frames - config.min_frames)


def test_huge_lengths_are_capped_at_one_clip_instead_of_overflowing() -> None:
    model = tiny_model()
    config = model.config
    generator = LatentGenerator(
        model, FrameCodec(config.latent_dim), config, pad_id=3, device=CPU
    )
    fixed = request([1, 12, 13, 14], seconds=1e308, seed=7)
    scaled = dataclasses.replace(
        request([1, 12, 13, 14], seconds=1.0, seed=8),
        parameters=GenerationParameters(duration_scale=1e308),
    )
    batch = [fixed, scaled]
    frames, samples = generator.target_lengths(batch, generator.conditions(batch))
    assert frames == [config.max_clip_frames, config.max_clip_frames]
    assert samples == [config.max_clip_frames * FrameCodec.hop_length] * 2


def test_predicted_lengths_round_to_the_nearest_frame_with_ties_to_even() -> None:
    model = tiny_model()
    config = model.config
    generator = generator_for(model)
    free = dataclasses.replace(
        request([1, 12, 13], seconds=1.0, seed=7), parameters=GenerationParameters()
    )
    continued = continuation([1, 30, 31], [1, 12, 13], frames=10, seconds=None, seed=7)
    batch = [free] * 6 + [continued]
    predicted = [20.49, 20.5, 20.51, 21.5, 3.2, 63.6, 45.0]
    frames, samples = generator.target_lengths(
        batch, generator.conditions(batch), predicted
    )
    min_frames = math.ceil(MIN_SECONDS * CODEC_SAMPLE_RATE / FrameCodec.hop_length)
    assert frames == [
        20,
        20,
        21,
        22,
        min_frames,
        config.max_clip_frames,
        config.max_clip_frames - config.min_frames,
    ]
    assert samples == [count * FrameCodec.hop_length for count in frames]


def test_requested_seconds_keep_their_samples_and_generate_whole_frames_over_them() -> (
    None
):
    model = tiny_model()
    config = model.config
    generator = generator_for(model)
    hop_length = FrameCodec.hop_length
    batch = [
        request([1, 12, 13], seconds=samples / CODEC_SAMPLE_RATE, seed=7)
        for samples in (20 * hop_length - 1, 20 * hop_length, 20 * hop_length + 1)
    ] + [request([1, 12, 13], seconds=0.1, seed=7)]
    frames, samples = generator.target_lengths(
        batch, generator.conditions(batch), [0.0] * len(batch)
    )
    min_samples = int(MIN_SECONDS * CODEC_SAMPLE_RATE)
    assert frames == [20, 20, 21, math.ceil(min_samples / hop_length)]
    assert samples == [
        20 * hop_length - 1,
        20 * hop_length,
        20 * hop_length + 1,
        min_samples,
    ]
    assert max(frames) <= config.max_clip_frames
