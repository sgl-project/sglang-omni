# SPDX-License-Identifier: Apache-2.0
"""Irodori-TTS on Intel XPU: the fast decoder, the condition encoders and the flow sampler, eager or replaying XPU graphs, give what they give on CPU."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.irodori_tts import sampler, stages
from sglang_omni.models.irodori_tts.checkpoint import parse_config
from sglang_omni.models.irodori_tts.fast_decoder import GRAPH_LENGTHS, FastDecoder
from sglang_omni.models.irodori_tts.generator import LatentGenerator
from sglang_omni.models.irodori_tts.model import IrodoriModel
from sglang_omni.models.irodori_tts.request import (
    DEFAULT_MEANFLOW_STEPS,
    GenerationParameters,
    IrodoriRequest,
)
from sglang_omni.models.irodori_tts.sampler import FlowBatcher
from tests.unit_test.irodori_tts.test_codec import tiny_codec
from tests.unit_test.irodori_tts.test_fast_decoder import tiny_payload
from tests.unit_test.irodori_tts.test_sampler import request, run
from tests.unit_test.irodori_tts.tiny import (
    VOCAB_SIZE,
    tiny_config_fields,
    tiny_text_encoder_config,
)

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(
        not (hasattr(torch, "xpu") and torch.xpu.is_available()),
        reason="needs Intel XPU",
    ),
]
CPU = torch.device("cpu")
XPU = torch.device("xpu")


def test_packed_clips_decode_on_xpu_as_on_cpu() -> None:
    decoder = FastDecoder.from_payload(tiny_payload())
    torch.manual_seed(1)
    clips = [torch.randn(frames, 8) for frames in (1, 7, 40, 23)]
    with torch.inference_mode():
        expected = decoder.decode_clips(clips)
        actual = decoder.to(XPU).decode_clips([clip.to(XPU) for clip in clips])
    for result, reference in zip(actual, expected, strict=True):
        assert result.device.type == "xpu"
        torch.testing.assert_close(result.cpu(), reference, atol=1e-5, rtol=1e-4)


def test_the_decoder_stage_pads_fast_decoder_clips_to_lengths_it_warmed_on_xpu() -> (
    None
):
    decoder = FastDecoder.from_payload(tiny_payload()).to(XPU)
    stages.warm_up_decoder(decoder, XPU)
    assert decoder.warm_lengths == GRAPH_LENGTHS
    assert decoder.pack([5]).indices.shape[1] == GRAPH_LENGTHS[0]


def tiny_model_on(device: torch.device, flow_parameterization: str) -> IrodoriModel:
    torch.manual_seed(0)
    model = IrodoriModel(
        parse_config(tiny_config_fields(flow_parameterization)),
        tiny_text_encoder_config(),
    ).eval()
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    model.to(device)
    model.fuse()
    return model


def sample(
    device: torch.device, flow_parameterization: str, requests: list[IrodoriRequest]
) -> dict[str, torch.Tensor]:
    model = tiny_model_on(device, flow_parameterization)
    codec = SimpleNamespace(hop_length=1920, sample_rate=48000)
    generator = LatentGenerator(model, codec, model.config, pad_id=3, device=device)
    ids = [str(index) for index in range(len(requests))]
    noise = torch.Generator().manual_seed(5)
    batcher = FlowBatcher(
        model=model, max_requests=4, device=device, graph_max_row_frames=4096
    )
    finished = {}
    with torch.inference_mode():
        prepared = generator.prepare(requests, ids)
        for item in prepared:
            item.flow.noise = torch.randn(
                item.flow.frames, model.config.latent_dim, generator=noise
            ).to(device)
        batcher.admit([item.flow for item in prepared])
        while batcher.active:
            for item in batcher.step():
                finished[item.request.request_id] = item.latents.cpu()
    return finished


def guided_requests(flow_parameterization: str) -> list[IrodoriRequest]:
    rectified = flow_parameterization == "rf_velocity"
    whisper_open, whisper_close = VOCAB_SIZE, VOCAB_SIZE + 1
    steps = 12 if rectified else DEFAULT_MEANFLOW_STEPS

    def request(
        text_ids: list[int],
        seconds: float,
        seed: int,
        untagged_ids: list[int] | None = None,
        voice_ids: list[int] | None = None,
        style_ids: list[int] | None = None,
    ) -> IrodoriRequest:
        return IrodoriRequest(
            text_ids=text_ids,
            untagged_ids=untagged_ids,
            voice_ids=voice_ids,
            style_ids=style_ids,
            reference_waveforms=[],
            reference_fingerprints=[],
            parameters=GenerationParameters(seconds=seconds),
            num_steps=steps,
            seed=seed,
        )

    return [
        request(
            [1, whisper_open, 10, 11, 12, whisper_close, 13],
            1.0,
            7,
            untagged_ids=[1, 10, 11, 12, 13] if rectified else None,
        ),
        request(
            [1, 20, 21, 22, 23, 24, 25, 26, 27],
            2.0,
            8,
            voice_ids=[1, 30, 31] if rectified else None,
            style_ids=[1, 40, 41, 42],
        ),
    ]


@pytest.mark.parametrize("flow_parameterization", ["rf_velocity", "meanflow"])
def test_a_guided_batch_samples_on_xpu_as_on_cpu(flow_parameterization: str) -> None:
    requests = guided_requests(flow_parameterization)
    expected = sample(CPU, flow_parameterization, requests)
    actual = sample(XPU, flow_parameterization, requests)
    assert actual.keys() == expected.keys()
    for request_id, latents in expected.items():
        torch.testing.assert_close(actual[request_id], latents, atol=1e-4, rtol=1e-4)


def test_a_guided_batch_samples_bit_identically_every_time_on_xpu() -> None:
    requests = guided_requests("rf_velocity")
    first = sample(XPU, "rf_velocity", requests)
    for _ in range(3):
        again = sample(XPU, "rf_velocity", requests)
        assert again.keys() == first.keys()
        for request_id, latents in first.items():
            assert torch.equal(again[request_id], latents)


def flows_on_xpu(model: IrodoriModel):
    codec = SimpleNamespace(hop_length=1920, sample_rate=48000)
    generator = LatentGenerator(model, codec, model.config, pad_id=3, device=XPU)
    return lambda item, request_id: generator.prepare([item], [request_id])[0].flow


@pytest.mark.parametrize("num_steps", [12, 40])
def test_a_request_replaying_another_requests_captured_steps_on_xpu_matches_eager(
    monkeypatch: pytest.MonkeyPatch, num_steps: int
) -> None:
    model = tiny_model_on(XPU, "rf_velocity")
    flow = flows_on_xpu(model)
    first = request(
        [1, 20, 21, 22, 23],
        style_ids=[1, 40, 41],
        seconds=1.0,
        seed=7,
        num_steps=num_steps,
    )
    second = request(
        [1, 30, 31, 32, 33, 34, 35],
        style_ids=[1, 42, 43],
        seconds=0.9,
        seed=8,
        num_steps=num_steps,
    )
    graphs = FlowBatcher(
        model=model, max_requests=2, device=XPU, graph_max_row_frames=4096
    )
    run(graphs, {0: [flow(first, "first")]})
    captured = len(graphs.captures)
    replayed = run(graphs, {0: [flow(second, "second")]})
    eager = run(
        FlowBatcher(model=model, max_requests=2, device=XPU, graph_max_row_frames=0),
        {0: [flow(second, "second")]},
    )
    monkeypatch.setattr(sampler, "GRAPH_MIN_STEPS", num_steps + 1)
    padded = run(
        FlowBatcher(model=model, max_requests=2, device=XPU, graph_max_row_frames=4096),
        {0: [flow(second, "second")]},
    )
    assert captured > 0
    assert len(graphs.captures) == captured
    assert torch.equal(replayed["second"], padded["second"])
    torch.testing.assert_close(
        replayed["second"], eager["second"], atol=1e-4, rtol=1e-4
    )


def test_steps_past_the_xpu_graph_token_limit_run_eagerly() -> None:
    batcher = FlowBatcher(
        model=tiny_model_on(XPU, "rf_velocity"),
        max_requests=2,
        device=XPU,
        graph_max_row_frames=4096,
    )
    limit = sampler.XPU_GRAPH_MAX_TOKENS
    assert batcher.resolve_graph_key(limit, 2, 128, 256) is not None
    assert batcher.resolve_graph_key(limit + 1, 2, 128, 256) is None


def test_recapturing_on_xpu_after_pool_growth_and_gc_matches_eager() -> None:
    model = tiny_model_on(XPU, "rf_velocity")
    flow = flows_on_xpu(model)
    first = request([1, 20, 21, 22, 23], style_ids=[1, 40, 41], seconds=1.0, seed=9)
    second = request([1, 30, 31, 32, 33], style_ids=[1, 42, 43], seconds=1.0, seed=10)
    graphs = FlowBatcher(
        model=model, max_requests=2, device=XPU, graph_max_row_frames=4096
    )
    run(graphs, {0: [flow(first, "first")]})
    assert graphs.captures
    previous_pool = graphs.graph_pool
    old_layout_ref = weakref.ref(next(iter(graphs.captures.values())))
    assert graphs.key_pool is not None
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
    replayed = run(graphs, {0: [flow(second, "second")]})
    eager = run(
        FlowBatcher(model=model, max_requests=2, device=XPU, graph_max_row_frames=0),
        {0: [flow(second, "second")]},
    )
    assert graphs.captures
    assert graphs.graph_pool != previous_pool
    torch.testing.assert_close(
        replayed["second"], eager["second"], atol=1e-4, rtol=1e-4
    )


def test_the_generation_stage_returns_its_load_time_cache_to_the_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tiny_model_on(XPU, "rf_velocity")
    scratch_bytes = 256 << 20

    def load_time_scratch() -> None:
        torch.empty(scratch_bytes, dtype=torch.uint8, device=XPU)

    monkeypatch.setattr(model, "warm_up_attention", load_time_scratch)
    monkeypatch.setattr(stages, "load_generation_model", lambda *args: (model, 3))
    monkeypatch.setattr(stages, "load_codec", lambda *args: tiny_codec().to(XPU))
    stages.create_generation_executor(
        "",
        device="xpu",
        gpu_id=0,
        dtype="float32",
        codec_path="",
        max_running_requests=2,
        max_admit_requests=2,
        cuda_graph_max_row_frames=0,
        fp8_min_rows=0,
    )
    torch.xpu.synchronize()
    assert torch.xpu.memory_reserved() - torch.xpu.memory_allocated() < scratch_bytes


def test_the_decoder_stage_decodes_the_same_latents_to_the_same_audio_on_xpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.backends.mkldnn, "deterministic", False)
    torch.manual_seed(0)
    decoder = FastDecoder(
        latent_dim=32,
        dim=256,
        ffn_dim=1152,
        num_layers=8,
        attention_layers=[2, 4, 6],
        num_heads=8,
        num_kv_heads=2,
        window=30,
        kernel_size=7,
        upsample=3,
        n_fft=1280,
        stft_hop_length=320,
        sample_rate=24000,
        rope_theta=1e6,
        max_log_magnitude=8.0,
        output_gain=0.92,
    ).to(XPU)
    monkeypatch.setattr(stages, "load_clip_decoder", lambda *args: decoder)
    stages.create_decoder_executor(
        "",
        device="xpu",
        gpu_id=0,
        dtype="float32",
        codec_path="",
        max_batch_size=2,
        max_batch_frames=4096,
    )
    latents = torch.randn(127, 32, generator=torch.Generator().manual_seed(1)).to(XPU)
    with torch.inference_mode():
        first = decoder.decode_clips([latents])[0].cpu()
        for _ in range(5):
            assert torch.equal(decoder.decode_clips([latents])[0].cpu(), first)
