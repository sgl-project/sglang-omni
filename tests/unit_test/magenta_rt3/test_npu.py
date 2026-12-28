# SPDX-License-Identifier: Apache-2.0
"""Ascend graph replay checks for Magenta RT3."""

import copy

import pytest
import torch

from sglang_omni.models.magenta_rt3.architecture import MRT3_BASE
from sglang_omni.models.magenta_rt3.components.depthformer import (
    frame_noise_keys,
    mix_32,
    sample_codes,
)
from sglang_omni.models.magenta_rt3.components.spectrostream_graph import (
    SpectroStreamSlots,
)
from sglang_omni.models.magenta_rt3.engine import STEP_ROWS
from sglang_omni.models.magenta_rt3.stages import use_reference_kernels
from sglang_omni.platforms import current_platform
from tests.unit_test.magenta_rt3.conftest import music_like_input

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(not current_platform.is_npu(), reason="Requires an NPU"),
]


@torch.inference_mode()
def test_replayed_sampling_matches_cpu_across_frame_and_seed_changes():
    device = torch.device("npu", torch.npu.current_device())
    backend = current_platform.get_device_graph_backend(device)
    assert backend is not None
    seeds = torch.tensor([42, 2**40, 11, 2**62 + 93])
    frames = torch.tensor([0, 51, 2**33, 899])
    vocabulary = mix_32(torch.arange(MRT3_BASE.codebook_size))
    logits = torch.zeros(STEP_ROWS, MRT3_BASE.codebook_size)
    temperature = torch.ones(STEP_ROWS)
    top_k = torch.full((STEP_ROWS,), MRT3_BASE.top_k)
    device_seeds = seeds.to(device)
    device_frames = frames.to(device)
    device_vocabulary = vocabulary.to(device)
    sampling_inputs = (logits.to(device), temperature.to(device), top_k.to(device))
    compiled_sample = torch.compile(sample_codes)
    stream = torch.npu.Stream(device=device)
    stream.wait_stream(torch.npu.current_stream(device))
    with torch.npu.stream(stream):
        for _ in range(2):
            keys = frame_noise_keys(device_seeds, device_frames)
            compiled_sample(*sampling_inputs, keys, device_vocabulary)
        with backend.capture(stream=stream) as graph:
            keys = frame_noise_keys(device_seeds, device_frames)
            codes = compiled_sample(*sampling_inputs, keys, device_vocabulary)
        for offset in (0, 1, 127):
            device_frames.copy_(frames + offset)
            device_seeds.copy_(seeds + offset)
            graph.replay()
            expected = frame_noise_keys(seeds + offset, frames + offset)
            assert torch.equal(keys.cpu(), expected)
            assert torch.equal(
                codes.cpu(),
                sample_codes(logits, temperature, top_k, expected, vocabulary),
            )


@torch.inference_mode()
def test_codec_graphs_replay_after_slot_reuse(random_codec, monkeypatch):
    device = torch.device("npu", torch.npu.current_device())
    monkeypatch.setattr(torch.npu.conv, "allow_hf32", True)
    use_reference_kernels(device)
    assert not torch.npu.conv.allow_hf32
    slots = SpectroStreamSlots(
        copy.deepcopy(random_codec).to(device),
        num_slots=STEP_ROWS,
        graph_batch_size=STEP_ROWS,
        encode_codebook_count=MRT3_BASE.input_audio_codebooks,
        decode_codebook_count=MRT3_BASE.output_codebooks,
    )
    assert set(slots.graphs) == {("encode", STEP_ROWS), ("decode", STEP_ROWS)}
    waveforms = music_like_input(3, 2).to(device)
    outputs = []
    for _ in range(2):
        rows = [slots.acquire() for _ in range(STEP_ROWS)]
        for waveform in waveforms:
            codes = slots.encode_step(waveform.repeat(STEP_ROWS, 1, 1), rows)
            decoded = slots.decode_step(torch.cat([codes, codes[:, :4]], dim=1), rows)
            outputs.append((codes.clone(), decoded.clone()))
        for row in rows:
            slots.release(row)
    assert outputs[2][1].ne(0).any()
    for first, second in zip(outputs[:3], outputs[3:], strict=True):
        assert torch.equal(first[0], second[0])
        assert torch.equal(first[1], second[1])
