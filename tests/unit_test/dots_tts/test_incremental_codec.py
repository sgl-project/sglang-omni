# SPDX-License-Identifier: Apache-2.0
"""Incremental streaming against the unmodified AudioVAE window decoder."""

from __future__ import annotations

import pytest
import torch

from sglang_omni.models.dots_tts.compat import import_dots_tts
from sglang_omni.models.dots_tts.incremental_codec_cuda_graph import (
    GRAPH_CAPTURE_DEVICE_TYPES,
    IncrementalCodecRunner,
)
from sglang_omni.models.dots_tts.vocoder_slot_pool import DotsVocoderSlotPool
from sglang_omni.scheduling.streaming_vocoder import vocoder_decode_stream_priority
from tests.unit_test.fixtures.accelerator import require_device_streams

import_dots_tts()

from dots_tts.modules.vocoder.bigvgan import AudioVAE
from dots_tts.modules.vocoder.config import AudioVAEConfig
from dots_tts.modules.vocoder.vocoder_inference import VocoderInference


@pytest.fixture
def inference() -> VocoderInference:
    torch.manual_seed(123)
    model = AudioVAE(
        AudioVAEConfig(
            upsample_rates=[4, 2],
            upsample_kernel_sizes=[8, 4],
            upsample_initial_channel=16,
            resblock_kernel_sizes=[3, 5],
            resblock_dilation_sizes=[[1, 2, 3], [1, 2, 3]],
            downsample_rates=[2, 4],
            downsample_channels=[12, 16, 16],
            latent_dim=4,
            causal=True,
            mi_num_layers=2,
        )
    ).eval()
    model.remove_weight_norm()
    return VocoderInference(model)


def make_pool(inference: VocoderInference, slots: int = 2) -> DotsVocoderSlotPool:
    return DotsVocoderSlotPool(inference, num_slots=slots, chunk_size=8, latent_dim=4)


@pytest.mark.parametrize("slots", [1, 2])
def test_incremental_stream_matches_window(
    inference: VocoderInference, slots: int
) -> None:
    reference = make_pool(inference, slots)
    pool = make_pool(inference, slots)
    pool.enable_incremental(step_batch_max=4, patch_size=2)
    assert pool.incremental is not None
    assert pool.arena is not None
    pool.incremental.validate(slots)
    for _ in range(slots):
        assert pool.acquire() == reference.acquire()

    def compare(active: list[int], frames: int) -> None:
        patches = {slot: torch.randn(1, frames, 4) for slot in active}
        expected, actual = reference.step(patches), pool.step(patches)
        for slot in active:
            torch.testing.assert_close(actual[slot], expected[slot])
        torch.testing.assert_close(pool.lstm_h, reference.lstm_h)
        torch.testing.assert_close(pool.lstm_c, reference.lstm_c)
        assert pool.emitted_frames == reference.emitted_frames

    threshold = pool.incremental.decoder.warm_frames
    while pool.total_frames[0] < threshold - 1:
        compare([0], min(8, threshold - 1 - pool.total_frames[0]))
    compare([0], 1)
    cold_window = pool.window[0].clone()
    for step in range(6):
        compare(list(reversed(range(slots))) if step % 2 else list(range(slots)), 8)
    compare([0], 3)
    torch.testing.assert_close(pool.window[0], cold_window)
    for slot in range(slots):
        torch.testing.assert_close(pool.flush(slot), reference.flush(slot))
        assert pool.flush(slot).numel() == 0
        assert pool.emitted_frames[slot] == pool.total_frames[slot]


def test_abort_and_reuse_discard_history(inference: VocoderInference) -> None:
    pool = make_pool(inference, 1)
    pool.enable_incremental(4, patch_size=2)
    slot = pool.acquire()
    assert pool.incremental is not None
    while pool.total_frames[slot] < pool.incremental.decoder.warm_frames:
        pool.step({slot: torch.randn(1, 8, 4)})
    pool.release(slot)
    pool.release(slot)
    with pytest.raises(RuntimeError, match="free slot"):
        pool.flush(slot)
    assert pool.acquire() == slot
    assert pool.arena is not None
    assert not pool.arena.rows.any()
    fresh = make_pool(inference, 1)
    fresh.acquire()
    patches = {slot: torch.randn(1, 1, 4)}
    assert pool.step(patches)[slot].numel() == fresh.step(patches)[slot].numel() == 0
    torch.testing.assert_close(pool.flush(slot), fresh.flush(slot))


def test_geometry_mismatch_keeps_window_decoder(inference: VocoderInference) -> None:
    pool = make_pool(inference)
    inference.vocoder.decoder.conv_pre.padding_mode = "replicate"
    pool.enable_incremental(4, patch_size=2)
    assert pool.arena is None and pool.incremental is None
    slot = pool.acquire()
    assert pool.step({slot: torch.randn(1, 8, 4)})[slot].shape[-1] == 6 * pool.hop_size


def test_failed_mixed_step_publishes_neither_group(
    inference: VocoderInference, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = make_pool(inference)
    pool.enable_incremental(2, patch_size=2)
    assert pool.incremental is not None and pool.arena is not None
    warm, cold = pool.acquire(), pool.acquire()
    while pool.total_frames[warm] < pool.incremental.decoder.warm_frames:
        pool.step({warm: torch.randn(1, 8, 4)})
    rows, windows = pool.arena.rows.clone(), pool.window.clone()
    total, emitted = pool.total_frames.copy(), pool.emitted_frames.copy()

    def fail(frames: torch.Tensor, history: torch.Tensor) -> None:
        raise RuntimeError("warm decode failed")

    monkeypatch.setattr(pool.incremental, "run", fail)
    with pytest.raises(RuntimeError, match="warm decode failed"):
        pool.step({cold: torch.randn(1, 8, 4), warm: torch.randn(1, 8, 4)})
    torch.testing.assert_close(pool.arena.rows, rows)
    torch.testing.assert_close(pool.window, windows)
    assert pool.total_frames == total
    assert pool.emitted_frames == emitted


@pytest.mark.parametrize("corrupt", ["audio", "state"])
def test_startup_rejects_swapped_output_rows(
    inference: VocoderInference, monkeypatch: pytest.MonkeyPatch, corrupt: str
) -> None:
    pool = make_pool(inference)
    pool.enable_incremental(2, patch_size=2)
    assert pool.incremental is not None
    run = pool.incremental.run

    def swap_rows(
        frames: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        audio, updated = run(frames, history)
        return (
            (audio.flip(0), updated) if corrupt == "audio" else (audio, updated.flip(0))
        )

    monkeypatch.setattr(pool.incremental, "run", swap_rows)
    with pytest.raises(AssertionError):
        pool.incremental.validate(2)


@pytest.mark.accelerator
@pytest.mark.parametrize("slots", [1, 3])
def test_warm_graphs_are_limited_to_reachable_batches(
    inference: VocoderInference, slots: int
) -> None:
    device = require_device_streams(GRAPH_CAPTURE_DEVICE_TYPES)
    inference.vocoder.to(device)
    pool = make_pool(inference, slots)
    pool.enable_incremental(step_batch_max=2, patch_size=2)
    assert pool.incremental is not None
    runner = pool.incremental
    maximum = min(2, slots)
    assert all(batch <= maximum for batch, _ in runner.cold_graphs)
    assert all(batch <= maximum for batch, _ in runner.warm_graphs)
    assert (1, runner.decoder.lookahead) in runner.warm_graphs
    assert (1, 6) in runner.warm_graphs and (2, 6) not in runner.warm_graphs
    assert (maximum, 4) in runner.cold_graphs
    assert (maximum, 8) in runner.warm_graphs
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        for batch in range(1, maximum + 1):
            runner.validate(batch)
        reference = make_pool(inference, slots)
        for _ in range(maximum):
            assert pool.acquire() == reference.acquire()
        for length in [2, 2] + [8] * ((runner.decoder.warm_frames + 7) // 8 + 1) + [6]:
            active = [0] if length == 6 else list(reversed(range(maximum)))
            patches = {
                slot: torch.randn(1, length, 4, device=device) for slot in active
            }
            expected, actual = reference.step(patches), pool.step(patches)
            for slot in active:
                torch.testing.assert_close(
                    actual[slot], expected[slot], atol=1e-4, rtol=1e-4
                )
        torch.testing.assert_close(
            pool.flush(0), reference.flush(0), atol=1e-4, rtol=1e-4
        )


@pytest.mark.accelerator
def test_incremental_graph_replays_on_decode_stream(
    inference: VocoderInference,
) -> None:
    device = require_device_streams(GRAPH_CAPTURE_DEVICE_TYPES)
    device_module = torch.get_device_module(device)
    inference.vocoder.to(device)
    pool = make_pool(inference)
    pool.enable_incremental(step_batch_max=2, patch_size=2)
    assert pool.incremental is not None and pool.incremental.graph_count > 0
    stream = device_module.Stream(
        priority=vocoder_decode_stream_priority(device_module)
    )
    stream.wait_stream(device_module.current_stream())

    with (
        device_module.stream(stream),
        torch.backends.cudnn.flags(enabled=True, allow_tf32=False),
    ):
        pool.incremental.validate(2)


@pytest.mark.parametrize(("slots", "limit"), [(1, 1), (3, 2)])
def test_capture_never_indexes_past_pool(
    inference: VocoderInference, monkeypatch: pytest.MonkeyPatch, slots: int, limit: int
) -> None:
    pool = make_pool(inference, slots)
    monkeypatch.setattr(
        DotsVocoderSlotPool, "device", property(lambda self: torch.device("cuda"))
    )
    batches = []
    monkeypatch.setattr(
        IncrementalCodecRunner, "capture", lambda self, count: batches.append(count)
    )
    pool.enable_incremental(step_batch_max=2, patch_size=2)
    assert batches == [limit]
