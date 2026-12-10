# SPDX-License-Identifier: Apache-2.0
"""Bucketed encoder CUDA graphs of Cohere ASR v2: CPU bucket rules plus CUDA graph-vs-eager parity."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch

from sglang_omni.models.cohere_asr_v2.encoder_cuda_graph import (
    MEL_FRAME_BUCKET,
    CohereAsrV2EncoderCudaGraphRunner,
)
from sglang_omni.platforms import current_platform
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.fixtures.cohere_asr_v2 import tiny_audio_model

MAX_MEL_FRAMES = 3 * MEL_FRAME_BUCKET + 10


def runner_for(model, device: torch.device) -> CohereAsrV2EncoderCudaGraphRunner:
    return CohereAsrV2EncoderCudaGraphRunner(
        model.encoder,
        model.encoder_bridge,
        graph_backend=current_platform.get_device_graph_backend(device),
        max_batch_size=4,
        max_mel_frames=MAX_MEL_FRAMES,
    )


@pytest.mark.parametrize(
    ("batch_size", "mel_frames", "bucket"),
    [
        (1, 1, (1, MEL_FRAME_BUCKET)),
        (3, MEL_FRAME_BUCKET + 1, (4, 2 * MEL_FRAME_BUCKET)),
        (4, MAX_MEL_FRAMES, (4, 4 * MEL_FRAME_BUCKET)),
        # Past the batch cap or the longest chunk the route sends: run eager.
        (5, 10, None),
        (1, MAX_MEL_FRAMES + 1, None),
    ],
)
def test_batches_pad_up_to_the_smallest_fitting_bucket(
    batch_size: int, mel_frames: int, bucket: tuple[int, int] | None
) -> None:
    runner = runner_for(tiny_audio_model(), torch.device("cpu"))
    assert runner.bucket(batch_size, mel_frames) == bucket


@pytest.fixture(autouse=True)
def full_precision_kernels() -> Iterator[None]:
    """Graph and eager pad to different lengths, so TF32 kernel choices would differ between them."""
    previous = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous


def graph_model():
    require_cuda()
    torch.manual_seed(0)
    return tiny_audio_model().to("cuda")


@pytest.mark.accelerator
def test_graph_replay_matches_eager_across_buckets() -> None:
    """A later, shorter batch in a bucket must not see the earlier batch's padding or lengths."""
    model = graph_model()
    mel_bins = model.config.encoder_config.num_mel_bins
    batches = [
        [torch.randn(length, mel_bins) for length in (300, 41, 177)],
        [torch.randn(length, mel_bins) for length in (90, 12)],
        [torch.randn(30, mel_bins)],
    ]
    runner = runner_for(model, torch.device("cuda"))
    with torch.inference_mode():
        for clips in batches:
            model.encoder_graph_runner = None
            eager = model.encode_audio(clips)
            model.encoder_graph_runner = runner
            graphed = model.encode_audio(clips)
            for eager_states, graph_states in zip(eager, graphed):
                torch.testing.assert_close(graph_states, eager_states)
    assert set(runner.graphs) == {
        (4, 2 * MEL_FRAME_BUCKET),
        (2, MEL_FRAME_BUCKET),
        (1, MEL_FRAME_BUCKET),
    }


@pytest.mark.accelerator
def test_batches_outside_every_bucket_fall_back_to_eager() -> None:
    model = graph_model()
    mel_bins = model.config.encoder_config.num_mel_bins
    clips = [torch.randn(MAX_MEL_FRAMES + 5, mel_bins)]
    runner = runner_for(model, torch.device("cuda"))
    with torch.inference_mode():
        model.encoder_graph_runner = None
        eager = model.encode_audio(clips)
        model.encoder_graph_runner = runner
        fallback = model.encode_audio(clips)
    torch.testing.assert_close(fallback[0], eager[0])
    assert runner.graphs == {}
