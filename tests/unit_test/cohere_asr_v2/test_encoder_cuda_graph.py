# SPDX-License-Identifier: Apache-2.0
"""Bucketed encoder CUDA graphs of Cohere ASR v2: CPU bucket rules and waveform input, plus CUDA graph-vs-eager parity."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    CohereAsrFeatureExtractor,
)

from sglang_omni.models.cohere_asr_v2.encoder_cuda_graph import (
    MEL_FRAME_BUCKET,
    CohereAsrV2EncoderCudaGraphRunner,
)
from sglang_omni.models.cohere_asr_v2.mel_features import (
    CohereAsrV2MelFrontend,
    dithered_waveform,
    mel_frame_count,
)
from sglang_omni.models.cohere_asr_v2.resample import CohereAsrV2Resampler
from sglang_omni.platforms import current_platform
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.fixtures.cohere_asr_v2 import tiny_audio_model

MAX_MEL_FRAMES = 3 * MEL_FRAME_BUCKET + 10
SAMPLE_RATE = 16000


def runner_for(
    model, device: torch.device, mel_frontend: CohereAsrV2MelFrontend | None = None
) -> CohereAsrV2EncoderCudaGraphRunner:
    return CohereAsrV2EncoderCudaGraphRunner(
        model.encoder,
        model.encoder_bridge,
        graph_backend=current_platform.get_device_graph_backend(device),
        max_batch_size=4,
        max_mel_frames=MAX_MEL_FRAMES,
        mel_frontend=mel_frontend,
    )


def tiny_extractor() -> CohereAsrFeatureExtractor:
    """The checkpoint's extractor with the tiny encoder's 16 mel bins."""
    return CohereAsrFeatureExtractor(
        feature_size=16, max_audio_clip_s=35, overlap_chunk_second=5
    )


def dithered_clips(
    extractor: CohereAsrFeatureExtractor, lengths: tuple[int, ...]
) -> list[torch.Tensor]:
    return [
        dithered_waveform(extractor, 0.1 * torch.randn(num_samples))
        for num_samples in lengths
    ]


def zero_padded_encoder_input(
    frontend: CohereAsrV2MelFrontend,
    clips: list[torch.Tensor],
    bucket: tuple[int, int],
    dtype: torch.dtype,
) -> torch.Tensor:
    """What the mel-feature graphs read: each clip's features in a zeroed bucket-sized buffer."""
    batch_bucket, mel_bucket = bucket
    encoder_input = torch.zeros(
        batch_bucket,
        mel_bucket,
        frontend.feature_extractor.feature_size,
        device=frontend.device,
        dtype=dtype,
    )
    for row, features in enumerate(frontend(clips)):
        encoder_input[row, : features.shape[0]] = features.to(dtype)
    return encoder_input


def test_waveform_buffer_width_holds_every_clip_of_its_mel_bucket() -> None:
    """The longest clip of at most mel_bucket frames is one sample shorter than the bucket's width."""
    extractor = CohereAsrFeatureExtractor(max_audio_clip_s=35, overlap_chunk_second=5)
    frontend = CohereAsrV2MelFrontend(extractor, torch.device("cpu"))
    for mel_bucket in range(MEL_FRAME_BUCKET, 15 * MEL_FRAME_BUCKET, MEL_FRAME_BUCKET):
        waveform_samples = frontend.waveform_samples(mel_bucket)
        assert mel_frame_count(extractor, waveform_samples - 1) == mel_bucket
        assert mel_frame_count(extractor, waveform_samples) > mel_bucket


def test_waveform_forward_matches_the_encoder_on_zero_padded_features() -> None:
    """Eager on CPU, the waveform graphs' forward after staging a batch encodes what the mel-feature graphs encode.

    The staged batch is shorter and smaller than an earlier one full of NaN, which stays in the buffer past each clip and in the padding row.
    """
    torch.manual_seed(0)
    model = tiny_audio_model()
    extractor = tiny_extractor()
    frontend = CohereAsrV2MelFrontend(extractor, torch.device("cpu"))
    runner = runner_for(model, torch.device("cpu"), frontend)
    stale = [torch.full((120_000,), float("nan")) for _ in range(4)]
    runner.stage_waveforms(stale, [mel_frame_count(extractor, 120_000)] * 4)
    clips = dithered_clips(extractor, (48_037, 6_600, 28_400))
    frame_counts = [mel_frame_count(extractor, clip.shape[0]) for clip in clips]
    bucket = runner.bucket(len(clips), max(frame_counts))
    runner.stage_waveforms(clips, frame_counts)
    with torch.no_grad():
        encoder_states = runner.waveform_project(*bucket)
        expected = runner.project(
            zero_padded_encoder_input(frontend, clips, bucket, runner.dtype),
            torch.tensor(frame_counts + [1] * (bucket[0] - len(clips))),
        )
    assert bucket == (4, 2 * MEL_FRAME_BUCKET)
    assert torch.equal(encoder_states, expected)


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


@pytest.mark.accelerator
def test_waveform_graph_replay_matches_the_eager_frontend_and_encoder() -> None:
    """Graphs with the log-mel frontend read the eager encoder input bit for bit and match its states.

    A later, shorter batch in a bucket must not see the earlier batch's samples, rows or lengths.
    """
    model = graph_model()
    extractor = tiny_extractor()
    device = torch.device("cuda")
    model.mel_frontend = CohereAsrV2MelFrontend(extractor, device)
    model.resampler = CohereAsrV2Resampler(device, SAMPLE_RATE)
    runner = runner_for(model, device, model.mel_frontend)
    batches = [(48_037, 6_600, 28_400), (14_400, 1_950), (41_700, 3_300, 900), (4_800,)]
    input_mismatches = 0
    with torch.inference_mode():
        for lengths in batches:
            clips = dithered_clips(extractor, lengths)
            sample_rates = [SAMPLE_RATE] * len(clips)
            dither_noises = [None] * len(clips)
            model.encoder_graph_runner = None
            eager = model.encode_audio(
                model.mel_features(clips, sample_rates, dither_noises)
            )
            model.encoder_graph_runner = runner
            graphed = model.encode_waveforms(clips, sample_rates, dither_noises)
            for eager_states, graph_states in zip(eager, graphed):
                torch.testing.assert_close(graph_states, eager_states)
            frame_counts = [mel_frame_count(extractor, length) for length in lengths]
            batch_bucket, mel_bucket = runner.bucket(len(clips), max(frame_counts))
            # The graph's own frontend kernels, run eagerly on the buffers it read.
            graph_input = model.mel_frontend.encoder_input(
                runner.waveforms[
                    :batch_bucket, : model.mel_frontend.waveform_samples(mel_bucket)
                ],
                *runner.waveform_lengths[:3, :batch_bucket],
                mel_bucket,
                runner.dtype,
            )
            expected_input = zero_padded_encoder_input(
                model.mel_frontend,
                [clip.to(device) for clip in clips],
                (batch_bucket, mel_bucket),
                runner.dtype,
            )
            input_mismatches += int(
                (
                    graph_input.view(torch.int32) != expected_input.view(torch.int32)
                ).sum()
            )
    assert input_mismatches == 0
    assert set(runner.waveform_graphs) == {
        (4, 2 * MEL_FRAME_BUCKET),
        (2, MEL_FRAME_BUCKET),
        (1, MEL_FRAME_BUCKET),
    }
    assert runner.graphs == {}


@pytest.mark.accelerator
def test_exact_fusions_keep_every_bit_eager_and_replayed() -> None:
    """The Triton rotary launch, folded macaron scale and once-per-forward masks change no bit.

    The fused encoder still captures into the mel-feature graphs and into the graphs that run the log-mel frontend first, and keeps every bit in both.
    """
    model = graph_model().to(torch.bfloat16)
    mel_bins = model.config.encoder_config.num_mel_bins
    extractor = tiny_extractor()
    device = torch.device("cuda")
    model.mel_frontend = CohereAsrV2MelFrontend(extractor, device)
    model.resampler = CohereAsrV2Resampler(device, SAMPLE_RATE)
    batches = [
        [torch.randn(length, mel_bins) for length in (300, 41, 177)],
        [torch.randn(30, mel_bins)],
    ]
    waveform_batches = [
        dithered_clips(extractor, lengths)
        for lengths in ((48_037, 6_600, 28_400), (4_800,))
    ]
    with torch.inference_mode():
        model.encoder_graph_runner = None
        plain = [model.encode_audio(clips) for clips in batches]
        model.encoder_graph_runner = runner_for(model, device, model.mel_frontend)
        plain += [model.encode_audio(clips) for clips in batches]
        plain += [
            model.encode_waveforms(
                clips, [SAMPLE_RATE] * len(clips), [None] * len(clips)
            )
            for clips in waveform_batches
        ]
        # 48 encoder frames cover the eager batches but not the 512 mel frame bucket, so both the table and the per-forward rotary path run.
        assert model.encoder.enable_exact_fusions(max_encoder_frames=48)
        model.encoder_graph_runner = None
        fused = [model.encode_audio(clips) for clips in batches]
        runner = runner_for(model, device, model.mel_frontend)
        model.encoder_graph_runner = runner
        fused += [model.encode_audio(clips) for clips in batches]
        fused += [
            model.encode_waveforms(
                clips, [SAMPLE_RATE] * len(clips), [None] * len(clips)
            )
            for clips in waveform_batches
        ]
    captured_buckets = {(4, 2 * MEL_FRAME_BUCKET), (1, MEL_FRAME_BUCKET)}
    assert set(runner.graphs) == captured_buckets
    assert set(runner.waveform_graphs) == captured_buckets
    for plain_states, fused_states in zip(plain, fused):
        for expected, actual in zip(plain_states, fused_states):
            assert torch.equal(actual, expected)
