# SPDX-License-Identifier: Apache-2.0
"""Pre-LM encoder service of Cohere ASR v2 on the CPU path (no device stream)."""

from __future__ import annotations

import pytest
import torch
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
from sglang.srt.multimodal.modality import MultimodalInputFormat
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    CohereAsrFeatureExtractor,
)

from sglang_omni.models.cohere_asr_v2.encoder_cuda_graph import (
    CohereAsrV2EncoderCudaGraphRunner,
)
from sglang_omni.models.cohere_asr_v2.encoder_service import (
    CohereAsrV2PreLMEncoderService,
)
from sglang_omni.models.cohere_asr_v2.mel_features import (
    CohereAsrV2MelFrontend,
    dither_noise,
    dithered_waveform,
    mel_frame_count,
)
from sglang_omni.models.cohere_asr_v2.resample import (
    CohereAsrV2Resampler,
    resampled_length,
)
from sglang_omni.platforms import current_platform
from tests.unit_test.fixtures.cohere_asr_v2 import tiny_audio_model

RESULT_TIMEOUT_S = 60.0
SAMPLE_RATE = 16000


def audio_item(mel_frames: int, mel_bins: int) -> MultimodalDataItem:
    return MultimodalDataItem(
        modality=Modality.AUDIO, feature=torch.randn(1, mel_frames, mel_bins)
    )


@pytest.fixture
def model():
    torch.manual_seed(0)
    return tiny_audio_model()


def test_submitted_clips_get_the_encoder_states_inline_prefill_would_compute(
    model,
) -> None:
    service = CohereAsrV2PreLMEncoderService(
        model, max_batch_size=4, max_batch_wait_ms=0.0
    )
    try:
        mel_bins = model.config.encoder_config.num_mel_bins
        item = audio_item(37, mel_bins)
        features = item.feature[0].clone()
        states = service.submit(item).result(timeout=RESULT_TIMEOUT_S)
        with torch.inference_mode():
            expected = model.encode_audio([features])[0]
        torch.testing.assert_close(states, expected)
        assert item.precomputed_embeddings is states
        assert item.feature is None
        assert item.format == MultimodalInputFormat.PRECOMPUTED_EMBEDDING
    finally:
        service.close()


def test_a_bad_clip_fails_only_its_own_request(model) -> None:
    """A batch that fails is retried clip by clip, so the other requests in it still get states."""
    service = CohereAsrV2PreLMEncoderService(
        model, max_batch_size=4, max_batch_wait_ms=500.0
    )
    try:
        mel_bins = model.config.encoder_config.num_mel_bins
        good = [audio_item(25, mel_bins), audio_item(40, mel_bins)]
        bad = audio_item(30, mel_bins + 1)
        futures = [service.submit(item) for item in (good[0], bad, good[1])]
        assert futures[0].result(timeout=RESULT_TIMEOUT_S).shape[-1] == 32
        assert futures[2].result(timeout=RESULT_TIMEOUT_S).shape[-1] == 32
        with pytest.raises(RuntimeError):
            futures[1].result(timeout=RESULT_TIMEOUT_S)
    finally:
        service.close()


def test_a_closed_service_refuses_new_clips(model) -> None:
    service = CohereAsrV2PreLMEncoderService(
        model, max_batch_size=4, max_batch_wait_ms=0.0
    )
    service.close()
    with pytest.raises(RuntimeError, match="closed"):
        service.submit(audio_item(10, model.config.encoder_config.num_mel_bins))


def waveform_items(
    extractor: CohereAsrFeatureExtractor,
) -> list[MultimodalDataItem]:
    """Two dithered 16 kHz clips and a 24 kHz clip whose dither is added after resampling."""
    generator = torch.Generator().manual_seed(1)
    items = [
        MultimodalDataItem(
            modality=Modality.AUDIO,
            feature=dithered_waveform(
                extractor, 0.1 * torch.randn(num_samples, generator=generator)
            )[None],
            model_specific_data={"audio_sample_rate": SAMPLE_RATE},
        )
        for num_samples in (21_000, 3_700)
    ]
    source_samples = 9_001
    items.append(
        MultimodalDataItem(
            modality=Modality.AUDIO,
            feature=0.1 * torch.randn(1, source_samples, generator=generator),
            model_specific_data={
                "audio_sample_rate": 24000,
                "audio_dither": dither_noise(
                    extractor, resampled_length(source_samples, 24000, SAMPLE_RATE)
                ),
            },
        )
    )
    return items


def test_waveform_clips_of_an_eager_bucket_encode_as_without_waveform_graphs(
    model,
) -> None:
    """With the log-mel frontend in the encoder graphs, clips whose bucket stays eager get the states the plain device frontend gives.

    On CPU no FFT plan cache can keep a captured plan, so the waveform bucket stays eager and its features are padded to the bucket's width before the eager encoder.
    """
    extractor = CohereAsrFeatureExtractor(
        feature_size=16, max_audio_clip_s=35, overlap_chunk_second=5
    )
    model.mel_frontend = CohereAsrV2MelFrontend(extractor, torch.device("cpu"))
    model.resampler = CohereAsrV2Resampler(torch.device("cpu"), SAMPLE_RATE)
    runner = CohereAsrV2EncoderCudaGraphRunner(
        model.encoder,
        model.encoder_bridge,
        graph_backend=current_platform.get_device_graph_backend(torch.device("cpu")),
        max_batch_size=4,
        max_mel_frames=2048,
        mel_frontend=model.mel_frontend,
    )
    frame_counts = [
        mel_frame_count(extractor, num_samples)
        for num_samples in (21_000, 3_700, 6_001)
    ]
    # The mel-feature graph for this bucket stays eager too: CPU captures none.
    runner.eager_buckets.add(runner.bucket(len(frame_counts), max(frame_counts)))
    states: dict[str, list[torch.Tensor]] = {}
    for name, graph_runner in (("plain", None), ("waveform_graphs", runner)):
        model.encoder_graph_runner = graph_runner
        service = CohereAsrV2PreLMEncoderService(
            model, max_batch_size=3, max_batch_wait_ms=RESULT_TIMEOUT_S * 1000
        )
        try:
            futures = [service.submit(item) for item in waveform_items(extractor)]
            states[name] = [
                future.result(timeout=RESULT_TIMEOUT_S) for future in futures
            ]
        finally:
            service.close()
    assert runner.waveform_eager_buckets == {(4, 256)}
    for plain, graphed in zip(states["plain"], states["waveform_graphs"]):
        assert torch.equal(graphed, plain)
