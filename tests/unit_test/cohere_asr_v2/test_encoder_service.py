# SPDX-License-Identifier: Apache-2.0
"""Pre-LM encoder service of Cohere ASR v2 on the CPU path (no device stream)."""

from __future__ import annotations

import pytest
import torch
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
from sglang.srt.multimodal.modality import MultimodalInputFormat

from sglang_omni.models.cohere_asr_v2.encoder_service import (
    CohereAsrV2PreLMEncoderService,
)
from tests.unit_test.fixtures.cohere_asr_v2 import tiny_audio_model

RESULT_TIMEOUT_S = 60.0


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
