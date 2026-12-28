# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
from sglang.srt.multimodal.modality import MultimodalInputFormat

from sglang_omni.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    CohereAsrV2EncoderConfig,
)
from sglang_omni.models.cohere_asr_v2.encoder import CohereAsrV2Encoder
from sglang_omni.models.cohere_asr_v2.encoder_service import (
    CohereAsrV2PreLMEncoderService,
)
from sglang_omni.models.cohere_asr_v2.sglang_model import (
    CohereAsrV2ForConditionalGeneration,
)
from tests.unit_test.fixtures.accelerator import require_device_streams

MEL_BINS = 8


def tiny_model(device: torch.device) -> CohereAsrV2ForConditionalGeneration:
    config = CohereAsrV2EncoderConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        subsampling_conv_channels=4,
        num_mel_bins=MEL_BINS,
    )
    model = object.__new__(CohereAsrV2ForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(encoder_config=config)
    model.encoder = CohereAsrV2Encoder(config)
    model.encoder_bridge = torch.nn.Linear(16, 8, bias=False)
    model.encoder_graph_runner = None
    model.mel_frontend = None
    return model.eval().to(device)


def test_encoded_clips_retain_only_their_own_frames() -> None:
    """A short clip kept every other clip's padded encoder states alive."""
    model = tiny_model(torch.device("cpu"))
    mel_features = [torch.randn(frame_count, MEL_BINS) for frame_count in (40, 96)]
    clips = [
        MultimodalDataItem(modality=Modality.AUDIO, feature=mel[None])
        for mel in mel_features
    ]
    with torch.inference_mode():
        expected = model.encode_audio(mel_features)
    service = CohereAsrV2PreLMEncoderService(
        model, max_batch_size=len(clips), max_batch_wait_ms=0
    )
    try:
        embeddings = service.execute_batch(clips)
    finally:
        service.close()

    for clip, embedding, reference in zip(clips, embeddings, expected, strict=True):
        assert clip.precomputed_embeddings is embedding
        torch.testing.assert_close(embedding, reference)
        assert embedding.untyped_storage().nbytes() == embedding.nbytes


@pytest.mark.accelerator
def test_device_stream_attaches_the_encoded_clip() -> None:
    device = require_device_streams()
    torch.manual_seed(0)
    model = tiny_model(device)
    mel = torch.randn(40, MEL_BINS)
    item = MultimodalDataItem(modality=Modality.AUDIO, feature=mel[None])
    service = CohereAsrV2PreLMEncoderService(
        model,
        max_batch_size=1,
        max_batch_wait_ms=0,
    )
    try:
        assert service.stream is not None
        assert service.consumer_stream == torch.get_device_module(
            device
        ).current_stream(device)
        embedding = service.submit(item).result(timeout=60)
    finally:
        service.close()
    with torch.inference_mode():
        expected = model.encode_audio([mel])[0]
    assert item.precomputed_embeddings is embedding
    assert item.format == MultimodalInputFormat.PRECOMPUTED_EMBEDDING
    assert item.feature is None
    assert embedding.device == device
    torch.testing.assert_close(embedding, expected)
