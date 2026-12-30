# SPDX-License-Identifier: Apache-2.0
"""AmphionLive speaker selection across sessions."""

import base64
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import soundfile as sf
import torch

from sglang_omni.models.amphionlive.talker_utils import SPEAKER_SAMPLE_RATE_HZ
from sglang_omni.models.amphionlive.talker_voice import AmphionLiveVoiceCache
from sglang_omni.models.dots_tts.codec import DotsReferenceEncoder


@pytest.fixture
def voices(tmp_path: Path) -> Iterator[AmphionLiveVoiceCache]:
    codec = Mock(sample_rate=SPEAKER_SAMPLE_RATE_HZ, patch_size=4, latent_dim=64)
    codec.encode_speaker_waveform.side_effect = (
        lambda waveform, sample_rate_hz: waveform
    )
    encoder = DotsReferenceEncoder(codec, model_id="test")
    yield AmphionLiveVoiceCache(encoder, voices_dir=tmp_path)
    encoder.close()


def test_voice_replaced_during_lookup_does_not_change_identical_copy(
    voices: AmphionLiveVoiceCache, tmp_path: Path
) -> None:
    """Replacing a packaged WAV during a cache miss must not change another voice backed by the original bytes."""
    voice = tmp_path / "serena.wav"
    backup = tmp_path / "backup.wav"
    update = tmp_path / "update.wav"
    sf.write(voice, [0.25], SPEAKER_SAMPLE_RATE_HZ)
    backup.write_bytes(voice.read_bytes())
    sf.write(update, [-0.5], SPEAKER_SAMPLE_RATE_HZ)

    speaker_cache = voices.reference_encoder.speaker_cache
    lookup = speaker_cache.get

    def replace_on_miss(reference_key: str) -> None:
        assert lookup(reference_key) is None
        update.replace(voice)

    with patch.object(speaker_cache, "get", replace_on_miss):
        original = voices.get_speaker_embedding("serena")
    with patch.object(sf, "read", wraps=sf.read) as decode:
        assert voices.get_speaker_embedding("backup").item() == 0.25
        decode.assert_not_called()
    assert original.item() == 0.25
    assert voices.get_speaker_embedding("serena").item() == -0.5


def test_pcm_clone_reuses_embedding_across_encodings(
    voices: AmphionLiveVoiceCache,
) -> None:
    """Raw and base64 samples select the same voice independently of the packaged voice name."""
    samples = np.full(2 * SPEAKER_SAMPLE_RATE_HZ, 8192, dtype="<i2").tobytes()
    codec = voices.reference_encoder.codec
    with patch.object(
        codec, "encode_speaker_waveform", wraps=codec.encode_speaker_waveform
    ) as encode:
        first = voices.get_speaker_embedding("first", samples)
        second = voices.get_speaker_embedding(
            "second", base64.b64encode(samples).decode()
        )
        encode.assert_called_once()
    assert first[0].item() == 0.25
    torch.testing.assert_close(first, second)
