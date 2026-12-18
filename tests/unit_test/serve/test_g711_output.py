# SPDX-License-Identifier: Apache-2.0
"""Verify G.711 codewords and the streaming decimator."""

import numpy as np
import pytest

from sglang_omni.serve.realtime.g711 import G711StreamDecoder
from sglang_omni.serve.realtime.g711_output import (
    G711StreamEncoder,
    encode_pcm16_samples,
)


@pytest.mark.parametrize(
    ("audio_format", "codewords"),
    [
        ("g711_alaw", [42, 125, 85, 213, 213, 252, 170]),
        ("g711_ulaw", [0, 82, 126, 255, 255, 210, 128]),
    ],
)
def test_g711_uses_standard_codewords(audio_format: str, codewords: list[int]) -> None:
    samples = np.array([-32768, -800, -1, 0, 1, 800, 32767], dtype=np.int16)
    assert encode_pcm16_samples(samples, audio_format) == bytes(codewords)


@pytest.mark.parametrize("audio_format", ["g711_alaw", "g711_ulaw"])
@pytest.mark.parametrize("sample_rate_hz", [16000, 24000])
def test_g711_encoder_keeps_filter_history_and_phase(
    audio_format: str, sample_rate_hz: int
) -> None:
    sample_indexes = np.arange(1205)
    samples = (
        12000 * np.sin(2 * np.pi * 997 * sample_indexes / sample_rate_hz)
    ).astype("<i2")
    expected = G711StreamEncoder(audio_format, sample_rate_hz).encode(samples.tobytes())
    encoder = G711StreamEncoder(audio_format, sample_rate_hz)
    packets = np.split(samples, [1, 2, 48, 370, 399, 802])
    assert b"".join(encoder.encode(packet.tobytes()) for packet in packets) == expected
    ratio = sample_rate_hz // 8000
    assert len(expected) == (len(samples) + ratio - 1) // ratio


def test_g711_downsample_rejects_audio_above_nyquist() -> None:
    sample_rate_hz = 24000
    sample_indexes = np.arange(2400)
    high_tone = (
        16000 * np.sin(2 * np.pi * 6000 * sample_indexes / sample_rate_hz)
    ).astype("<i2")
    encoded = G711StreamEncoder("g711_alaw", sample_rate_hz).encode(high_tone.tobytes())
    decoded = np.frombuffer(G711StreamDecoder("g711_alaw").decode(encoded), dtype="<i2")
    assert np.abs(decoded[200:]).max() < 200
