# SPDX-License-Identifier: Apache-2.0

import numpy as np

from sglang_omni.models.liveact.tempo import tempo

RATE_HZ = 16000


def test_tempo_shortens_the_audio_by_its_factor():
    for size in (3000, 44000, 44001):
        audio = np.random.default_rng(size).standard_normal(size).astype(np.float32)
        assert tempo(0.1 * audio, RATE_HZ, 1.25).size == int(size / 1.25 + 0.5)


def test_tempo_keeps_the_pitch():
    t = np.arange(44000) / RATE_HZ
    out = tempo(0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32), RATE_HZ, 1.25)
    spectrum = np.abs(np.fft.rfft(out * np.hanning(out.size)))
    assert abs(np.argmax(spectrum) * RATE_HZ / out.size - 440) < 5


def test_the_first_segment_passes_through_and_full_scale_clips():
    audio = 2 * np.random.default_rng(0).standard_normal(44000).astype(np.float32)
    out = tempo(audio, RATE_HZ, 1.25)
    # Note (Junnan Li): SoX's first segment is the input from its start, past half a search window of silence it prepends; 82 ms at 16 kHz less a 12 ms overlap.
    assert np.array_equal(out[:1120], np.clip(audio[:1120], -1, 1))
    assert np.abs(out).max() <= 1


def test_silence_stays_silent():
    assert not tempo(np.zeros(44000, dtype=np.float32), RATE_HZ, 1.25).any()
