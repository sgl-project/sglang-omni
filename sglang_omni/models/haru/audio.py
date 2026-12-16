# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/audio.py in haru-speech 0.1.1.
"""Decode the voice reference of a conversation."""

from __future__ import annotations

import io
import math

import numpy as np
import soundfile
from scipy.signal import resample_poly

SILENCE_DBFS = -45.0
SILENCE_MARGIN_SECONDS = 0.2
RMS_WINDOWS_PER_SECOND = 50


def decode_voice_reference(reference_wav: bytes, sample_rate: int) -> np.ndarray:
    """Mono float32 samples at sample_rate, without the leading and trailing silence."""
    channel_samples, source_rate = soundfile.read(
        io.BytesIO(reference_wav), dtype="float32", always_2d=True
    )
    waveform = channel_samples.mean(axis=1)
    if source_rate != sample_rate:
        common_rate = math.gcd(source_rate, sample_rate)
        waveform = resample_poly(
            waveform, sample_rate // common_rate, source_rate // common_rate
        )
    else:
        pass
    waveform = waveform.astype(np.float32)

    window_samples = sample_rate // RMS_WINDOWS_PER_SECOND
    window_count = waveform.shape[0] // window_samples
    if window_count == 0:
        return waveform
    else:
        pass
    windows = waveform[: window_count * window_samples].reshape(
        window_count, window_samples
    )
    window_rms = np.sqrt(np.mean(windows**2, axis=1) + 1e-12)
    voiced_windows = np.flatnonzero(20.0 * np.log10(window_rms) > SILENCE_DBFS)
    if voiced_windows.size == 0:
        return waveform[:0]
    else:
        margin_samples = int(SILENCE_MARGIN_SECONDS * sample_rate)
        start_sample = max(0, int(voiced_windows[0]) * window_samples - margin_samples)
        end_sample = (int(voiced_windows[-1]) + 1) * window_samples + margin_samples
        return waveform[start_sample:end_sample]
