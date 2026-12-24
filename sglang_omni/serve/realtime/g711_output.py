# SPDX-License-Identifier: Apache-2.0
"""Convert streaming PCM16 replies to narrowband G.711."""

import numpy as np
from scipy.signal import firwin, lfilter

from sglang_omni.serve.realtime.constants import (
    G711_AUDIO_FORMATS,
    G711_OUTPUT_PCM_SAMPLE_RATES_HZ,
    G711_SAMPLE_RATE_HZ,
)

ALAW_SEGMENT_ENDS = (31, 63, 127, 255, 511, 1023, 2047, 4095)
ULAW_SEGMENT_ENDS = (63, 127, 255, 511, 1023, 2047, 4095, 8191)
LOWPASS_CUTOFF_HZ = 3400
LOWPASS_TAPS = 97


def encode_pcm16_samples(samples: np.ndarray, audio_format: str) -> bytes:
    """Compand signed PCM16 samples into one G.711 byte per sample."""
    if audio_format == "g711_alaw":
        scaled_samples = samples.astype(np.int32) >> 3
        negative = scaled_samples < 0
        magnitude = np.where(negative, -scaled_samples - 1, scaled_samples)
        segments = np.searchsorted(ALAW_SEGMENT_ENDS, magnitude)
        mantissa = (magnitude >> np.maximum(1, segments)) & 15
        mask = np.where(negative, 0x55, 0xD5)
    elif audio_format == "g711_ulaw":
        scaled_samples = samples.astype(np.int32) >> 2
        negative = scaled_samples < 0
        magnitude = np.minimum(np.abs(scaled_samples), 8159) + 33
        segments = np.searchsorted(ULAW_SEGMENT_ENDS, magnitude)
        mantissa = (magnitude >> (segments + 1)) & 15
        mask = np.where(negative, 0x7F, 0xFF)
    else:
        raise ValueError(f"Unsupported G.711 format: {audio_format}")
    code = np.minimum((segments << 4) | mantissa, 127) ^ mask
    return code.astype(np.uint8).tobytes()


class G711StreamEncoder:
    """Low-pass and decimate a reply with continuous filter and sample phase."""

    def __init__(self, audio_format: str, pcm_sample_rate_hz: int) -> None:
        if audio_format not in G711_AUDIO_FORMATS.values():
            raise ValueError(f"Unsupported G.711 format: {audio_format}")
        elif pcm_sample_rate_hz not in G711_OUTPUT_PCM_SAMPLE_RATES_HZ:
            raise ValueError(f"Unsupported G.711 source rate: {pcm_sample_rate_hz}")
        else:
            pass
        self.audio_format = audio_format
        self.decimation = pcm_sample_rate_hz // G711_SAMPLE_RATE_HZ
        self.filter_coefficients = firwin(
            LOWPASS_TAPS, LOWPASS_CUTOFF_HZ, fs=pcm_sample_rate_hz
        )
        self.filter_history = np.zeros(LOWPASS_TAPS - 1)
        self.next_sample_offset = 0

    def encode(self, pcm: bytes) -> bytes:
        if not pcm:
            return b""
        else:
            pass
        samples = np.frombuffer(pcm, dtype="<i2")
        filtered_samples, self.filter_history = lfilter(
            self.filter_coefficients, [1.0], samples, zi=self.filter_history
        )
        narrowband_samples = filtered_samples[
            self.next_sample_offset :: self.decimation
        ]
        self.next_sample_offset = (
            self.next_sample_offset - len(samples)
        ) % self.decimation
        pcm16_samples = np.clip(np.rint(narrowband_samples), -32768, 32767).astype(
            np.int16
        )
        return encode_pcm16_samples(pcm16_samples, self.audio_format)
