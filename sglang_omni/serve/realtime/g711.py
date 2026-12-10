# SPDX-License-Identifier: Apache-2.0
"""G.711 narrowband decoding for realtime audio input."""

from __future__ import annotations

import numpy as np

G711_FORMATS = frozenset({"g711_ulaw", "g711_alaw"})


def ulaw_code_to_pcm16(code: int) -> int:
    value = (~code) & 0xFF
    sign = value & 0x80
    exponent = (value >> 4) & 0x07
    mantissa = value & 0x0F
    sample = ((mantissa << 3) + 0x84) << exponent
    sample -= 0x84
    return -sample if sign else sample


def alaw_code_to_pcm16(code: int) -> int:
    value = code ^ 0x55
    sign = value & 0x80
    exponent = (value >> 4) & 0x07
    mantissa = value & 0x0F
    if exponent == 0:
        sample = (mantissa << 4) + 8
    else:
        sample = ((mantissa << 4) + 0x108) << (exponent - 1)
    return sample if sign else -sample


ULAW_PCM16_TABLE = np.array(
    [ulaw_code_to_pcm16(code) for code in range(256)], dtype=np.int16
)
ALAW_PCM16_TABLE = np.array(
    [alaw_code_to_pcm16(code) for code in range(256)], dtype=np.int16
)


class G711StreamDecoder:
    """Decode G.711 8 kHz bytes into PCM16 at 16 kHz.

    The 2x upsample inserts the midpoint before each input sample and carries
    the previous sample across chunks, so chunk boundaries do not click.
    """

    def __init__(self, audio_format: str) -> None:
        if not is_g711(audio_format):
            raise ValueError(f"Unsupported G.711 format: {audio_format}")
        else:
            pass
        self.pcm16_table = (
            ULAW_PCM16_TABLE if audio_format == "g711_ulaw" else ALAW_PCM16_TABLE
        )
        self.previous_sample: int | None = None

    def decode(self, payload: bytes) -> bytes:
        if not payload:
            return b""
        else:
            pass
        samples = self.pcm16_table[np.frombuffer(payload, dtype=np.uint8)]
        previous_sample = (
            samples[0] if self.previous_sample is None else self.previous_sample
        )
        joined = np.concatenate((np.array([previous_sample], dtype=np.int16), samples))
        output = np.empty(samples.size * 2, dtype="<i2")
        output[0::2] = (joined[:-1].astype(np.int32) + joined[1:]) // 2
        output[1::2] = samples
        self.previous_sample = int(samples[-1])
        return output.tobytes()


def is_g711(audio_format: str) -> bool:
    return audio_format in G711_FORMATS


__all__ = ["G711StreamDecoder", "is_g711"]
