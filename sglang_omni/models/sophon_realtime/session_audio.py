# SPDX-License-Identifier: Apache-2.0
"""Audio of a Sophon-Realtime Session: the energy VAD, the user's current utterance and audio message parts."""

from __future__ import annotations

import base64
import io
import wave
from dataclasses import dataclass, field

import numpy as np
import soxr

INPUT_SAMPLE_RATE_HZ = 16000
SPEECH_SAMPLE_RATE_HZ = 24000
FRAME_SAMPLES = 320
FRAME_MS = 20.0
PRE_ROLL_SECONDS = 0.6
MIN_VOICED_RMS = 0.012
NOISE_FLOOR_FACTOR = 3.5
INITIAL_NOISE_RMS = 0.003
NOISE_TRACKING_FRAMES = 100
MAX_NOISE_UPDATE_RMS = 0.05
SILENT_SAMPLE_LEVEL = 1e-3
LEAD_MARGIN_SECONDS = 0.02


def wav_base64(samples: np.ndarray) -> str:
    """16 kHz mono float samples as a base64 16-bit WAV."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(INPUT_SAMPLE_RATE_HZ)
        wav.writeframes(pcm)
    return base64.b64encode(buffer.getvalue()).decode()


def audio_part(samples: np.ndarray) -> dict[str, object]:
    return {
        "type": "input_audio",
        "input_audio": {"data": wav_base64(samples), "format": "wav"},
    }


def speech_to_input_rate(samples: np.ndarray) -> np.ndarray:
    """24 kHz reply audio at the 16 kHz the thinker hears."""
    return soxr.resample(samples, SPEECH_SAMPLE_RATE_HZ, INPUT_SAMPLE_RATE_HZ).astype(
        np.float32
    )


def trim_lead(
    samples: np.ndarray, trimmed_samples: int, limit_samples: int
) -> tuple[np.ndarray, int]:
    """Drop the talker's leading silence from 24 kHz reply audio, up to limit_samples in all; returns the rest and the samples dropped so far."""
    voiced = np.flatnonzero(np.abs(samples) > SILENT_SAMPLE_LEVEL)
    if voiced.size == 0 and trimmed_samples + samples.size <= limit_samples:
        return samples[:0], trimmed_samples + samples.size
    elif voiced.size == 0:
        return samples, trimmed_samples
    else:
        margin = int(LEAD_MARGIN_SECONDS * SPEECH_SAMPLE_RATE_HZ)
        drop = min(
            max(0, int(voiced[0]) - margin),
            max(0, limit_samples - trimmed_samples),
        )
        return samples[drop:], trimmed_samples + drop


@dataclass(kw_only=True)
class EnergyVad:
    """A 20 ms energy VAD with an adaptive noise floor, optionally the minimum frame RMS of the last 2 s."""

    min_statistics: bool = False
    noise_rms: float = INITIAL_NOISE_RMS
    recent_rms: list[float] = field(default_factory=list)

    def is_voiced(self, frame: np.ndarray, idle: bool) -> tuple[bool, float]:
        rms = float(np.sqrt(np.mean(frame * frame)))
        if self.min_statistics:
            self.recent_rms.append(rms)
            del self.recent_rms[:-NOISE_TRACKING_FRAMES]
            floor_rms = min(self.recent_rms)
            if floor_rms < self.noise_rms:
                self.noise_rms = floor_rms
            else:
                self.noise_rms = 0.97 * self.noise_rms + 0.03 * floor_rms
        else:
            pass
        voiced = rms > max(MIN_VOICED_RMS, self.noise_rms * NOISE_FLOOR_FACTOR)
        if idle and not voiced:
            self.noise_rms = 0.98 * self.noise_rms + 0.02 * min(
                rms, MAX_NOISE_UPDATE_RMS
            )
        else:
            pass
        return voiced, rms


@dataclass(kw_only=True)
class Utterance:
    """The user's current utterance and its pause."""

    frames: list[np.ndarray] = field(default_factory=list)
    pre_roll: list[np.ndarray] = field(default_factory=list)
    # Voiced run before an onset
    voiced_ms: float = 0.0
    # 0 while idle
    speech_ms: float = 0.0
    silence_ms: float = 0.0
    next_check: int = 0
    # Changes when speech resumes, so a turn check of an earlier pause no longer counts
    generation: int = 0
    is_check_running: bool = False
    # Judged finished: reply as soon as allowed
    is_finished: bool = False
    is_fallback: bool = False
    # Judged finished by a periodic check, not at a pause
    is_periodic_hit: bool = False
    # Judged a back-channel over a reply that was just cut
    wants_resume: bool = False
    max_finished: float = 0.0
    last_backchannel: float = 0.0
    segment_rms: list[float] = field(default_factory=list)
    periodic_at_ms: float = -1e9

    def samples(self) -> np.ndarray:
        if self.frames:
            return np.concatenate(self.frames)
        else:
            return np.zeros(0, np.float32)

    def push_pre_roll(self, frame: np.ndarray) -> None:
        self.pre_roll.append(frame)
        del self.pre_roll[
            : -int(PRE_ROLL_SECONDS * INPUT_SAMPLE_RATE_HZ / FRAME_SAMPLES)
        ]
