# SPDX-License-Identifier: Apache-2.0
"""Streaming mel extraction and speech activity detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from sglang_omni.audio.encoder_state_pool import EncoderStateSlot
from sglang_omni.audio.vad import VAD_FRAME_SAMPLES, SileroSpeechModel
from sglang_omni.models.amphionlive.frame_payloads import INPUT_SAMPLE_RATE_HZ
from sglang_omni.vendor.nemotron3_5_asr.feature_extraction_nemotron_asr_streaming import (
    NemotronAsrStreamingFeatureExtractor,
)

MEL_OVERLAP_FRAMES = 4
LOG_ZERO_GUARD_VALUE = 2.0**-24
SPEECH_PROBABILITY_THRESHOLD = 0.5
LISTENING_RMS_THRESHOLD = 0.01
TALKING_OVER_RMS_THRESHOLD = 0.02


class StreamingMelExtractor:
    """GPU log-mel extractor matching NemotronAsrStreamingFeatureExtractor."""

    def __init__(
        self,
        encoder_dir: str | Path,
        *,
        device: torch.device,
    ) -> None:
        feature_extractor = NemotronAsrStreamingFeatureExtractor.from_pretrained(
            str(encoder_dir),
            local_files_only=True,
        )
        self.device: torch.device = device
        self.sample_rate_hz: int = int(feature_extractor.sampling_rate)
        self.hop_length_samples: int = int(feature_extractor.hop_length)
        self.n_fft: int = int(feature_extractor.n_fft)
        self.half_window_samples: int = self.n_fft // 2
        self.win_length_samples: int = int(feature_extractor.win_length)
        self.preemphasis: float = (
            float(feature_extractor.preemphasis)
            if feature_extractor.preemphasis is not None
            else 0.0
        )
        self.num_mel_bins: int = int(feature_extractor.feature_size)
        self.mel_filters: torch.Tensor = feature_extractor.mel_filters.to(
            device=device, dtype=torch.float32
        )
        self.hann_window: torch.Tensor = torch.hann_window(
            self.win_length_samples,
            periodic=False,
            device=device,
            dtype=torch.float32,
        )

    @torch.inference_mode()
    def extract_batch(
        self,
        waveforms: torch.Tensor,
        *,
        center: bool = True,
    ) -> torch.Tensor:
        """Convert [batch_size, num_samples] float32 audio into [batch_size, frames, bins]."""
        batch_waveforms = waveforms.to(device=self.device, dtype=torch.float32)
        if self.preemphasis != 0.0:
            batch_waveforms = torch.cat(
                (
                    batch_waveforms[:, :1],
                    batch_waveforms[:, 1:] - self.preemphasis * batch_waveforms[:, :-1],
                ),
                dim=1,
            )
        else:
            pass
        stft = torch.stft(
            batch_waveforms,
            self.n_fft,
            hop_length=self.hop_length_samples,
            win_length=self.win_length_samples,
            window=self.hann_window,
            return_complex=True,
            pad_mode="constant",
            center=center,
        )
        magnitudes = torch.view_as_real(stft)
        magnitudes = torch.sqrt(magnitudes.pow(2).sum(-1)).pow(2)
        mel_spectrogram = torch.matmul(self.mel_filters, magnitudes)
        mel_spectrogram = torch.log(mel_spectrogram + LOG_ZERO_GUARD_VALUE)
        return mel_spectrogram.permute(0, 2, 1)


@dataclass(frozen=True, kw_only=True)
class BlockSpeechActivity:
    """Speech activity decision for one 80 ms microphone block."""

    block_rms: float
    speech_prob: float | None
    is_listening_speech: bool
    is_talking_over_speech: bool


class SpeechActivityDetector:
    """Per-session streaming 80 ms block RMS and optional Silero VAD detector."""

    def __init__(self, *, use_silero_vad: bool) -> None:
        self.silero_model: SileroSpeechModel | None = (
            SileroSpeechModel() if use_silero_vad else None
        )
        self.window_buffer: NDArray[np.float32] = np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        if self.silero_model is not None:
            self.silero_model.reset()
        else:
            pass
        self.window_buffer = np.zeros(0, dtype=np.float32)

    @torch.inference_mode()
    def evaluate_block(self, block_samples: NDArray[np.float32]) -> BlockSpeechActivity:
        block_rms = float(np.sqrt(np.mean(block_samples * block_samples)))
        if self.silero_model is None:
            return BlockSpeechActivity(
                block_rms=block_rms,
                speech_prob=None,
                is_listening_speech=block_rms >= LISTENING_RMS_THRESHOLD,
                is_talking_over_speech=block_rms >= TALKING_OVER_RMS_THRESHOLD,
            )
        else:
            self.window_buffer = np.concatenate((self.window_buffer, block_samples))
            max_probability = 0.0
            while len(self.window_buffer) >= VAD_FRAME_SAMPLES:
                window_probability = self.silero_model.predict(
                    self.window_buffer[:VAD_FRAME_SAMPLES], INPUT_SAMPLE_RATE_HZ
                )
                if window_probability > max_probability:
                    max_probability = window_probability
                else:
                    pass
                self.window_buffer = self.window_buffer[VAD_FRAME_SAMPLES:]
            return BlockSpeechActivity(
                block_rms=block_rms,
                speech_prob=max_probability,
                is_listening_speech=(
                    max_probability >= SPEECH_PROBABILITY_THRESHOLD
                    and block_rms >= LISTENING_RMS_THRESHOLD
                ),
                is_talking_over_speech=(
                    max_probability >= SPEECH_PROBABILITY_THRESHOLD
                    and block_rms >= TALKING_OVER_RMS_THRESHOLD
                ),
            )


@dataclass(kw_only=True)
class PerceptionSessionState:
    """Mutable streaming audio buffer, encoder slot, and VAD state for one session."""

    encoder_slot: EncoderStateSlot
    speech_detector: SpeechActivityDetector
    audio_buffer: torch.Tensor
    audio_base_samples: int
    mel_used_frames: int
    ready_frames: deque[torch.Tensor] = field(default_factory=deque)
    emitted_frame_count: int = 0
    is_ended: bool = False

    @property
    def total_samples(self) -> int:
        return self.audio_base_samples + int(self.audio_buffer.numel())
