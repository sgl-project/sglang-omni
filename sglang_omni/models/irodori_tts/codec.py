# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Aratako. Adapted from Irodori-TTS; see LICENSE for the MIT notice.
"""Deterministic continuous-latent codec for 48 kHz speech."""

import math
from collections.abc import Iterable
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import soxr
import torch
from torch import Tensor
from torch.nn import functional as F

try:
    from audiotools import AudioSignal
    from dacvae import DACVAE
except ImportError as exc:
    AudioSignal = None
    DACVAE = None
    CODEC_IMPORT_ERROR: ImportError | None = exc
else:
    CODEC_IMPORT_ERROR = None

from sglang_omni.models.irodori_tts.checkpoint import HOP_LENGTH_SAMPLES, SAMPLE_RATE_HZ

TARGET_LOUDNESS_DB: float = -16.0
TAIL_WINDOW_FRAMES: int = 20
TAIL_STD_THRESHOLD: float = 0.05
TAIL_MEAN_THRESHOLD: float = 0.1


def resample(
    waveform: Tensor, source_sample_rate_hz: int, target_sample_rate_hz: int
) -> Tensor:
    """Resample reference audio with bounded memory even for coprime rates."""
    samples = waveform.detach().cpu().numpy().T
    resampled = soxr.resample(samples, source_sample_rate_hz, target_sample_rate_hz)
    return torch.from_numpy(np.ascontiguousarray(resampled.T, dtype=np.float32))


def require_codec_dependencies() -> None:
    if DACVAE is None or AudioSignal is None:
        raise ImportError(
            "Install the Irodori-TTS codec dependencies described in the cookbook"
        ) from CODEC_IMPORT_ERROR
    else:
        pass


class SpeechCodec:
    def __init__(self, directory: Path, device: torch.device, latent_dim: int) -> None:
        require_codec_dependencies()
        checkpoint = torch.load(
            directory / "weights.pth",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        self.model: DACVAE = DACVAE(**checkpoint["metadata"]["kwargs"])
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        if (self.model.sample_rate, self.model.hop_length) != (
            SAMPLE_RATE_HZ,
            HOP_LENGTH_SAMPLES,
        ):
            raise ValueError(
                "Irodori-TTS requires the 48 kHz Semantic-DACVAE codec with a "
                "1920-sample hop"
            )
        else:
            pass
        self.model.eval().to(device=device, dtype=torch.float32)
        self.device: torch.device = device
        # note (goldenfox2025): Run the scripted Snake profiling pass before the first seeded render.
        with torch.inference_mode():
            probe = torch.zeros(
                1, 1, HOP_LENGTH_SAMPLES, device=device, dtype=torch.float32
            )
            moments = self.model.quantizer.in_proj(self.model.encoder(probe))
        if moments.shape != (1, 2 * latent_dim, 1):
            raise ValueError(
                "Irodori-TTS model and codec latent dimensions do not match"
            )
        else:
            pass

    def encode(
        self,
        references: Iterable[tuple[Tensor, int]],
        max_seconds: float,
        *,
        max_reference_seconds: float | None = None,
    ) -> Tensor | None:
        max_frame_count = math.ceil(
            Decimal(str(max_seconds)) * SAMPLE_RATE_HZ / HOP_LENGTH_SAMPLES
        )
        if max_reference_seconds is not None:
            admitted_references: list[tuple[Tensor, int]] = []
            max_reference_budget = Fraction(str(max_reference_seconds))
            used_reference_seconds = Fraction(0)
            for waveform, sample_rate_hz in references:
                if sample_rate_hz <= 0:
                    raise ValueError(
                        "Irodori-TTS request: reference audio sample rate must be positive"
                    )
                else:
                    pass
                used_reference_seconds += Fraction(waveform.shape[-1], sample_rate_hz)
                if used_reference_seconds > max_reference_budget:
                    raise ValueError(
                        f"Irodori-TTS request: reference audio exceeds the "
                        f"{max_reference_seconds:g}s limit"
                    )
                else:
                    pass
                admitted_references.append((waveform, sample_rate_hz))
            clip_iterable: Iterable[tuple[Tensor, int]] = admitted_references
        else:
            clip_iterable = references
        encoded_segments: list[Tensor] = []
        total_frame_count = 0
        for waveform, sample_rate_hz in clip_iterable:
            if sample_rate_hz <= 0:
                raise ValueError(
                    "Irodori-TTS request: reference audio sample rate must be positive"
                )
            else:
                pass
            waveform = waveform.float().mean(dim=0, keepdim=True)
            if sample_rate_hz != SAMPLE_RATE_HZ:
                waveform = resample(waveform, sample_rate_hz, SAMPLE_RATE_HZ)
            else:
                pass
            padding_samples = -waveform.shape[-1] % HOP_LENGTH_SAMPLES
            if waveform.shape[-1] <= padding_samples:
                raise ValueError(
                    "Irodori-TTS request: reference audio is too short "
                    "for codec padding"
                )
            else:
                pass
            signal = AudioSignal(waveform.unsqueeze(0), SAMPLE_RATE_HZ)
            signal.normalize(TARGET_LOUDNESS_DB)
            signal.ensure_max_of_audio()
            normalized_audio = signal.audio_data
            if not torch.isfinite(normalized_audio).all():
                raise ValueError(
                    "Irodori-TTS request: reference audio normalization produced "
                    "non-finite samples"
                )
            else:
                pass
            padded_audio = F.pad(
                normalized_audio.to(self.device),
                (0, padding_samples),
                mode="reflect",
            )
            encoded = self.model.encoder(padded_audio)
            mean_latent, _ = self.model.quantizer.in_proj(encoded).chunk(2, dim=1)
            encoded_segments.append(mean_latent.transpose(1, 2))
            total_frame_count += mean_latent.shape[-1]
            if total_frame_count >= max_frame_count:
                break
            else:
                pass
        if not encoded_segments:
            return None
        else:
            return torch.cat(encoded_segments, dim=1)[:, :max_frame_count]

    def decode(self, latent: Tensor, sample_count: int, trim_tail: bool) -> Tensor:
        embedding = self.model.quantizer.out_proj(latent.transpose(1, 2).contiguous())
        decoder = self.model.decoder
        for layer in decoder.model:
            embedding = layer(embedding)
        waveform = decoder.wm_model.encoder_block.forward_no_conv(embedding)
        if trim_tail and latent.shape[1] > 0:
            padded = F.pad(latent[0], (0, 0, 0, TAIL_WINDOW_FRAMES))
            windows = padded.unfold(0, TAIL_WINDOW_FRAMES, 1)[: latent.shape[1]]
            flat_frames = (
                windows.std(dim=(1, 2), unbiased=False) < TAIL_STD_THRESHOLD
            ) & (windows.mean(dim=(1, 2)).abs() < TAIL_MEAN_THRESHOLD)
            first_flat_frame = int(flat_frames.to(torch.uint8).argmax().item())
            if first_flat_frame > 0:
                sample_count = min(sample_count, first_flat_frame * HOP_LENGTH_SAMPLES)
            else:
                pass
        else:
            pass
        return waveform[0, 0, :sample_count]
