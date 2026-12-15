# SPDX-License-Identifier: Apache-2.0
"""Talker asset resolution, voice reference decoding, and lead trimming."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from sglang_omni.models.amphionlive.frame_payloads import PCM16_BYTES_PER_SAMPLE
from sglang_omni.models.amphionlive.spec import DecodePresetSpec
from sglang_omni.utils.audio import (
    ResampleOptions,
    cached_resample,
    resample_with_scipy,
)

MAX_SINC_KERNEL_BYTES = 4 * 1024 * 1024

TTS_INTERLEAVE_PREFIX = "[\u6d41\u5f0f\u8bed\u97f3\u5408\u6210]"
DOTS_YIELD_TOKEN = "<|audio_gen_yield|>"
TEXT_COND_END_TOKEN = "<|text_cond_end|>"
AUDIO_GEN_START_TOKEN = "<|audio_gen_start|>"
DOTS_SAMPLE_RATE_HZ = 48000
SPEAKER_SAMPLE_RATE_HZ = 16000
FRAMES_PER_PATCH = 2
DEFAULT_SPEECH_DELAY_FRAMES = 2
DEFAULT_SPEAKER_SCALE = 1.5
DEFAULT_GUIDANCE_SCALE = 1.2
DEFAULT_EOS_THRESHOLD = DecodePresetSpec.eos_threshold
PCM16_OUTPUT_SCALE = 32767.0
PCM16_SAMPLE_BYTES = PCM16_BYTES_PER_SAMPLE
DEFAULT_INITIAL_SILENCE_PATCHES = 2
VOICE_FILENAME_SUFFIXES: tuple[str, ...] = (
    "_en_ref_16k",
    "_zh_ref_16k",
    "_ref_16k",
    "_ref",
    "",
)
VOICE_CLONE_MIN_SECONDS = 1.5
VOICE_CLONE_MAX_SECONDS = 12.0
VOICE_CLONE_MIN_RMS = 0.005
LEAD_SILENCE_THRESHOLD = 0.002
LEAD_PREROLL_DIVISOR = 50
PCM16_INPUT_SCALE = 32768.0
HIGH_QUALITY_RESAMPLE_OPTIONS: ResampleOptions = {
    "lowpass_filter_width": 64,
    "rolloff": 0.95,
    "resampling_method": "sinc_interp_kaiser",
}


def high_quality_resample(
    waveform: torch.Tensor, source_sample_rate_hz: int, target_sample_rate_hz: int
) -> torch.Tensor:
    if source_sample_rate_hz == target_sample_rate_hz:
        return waveform
    else:
        pass
    divisor = math.gcd(source_sample_rate_hz, target_sample_rate_hz)
    down = source_sample_rate_hz // divisor
    up = target_sample_rate_hz // divisor
    options = HIGH_QUALITY_RESAMPLE_OPTIONS
    width = math.ceil(
        options["lowpass_filter_width"] * down / (min(up, down) * options["rolloff"])
    )
    kernel_bytes = up * (down + 2 * width) * waveform.element_size()
    if kernel_bytes > MAX_SINC_KERNEL_BYTES:
        samples = waveform.detach().float().cpu().numpy()
        return torch.from_numpy(
            resample_with_scipy(samples, source_sample_rate_hz, target_sample_rate_hz)
        ).to(waveform)
    else:
        return cached_resample(
            waveform,
            source_sample_rate_hz,
            target_sample_rate_hz,
            HIGH_QUALITY_RESAMPLE_OPTIONS,
        )


def waveform_to_pcm16_bytes(
    waveform: torch.Tensor,
    *,
    source_sample_rate_hz: int,
    target_sample_rate_hz: int,
) -> bytes:
    mono = waveform.reshape(-1).detach().float().cpu()
    if mono.numel() == 0:
        return b""
    else:
        pass
    if source_sample_rate_hz != target_sample_rate_hz:
        mono = high_quality_resample(
            mono.unsqueeze(0), source_sample_rate_hz, target_sample_rate_hz
        )[0]
    else:
        pass
    clipped = mono.clamp(-1.0, 1.0).numpy()
    return (clipped * PCM16_OUTPUT_SCALE).astype("<i2").tobytes()


def load_talker_manifest_flags(
    manifest_path: Path | None,
) -> tuple[bool, int, str]:
    """Read talker_number_words, speech_delay_frames, and yield token from amphionlive.json."""
    if manifest_path is None or not manifest_path.is_file():
        return True, DEFAULT_SPEECH_DELAY_FRAMES, DOTS_YIELD_TOKEN
    else:
        pass
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_manifest, Mapping):
        raise ValueError(f"Invalid manifest JSON at {manifest_path}")
    else:
        pass
    use_number_words = raw_manifest.get("talker_number_words", True)
    speech_delay_frames = raw_manifest.get(
        "speech_delay_frames", DEFAULT_SPEECH_DELAY_FRAMES
    )
    yield_token_text = raw_manifest.get("dots_yield_token", DOTS_YIELD_TOKEN)
    if not isinstance(use_number_words, bool):
        raise ValueError(
            f"Expected bool for talker_number_words, got {use_number_words!r}"
        )
    elif isinstance(speech_delay_frames, bool) or not isinstance(
        speech_delay_frames, int
    ):
        raise ValueError(
            f"Expected integer for speech_delay_frames, got {speech_delay_frames!r}"
        )
    elif not isinstance(yield_token_text, str):
        raise ValueError(f"Expected str for dots_yield_token, got {yield_token_text!r}")
    else:
        return use_number_words, speech_delay_frames, yield_token_text


def resolve_amphionlive_talker_assets(
    model_path: str | Path,
) -> tuple[Path, Path | None, Path | None]:
    """Locate the bundle and validate its checkpoint files."""
    root_dir = Path(model_path)
    talker_dir = root_dir / "talker"
    voices_dir = (root_dir / "voices") if (root_dir / "voices").is_dir() else None
    manifest_path = (
        (root_dir / "amphionlive.json")
        if (root_dir / "amphionlive.json").is_file()
        else None
    )
    for filename in (
        "model.safetensors",
        "vocoder.safetensors",
        "speaker_encoder.safetensors",
        "latent_stats.pt",
    ):
        required_path = talker_dir / filename
        if not required_path.is_file():
            raise FileNotFoundError(f"Missing required talker asset: {required_path}")
        else:
            pass
    return talker_dir, voices_dir, manifest_path


def resolve_voice_path(voice_name_or_path: str, voices_dir: Path | None) -> Path:
    direct_path = Path(voice_name_or_path)
    if direct_path.is_file():
        return direct_path
    else:
        pass
    if voices_dir is None or not voices_dir.is_dir():
        raise FileNotFoundError(
            f"Voice {voice_name_or_path!r} not found and no voices_dir configured"
        )
    else:
        pass
    normalized = voice_name_or_path.strip().lower()
    for voice_stem in dict.fromkeys((normalized, voice_name_or_path.strip())):
        for suffix in VOICE_FILENAME_SUFFIXES:
            filename = f"{voice_stem}{suffix}.wav" if suffix else f"{voice_stem}.wav"
            candidate = voices_dir / filename
            if candidate.is_file():
                return candidate
            else:
                pass
    exact_path = voices_dir / voice_name_or_path
    if exact_path.is_file():
        return exact_path
    else:
        pass
    raise FileNotFoundError(f"Unknown voice {voice_name_or_path!r} in {voices_dir}")


def load_reference_waveform_16k(audio_path: Path) -> torch.Tensor:
    audio_array, sample_rate_hz = sf.read(
        str(audio_path), dtype="float32", always_2d=True
    )
    mono = torch.from_numpy(audio_array.mean(axis=1)).contiguous()
    return high_quality_resample(
        mono.unsqueeze(0), int(sample_rate_hz), SPEAKER_SAMPLE_RATE_HZ
    )[0]


def decode_voice_clone_pcm16(raw_bytes: bytes) -> torch.Tensor:
    """Validate and decode a 16 kHz mono PCM16 voice sample."""
    if len(raw_bytes) == 0 or len(raw_bytes) % 2 != 0:
        raise ValueError("voice_sample must contain complete 16-bit PCM samples")
    else:
        pass
    pcm = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / PCM16_INPUT_SCALE
    duration_seconds = len(pcm) / SPEAKER_SAMPLE_RATE_HZ
    if not VOICE_CLONE_MIN_SECONDS <= duration_seconds <= VOICE_CLONE_MAX_SECONDS:
        raise ValueError(
            f"Voice sample duration {duration_seconds:.2f}s outside "
            f"[{VOICE_CLONE_MIN_SECONDS}, {VOICE_CLONE_MAX_SECONDS}]s"
        )
    else:
        pass
    rms = float(np.sqrt(np.mean(pcm**2)))
    if rms < VOICE_CLONE_MIN_RMS:
        raise ValueError(f"Voice sample is too quiet (rms={rms:.5f})")
    else:
        pass
    return torch.from_numpy(pcm)


@dataclass(kw_only=True)
class LeadSilenceTrimmer:
    """Drops up to budget_samples of near-silence before a reply's first voiced sample."""

    budget_samples: int
    sample_rate_hz: int = DOTS_SAMPLE_RATE_HZ
    trimmed_samples: int = 0
    is_voiced: bool = False

    def trim(self, waveform: torch.Tensor) -> torch.Tensor | None:
        if self.budget_samples <= 0 or self.is_voiced:
            return waveform
        else:
            pass
        remaining_budget = self.budget_samples - self.trimmed_samples
        loud_indices = (waveform.abs() > LEAD_SILENCE_THRESHOLD).nonzero(as_tuple=False)
        if loud_indices.numel() == 0:
            cut_samples = min(remaining_budget, waveform.numel())
        else:
            self.is_voiced = True
            first_loud = int(loud_indices[0, 0].item())
            preroll = self.sample_rate_hz // LEAD_PREROLL_DIVISOR
            cut_samples = max(0, min(first_loud - preroll, remaining_budget))
        self.trimmed_samples += cut_samples
        return waveform[cut_samples:] if cut_samples < waveform.numel() else None
