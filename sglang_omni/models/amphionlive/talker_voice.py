# SPDX-License-Identifier: Apache-2.0
"""Resolve AmphionLive voice inputs for the dots speaker encoder."""

from __future__ import annotations

import base64
import binascii
from pathlib import Path

import torch

from sglang_omni.models.amphionlive.talker_utils import (
    SPEAKER_SAMPLE_RATE_HZ,
    decode_voice_clone_pcm16,
    load_reference_waveform_16k,
    resolve_voice_path,
)
from sglang_omni.models.dots_tts.codec import DotsReferenceEncoder
from sglang_omni.preprocessing.cache_key import hash_bytes


class AmphionLiveVoiceCache:
    """Speaker embeddings of named voices, WAV paths, and PCM16 clones through the bounded shared reference cache."""

    def __init__(
        self, reference_encoder: DotsReferenceEncoder, *, voices_dir: Path | None
    ) -> None:
        self.reference_encoder: DotsReferenceEncoder = reference_encoder
        self.voices_dir: Path | None = voices_dir

    def get_speaker_embedding(
        self, voice: str, voice_sample_pcm16: bytes | str | None = None
    ) -> torch.Tensor:
        if voice_sample_pcm16 is None:
            voice_path = resolve_voice_path(voice, self.voices_dir)
            try:
                reference_audio = voice_path.read_bytes()
            except OSError as exc:
                raise ValueError(
                    f"Failed to read reference audio {voice_path}: {exc}"
                ) from exc
            reference_key = f"file:{hash_bytes(reference_audio)}"
        else:
            voice_path = None
            if isinstance(voice_sample_pcm16, str):
                try:
                    reference_audio = base64.b64decode(
                        voice_sample_pcm16, validate=True
                    )
                except (binascii.Error, ValueError) as exc:
                    raise ValueError("voice_sample is not valid base64") from exc
            else:
                reference_audio = voice_sample_pcm16
            reference_key = f"clone:{hash_bytes(reference_audio)}"

        def load_waveform() -> tuple[torch.Tensor, int]:
            waveform = (
                load_reference_waveform_16k(voice_path, audio_bytes=reference_audio)
                if voice_path is not None
                else decode_voice_clone_pcm16(reference_audio)
            )
            return waveform, SPEAKER_SAMPLE_RATE_HZ

        return self.reference_encoder.encode_speaker_from_loader(
            reference_key, load_waveform
        )
