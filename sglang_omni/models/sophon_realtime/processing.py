# SPDX-License-Identifier: Apache-2.0
"""Audio features and audio placeholders of the DuplexJev thinker of Sophon-Realtime.

Features are Whisper-style 128-bin log-mel in 30 s chunks. Every clip is right-padded with silence to a whole number of audio tokens, so a clip yields the same tokens whatever it is batched with.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase, WhisperFeatureExtractor

MEL_HOP_SAMPLES = 160
INPUT_SAMPLE_RATE_HZ = 16000
CHUNK_MEL_FRAMES = 3000
ENCODER_DOWNSAMPLE_FACTOR = 8
ENCODER_WINDOW_MEL_FRAMES = 100
ENCODER_FRAMES_PER_WINDOW = 13
AUDIO_PLACEHOLDER = "<|audio|>"


def encoder_output_lengths(
    mel_lengths: torch.Tensor, window_mel_frames: int
) -> torch.Tensor:
    """Encoder frames the Qwen3-ASR front end produces for clips of mel_lengths mel frames."""
    remainder_mel_frames = mel_lengths % window_mel_frames
    remainder_frames = (remainder_mel_frames - 1) // 2 + 1
    remainder_frames = ((remainder_frames - 1) // 2 + 1 - 1) // 2 + 1
    whole_windows = mel_lengths // window_mel_frames
    return remainder_frames + whole_windows * ENCODER_FRAMES_PER_WINDOW


@dataclass(kw_only=True)
class AudioChunks:
    """One clip as encoder chunks of CHUNK_MEL_FRAMES mel frames, each with its valid mel frames and its audio tokens."""

    features: torch.Tensor
    mel_lengths: list[int]
    token_lengths: list[int]

    @property
    def num_tokens(self) -> int:
        return sum(self.token_lengths)


class DuplexJevAudioProcessor:
    def __init__(
        self,
        feature_extractor: WhisperFeatureExtractor,
        *,
        stack_factor: int,
        full_length: bool,
    ) -> None:
        self.feature_extractor = feature_extractor
        self.stack_factor = stack_factor
        self.full_length = full_length

    def pad_to_whole_tokens(self, samples: np.ndarray) -> np.ndarray:
        samples_per_token = (
            MEL_HOP_SAMPLES * ENCODER_DOWNSAMPLE_FACTOR * self.stack_factor
        )
        padded_samples = max(len(samples), 2 * MEL_HOP_SAMPLES)
        padded_samples = -(-padded_samples // samples_per_token) * samples_per_token
        return np.pad(samples, (0, padded_samples - len(samples)))

    def __call__(self, samples: np.ndarray) -> AudioChunks:
        """Chunks of a 16 kHz mono clip."""
        samples = self.pad_to_whole_tokens(np.asarray(samples, dtype=np.float32))
        features = self.feature_extractor(
            [samples],
            sampling_rate=INPUT_SAMPLE_RATE_HZ,
            padding="longest",
            pad_to_multiple_of=MEL_HOP_SAMPLES,
            truncation=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        mel = torch.as_tensor(features.input_features)[0]
        mel_frames = int(torch.as_tensor(features.attention_mask)[0].sum())
        chunks: list[torch.Tensor] = []
        mel_lengths: list[int] = []
        for start in range(0, mel_frames, CHUNK_MEL_FRAMES):
            chunk = mel[:, start : start + CHUNK_MEL_FRAMES]
            chunks.append(
                torch.nn.functional.pad(chunk, (0, CHUNK_MEL_FRAMES - chunk.shape[-1]))
            )
            mel_lengths.append(min(mel_frames - start, CHUNK_MEL_FRAMES))
        lengths = torch.tensor(mel_lengths)
        if self.full_length:
            token_lengths = torch.ceil(
                encoder_output_lengths(lengths, ENCODER_WINDOW_MEL_FRAMES).float()
                / self.stack_factor
            )
        else:
            token_lengths = torch.ceil(
                lengths / (ENCODER_DOWNSAMPLE_FACTOR * self.stack_factor)
            )
        return AudioChunks(
            features=torch.stack(chunks),
            mel_lengths=mel_lengths,
            token_lengths=[int(tokens) for tokens in token_lengths],
        )


def expand_audio_placeholders(
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    clips: list[AudioChunks],
    audio_token_id: int,
) -> list[int]:
    """Token ids of text with each audio placeholder replaced by its clip's audio tokens."""
    parts = text.split(AUDIO_PLACEHOLDER)
    if len(parts) != len(clips) + 1:
        raise ValueError(f"{len(parts) - 1} audio placeholders for {len(clips)} clips")
    else:
        pass
    token_ids: list[int] = []
    for i, part in enumerate(parts):
        token_ids.extend(tokenizer(part, add_special_tokens=False)["input_ids"])
        if i < len(clips):
            token_ids.extend([audio_token_id] * clips[i].num_tokens)
        else:
            pass
    return token_ids
