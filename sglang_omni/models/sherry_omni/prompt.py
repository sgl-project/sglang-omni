# SPDX-License-Identifier: Apache-2.0
"""SherryOmni prompt expansion and cached prefill slices."""

import hashlib
import struct
from dataclasses import dataclass

import torch


@dataclass
class SpeechPrompt:
    input_ids: list[int]
    cache_key: str | None
    spans: list[tuple[int, torch.Tensor]]


def inject_audio(
    embeddings: torch.Tensor, start: int, offset: int, clip: torch.Tensor
) -> None:
    """Replace only the audio rows overlapping this prefill chunk."""
    left = max(start, offset)
    right = min(start + len(embeddings), offset + len(clip))
    if left < right:
        embeddings[left - start : right - start].copy_(
            clip[left - offset : right - offset]
        )
    else:
        pass


def prepare_prompt(
    tokens: list[int],
    clips: list[torch.Tensor],
    max_new_tokens: int,
    audio_token_id: int = 248076,
) -> SpeechPrompt:
    """Keep Qwen4 n-gram IDs in vocabulary and isolate audio via Req.extra_key."""
    if tokens.count(audio_token_id) != len(clips):
        raise ValueError("Expected one audio marker per clip")
    else:
        pass
    if any(clip.ndim != 2 or not clip.numel() for clip in clips):
        raise ValueError("Expected nonempty projected audio matrices")
    else:
        pass
    size = len(tokens) - len(clips) + sum(len(clip) for clip in clips)
    if not size or max_new_tokens < 1 or size + max_new_tokens > 32768:
        raise ValueError("Invalid SherryOmni context length")
    else:
        pass
    expanded = []
    spans = []
    digest = hashlib.sha256(b"sherry_omni:projected:v1")
    for token in tokens:
        if token != audio_token_id:
            expanded.append(token)
            continue
        else:
            pass
        clip = clips[len(spans)]
        if clip.size(1) != clips[0].size(1) or not clip.isfinite().all():
            raise ValueError("Invalid projected audio features")
        else:
            pass
        digest.update(struct.pack(">III", len(expanded), *clip.shape))
        digest.update(clip.detach().float().cpu().contiguous().numpy().tobytes())
        spans.append((len(expanded), clip))
        expanded.extend([token] * len(clip))
    return SpeechPrompt(expanded, digest.hexdigest() if spans else None, spans)
