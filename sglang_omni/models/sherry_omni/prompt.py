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

    def inject(self, embeddings: torch.Tensor, start: int) -> None:
        """Replace only the audio rows overlapping this prefill chunk."""
        stop = start + len(embeddings)
        if start < 0 or stop > len(self.input_ids):
            raise ValueError("Prefill slice outside prompt")
        for offset, clip in self.spans:
            left = max(start, offset)
            right = min(stop, offset + len(clip))
            if left < right:
                embeddings[left - start : right - start].copy_(
                    clip[left - offset : right - offset]
                )


def prepare_prompt(
    tokens: list[int],
    clips: list[torch.Tensor],
    max_new_tokens: int,
    audio_token_id: int = 248076,
) -> SpeechPrompt:
    """Keep Qwen4 n-gram IDs in vocabulary and isolate audio via Req.extra_key."""
    if tokens.count(audio_token_id) != len(clips):
        raise ValueError("Expected one audio marker per clip")
    if any(clip.ndim != 2 or not clip.numel() for clip in clips):
        raise ValueError("Expected nonempty projected audio matrices")
    size = len(tokens) - len(clips) + sum(len(clip) for clip in clips)
    if not size or max_new_tokens < 1 or size + max_new_tokens > 32768:
        raise ValueError("Invalid SherryOmni context length")
    expanded = []
    spans = []
    digest = hashlib.sha256(b"sherry_omni:projected:v1")
    for token in tokens:
        if token != audio_token_id:
            expanded.append(token)
            continue
        clip = clips[len(spans)]
        if clip.size(1) != clips[0].size(1) or not clip.isfinite().all():
            raise ValueError("Invalid projected audio features")
        digest.update(struct.pack(">III", len(expanded), *clip.shape))
        digest.update(clip.detach().float().cpu().contiguous().numpy().tobytes())
        spans.append((len(expanded), clip))
        expanded.extend([token] * len(clip))
    return SpeechPrompt(expanded, digest.hexdigest() if spans else None, spans)
