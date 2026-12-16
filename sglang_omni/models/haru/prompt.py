# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/prompt.py in haru-speech 0.1.1.
"""Conversation prompt: a character card as text only, then a voice reference on the model's audio stream."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tokenizers import Tokenizer

from sglang_omni.models.haru.codec import VibeVoiceCodec
from sglang_omni.models.haru.model_config import HaruConfig

SILENCE_FRAMES = 16


@dataclass(kw_only=True)
class Prompt:
    """Text tokens [n], both audio streams [n, latent_dim] and the positions [n] that carry them."""

    tokens: torch.Tensor
    model_latents: torch.Tensor
    user_latents: torch.Tensor
    model_mask: torch.Tensor
    user_mask: torch.Tensor


@torch.no_grad()
def build_prompt(
    config: HaruConfig,
    codec: VibeVoiceCodec,
    tokenizer: Tokenizer,
    system_prompt: str,
    reference: torch.Tensor | None,
    speak_first: bool,
    generator: torch.Generator,
) -> Prompt:
    """The card, then the voice reference, then with speak_first an opening turn."""
    device = codec.device
    pad_token_id, eop_token_id = config.pad_token_id, config.eop_token_id
    if system_prompt:
        card_token_ids = tokenizer.encode(
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n",
            add_special_tokens=False,
        ).ids
    else:
        card_token_ids = []
    if reference is not None and len(reference):
        reference_latents = codec.sample(codec.encode(reference), generator)[0].float()
        reference_token_ids = [pad_token_id] * (len(reference_latents) - 1) + [
            eop_token_id
        ]
    else:
        reference_latents = None
        reference_token_ids = []
    if speak_first:
        # A reference already ends in EOP, so an opening turn starts with PAD, EOP.
        opening_token_ids = [pad_token_id, eop_token_id]
    elif not card_token_ids and not reference_token_ids:
        opening_token_ids = [pad_token_id]
    else:
        opening_token_ids = []
    tokens = card_token_ids + reference_token_ids + opening_token_ids
    opening_start = len(tokens) - len(opening_token_ids)

    model_latents = torch.zeros(len(tokens), config.latent_dim, device=device)
    user_latents = torch.zeros(len(tokens), config.latent_dim, device=device)
    if reference_latents is not None:
        model_latents[len(card_token_ids) : opening_start] = reference_latents
    else:
        pass
    if opening_token_ids:
        model_latents[opening_start:] = room_tone(codec, reference, reference_latents)
        user_latents[opening_start:] = silence_latent(codec)
    else:
        pass
    positions = torch.arange(len(tokens), device=device)
    return Prompt(
        tokens=torch.tensor(tokens, device=device),
        model_latents=model_latents,
        user_latents=user_latents,
        model_mask=positions >= len(card_token_ids),
        user_mask=positions >= opening_start,
    )


def silence_latent(codec: VibeVoiceCodec) -> torch.Tensor:
    """Latent of digital silence, the input of an audio stream with no sound yet."""
    if codec.silence_latent is None:
        silence = torch.zeros(SILENCE_FRAMES * codec.config.frame_samples)
        codec.silence_latent = codec.encode(silence)[0, -1].float()
    else:
        pass
    return codec.silence_latent


def room_tone(
    codec: VibeVoiceCodec,
    reference: torch.Tensor | None,
    reference_latents: torch.Tensor | None,
) -> torch.Tensor:
    """The reference's quietest whole frame, which is the speaker's noise floor, else silence."""
    frame_samples = codec.config.frame_samples
    if reference_latents is None or len(reference) < frame_samples:
        return silence_latent(codec)
    else:
        whole_frames = len(reference) // frame_samples
        frame_energies = (
            reference[: whole_frames * frame_samples]
            .reshape(whole_frames, -1)
            .square()
            .mean(dim=1)
        )
        return reference_latents[int(frame_energies.argmin())]
