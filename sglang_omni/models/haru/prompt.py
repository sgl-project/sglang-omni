# SPDX-License-Identifier: Apache-2.0
# Adapted from higurashi-ai/Haru (haru-speech 0.1.1).
"""Conversation prompt: a character card, then a voice reference.

    position:  [0, P)          [P, S)                 [S, ...)
    text:      system card     PAD ... PAD EOP        live text stream
    model:     -               reference latents      model audio
    user:      -               -                      user audio

The card is a ChatML system turn and carries no audio. The reference is audio
only, on the model channel; its text is PAD on every frame and EOP on the last.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sglang_omni.models.haru.codec import VibeVoiceCodec
from sglang_omni.models.haru.model_config import HaruConfig


def system_prompt_ids(tokenizer, system_prompt: str) -> list[int]:
    if not system_prompt:
        return []
    else:
        pass
    text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
    return tokenizer.encode(text, add_special_tokens=False).ids


def reference_ids(frames: int, pad_id: int, eop_id: int) -> list[int]:
    return [pad_id] * (frames - 1) + [eop_id] if frames > 0 else []


@dataclass
class Prompt:
    """Inputs of the prompt positions: text tokens and both audio streams."""

    tokens: torch.Tensor  # [n]
    model_latents: torch.Tensor  # [n, D]
    user_latents: torch.Tensor  # [n, D]
    model_mask: torch.Tensor  # [n] positions that carry model audio
    user_mask: torch.Tensor  # [n] positions that carry user audio

    @property
    def length(self) -> int:
        return self.tokens.shape[0]


@torch.no_grad()
def build_prompt(
    config: HaruConfig,
    codec: VibeVoiceCodec,
    tokenizer,
    system_prompt: str = "",
    reference: torch.Tensor | None = None,
    speak_first: bool = False,
    generator: torch.Generator | None = None,
) -> Prompt:
    """System prompt, then the voice reference, then (``speak_first``) an opening turn."""
    device = codec.device
    pad, eop = config.pad_token_id, config.eop_token_id
    card = system_prompt_ids(tokenizer, system_prompt)
    ref_latents = None
    if reference is not None and len(reference):
        ref_latents = codec.sample(codec.encode(reference), generator)[0].float()
    else:
        pass
    n_ref = 0 if ref_latents is None else ref_latents.shape[0]
    # A reference already ends in EOP, so an opening turn starts with PAD, EOP.
    grid = [pad, eop] if speak_first else []
    if not card and not n_ref and not grid:
        grid = [pad]
    else:
        pass
    tokens = card + reference_ids(n_ref, pad, eop) + grid
    n, n_card, n_grid = len(tokens), len(card), len(grid)

    # Audio streams per position: none on the card, the model's only on the
    # reference. Positions before any generated audio carry the speaker's
    # room tone, and encoded silence on the user side.
    model_latents = torch.zeros(n, config.latent_dim, device=device)
    user_latents = torch.zeros(n, config.latent_dim, device=device)
    if n_ref:
        model_latents[n_card : n_card + n_ref] = ref_latents
    else:
        pass
    if n_grid:
        model_latents[n - n_grid :] = room_tone(codec, reference, ref_latents)
        user_latents[n - n_grid :] = silence_latent(codec)
    else:
        pass
    positions = torch.arange(n, device=device)
    return Prompt(
        tokens=torch.tensor(tokens, device=device),
        model_latents=model_latents,
        user_latents=user_latents,
        model_mask=positions >= n_card,
        user_mask=positions >= n - n_grid,
    )


def silence_latent(codec: VibeVoiceCodec) -> torch.Tensor:
    """Latent of digital silence: the input of an audio stream with no sound yet."""
    if codec.silence_latent is None:
        silence = torch.zeros(16 * codec.config.frame_samples)
        codec.silence_latent = codec.encode(silence)[0, -1].float()
    else:
        pass
    return codec.silence_latent


def room_tone(
    codec: VibeVoiceCodec,
    reference: torch.Tensor | None,
    ref_latents: torch.Tensor | None,
) -> torch.Tensor:
    """The reference's quietest frame (the speaker's noise floor), else silence."""
    frame = codec.config.frame_samples
    whole = 0 if reference is None else len(reference) // frame
    if ref_latents is None or whole == 0:
        return silence_latent(codec)
    else:
        pass
    energy = reference[: whole * frame].reshape(whole, -1).square().mean(dim=1)
    return ref_latents[int(energy.argmin())]
