# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/prompt.py in haru-speech 0.1.1.
"""Build Haru prompts while reusing deterministic voice-reference encodings."""

from dataclasses import dataclass
from hashlib import sha256

import torch
from tokenizers import Tokenizer

from sglang_omni.models.haru.audio import decode_voice_reference
from sglang_omni.models.haru.codec import VibeVoiceCodec
from sglang_omni.models.haru.model_config import HaruConfig
from sglang_omni.scheduling.stage_cache import StageOutputCache


SILENCE_FRAMES = 16


@dataclass(kw_only=True)
class Prompt:
    """Text tokens [n], both audio streams [n, latent_dim] and the positions [n] that carry them."""

    tokens: torch.Tensor
    model_latents: torch.Tensor
    user_latents: torch.Tensor
    model_mask: torch.Tensor
    user_mask: torch.Tensor


def silence_latent(codec: VibeVoiceCodec) -> torch.Tensor:
    """Latent of digital silence, the input of an audio stream with no sound yet."""
    if codec.silence_latent is None:
        silence = torch.zeros(SILENCE_FRAMES * codec.config.frame_samples)
        codec.silence_latent = codec.encode(silence)[0, -1].float()
    else:
        pass
    return codec.silence_latent


@torch.no_grad()
def build_prompt(
    config: HaruConfig,
    codec: VibeVoiceCodec,
    tokenizer: Tokenizer,
    instructions: str,
    reference_wav: bytes | None,
    speak_first: bool,
    generator: torch.Generator,
    reference_cache: StageOutputCache[tuple[torch.Tensor, int | None]],
) -> Prompt:
    reference_latents = None
    room_tone_frame = None
    if reference_wav is not None:
        reference_hash = sha256(reference_wav).hexdigest()
        cached_reference = reference_cache.get(reference_hash)
        if cached_reference is None:
            reference = torch.from_numpy(
                decode_voice_reference(reference_wav, config.sample_rate)
            )
            if len(reference):
                reference_means = codec.encode(reference)
                whole_frames = len(reference) // config.frame_samples
                if whole_frames:
                    energy = (
                        reference[: whole_frames * config.frame_samples]
                        .reshape(whole_frames, -1)
                        .square()
                        .mean(dim=1)
                    )
                    room_tone_frame = int(energy.argmin())
                else:
                    pass
                reference_cache.put(reference_hash, (reference_means, room_tone_frame))
            else:
                reference_means = None
        else:
            assert isinstance(cached_reference, tuple)
            reference_means, room_tone_frame = cached_reference
        if reference_means is not None:
            # note (Yihong): Reference noise belongs to the session's generator; caching sampled latents would change its later draws.
            reference_latents = codec.sample(reference_means, generator)[0].float()
        else:
            pass
    else:
        pass

    card_tokens = (
        tokenizer.encode(
            f"<|im_start|>system\n{instructions}<|im_end|>\n",
            add_special_tokens=False,
        ).ids
        if instructions
        else []
    )
    reference_frames = 0 if reference_latents is None else reference_latents.shape[0]
    opening_tokens = [config.pad_token_id, config.eop_token_id] if speak_first else []
    if not card_tokens and not reference_frames and not opening_tokens:
        opening_tokens = [config.pad_token_id]
    else:
        pass
    reference_tokens = (
        [config.pad_token_id] * (reference_frames - 1) + [config.eop_token_id]
        if reference_frames
        else []
    )
    tokens = card_tokens + reference_tokens + opening_tokens
    prompt_positions = len(tokens)
    card_positions = len(card_tokens)
    opening_positions = len(opening_tokens)
    model_latents = torch.zeros(
        prompt_positions, config.latent_dim, device=codec.device
    )
    user_latents = torch.zeros_like(model_latents)
    if reference_frames:
        model_latents[card_positions : card_positions + reference_frames] = (
            reference_latents
        )
    else:
        pass
    if opening_positions:
        if reference_latents is None or room_tone_frame is None:
            room_tone = silence_latent(codec)
        else:
            room_tone = reference_latents[room_tone_frame]
        model_latents[prompt_positions - opening_positions :] = room_tone
        user_latents[prompt_positions - opening_positions :] = silence_latent(codec)
    else:
        pass
    positions = torch.arange(prompt_positions, device=codec.device)
    return Prompt(
        tokens=torch.tensor(tokens, device=codec.device),
        model_latents=model_latents,
        user_latents=user_latents,
        model_mask=positions >= card_positions,
        user_mask=positions >= prompt_positions - opening_positions,
    )
