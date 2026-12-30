# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/models/vibevoice_codec.py in haru-speech 0.1.1.
# The codec implements the VibeVoice acoustic tokenizer architecture (Copyright (c) 2025 Microsoft, MIT License).
"""Encode and decode live conversations one codec frame at a time."""

from __future__ import annotations

from importlib.util import find_spec
from typing import Literal

import torch

from sglang_omni.models.haru.codec import VibeVoiceCodec

# Note (Junnan Li): The kernels use NVIDIA instructions, and hosts without CUDA may not have Triton at all.
HAS_CUDA_TRITON = torch.version.cuda is not None and find_spec("triton") is not None
if HAS_CUDA_TRITON:
    from sglang_omni.models.haru.codec_triton.stream import TritonCodecStream
else:
    pass


class TorchCodecStream:
    """The PyTorch codec with the left context of batch_size conversations."""

    def __init__(self, codec: VibeVoiceCodec, batch_size: int) -> None:
        self.codec = codec
        self.encoder_state = codec.encoder.init_state(batch_size)
        self.decoder_state = codec.decoder.init_state(batch_size)

    def reset(self) -> None:
        for layer_state in (*self.encoder_state, *self.decoder_state):
            layer_state.zero_()

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Latent means [B, 1, latent_dim] of the next frame [B, frame_samples]."""
        latent_means, self.encoder_state = self.codec.encoder(
            waveform.to(self.codec.device, self.codec.dtype)[:, None],
            self.encoder_state,
        )
        return latent_means

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Audio [B, frame_samples] of the next latents [B, 1, latent_dim]."""
        waveform, self.decoder_state = self.codec.decoder(
            latents.to(self.codec.device, self.codec.dtype), self.decoder_state
        )
        return waveform


def resolve_codec_backend(
    codec: VibeVoiceCodec,
    backend: Literal["torch", "triton", "auto"],
) -> Literal["torch", "triton"]:
    """Resolve the backend once using the native codec's capability rule."""
    can_use_triton = (
        HAS_CUDA_TRITON
        and codec.device.type == "cuda"
        and codec.dtype == torch.bfloat16
    )
    if backend == "triton" and not can_use_triton:
        raise RuntimeError(
            "the Triton codec backend needs triton and a bfloat16 codec on CUDA"
        )
    elif backend == "torch" or not can_use_triton:
        return "torch"
    else:
        return "triton"


def open_stream(
    codec: VibeVoiceCodec,
    *,
    backend: Literal["torch", "triton", "auto"],
    batch_size: int = 1,
) -> TorchCodecStream | TritonCodecStream:
    """A codec stream; auto picks Triton for a bfloat16 codec on CUDA."""
    if resolve_codec_backend(codec, backend) == "torch":
        return TorchCodecStream(codec, batch_size)
    else:
        return TritonCodecStream(codec, batch_size)
