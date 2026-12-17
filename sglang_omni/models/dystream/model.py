# SPDX-License-Identifier: Apache-2.0
# Inference recipe adapted from the DyStream release (Chen and Liu, arXiv 2512.24408), which has no license. See NOTICE.
"""DyStream's inference: a portrait's latents, both parties' audio features, the next frames' motion latents and their pictures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2Config

from sglang_omni.models.dystream.animator import HeadAnimator, animator_weights
from sglang_omni.models.dystream.motion import (
    HISTORY_FRAMES,
    MOTION_DIM,
    AudioEncoder,
    MotionGenerator,
    motion_weights,
)
from sglang_omni.models.dystream.node import FPS

DYSTREAM_REPO = "robinwitch/DyStream"
DYSTREAM_REVISION = "9ad5b1d3b0ef7aece4b9855d972c1f819f04dfbb"
MOTION_CHECKPOINT = "checkpoints/last.ckpt"
ANIMATOR_CHECKPOINT = "tools/pretrained_model/epoch=0-step=312000.ckpt"
WAV2VEC_REPO = "facebook/wav2vec2-base-960h"
WAV2VEC_REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
WAV2VEC_LAYERS = 8
WAV2VEC_RATE_HZ = 50
# Note (Junnan Li): The release appends 80 zero samples to the audio, so its length gives a whole number of features.
WAV2VEC_PAD_SAMPLES = 80
DENOISING_STEPS = 5


@dataclass(frozen=True, kw_only=True)
class GuidanceBranch:
    hears_own: bool
    hears_other: bool
    sees_anchor: bool
    weight: float


# Note (Junnan Li): The release's guidance, in the order its formula adds the branches to the unconditional one. It also has a branch that sees only the anchor, whose weight is 0, so leaving it out changes nothing in the sum.
UNCONDITIONAL = GuidanceBranch(
    hears_own=False, hears_other=False, sees_anchor=False, weight=0.0
)
CONDITIONAL_BRANCHES = (
    GuidanceBranch(hears_own=True, hears_other=False, sees_anchor=False, weight=0.5),
    GuidanceBranch(hears_own=False, hears_other=True, sees_anchor=False, weight=0.5),
    GuidanceBranch(hears_own=True, hears_other=True, sees_anchor=True, weight=1.0),
)
BRANCHES = (UNCONDITIONAL, *CONDITIONAL_BRANCHES)


@dataclass(frozen=True, kw_only=True)
class Portrait:
    """What the model keeps of a picture: its motion latent (1, 1, MOTION_DIM), the anchor rows of the guidance branches, and its appearance volume."""

    latent: torch.Tensor
    anchor_rows: torch.Tensor
    appearance: torch.Tensor


def load_checkpoint(
    filename: str,
) -> dict[str, dict[str, torch.Tensor | list[torch.Tensor]]]:
    # Note (Junnan Li): Most of a checkpoint is optimizer state that nothing here reads, so it stays on disk.
    return torch.load(
        hf_hub_download(DYSTREAM_REPO, filename, revision=DYSTREAM_REVISION),
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )


def normalized(samples: np.ndarray) -> np.ndarray:
    """The samples at zero mean and unit variance, as the release's wav2vec processor makes them."""
    return (samples - samples.mean()) / np.float32(
        np.sqrt(np.float64(samples.var()) + 1e-7)
    )


class DyStreamModel:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.motion = MotionGenerator(
            Wav2Vec2Config.from_pretrained(
                WAV2VEC_REPO,
                revision=WAV2VEC_REVISION,
                num_hidden_layers=WAV2VEC_LAYERS,
            )
        )
        checkpoint = load_checkpoint(MOTION_CHECKPOINT)
        self.motion.load_state_dict(
            motion_weights(
                checkpoint["state_dict"], checkpoint["ema_state"]["shadow_params"]
            )
        )
        self.motion.to(device).eval().requires_grad_(False)
        self.animator = HeadAnimator().to(device)
        self.animator.load_state_dict(
            animator_weights(load_checkpoint(ANIMATOR_CHECKPOINT)["state_dict"], device)
        )
        self.animator.eval().requires_grad_(False)
        self.prepare_steps()
        self.transformer_forward = self.motion.forward
        self.head_forward = self.motion.diffusion_head.forward

    @torch.inference_mode()
    def prepare_steps(self) -> None:
        scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1)
        scheduler.set_timesteps(DENOISING_STEPS, device=self.device)
        self.sigmas = scheduler.sigmas.to(self.device)
        # Note (Junnan Li): The release cuts a step's timestep to an integer before it embeds it.
        self.timestep_embeddings = [
            self.motion.time_embed(timestep).unsqueeze(1)
            for timestep in scheduler.timesteps.long().split(1)
        ]

    def compile(self) -> None:
        """Compile the two networks that run for every frame and replay them as CUDA graphs."""
        self.transformer_forward = torch.compile(self.motion, mode="reduce-overhead")
        self.head_forward = torch.compile(
            self.motion.diffusion_head, mode="reduce-overhead"
        )

    @torch.inference_mode()
    def open_portrait(self, pixels: np.ndarray) -> Portrait:
        """The portrait of a (512, 512, 3) uint8 picture."""
        picture = torch.from_numpy(pixels).permute(2, 0, 1)[None].float().div(255)
        picture = ((picture - 0.5) / 0.5).to(self.device)
        latent = self.animator.motion_encoder(picture)[:, None]
        anchor = self.motion.anchor_embed(latent)
        return Portrait(
            latent=latent,
            anchor_rows=torch.cat([anchor * branch.sees_anchor for branch in BRANCHES]),
            appearance=self.animator.face_encoder(picture),
        )

    def audio_features(
        self, encoder: AudioEncoder, samples: np.ndarray
    ) -> torch.Tensor:
        """The encoder's features of 16 kHz samples, (1, frames, AUDIO_DIM) at the video rate."""
        values = torch.from_numpy(normalized(samples)).to(self.device)
        features = encoder(F.pad(values, (0, WAV2VEC_PAD_SAMPLES))[None])
        return F.interpolate(
            features.transpose(1, 2),
            scale_factor=FPS / WAV2VEC_RATE_HZ,
            mode="linear",
            align_corners=True,
        ).transpose(1, 2)

    @torch.inference_mode()
    def audio_rows(self, speech: np.ndarray, listen: np.ndarray) -> torch.Tensor:
        """What each guidance branch hears of the avatar's own speech and of the other party, (branches, frames, HIDDEN_SIZE)."""
        motion = self.motion
        own = motion.audio_proj(self.audio_features(motion.audio_encoder_face, speech))
        other = motion.audio_other_proj(
            self.audio_features(motion.audio_encoder_face_other, listen)
        )
        return torch.cat(
            [
                motion.audio_audioother_fusion(
                    torch.cat(
                        [own * branch.hears_own, other * branch.hears_other], dim=-1
                    )
                )
                for branch in BRANCHES
            ]
        )

    @torch.inference_mode()
    def next_latent(
        self,
        history: torch.Tensor,
        audio: torch.Tensor,
        anchor_rows: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """The motion latent (1, 1, MOTION_DIM) after history (1, HISTORY_FRAMES, MOTION_DIM), from the audio rows of as many frames, which end at its own."""
        # Note (Junnan Li): A compiled network's next call overwrites what its last call returned, so both outputs are copied.
        condition = self.transformer_forward(
            self.motion.face_embed(history).repeat(len(BRANCHES), 1, 1),
            audio,
            anchor_rows,
        ).clone()
        latent = torch.randn(
            (1, 1, MOTION_DIM), generator=generator, device=self.device
        )
        for sigma, next_sigma, timestep_embedding in zip(
            self.sigmas[:-1], self.sigmas[1:], self.timestep_embeddings
        ):
            unconditional, *conditional = (
                self.head_forward(latent, condition, timestep_embedding)
                .clone()
                .split(1)
            )
            prediction = unconditional
            for branch, row in zip(CONDITIONAL_BRANCHES, conditional):
                prediction = prediction + branch.weight * (row - unconditional)
            # Note (Junnan Li): The head predicts the clean latent, and the release turns that into the velocity its Euler step takes.
            velocity = (latent - prediction) / (sigma + 1e-9)
            latent = latent + (next_sigma - sigma) * velocity
        return latent

    @torch.inference_mode()
    def next_latents(
        self,
        history: torch.Tensor,
        speech: np.ndarray,
        listen: np.ndarray,
        frames: int,
        portrait: Portrait,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """history with the latents of the next frames appended; both audio windows start at history's first frame and reach past the last new one."""
        audio = self.audio_rows(speech, listen)
        for frame in range(frames):
            latent = self.next_latent(
                history[:, frame:],
                # Note (Junnan Li): A token pairs a past latent with the audio of the frame after it, so the last token hears the frame it predicts.
                audio[:, frame + 1 : frame + 1 + HISTORY_FRAMES],
                portrait.anchor_rows,
                generator,
            )
            history = torch.cat([history, latent], dim=1)
        return history

    @torch.inference_mode()
    def draw(
        self,
        reference_latent: torch.Tensor,
        motion_latents: torch.Tensor,
        portrait: Portrait,
    ) -> torch.Tensor:
        """Frames (frames, 3, 512, 512) in uint8 of motion_latents (frames, MOTION_DIM)."""
        frames = self.animator(reference_latent, motion_latents, portrait.appearance)
        return ((frames + 1) / 2 * 255).clamp(0, 255).to(torch.uint8)


__all__ = [
    "BRANCHES",
    "DyStreamModel",
    "Portrait",
    "normalized",
]
