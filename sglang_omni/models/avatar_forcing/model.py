# SPDX-License-Identifier: Apache-2.0
# AvatarForcing streaming inference (KlingAIResearch/AvatarForcing, arXiv:2603.14331): the windows of its inference_avatar_forcing, one per chunk.
from __future__ import annotations

import functools
import html
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan
from huggingface_hub import hf_hub_download
from transformers import (
    AutoTokenizer,
    UMT5EncoderModel,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
)

from sglang_omni.models.avatar_forcing.decoder import (
    DecoderCache,
    TinyDecoder,
    WanDecoder,
)
from sglang_omni.models.avatar_forcing.node import FPS, LATENTS_PER_BLOCK, WINDOW_BLOCKS
from sglang_omni.models.avatar_forcing.transformer import (
    AUDIO_DIM,
    FRAMES_PER_LATENT,
    PATCH,
    AvatarForcingTransformer,
    LayerKeys,
    rope_frequencies,
    rope_table,
)

AVATAR_FORCING_REPO = "lycui/AvatarForcing"
AVATAR_FORCING_REVISION = "e2448919a7b535c29f34e07892884ae1a43c6ace"
AVATAR_FORCING_FILE = "model.pt"
WAN_REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
WAN_REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
WAV2VEC_REPO = "facebook/wav2vec2-base-960h"
WAV2VEC_REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
SAMPLE_RATE_HZ = 16000
TEXT_LEN = 512
# Note (Junnan Li): The alpha over the rank of the authors' LoRA.
LORA_SCALE = 64.0 / 128.0
# Note (Junnan Li): The authors' noise levels, one per block of a full window; a block goes down one level per window.
DENOISE_STEPS = (1000, 800, 400, 200)
NUM_TRAIN_TIMESTEPS = 1000
TIMESTEP_SHIFT = 5.0
# Note (Junnan Li): Past the first window the authors' attention reads the portrait's latent and the last two finished latents before the window's own.
RECENT_FRAMES = 2
# Note (Junnan Li): An encoding is at most 512 x 4096 bf16 values, 4 MiB, so the cache holds at most 64 MiB.
PROMPT_CACHE_SIZE = 16


def noise_schedule() -> tuple[torch.Tensor, torch.Tensor]:
    """The timestep and sigma of each of DENOISE_STEPS, which the authors read as places in their flow matching table."""
    table = torch.linspace(1.0, 0.0, NUM_TRAIN_TIMESTEPS + 1)[:-1]
    sigmas = (TIMESTEP_SHIFT * table / (1 + (TIMESTEP_SHIFT - 1) * table))[
        NUM_TRAIN_TIMESTEPS - torch.tensor(DENOISE_STEPS)
    ]
    return sigmas * NUM_TRAIN_TIMESTEPS, sigmas


def merge_lora(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The checkpoint's weights under the transformer's names, each LoRA added to its base layer."""
    merged = {}
    for name, value in state.items():
        name = name.removeprefix("model.")
        if ".lora_A." in name or ".lora_B." in name:
            continue
        elif name.endswith(".base_layer.weight"):
            layer = name.removesuffix(".base_layer.weight")
            down = state[f"model.{layer}.lora_A.default.weight"].float()
            up = state[f"model.{layer}.lora_B.default.weight"].float()
            merged[f"{layer}.weight"] = value.float() + LORA_SCALE * (up @ down)
        else:
            merged[name.replace(".base_layer.", ".")] = value
    return merged


@dataclass(frozen=True, kw_only=True)
class Avatar:
    """What every window of a Session reads of its picture and prompt."""

    condition: torch.Tensor
    sink: list[LayerKeys]
    prompt: list[LayerKeys]


class AvatarForcingModel:
    """The networks and the schedule; everything a Session carries on is passed in and handed back, so Sessions share one model."""

    def __init__(self, device: torch.device, *, tiny_decoder: bool = True) -> None:
        self.device = device
        self.dtype = torch.bfloat16
        checkpoint = torch.load(
            hf_hub_download(
                AVATAR_FORCING_REPO,
                AVATAR_FORCING_FILE,
                revision=AVATAR_FORCING_REVISION,
            ),
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        with torch.device("meta"):
            self.transformer = AvatarForcingTransformer()
        self.transformer.load_state_dict(
            {
                name: value.to(self.dtype)
                for name, value in merge_lora(checkpoint["generator"]).items()
            },
            assign=True,
        )
        self.transformer.to(device).eval().requires_grad_(False)
        # Note (Junnan Li): Only a full window and its finished block after a Session's first chunk, which every later chunk repeats, replay as CUDA graphs; the windows that fill a first one come in six more shapes, each a compile of its own, and run eagerly.
        self.steady_transformer = torch.compile(
            self.transformer, mode="reduce-overhead", dynamic=False
        )
        self.rope_frequencies = rope_frequencies().to(device)
        self.level_timesteps, self.level_sigmas = (
            values.to(device) for values in noise_schedule()
        )
        # Note (Junnan Li): A window's oldest block is at the last level and its newest at the first.
        self.frame_timesteps, self.frame_sigmas = (
            values.flip(0).repeat_interleave(LATENTS_PER_BLOCK)
            for values in (self.level_timesteps, self.level_sigmas)
        )
        self.vae = (
            AutoencoderKLWan.from_pretrained(
                WAN_REPO, subfolder="vae", revision=WAN_REVISION, torch_dtype=self.dtype
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        self.latent_mean = torch.tensor(
            self.vae.config.latents_mean, dtype=self.dtype, device=device
        ).view(1, -1, 1, 1, 1)
        self.latent_inverse_std = (
            1.0
            / torch.tensor(self.vae.config.latents_std, dtype=self.dtype, device=device)
        ).view(1, -1, 1, 1, 1)
        if tiny_decoder:
            self.decoder: TinyDecoder | WanDecoder = TinyDecoder.load(
                device, self.dtype
            )
        else:
            self.decoder = WanDecoder(
                self.vae, self.latent_mean, self.latent_inverse_std
            )
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            WAV2VEC_REPO, revision=WAV2VEC_REVISION
        )
        # Note (Junnan Li): The checkpoint is a speech recognizer's; loaded as one with its training-time masking off, every weight has a place and no load report is printed.
        self.wav2vec = (
            Wav2Vec2ForCTC.from_pretrained(
                WAV2VEC_REPO,
                revision=WAV2VEC_REVISION,
                mask_time_prob=0.0,
                attn_implementation="eager",
            )
            .wav2vec2.to(device)
            .eval()
            .requires_grad_(False)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            WAN_REPO, subfolder="tokenizer", revision=WAN_REVISION
        )
        # Note (Junnan Li): umt5-xxl takes about 11 GB and encodes only as a Session with its own prompt opens, so it stays on the CPU, off the thread that renders.
        self.text_encoder = (
            UMT5EncoderModel.from_pretrained(
                WAN_REPO,
                subfolder="text_encoder",
                revision=WAN_REVISION,
                dtype=self.dtype,
            )
            .eval()
            .requires_grad_(False)
        )
        self.encode_prompt = functools.lru_cache(maxsize=PROMPT_CACHE_SIZE)(
            self.run_text_encoder
        )

    @torch.inference_mode()
    def run_text_encoder(self, prompt: str) -> torch.Tensor:
        """The encoding of the prompt's own tokens, (tokens, 4096), on the CPU."""
        tokens = self.tokenizer(
            [" ".join(html.unescape(html.unescape(prompt)).split())],
            padding="max_length",
            truncation=True,
            max_length=TEXT_LEN,
            return_tensors="pt",
        )
        hidden = self.text_encoder(
            input_ids=tokens.input_ids, attention_mask=tokens.attention_mask
        ).last_hidden_state
        return hidden[0, : int(tokens.attention_mask.sum())].clone()

    @torch.inference_mode()
    def audio_rows(self, speech: np.ndarray) -> torch.Tensor:
        """The audio condition of 16 kHz speech, (video frames, AUDIO_DIM)."""
        values = torch.from_numpy(
            np.squeeze(
                self.feature_extractor(
                    speech, sampling_rate=SAMPLE_RATE_HZ
                ).input_values
            )
        )
        convolved = self.wav2vec.feature_extractor(
            values.to(self.device, torch.float32)[None]
        )
        # Note (Junnan Li): The authors resample wav2vec's 50 Hz convolution features to the video rate before its transformer.
        hidden, _ = self.wav2vec.feature_projection(
            F.interpolate(
                convolved,
                size=len(speech) * FPS // SAMPLE_RATE_HZ,
                align_corners=True,
                mode="linear",
            ).transpose(1, 2)
        )
        encoder = self.wav2vec.encoder
        hidden = encoder.layer_norm(hidden + encoder.pos_conv_embed(hidden))
        states = [hidden]
        for layer in encoder.layers:
            hidden = layer(hidden)
            states.append(hidden)
        return torch.cat([hidden, *states], dim=-1)[0].to(self.dtype)

    def rope(
        self, start_frame: int, frames: int, latents: torch.Tensor
    ) -> torch.Tensor:
        height, width = latents.shape[-2] // PATCH[1], latents.shape[-1] // PATCH[2]
        return rope_table(self.rope_frequencies, start_frame, frames, height, width)

    def memory(
        self,
        avatar: Avatar,
        recent: list[LayerKeys] | None,
        sink_frame: int,
        start_frame: int,
        latents: torch.Tensor,
    ) -> tuple[tuple[list[LayerKeys], ...], torch.Tensor]:
        """What the latents from start_frame attend to before themselves, the portrait at sink_frame, and the positions of it."""
        sink_rope = self.rope(sink_frame, 1, latents)
        if recent is None:
            return (avatar.sink,), sink_rope
        else:
            recent_rope = self.rope(start_frame - RECENT_FRAMES, RECENT_FRAMES, latents)
            return (avatar.sink, recent), torch.cat([sink_rope, recent_rope])

    @torch.inference_mode()
    def open_avatar(
        self, pixels: torch.Tensor, prompt: torch.Tensor
    ) -> tuple[Avatar, DecoderCache]:
        """A Session's avatar from its picture (1, 3, H, W) in [-1, 1] and its prompt's encoding, and the decoder's cache after the picture."""
        mean = self.vae.encode(
            pixels.to(self.device, self.dtype)[:, :, None]
        ).latent_dist.mode()
        latent = (mean - self.latent_mean) * self.latent_inverse_std
        context = torch.zeros(
            1, TEXT_LEN, prompt.shape[1], device=self.device, dtype=self.dtype
        )
        context[0, : prompt.shape[0]] = prompt
        prompt_keys = self.transformer.prompt_keys(context)
        latents = latent.transpose(1, 2)
        # Note (Junnan Li): The condition's last channel is 0 on the portrait's own latent and 1 on every latent after it.
        _, sink = self.transformer(
            latents,
            torch.cat([latent, torch.zeros_like(latent[:, :1])], dim=1),
            torch.zeros(1, device=self.device),
            torch.zeros(
                1, FRAMES_PER_LATENT, AUDIO_DIM, device=self.device, dtype=self.dtype
            ),
            self.rope(0, 1, latents),
            prompt_keys,
            (),
            None,
            1,
        )
        avatar = Avatar(
            condition=torch.cat([latent, torch.ones_like(latent[:, :1])], dim=1),
            sink=sink,
            prompt=prompt_keys,
        )
        return avatar, self.decoder.prime(latents)

    @torch.inference_mode()
    def denoise(
        self,
        avatar: Avatar,
        pending: tuple[torch.Tensor, ...],
        noise: list[torch.Tensor],
        audio: torch.Tensor,
        start_frame: int,
        recent: list[LayerKeys] | None,
    ) -> tuple[torch.Tensor | None, tuple[torch.Tensor, ...]]:
        """One window from start_frame over the pending blocks, oldest first, and a new one: the block a full window finishes, and the blocks pending after it, each a noise level down.

        noise is the new block's and then that of each block still pending, oldest first; audio is the window's rows.
        """
        latents = torch.cat([*pending, noise[0]], dim=1)
        frames = latents.shape[1]
        # Note (Junnan Li): The authors move the portrait to just before the frames the window remembers.
        remembered = 0 if recent is None else RECENT_FRAMES
        memories, memory_rope = self.memory(
            avatar, recent, start_frame - remembered - 1, start_frame, latents
        )
        is_full = frames == WINDOW_BLOCKS * LATENTS_PER_BLOCK
        forward = (
            self.steady_transformer
            if is_full and recent is not None
            else self.transformer
        )
        flow, _ = forward(
            latents,
            avatar.condition,
            self.frame_timesteps[-frames:],
            audio[None],
            self.rope(start_frame, frames, latents),
            avatar.prompt,
            memories,
            memory_rope,
            0,
        )
        sigmas = self.frame_sigmas[-frames:].double().view(1, -1, 1, 1, 1)
        clean = (latents.double() - sigmas * flow.double()).to(self.dtype)
        blocks = clean.split(LATENTS_PER_BLOCK, dim=1)
        renoised = []
        for block, block_noise in zip(blocks[int(is_full) :], noise[1:], strict=True):
            # Note (Junnan Li): A sigma of one element per dimension, as the authors' scheduler shapes it, so the blend runs in float32.
            level = len(blocks) - int(is_full) - len(renoised)
            sigma = self.level_sigmas[level].view(1, 1, 1, 1, 1)
            renoised.append(((1 - sigma) * block + sigma * block_noise).to(self.dtype))
        return blocks[0] if is_full else None, tuple(renoised)

    @torch.inference_mode()
    def remember(
        self,
        avatar: Avatar,
        finished: torch.Tensor,
        audio: torch.Tensor,
        start_frame: int,
        recent: list[LayerKeys] | None,
    ) -> list[LayerKeys]:
        """The keys and values of a finished block's last frames, which the next window attends to."""
        # Note (Junnan Li): The authors leave the portrait at its own position here, unlike in a window.
        memories, memory_rope = self.memory(avatar, recent, 0, start_frame, finished)
        forward = self.transformer if recent is None else self.steady_transformer
        _, written = forward(
            finished,
            avatar.condition,
            torch.zeros(LATENTS_PER_BLOCK, device=self.device),
            audio[None],
            self.rope(start_frame, LATENTS_PER_BLOCK, finished),
            avatar.prompt,
            memories,
            memory_rope,
            RECENT_FRAMES,
        )
        # Note (Junnan Li): The next replay of the CUDA graph writes over its outputs, so the state keeps copies.
        return [(key.clone(), value.clone()) for key, value in written]


__all__ = [
    "AVATAR_FORCING_REPO",
    "AVATAR_FORCING_REVISION",
    "Avatar",
    "AvatarForcingModel",
    "LORA_SCALE",
    "SAMPLE_RATE_HZ",
    "merge_lora",
    "noise_schedule",
]
