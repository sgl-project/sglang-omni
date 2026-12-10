# SPDX-License-Identifier: Apache-2.0
# SoulX-LiveAct streaming inference (Soul AI Lab, arXiv:2603.11746): the steps of its generate.py --steam_audio, one block per chunk.
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from diffusers import AutoencoderKLWan
from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps
from safetensors.torch import load_file
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForPreTraining

from sglang_omni.models.liveact.decoder import StreamingDecoder
from sglang_omni.models.liveact.encoders import (
    CLIP_FILE,
    T5_FILE,
    clip_features,
    text_context,
)
from sglang_omni.models.liveact.fp8_kernels import quantize_linears, supports_fp8
from sglang_omni.models.liveact.node import CHUNK_FRAMES, FPS, LOOKAHEAD_FRAMES
from sglang_omni.models.liveact.tempo import tempo
from sglang_omni.models.liveact.transformer import (
    KEPT_MEMORY_LATENTS,
    MEMORY_LATENTS,
    PATCH_SIZE,
    LiveActTransformer,
)
from sglang_omni.models.speech_video_common.session import RendererState
from sglang_omni.utils.device import device_guard

LIVEACT_REPO = "Soul-AILab/LiveAct"
LIVEACT_REVISION = "1bcdef1d8941edf2a9a6e1d21f5657f0a69fcd37"
WAV2VEC_REPO = "TencentGameMate/chinese-wav2vec2-base"
WAV2VEC_REVISION = "3991242c806928916fff4a8c0e4f76acf661b743"
LIVEACT_FILES = [
    "config.json",
    "diffusion_pytorch_model*",
    "Wan2.1_VAE.pth",
    CLIP_FILE,
    T5_FILE,
    "google/umt5-xxl/*",
]
SAMPLE_RATE_HZ = 16000
# Note (Junnan Li): the audio encoder was trained on 25 fps features, so the speech is sped up to put 25 feature frames in each 20 video frames.
FEATURE_FPS = 25
AUDIO_GAIN = 3.0
VAE_STRIDE = (4, 8, 8)
BLOCK_LATENTS = CHUNK_FRAMES // VAE_STRIDE[0]
WINDOW_FRAMES = (MEMORY_LATENTS + BLOCK_LATENTS - 1) * VAE_STRIDE[0] + 1
TIMESTEPS = (1000.0, 937.5, 833.33333333, 0.0)
AUDIO_STEPS = (1, 2)
SEED = 42
DEFAULT_PROMPT = "一个人在说话"


@dataclass(frozen=True, kw_only=True)
class LiveActState(RendererState):
    # Note (Junnan Li): The noise generator after the Session's last chunk, and whether it had none. The memory and the decoder's causal cache are not part of it: the authors' model never goes back, so a chunk rendered again reads the ones the model holds now.
    generator_state: torch.Tensor
    first: bool


def portrait_pixels(image: Image.Image, width: int, height: int) -> torch.Tensor:
    """The portrait scaled to cover width x height and center-cropped, in [-1, 1], (1, 3, 1, height, width)."""
    # Note (Junnan Li): A camera stores a picture as its sensor read it and writes which way is up in a tag.
    image = ImageOps.exif_transpose(image).convert("RGB")
    scale = max(width / image.width, height / image.height)
    image = image.resize(
        (round(image.width * scale), round(image.height * scale)),
        resample=Image.BICUBIC,
    )
    left = (image.width - width) // 2
    top = (image.height - height) // 2
    image = image.crop((left, top, left + width, top + height))
    picture = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)
    return ((picture - 0.5) / 0.5).permute(2, 0, 1)[None, :, None]


class LiveActModel:
    def __init__(
        self,
        device: torch.device,
        image: Image.Image,
        *,
        width: int,
        height: int,
        prompt: str,
        group: dist.ProcessGroup | None = None,
        fp8: bool = True,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        snapshot = Path(
            snapshot_download(
                LIVEACT_REPO, revision=LIVEACT_REVISION, allow_patterns=LIVEACT_FILES
            )
        )
        config = json.loads((snapshot / "config.json").read_text())
        with torch.device("meta"):
            self.transformer = LiveActTransformer(
                **{
                    key: config[key]
                    for key in (
                        "in_dim",
                        "dim",
                        "ffn_dim",
                        "freq_dim",
                        "out_dim",
                        "num_heads",
                        "num_layers",
                        "eps",
                        "text_len",
                        "audio_window",
                        "intermediate_dim",
                        "output_dim",
                        "context_tokens",
                        "vae_scale",
                    )
                },
                group=group,
            )
        expected = self.transformer.state_dict().keys()
        state = {}
        for shard in sorted(snapshot.glob("diffusion_pytorch_model-*.safetensors")):
            state.update(
                {
                    key: value.to(torch.bfloat16)
                    for key, value in load_file(shard, device=str(device)).items()
                    if key in expected
                }
            )
        self.transformer.load_state_dict(state, assign=True)
        del state
        self.transformer.freqs = self.transformer.freqs.to(device)
        self.transformer.eval().requires_grad_(False)
        if fp8 and supports_fp8(device):
            for block in self.transformer.blocks:
                quantize_linears(block)
        else:
            pass
        self.forward = self.transformer
        self.vae = AutoencoderKLWan()
        self.vae.load_state_dict(
            convert_wan_vae_to_diffusers(
                torch.load(
                    snapshot / "Wan2.1_VAE.pth", map_location="cpu", weights_only=True
                )
            )
        )
        self.vae.to(device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.latent_mean = torch.tensor(
            self.vae.config.latents_mean, dtype=torch.bfloat16, device=device
        ).view(1, -1, 1, 1, 1)
        self.latent_inv_std = (
            1.0
            / torch.tensor(
                self.vae.config.latents_std, dtype=torch.bfloat16, device=device
            )
        ).view(1, -1, 1, 1, 1)
        wav2vec = snapshot_download(WAV2VEC_REPO, revision=WAV2VEC_REVISION)
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(wav2vec)
        # Note (Junnan Li): The checkpoint is a pretraining one; loaded as one, every weight has a place and no load report is printed.
        self.audio_encoder = (
            Wav2Vec2ForPreTraining.from_pretrained(wav2vec, dtype=torch.bfloat16)
            .wav2vec2.to(device)
            .eval()
            .requires_grad_(False)
        )
        self.frame_tokens = (height // (PATCH_SIZE[1] * VAE_STRIDE[1])) * (
            width // (PATCH_SIZE[2] * VAE_STRIDE[2])
        )
        cache_tokens = self.frame_tokens * (MEMORY_LATENTS + BLOCK_LATENTS)
        self.decoder = StreamingDecoder(
            self.vae,
            self.latent_mean,
            self.latent_inv_std,
            height // VAE_STRIDE[1],
            group,
            self.transformer.rank,
            self.transformer.world,
        )
        heads = config["num_heads"] // self.transformer.world
        self.cache = {
            step: {
                layer: {
                    name: torch.zeros(
                        [1, cache_tokens, heads, config["dim"] // config["num_heads"]],
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    for name in ("k", "v")
                }
                for layer in range(config["num_layers"])
            }
            for step in range(len(TIMESTEPS) - 1)
        }
        self.timesteps = [
            torch.tensor([step], dtype=torch.float32, device=device)
            for step in TIMESTEPS
        ]
        self.generator = torch.Generator(device)
        picture = portrait_pixels(image, width, height).to(device, torch.bfloat16)
        with torch.no_grad():
            self.context = self.transformer.embed_context(
                text_context(snapshot, prompt).to(device, torch.bfloat16),
                clip_features(snapshot, picture),
            )
            padded = torch.concat(
                [
                    picture,
                    torch.zeros(
                        1,
                        3,
                        WINDOW_FRAMES - 1,
                        height,
                        width,
                        dtype=picture.dtype,
                        device=device,
                    ),
                ],
                dim=2,
            )
            latents = self.vae.encode(padded).latent_dist.mode()
            latents = (latents - self.latent_mean) * self.latent_inv_std
            # Note (Junnan Li): One mask channel per frame a latent frame covers, set on the portrait's latent frame.
            mask = torch.zeros(
                1,
                VAE_STRIDE[0],
                *latents.shape[2:],
                dtype=torch.bfloat16,
                device=device,
            )
            mask[:, :, 0] = 1
            self.condition = torch.concat([mask, latents], dim=1)[0]
        # Note (Junnan Li): A Session starts from the seed, as the authors' pipeline does.
        self.first_state = LiveActState(
            generator_state=torch.Generator(device).manual_seed(SEED).get_state(),
            first=True,
        )
        self.primed = False
        self.primed_memory: list[torch.Tensor] = []
        self.primed_decoder_cache: tuple[torch.Tensor | str | None, ...] = ()

    @torch.no_grad()
    def audio_features(self, speech: np.ndarray) -> torch.Tensor:
        audio = tempo(speech, SAMPLE_RATE_HZ, FEATURE_FPS / FPS) * np.float32(
            AUDIO_GAIN
        )
        values = self.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE_HZ
        ).input_values
        values = torch.from_numpy(np.squeeze(values)).to(self.device, torch.bfloat16)[
            None
        ]
        features = self.audio_encoder.feature_extractor(values).transpose(1, 2)
        length = int(audio.size / SAMPLE_RATE_HZ * FEATURE_FPS)
        features = F.interpolate(
            features.transpose(1, 2), size=length, align_corners=True, mode="linear"
        ).transpose(1, 2)
        hidden, _ = self.audio_encoder.feature_projection(features)
        encoder = self.audio_encoder.encoder
        hidden = encoder.layer_norm(hidden + encoder.pos_conv_embed(hidden))
        layers = []
        for layer in encoder.layers:
            hidden = layer(hidden)
            layers.append(hidden)
        embedding = torch.stack(layers, dim=1)[0].transpose(0, 1)
        reach = torch.arange(-LOOKAHEAD_FRAMES, LOOKAHEAD_FRAMES + 1)
        centers = torch.arange(WINDOW_FRAMES)[:, None] + reach[None]
        return embedding[centers.clamp(0, embedding.shape[0] - 1)][None]

    def randn(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(
            shape, generator=self.generator, dtype=torch.bfloat16, device=self.device
        )

    def run_block(
        self, block: int, audio: torch.Tensor, update_cache: bool
    ) -> torch.Tensor | None:
        if block == 0:
            start, end = 0, MEMORY_LATENTS
        else:
            start, end = MEMORY_LATENTS, MEMORY_LATENTS + BLOCK_LATENTS
        latent = self.randn(
            (
                self.transformer.out_dim,
                end - start,
                self.height // VAE_STRIDE[1],
                self.width // VAE_STRIDE[2],
            )
        )
        for step in range(len(TIMESTEPS) - 1):
            timestep = self.timesteps[step]
            noise = self.forward(
                latent,
                timestep,
                y=self.condition[:, start:end],
                context=self.context,
                audio=audio,
                cache=self.cache[step],
                start=start * self.frame_tokens,
                end=end * self.frame_tokens,
                update_cache=update_cache,
                skip_audio=step not in AUDIO_STEPS,
            )
            x0 = latent - noise * (timestep[0] / 1000)
            after = self.timesteps[step + 1][0] / 1000
            latent = (1 - after) * x0 + self.randn(x0.shape) * after
        if self.transformer.rank >= self.decoder.parts:
            return None
        else:
            pass
        video = self.decoder.decode(latent, block == 0)
        return video if self.transformer.rank == 0 else None

    def memory(self) -> list[torch.Tensor]:
        # Note (Junnan Li): Only block 0 writes the memory's first frames, and it runs once, at priming, so a Session's first chunk restores the rest.
        start = KEPT_MEMORY_LATENTS * self.frame_tokens
        end = MEMORY_LATENTS * self.frame_tokens
        return [
            tensor[:, start:end]
            for layers in self.cache.values()
            for names in layers.values()
            for tensor in names.values()
        ]

    @torch.no_grad()
    def prime(self, silence: np.ndarray) -> None:
        # Note (Junnan Li): block 0 runs once, on silence, and every Session starts from its caches, as the authors' real-time demo does, so a first chunk runs one block.
        self.generator.manual_seed(SEED)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.run_block(0, self.audio_features(silence), update_cache=False)
        self.primed_memory = [tensor.clone() for tensor in self.memory()]
        self.primed_decoder_cache = tuple(self.decoder.cache)
        self.primed = True
        self.first_state = LiveActState(
            generator_state=self.generator.get_state(), first=True
        )

    @torch.no_grad()
    def render(
        self, state: LiveActState, speech: np.ndarray
    ) -> tuple[LiveActState, np.ndarray | None]:
        with device_guard(self.device):
            if state.first and self.primed:
                for tensor, primed in zip(
                    self.memory(), self.primed_memory, strict=True
                ):
                    tensor.copy_(primed)
                # Note (Junnan Li): The decoder replaces its cache entries rather than writing into them, so the primed entries are kept without a copy.
                self.decoder.cache = list(self.primed_decoder_cache)
            else:
                pass
            self.generator.set_state(state.generator_state)
            audio = self.audio_features(speech)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                # Note (Junnan Li): Unprimed, a Session's first chunk also runs block 0, which reads the portrait, and shows none of its frames.
                if state.first and not self.primed:
                    self.run_block(0, audio, update_cache=False)
                else:
                    pass
                video = self.run_block(1, audio, update_cache=not state.first)
            next_state = LiveActState(
                generator_state=self.generator.get_state(), first=False
            )
            if video is None:
                return next_state, None
            else:
                pass
            frames = ((video[0].float().permute(1, 2, 3, 0) + 1.0) * 127.5).clamp(
                0, 255
            )
            return next_state, frames.to(torch.uint8).cpu().numpy()


__all__ = [
    "LiveActModel",
    "LiveActState",
    "SAMPLE_RATE_HZ",
    "WINDOW_FRAMES",
]
