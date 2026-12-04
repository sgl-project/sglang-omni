# SPDX-License-Identifier: Apache-2.0
# SoulX-LiveAct streaming inference (Soul AI Lab, arXiv:2603.11746): the steps of its generate.py --steam_audio, one block per chunk.
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from diffusers import AutoencoderKLWan
from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import load_file
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from sglang_omni.models.liveact.decoder import StreamingDecoder
from sglang_omni.models.liveact.encoders import (
    CLIP_FILE,
    T5_FILE,
    clip_features,
    text_context,
)
from sglang_omni.models.liveact.fp8_kernels import quantize_linears, supports_fp8
from sglang_omni.models.liveact.node import FPS
from sglang_omni.models.liveact.tempo import tempo
from sglang_omni.models.liveact.transformer import (
    BLOCK_LATENTS,
    MEMORY_LATENTS,
    PATCH_SIZE,
    LiveActTransformer,
)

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
WINDOW_FRAMES = (MEMORY_LATENTS + BLOCK_LATENTS - 1) * VAE_STRIDE[0] + 1
FEATURE_REACH = 2
TIMESTEPS = (1000.0, 937.5, 833.33333333, 0.0)
AUDIO_STEPS = (1, 2)
DEFAULT_PROMPT = "一个人在说话"


def center_crop(image: Image.Image, width: int, height: int) -> Image.Image:
    scale = max(width / image.width, height / image.height)
    resized = image.resize(
        (round(image.width * scale), round(image.height * scale)),
        resample=Image.BICUBIC,
    )
    left = (resized.width - width) // 2
    top = (resized.height - height) // 2
    return resized.crop((left, top, left + width, top + height))


def first_frame_mask(
    frames: int, height: int, width: int, device: torch.device
) -> torch.Tensor:
    mask = torch.ones(
        1, frames, height // VAE_STRIDE[1], width // VAE_STRIDE[2], device=device
    )
    mask[:, 1:] = 0
    mask = torch.concat(
        [torch.repeat_interleave(mask[:, 0:1], repeats=4, dim=1), mask[:, 1:]], dim=1
    )
    mask = mask.view(1, mask.shape[1] // 4, 4, *mask.shape[2:])
    return mask.transpose(1, 2).to(torch.bfloat16)


class LiveActModel:
    def __init__(
        self,
        device: torch.device,
        image: Image.Image,
        *,
        width: int,
        height: int,
        prompt: str = DEFAULT_PROMPT,
        seed: int = 42,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        self.seed = seed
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
                }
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
        if supports_fp8(device):
            # Note (Junnan Li): the authors' real-time setup runs the transformer's linear layers in FP8, as these blocks do on Hopper and later GPUs.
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
        # Note (Junnan Li): cuDNN runs the decoder's 3D convolutions faster on channels-last weights.
        for module in self.vae.decoder.modules():
            if isinstance(module, torch.nn.Conv3d):
                module.weight.data = module.weight.data.to(
                    memory_format=torch.channels_last_3d
                )
            else:
                pass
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
        self.audio_encoder = (
            Wav2Vec2Model.from_pretrained(wav2vec, dtype=torch.bfloat16)
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        self.frame_tokens = (height // (PATCH_SIZE[1] * VAE_STRIDE[1])) * (
            width // (PATCH_SIZE[2] * VAE_STRIDE[2])
        )
        cache_tokens = self.frame_tokens * (MEMORY_LATENTS + BLOCK_LATENTS)
        if group is not None:
            self.transformer.parallelize(group)
        else:
            pass
        self.rank = 0 if group is None else dist.get_rank(group)
        self.group = group
        self.decoder = StreamingDecoder(
            self.vae,
            self.latent_mean,
            self.latent_inv_std,
            height // VAE_STRIDE[1],
            group,
        )
        heads = config["num_heads"] // (
            1 if group is None else dist.get_world_size(group)
        )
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
        picture = torch.from_numpy(
            np.asarray(
                center_crop(image.convert("RGB"), width, height), dtype=np.float32
            )
            / 255.0
        )
        picture = ((picture - 0.5) / 0.5).permute(2, 0, 1)
        picture = picture[None, :, None].to(device, torch.bfloat16)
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
            self.condition = torch.concat(
                [first_frame_mask(WINDOW_FRAMES, height, width, device), latents],
                dim=1,
            )[0]
        self.blocks = 0
        self.primed = None
        self.sessions = 0

    def compile(self) -> None:
        self.forward = torch.compile(self.transformer)
        self.decoder.compile()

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
        reach = torch.arange(-FEATURE_REACH, FEATURE_REACH + 1)
        centers = torch.arange(WINDOW_FRAMES)[:, None] + reach[None]
        return embedding[centers.clamp(0, embedding.shape[0] - 1)][None]

    def randn(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(
            shape, generator=self.generator, dtype=torch.bfloat16, device=self.device
        )

    def run_block(self, block: int, audio: torch.Tensor) -> torch.Tensor | None:
        first = min(block, 1)
        start = (0, MEMORY_LATENTS)[first]
        end = start + (MEMORY_LATENTS, BLOCK_LATENTS)[first]
        latent = self.randn(
            (
                16,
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
                update_cache=block > 1,
                skip_audio=step not in AUDIO_STEPS,
            )
            x0 = latent + (-noise) * (timestep[0] / 1000 - 0.0)
            after = self.timesteps[step + 1][0] / 1000
            latent = (1 - after) * x0 + self.randn(x0.shape) * after
        if self.rank >= self.decoder.parts:
            return None
        else:
            pass
        video = self.decoder.decode(latent, first == 0)
        return video if self.rank == 0 else None

    def prime_fits(self) -> bool:
        # Note (Junnan Li): the copy of block 0's caches goes beside the peak a Session reached, with a tenth of the GPU spare, and every GPU must agree.
        tokens = MEMORY_LATENTS * self.frame_tokens
        copy = sum(
            tensor[:, :tokens].nbytes
            for layers in self.cache.values()
            for names in layers.values()
            for tensor in names.values()
        )
        total = torch.cuda.get_device_properties(self.device).total_memory
        fits = torch.tensor(
            float(torch.cuda.max_memory_allocated(self.device) + copy < 0.9 * total),
            device=self.device,
        )
        if self.group is not None:
            dist.all_reduce(fits, op=dist.ReduceOp.MIN, group=self.group)
        else:
            pass
        return bool(fits.item())

    def prime(self, speech: np.ndarray) -> None:
        # Note (Junnan Li): block 0 runs once, on silence, and every Session starts from its caches, as the authors' real-time demo does, so a first chunk runs one block.
        self.generator.manual_seed(self.seed)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.run_block(0, self.audio_features(np.zeros_like(speech)))
        tokens = MEMORY_LATENTS * self.frame_tokens
        self.primed = (
            {
                (step, layer, name): tensor[:, :tokens].clone()
                for step, layers in self.cache.items()
                for layer, names in layers.items()
                for name, tensor in names.items()
            },
            self.generator.get_state(),
            [
                entry.clone() if isinstance(entry, torch.Tensor) else entry
                for entry in self.decoder.cache
            ],
        )

    def restore_primed(self) -> None:
        kv, generator, decode_cache = self.primed
        tokens = MEMORY_LATENTS * self.frame_tokens
        for (step, layer, name), tensor in kv.items():
            self.cache[step][layer][name][:, :tokens].copy_(tensor)
        self.generator.set_state(generator)
        self.decoder.cache = [
            entry.clone() if isinstance(entry, torch.Tensor) else entry
            for entry in decode_cache
        ]

    @torch.no_grad()
    def render(self, restart: bool, speech: np.ndarray) -> torch.Tensor | None:
        audio = self.audio_features(speech)
        if restart:
            self.sessions += 1
            if self.primed is None and self.sessions == 2 and self.prime_fits():
                self.prime(speech)
            else:
                pass
            if self.primed is None:
                self.generator.manual_seed(self.seed)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    self.run_block(0, audio)
            else:
                self.restore_primed()
            self.blocks = 0
        else:
            pass
        self.blocks += 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            video = self.run_block(self.blocks, audio)
        if video is None:
            return None
        else:
            pass
        frames = ((video[0].float() + 1.0) * 127.5).clamp(0, 255)
        return frames.to(torch.uint8).transpose(0, 1)


__all__ = [
    "LiveActModel",
    "SAMPLE_RATE_HZ",
    "WINDOW_FRAMES",
]
