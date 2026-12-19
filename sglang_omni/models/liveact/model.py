# SPDX-License-Identifier: Apache-2.0
# SoulX-LiveAct streaming inference (Soul AI Lab, arXiv:2603.11746): the steps of its generate.py --steam_audio, one block per chunk.
from __future__ import annotations

import functools
import io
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

from sglang_omni.models.liveact.attention import MEMORY_LATENTS
from sglang_omni.models.liveact.decoder import StreamingDecoder
from sglang_omni.models.liveact.encoders import (
    CLIP_FILE,
    T5_FILE,
    PortraitEncoder,
    PromptEncoder,
)
from sglang_omni.models.liveact.fp8_kernels import quantize_linears, supports_fp8
from sglang_omni.models.liveact.node import (
    CHUNK_FRAMES,
    FPS,
    LOOKAHEAD_FRAMES,
    T5Device,
)
from sglang_omni.models.liveact.tempo import tempo
from sglang_omni.models.liveact.transformer import PATCH_SIZE, LiveActTransformer
from sglang_omni.models.speech_video_common.session import RendererState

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
# Note (Junnan Li): The audio encoder was trained on 25 fps features, so the speech is sped up to put 25 feature frames in each 20 video frames.
FEATURE_FPS = 25
AUDIO_GAIN = 3.0
VAE_STRIDE = (4, 8, 8)
BLOCK_LATENTS = CHUNK_FRAMES // VAE_STRIDE[0]
WINDOW_FRAMES = (MEMORY_LATENTS + BLOCK_LATENTS - 1) * VAE_STRIDE[0] + 1
WINDOW_SAMPLES = (WINDOW_FRAMES + LOOKAHEAD_FRAMES) * (SAMPLE_RATE_HZ // FPS)
TIMESTEPS = (1000.0, 937.5, 833.33333333, 0.0)
AUDIO_STEPS = (1, 2)
# Note (Junnan Li): The default --seed of the authors' generate.py and demo.py.
SEED = 42
# Note (Junnan Li): The prompt of every task in the authors' examples/example.json.
DEFAULT_PROMPT = "一个人在说话"
# Note (Junnan Li): An encoding is at most 512 x 4096 bf16 values, 4 MiB, so the cache holds at most 64 MiB.
PROMPT_CACHE_SIZE = 16


@dataclass(frozen=True, kw_only=True)
class LiveActState(RendererState):
    # Note (Junnan Li): The noise generator after the Session's last chunk, and whether it had none; the memory and the decoder's causal cache stay in the model, as the authors' model never goes back.
    generator_state: torch.Tensor
    is_first: bool
    # note (ratish): Which of the model's Sessions the state is of, as the memory it renders from is the model's and holds one Session.
    session: int


@dataclass(frozen=True, kw_only=True)
class AvatarEncoding:
    """A Session's own prompt and portrait encodings, as CPU tensors every GPU can take; a part left out is None, and the stage's is used."""

    text: torch.Tensor | None
    clip: torch.Tensor | None
    pixels: torch.Tensor | None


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
        prime: bool = True,
        t5_device: T5Device = "cpu",
        clip_offload: bool = False,
    ) -> None:
        self.device = device
        self.prime = prime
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
                    for key, value in load_file(
                        shard, device="cpu" if device.type == "xpu" else str(device)
                    ).items()
                    if key in expected
                }
            )
        self.transformer.load_state_dict(state, assign=True)
        del state
        self.transformer.freqs = self.transformer.freqs.to(device)
        self.transformer.eval().requires_grad_(False)
        # note (siju): The bf16 checkpoint is 38 GB, more than a 24 GB card holds, so the blocks reach the device one at a time and are quantized there.
        if fp8 and supports_fp8(device):
            for block in self.transformer.blocks:
                quantize_linears(block.to(device))
        else:
            pass
        self.transformer.to(device)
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
        self.session = 0
        picture = portrait_pixels(image, width, height).to(device, torch.bfloat16)
        # Note (Junnan Li): Every GPU encodes the stage's prompt on the same kind of device, so their contexts match.
        encode_prompt = functools.lru_cache(maxsize=PROMPT_CACHE_SIZE)(
            PromptEncoder(
                snapshot, device if t5_device == "gpu" else torch.device("cpu")
            ).encode
        )
        portrait_encoder = PortraitEncoder(snapshot, device, offload=clip_offload)
        with torch.no_grad():
            self.default_text = encode_prompt(prompt).to(device, torch.bfloat16)
            self.default_clip = portrait_encoder.encode(picture)
            self.default_context = self.transformer.embed_context(
                self.default_text, self.default_clip
            )
            self.default_condition = self.encode_condition(picture)
        self.context, self.condition = self.default_context, self.default_condition
        # Note (Junnan Li): The first GPU encodes a Session's own prompt and portrait and sends the encodings to the others, so only it keeps the encoders.
        if self.transformer.rank == 0:
            self.encode_prompt = encode_prompt
            self.portrait_encoder = portrait_encoder
        else:
            pass

    @torch.no_grad()
    def encode_condition(self, picture: torch.Tensor) -> torch.Tensor:
        """The portrait's latent frame and its mask, which every block reads."""
        padded = torch.concat(
            [
                picture,
                torch.zeros(
                    1,
                    3,
                    WINDOW_FRAMES - 1,
                    self.height,
                    self.width,
                    dtype=picture.dtype,
                    device=self.device,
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
            device=self.device,
        )
        mask[:, :, 0] = 1
        return torch.concat([mask, latents], dim=1)[0]

    @torch.no_grad()
    def encode_avatar(self, image: bytes | None, prompt: str | None) -> AvatarEncoding:
        """Encodes a Session's own portrait on this GPU and its prompt on T5's device."""
        if image is None:
            clip = pixels = None
        else:
            with Image.open(io.BytesIO(image)) as picture:
                pixels = portrait_pixels(picture, self.width, self.height).to(
                    torch.bfloat16
                )
            clip = self.portrait_encoder.encode(pixels.to(self.device)).cpu()
        return AvatarEncoding(
            text=None if prompt is None else self.encode_prompt(prompt),
            clip=clip,
            pixels=pixels,
        )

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

    @torch.no_grad()
    def first_state(self, seed: int, avatar: AvatarEncoding | None) -> LiveActState:
        """The state a Session's first chunk renders from: noise from seed, picture from avatar or the stage's portrait and prompt."""
        # Note (Junnan Li): The stage holds one Session, so the last Session's context and condition are let go before the next one's are made.
        self.context, self.condition = self.default_context, self.default_condition
        if avatar is None:
            pass
        else:
            text = (
                self.default_text
                if avatar.text is None
                else avatar.text.to(self.device, torch.bfloat16)
            )
            if avatar.pixels is None:
                clip = self.default_clip
            else:
                clip = avatar.clip.to(self.device)
                self.condition = self.encode_condition(avatar.pixels.to(self.device))
            self.context = self.transformer.embed_context(text, clip)
        self.session += 1
        self.generator.manual_seed(seed)
        # Note (Junnan Li): Primed, block 0 runs here on silence, so the Session's first chunk runs one block; the authors run it on a task's first speech.
        if self.prime:
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                self.run_block(
                    0,
                    self.audio_features(np.zeros(WINDOW_SAMPLES, dtype=np.float32)),
                    update_cache=False,
                )
        else:
            pass
        return LiveActState(
            generator_state=self.generator.get_state(),
            is_first=True,
            session=self.session,
        )

    @torch.no_grad()
    def render(
        self, state: LiveActState, speech: np.ndarray
    ) -> tuple[LiveActState, torch.Tensor | None]:
        self.generator.set_state(state.generator_state)
        audio = self.audio_features(speech)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            # Note (Junnan Li): Block 0 reads the portrait, and none of its frames are shown.
            if state.is_first and not self.prime:
                self.run_block(0, audio, update_cache=False)
            else:
                pass
            video = self.run_block(1, audio, update_cache=not state.is_first)
        next_state = LiveActState(
            generator_state=self.generator.get_state(),
            is_first=False,
            session=state.session,
        )
        if video is None:
            return next_state, None
        else:
            pass
        frames = ((video[0].float() + 1.0) * 127.5).clamp(0, 255)
        return next_state, frames.to(torch.uint8).transpose(0, 1)


__all__ = [
    "AvatarEncoding",
    "LiveActModel",
    "LiveActState",
    "SAMPLE_RATE_HZ",
    "WINDOW_FRAMES",
]
