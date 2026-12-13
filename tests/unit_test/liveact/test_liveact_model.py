# SPDX-License-Identifier: Apache-2.0

import functools
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers import AutoencoderKLWan
from PIL import Image

from sglang_omni.models.liveact import encoders
from sglang_omni.models.liveact.decoder import StreamingDecoder
from sglang_omni.models.liveact.model import (
    BLOCK_LATENTS,
    PROMPT_CACHE_SIZE,
    SEED,
    TIMESTEPS,
    WINDOW_FRAMES,
    LiveActModel,
    LiveActState,
    portrait_pixels,
)
from sglang_omni.models.liveact.transformer import MEMORY_LATENTS, LiveActTransformer

EXIF_ORIENTATION = 0x0112
HEADS = 4
HEAD_DIM = 32
LAYERS = 2
LATENT_CHANNELS = 16
SIZE = 64
# Note (Junnan Li): The meta device stands in for the GPU, which the unit tests do not have.
GPU = torch.device("meta")
CPU = torch.device("cpu")


def tiny_model(prime: bool = True) -> LiveActModel:
    """LiveActModel's chunk steps over a two-layer transformer and a small VAE on the CPU, primed or not, with speech features that are the speech's first sample."""
    torch.manual_seed(0)
    transformer = LiveActTransformer(
        in_dim=LATENT_CHANNELS + 20,
        dim=HEADS * HEAD_DIM,
        ffn_dim=256,
        freq_dim=256,
        out_dim=LATENT_CHANNELS,
        num_heads=HEADS,
        num_layers=LAYERS,
        eps=1e-6,
        text_len=8,
        audio_window=5,
        intermediate_dim=32,
        output_dim=64,
        context_tokens=4,
        vae_scale=4,
    )
    vae = AutoencoderKLWan(base_dim=8, z_dim=LATENT_CHANNELS, dim_mult=[1, 2, 2, 2])
    for parameter in [*transformer.parameters(), *vae.parameters()]:
        parameter.data.normal_(0, 0.05)
    # Note (Junnan Li): The model holds bf16 weights and caches, as it does on the GPU.
    transformer.to(torch.bfloat16)
    vae.to(torch.bfloat16)
    model = object.__new__(LiveActModel)
    model.device = torch.device("cpu")
    model.width = model.height = SIZE
    model.transformer = transformer.eval()
    model.forward = model.transformer
    model.vae = vae.eval()
    model.latent_mean = torch.zeros(1, LATENT_CHANNELS, 1, 1, 1, dtype=torch.bfloat16)
    model.latent_inv_std = torch.ones(1, LATENT_CHANNELS, 1, 1, 1, dtype=torch.bfloat16)
    model.decoder = StreamingDecoder(
        model.vae, model.latent_mean, model.latent_inv_std, SIZE // 8, None, 0, 1
    )
    model.frame_tokens = (SIZE // 16) ** 2
    model.cache = {
        step: {
            layer: {
                name: torch.zeros(
                    1,
                    model.frame_tokens * (MEMORY_LATENTS + BLOCK_LATENTS),
                    HEADS,
                    HEAD_DIM,
                    dtype=torch.bfloat16,
                )
                for name in ("k", "v")
            }
            for layer in range(LAYERS)
        }
        for step in range(len(TIMESTEPS) - 1)
    }
    model.timesteps = [torch.tensor([step]) for step in TIMESTEPS]
    model.generator = torch.Generator()
    model.default_text = torch.randn(5, 4096, dtype=torch.bfloat16)
    model.default_clip = torch.randn(1, 257, 1280, dtype=torch.bfloat16)
    with torch.no_grad():
        model.default_context = transformer.embed_context(
            model.default_text, model.default_clip
        )
    model.default_condition = torch.randn(
        20, MEMORY_LATENTS + BLOCK_LATENTS, SIZE // 8, SIZE // 8, dtype=torch.bfloat16
    )
    model.context, model.condition = model.default_context, model.default_condition

    def audio_features(speech: np.ndarray) -> torch.Tensor:
        return torch.full(
            (1, WINDOW_FRAMES, 5, 12, 768), float(speech[0]), dtype=torch.bfloat16
        )

    model.audio_features = audio_features
    model.prime = prime
    return model


def cpu_autocast(monkeypatch) -> None:
    autocast = torch.autocast
    # Note (Junnan Li): The model autocasts on CUDA; on the CPU the same autocast runs as the CPU's.
    monkeypatch.setattr(
        torch, "autocast", lambda device_type, **kwargs: autocast("cpu", **kwargs)
    )


def render_chunks(
    model: LiveActModel, speeches: list[np.ndarray]
) -> tuple[list[LiveActState], list[torch.Tensor]]:
    states = [model.first_state(SEED, None)]
    videos = []
    for speech in speeches:
        state, video = model.render(states[-1], speech)
        states.append(state)
        videos.append(video)
    return states, videos


def test_a_chunk_rendered_again_from_its_state_draws_its_noise(monkeypatch):
    """An interrupt renders a taken-back chunk again from its state's generator; the memory is the model's own, so the transformer here ignores it."""
    cpu_autocast(monkeypatch)
    model = tiny_model()
    model.forward = lambda latent, *args, **kwargs: torch.zeros_like(latent)
    latents = []
    decode = model.decoder.decode
    monkeypatch.setattr(
        model.decoder,
        "decode",
        lambda latent, first: latents.append(latent) or decode(latent, first),
    )
    speeches = [np.full(1, value, dtype=np.float32) for value in (0.1, 0.2, 0.3)]
    states, _ = render_chunks(model, speeches)
    again, _ = model.render(states[1], speeches[1])
    assert torch.equal(latents[-1], latents[-3])
    assert torch.equal(again.generator_state, states[2].generator_state)


@pytest.mark.parametrize("prime", [True, False])
def test_a_session_starts_over_from_the_first_state(monkeypatch, prime):
    """A Session runs block 0 again, at its open primed or on its first chunk unprimed, so a new Session's chunks repeat the first Session's whatever the caches held."""
    cpu_autocast(monkeypatch)
    model = tiny_model(prime)
    speeches = [np.full(1, value, dtype=np.float32) for value in (0.1, 0.2, 0.3)]
    states, videos = render_chunks(model, speeches)
    again_states, again = render_chunks(model, speeches)
    for video, repeated in zip(videos, again, strict=True):
        assert torch.equal(repeated, video)
    for state, repeated in zip(states, again_states, strict=True):
        assert torch.equal(repeated.generator_state, state.generator_state)


@pytest.mark.parametrize("prime", [True, False])
def test_an_unprimed_session_runs_block_0_on_its_first_chunk(monkeypatch, prime):
    """Primed, a Session's open runs block 0 and every chunk one block; unprimed, a Session's first chunk runs block 0 before its own, as the authors' pipeline does."""
    cpu_autocast(monkeypatch)
    model = tiny_model(prime)
    model.forward = lambda latent, *args, **kwargs: torch.zeros_like(latent)
    blocks = []
    run_block = model.run_block
    monkeypatch.setattr(
        model,
        "run_block",
        lambda block, *args, **kwargs: blocks.append(block)
        or run_block(block, *args, **kwargs),
    )
    state = model.first_state(SEED, None)
    assert blocks == ([0] if prime else [])
    for speech in (0.1, 0.2):
        state, _ = model.render(state, np.full(1, speech, dtype=np.float32))
    assert blocks == [0, 1, 1]


@pytest.mark.parametrize("prime", [True, False])
def test_a_sessions_seed_draws_its_noise(monkeypatch, prime):
    cpu_autocast(monkeypatch)
    model = tiny_model(prime)
    speech = np.full(1, 0.1, dtype=np.float32)
    _, seeded = model.render(model.first_state(7, None), speech)
    _, again = model.render(model.first_state(7, None), speech)
    _, default = model.render(model.first_state(SEED, None), speech)
    assert torch.equal(again, seeded)
    assert not torch.equal(default, seeded)


def test_a_portrait_stored_on_its_side_is_turned_upright():
    """A picture whose orientation tag says it is stored turned is animated the way it is shown."""
    stored = np.zeros((300, 600, 3), dtype=np.uint8)
    stored[:, 250:350] = 255
    picture = Image.fromarray(stored)
    picture.getexif()[EXIF_ORIENTATION] = 6
    pixels = portrait_pixels(picture, SIZE, SIZE)
    assert pixels.shape == (1, 3, 1, SIZE, SIZE)
    assert pixels[0, 0, 0, SIZE // 2].min() == 1
    assert pixels[0, 0, 0, 0, SIZE // 2] == -1 and pixels[0, 0, 0, -1, SIZE // 2] == -1


class PromptEncoder:
    """Stands in for T5: each prompt's encoding is drawn from its length, and the prompts it encoded are kept."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def encode(self, prompt: str) -> torch.Tensor:
        self.prompts.append(prompt)
        generator = torch.Generator().manual_seed(len(prompt))
        return torch.randn(3, 4096, generator=generator).bfloat16()


class PortraitEncoder:
    """Stands in for CLIP: a picture's features are its mean pixel."""

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (1, 257, 1280), pixels.float().mean().item(), dtype=torch.bfloat16
        )


def test_a_sessions_prompt_renders_its_frames_and_the_next_session_without_one_renders_the_stages(
    monkeypatch,
):
    """A prompt is encoded once for every Session that sets it; a Session that sets none renders from the context the stage loaded."""
    cpu_autocast(monkeypatch)
    model = tiny_model()
    encoder = PromptEncoder()
    model.encode_prompt = functools.lru_cache(maxsize=PROMPT_CACHE_SIZE)(encoder.encode)
    speech = np.full(1, 0.1, dtype=np.float32)
    _, default = model.render(model.first_state(SEED, None), speech)
    renders = []
    for _ in range(2):
        avatar = model.encode_avatar(None, "a person smiling")
        assert (avatar.clip, avatar.pixels) == (None, None)
        renders.append(model.render(model.first_state(SEED, avatar), speech)[1])
    state = model.first_state(SEED, None)
    assert model.context is model.default_context
    assert model.condition is model.default_condition
    _, restored = model.render(state, speech)
    assert encoder.prompts == ["a person smiling"]
    assert not torch.equal(renders[0], default)
    assert torch.equal(renders[1], renders[0])
    assert torch.equal(restored, default)


def test_a_sessions_portrait_is_its_condition_and_the_stages_prompt_stays(
    monkeypatch,
):
    cpu_autocast(monkeypatch)
    model = tiny_model()
    model.portrait_encoder = PortraitEncoder()
    speech = np.full(1, 0.1, dtype=np.float32)
    _, default = model.render(model.first_state(SEED, None), speech)
    gradient = np.tile(np.arange(0, 240, 3, dtype=np.uint8), (48, 1))
    picture = io.BytesIO()
    Image.fromarray(np.stack([gradient] * 3, axis=-1)).save(picture, format="PNG")
    avatar = model.encode_avatar(picture.getvalue(), None)
    assert avatar.text is None
    assert avatar.pixels.shape == (1, 3, 1, SIZE, SIZE)
    state = model.first_state(SEED, avatar)
    assert torch.equal(model.condition, model.encode_condition(avatar.pixels))
    with torch.no_grad():
        context = model.transformer.embed_context(model.default_text, avatar.clip)
    for session, expected in zip(model.context, context, strict=True):
        for tensor, expected_tensor in zip(session, expected, strict=True):
            assert torch.equal(tensor, expected_tensor)
    _, pictured = model.render(state, speech)
    assert not torch.equal(pictured, default)


class Tokenizer:
    """Stands in for umt5's tokenizer: every prompt is three tokens padded to four."""

    def __call__(self, prompts: list[str], **kwargs) -> SimpleNamespace:
        return SimpleNamespace(
            input_ids=torch.ones(1, 4, dtype=torch.long),
            attention_mask=torch.tensor([[1, 1, 1, 0]]),
        )


class TextEncoder:
    """Stands in for T5: it keeps the devices of the tokens it is given."""

    def __init__(self) -> None:
        self.devices: list[tuple[torch.device, torch.device]] = []

    def __call__(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> SimpleNamespace:
        self.devices.append((input_ids.device, attention_mask.device))
        return SimpleNamespace(last_hidden_state=torch.ones(1, 4, 8))


@pytest.mark.parametrize("device", [CPU, GPU])
def test_t5_encodes_a_prompt_on_its_device_and_gives_the_encoding_on_the_cpu(device):
    encoder = object.__new__(encoders.PromptEncoder)
    encoder.device = device
    encoder.tokenizer = Tokenizer()
    encoder.encoder = TextEncoder()
    text = encoder.encode("a person talking")
    assert encoder.encoder.devices == [(device, device)]
    assert text.device == CPU
    assert text.shape == (3, 8)


class VisionModel:
    """Stands in for CLIP's vision transformer: it keeps where it was moved and where it encoded."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.encoded_on: list[torch.device] = []

    def to(self, device: torch.device | str) -> "VisionModel":
        self.device = torch.device(device)
        return self

    def __call__(self, pixels: torch.Tensor) -> torch.Tensor:
        self.encoded_on.append(self.device)
        return pixels.mean().reshape(1)


@pytest.mark.parametrize("offload", [True, False])
def test_clip_is_on_the_gpu_to_encode_and_offloaded_moves_back_to_the_cpu(offload):
    encoder = object.__new__(encoders.PortraitEncoder)
    encoder.device = GPU
    encoder.offload = offload
    encoder.model = VisionModel(CPU if offload else GPU)
    encoder.encode(torch.zeros(1, 3, 1, 16, 16))
    assert encoder.model.encoded_on == [GPU]
    assert encoder.model.device == (CPU if offload else GPU)
