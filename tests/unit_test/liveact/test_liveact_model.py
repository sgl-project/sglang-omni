# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
from diffusers import AutoencoderKLWan
from PIL import Image

from sglang_omni.models.liveact.decoder import StreamingDecoder
from sglang_omni.models.liveact.model import (
    BLOCK_LATENTS,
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
    with torch.no_grad():
        model.context = transformer.embed_context(
            torch.randn(5, 4096, dtype=torch.bfloat16),
            torch.randn(1, 257, 1280, dtype=torch.bfloat16),
        )
    model.condition = torch.randn(
        20, MEMORY_LATENTS + BLOCK_LATENTS, SIZE // 8, SIZE // 8, dtype=torch.bfloat16
    )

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
    states = [model.first_state(SEED)]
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
    state = model.first_state(SEED)
    assert blocks == ([0] if prime else [])
    for speech in (0.1, 0.2):
        state, _ = model.render(state, np.full(1, speech, dtype=np.float32))
    assert blocks == [0, 1, 1]


@pytest.mark.parametrize("prime", [True, False])
def test_a_sessions_seed_draws_its_noise(monkeypatch, prime):
    cpu_autocast(monkeypatch)
    model = tiny_model(prime)
    speech = np.full(1, 0.1, dtype=np.float32)
    _, seeded = model.render(model.first_state(7), speech)
    _, again = model.render(model.first_state(7), speech)
    _, default = model.render(model.first_state(SEED), speech)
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
