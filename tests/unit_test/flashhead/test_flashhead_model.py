# SPDX-License-Identifier: Apache-2.0

import io

import numpy as np
import pytest
import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from PIL import Image

from sglang_omni.models.flashhead.model import (
    TIMESTEPS,
    FlashHeadModel,
    apply_rope,
    audio_windows,
    grid_rope,
    lab_statistics,
    match_colors,
    portrait_tensor,
    rgb_to_lab,
    shifted_timestep,
)
from sglang_omni.models.flashhead.node import CHUNK_FRAMES, GENERATED_FRAMES
from sglang_omni.models.flashhead.renderer import FlashHeadRenderer
from sglang_omni.models.flashhead.session import ChunkGeometry

GEOMETRY = ChunkGeometry(
    fps=25,
    chunk_frames=CHUNK_FRAMES,
    context_samples=128000 - CHUNK_FRAMES * 640,
    lookahead_samples=0,
)


def official_audio_embedding(features, start, end):
    """FlashHead's get_audio_embedding after preprocess_audio."""
    indices = (torch.arange(2 * 2 + 1) - 2) * 1
    center = torch.arange(start, end, 1).unsqueeze(1) + indices.unsqueeze(0)
    center = torch.clamp(center, min=0, max=end - 1)
    return features[center][None, ...].contiguous()


def test_a_chunks_audio_windows_are_the_official_ones():
    features = torch.randn(200, 12, 4)
    native = audio_windows(features, 183, 200)
    assert native.shape == (1, 17, 5, 12, 4)
    assert torch.equal(native, official_audio_embedding(features, 183, 200))


def official_rope(x, f, h, w):
    """FlashHead's precompute_freqs_cis_3d and rope_apply on one sample."""

    def freqs_cis(dim, end=1024):
        freqs = 1.0 / (
            10000.0 ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim)
        )
        return torch.polar(
            torch.ones(end, dim // 2, dtype=torch.float64),
            torch.outer(torch.arange(end), freqs),
        )

    dim = x.shape[3]
    freqs = torch.cat(
        [freqs_cis(dim - 2 * (dim // 3)), freqs_cis(dim // 3), freqs_cis(dim // 3)],
        dim=1,
    )
    s, n, c = x.size(1), x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    x_i = torch.view_as_complex(x[0, :s].to(torch.float64).reshape(s, n, -1, 2))
    freqs_i = torch.cat(
        [
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(f * h * w, 1, -1)
    return torch.view_as_real(x_i * freqs_i).flatten(2).unsqueeze(0).to(x.dtype)


def test_the_3d_rotary_embedding_is_the_official_one():
    x = torch.randn(1, 3 * 4 * 5, 2, 128, dtype=torch.bfloat16)
    native = apply_rope(x, grid_rope(128, 3, 4, 5))
    assert torch.equal(native, official_rope(x, 3, 4, 5))


def test_the_four_steps_are_the_official_shifted_timesteps():
    shifted = [shifted_timestep(torch.tensor([t])).item() for t in TIMESTEPS]
    assert shifted == pytest.approx([1000.0, 937.5, 2500 / 3, 625.0, 0.0])


def test_a_portrait_is_scaled_to_cover_the_square_and_center_cropped():
    picture = np.zeros((300, 600, 3), dtype=np.uint8)
    picture[:, 250:350] = 255
    tensor = portrait_tensor(Image.fromarray(picture))
    assert tensor.shape == (1, 3, 1, 512, 512) and tensor.dtype == torch.uint8
    row = tensor[0, 0, 0, 256].numpy()
    assert row[256] == 255 and row[0] == 0 and row[-1] == 0


def test_color_matching_moves_each_frames_lab_statistics_to_the_reference():
    torch.manual_seed(0)
    reference = torch.rand(1, 3, 1, 32, 32) * 0.6 - 0.3
    video = torch.rand(1, 3, 4, 32, 32) * 0.4 + 0.2
    matched = match_colors(video, *lab_statistics(reference))
    assert matched.shape == video.shape
    assert torch.allclose(
        match_colors(reference.repeat(1, 1, 2, 1, 1), *lab_statistics(reference)),
        reference.repeat(1, 1, 2, 1, 1),
        atol=1e-3,
    )
    lab = rgb_to_lab(((matched + 1) / 2).permute(0, 2, 3, 4, 1))
    reference_lab = rgb_to_lab(((reference + 1) / 2).permute(0, 2, 3, 4, 1))
    assert (lab.mean(dim=(2, 3)) - reference_lab.mean(dim=(2, 3))).abs().max() < 0.5


class StubModel:
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self) -> None:
        self.motion_in: list[torch.Tensor] = []
        self.noise: list[float] = []
        self.audio_shapes: list[tuple[int, ...]] = []

    def reference(self, picture):
        portrait = (portrait_tensor(picture).float() / 255 - 0.5) * 2
        return portrait, torch.zeros(128, 3, 16, 16)

    def audio_features(self, speech):
        frames = int(len(speech) * 25 / 16000)
        return torch.full((frames, 12, 768), float(np.abs(speech).max()))

    def generate(
        self, audio, motion_latents, reference_latents, portrait_colors, generator
    ):
        self.audio_shapes.append(tuple(audio.shape))
        self.motion_in.append(motion_latents)
        self.noise.append(torch.rand(1, generator=generator).item())
        level = audio.max() * 2 - 1
        video = torch.full((1, 3, GENERATED_FRAMES, 512, 512), float(level))
        return video, motion_latents + 1


def test_the_renderer_starts_a_session_from_the_portrait_and_carries_its_state():
    model = StubModel()
    picture = Image.fromarray(np.full((512, 512, 3), 200, dtype=np.uint8))
    renderer = FlashHeadRenderer(model, picture, GEOMETRY)
    assert np.asarray(
        Image.open(io.BytesIO(renderer.idle_picture))
    ).mean() == pytest.approx(200, abs=1)
    loud = np.ones(GEOMETRY.window_samples, dtype=np.float32)
    state, first = renderer.render(None, loud)
    _, second = renderer.render(state, loud)
    again, _ = renderer.render(None, loud)
    assert len(first) == len(second) == GEOMETRY.chunk_frames
    assert model.audio_shapes[0] == (1, GENERATED_FRAMES, 5, 12, 768)
    assert model.motion_in[0].shape[1] == 1
    assert torch.equal(model.motion_in[1], model.motion_in[0] + 1)
    assert model.noise[2] == model.noise[0] != model.noise[1]
    assert np.asarray(Image.open(io.BytesIO(first[0]))).mean() > 250
    assert torch.equal(again.motion_latents, state.motion_latents)


class StubPosterior:
    def __init__(self, video):
        self.latent_dist = DiagonalGaussianDistribution(
            torch.cat([video, torch.zeros_like(video)], dim=1)
        )


def test_a_sessions_latents_do_not_depend_on_what_else_drew_random_numbers():
    model = object.__new__(FlashHeadModel)
    model.vae_encode = StubPosterior
    model.latents_mean = torch.zeros(1, 3, 1, 1, 1)
    model.latents_std = torch.ones(1, 3, 1, 1, 1)
    video = torch.zeros(1, 3, 2, 4, 4)
    first = model.encode(video, torch.Generator().manual_seed(7))
    torch.rand(100)
    other = model.encode(video, torch.Generator().manual_seed(8))
    again = model.encode(video, torch.Generator().manual_seed(7))
    assert torch.equal(first, again)
    assert not torch.equal(first, other)
