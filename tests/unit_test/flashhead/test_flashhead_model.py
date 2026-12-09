# SPDX-License-Identifier: Apache-2.0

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
    match_colors,
    portrait_tensor,
    rgb_to_lab,
    shifted_timestep,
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
    matched = match_colors(video, reference)
    assert matched.shape == video.shape
    assert torch.allclose(
        match_colors(reference.repeat(1, 1, 2, 1, 1), reference),
        reference.repeat(1, 1, 2, 1, 1),
        atol=1e-3,
    )
    lab = rgb_to_lab(((matched + 1) / 2).permute(0, 2, 3, 4, 1))
    reference_lab = rgb_to_lab(((reference + 1) / 2).permute(0, 2, 3, 4, 1))
    assert (lab.mean(dim=(2, 3)) - reference_lab.mean(dim=(2, 3))).abs().max() < 0.5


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
