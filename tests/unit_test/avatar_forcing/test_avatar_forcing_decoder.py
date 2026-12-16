# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from diffusers import AutoencoderKLWan

from sglang_omni.models.avatar_forcing.decoder import (
    TinyDecoder,
    WanDecoder,
    tiny_layers,
)


@pytest.fixture
def wan_decoder() -> WanDecoder:
    """The streaming decoder over a narrow random Wan VAE, uncompiled."""
    torch.manual_seed(0)
    vae = AutoencoderKLWan(base_dim=8, num_res_blocks=1).eval().requires_grad_(False)
    decoder = WanDecoder(
        vae, torch.full((1, 16, 1, 1, 1), 0.1), torch.full((1, 16, 1, 1, 1), 0.5)
    )
    decoder.decode_latent = decoder.run_latent
    return decoder


def test_a_stream_decodes_to_the_frames_of_the_whole_video(wan_decoder):
    latents = torch.randn(1, 9, 16, 4, 6)
    whole = wan_decoder.vae.decode(latents.transpose(1, 2) / 0.5 + 0.1).sample
    expected = (whole[0].transpose(0, 1) * 0.5 + 0.5).clamp(0, 1)
    cache = wan_decoder.prime(latents[:, :1])
    first, cache = wan_decoder.decode(latents[:, 1:5], cache)
    second, _ = wan_decoder.decode(latents[:, 5:], cache)
    assert first.shape == (16, 3, 32, 48)
    assert torch.allclose(torch.cat([first, second]), expected[1:], atol=1e-5)


def test_a_block_decoded_again_from_its_cache_gives_the_same_frames(wan_decoder):
    """Decoding changes nothing it was handed, so a chunk taken back decodes as it did."""
    latents = torch.randn(1, 4, 16, 4, 6)
    cache = wan_decoder.prime(torch.randn(1, 1, 16, 4, 6))
    once, _ = wan_decoder.decode(latents, cache)
    again, _ = wan_decoder.decode(latents, cache)
    assert torch.equal(once, again)


def test_taehv_decodes_a_stream_to_the_frames_of_the_whole_video():
    """Each memory block reads the frame before across calls, and a block's 16 frames follow the portrait's."""
    torch.manual_seed(0)
    decoder = TinyDecoder(tiny_layers().eval().requires_grad_(False))
    latents = torch.randn(1, 9, 16, 4, 6)
    whole, _ = decoder.decode(latents, [])
    cache = decoder.prime(latents[:, :1])
    first, cache = decoder.decode(latents[:, 1:5], cache)
    second, _ = decoder.decode(latents[:, 5:], cache)
    assert first.shape == (16, 3, 32, 48)
    assert torch.allclose(torch.cat([first, second]), whole[4:], atol=1e-5)


def test_taehvs_layers_are_numbered_as_in_its_checkpoint():
    shapes = {name: tuple(w.shape) for name, w in tiny_layers().state_dict().items()}
    assert len(shapes) == 64
    assert shapes["1.weight"] == (256, 16, 3, 3)
    assert shapes["7.conv.weight"] == (256, 256, 1, 1)
    assert shapes["9.conv.0.weight"] == (128, 256, 3, 3)
    assert shapes["13.conv.weight"] == (256, 128, 1, 1)
    assert shapes["20.weight"] == (64, 64, 3, 3)
    assert shapes["22.weight"] == (3, 64, 3, 3)
