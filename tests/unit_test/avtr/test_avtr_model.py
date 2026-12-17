# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from sglang_omni.models.avtr.motion import (
    LATENT_DIM,
    MOTION_FEATURES,
    ROUTES,
    DecoderLayer,
    FinalLayer,
    GestureDecoder,
    chunk_noise,
    rotmat_to_rotvec,
    rotvec_to_rotmat,
    truncated_normal,
)
from sglang_omni.models.avtr.node import CHUNK_FRAMES

FINAL_GROUP_SIZES = (36, 109, 219, 148)


def randomized(module: torch.nn.Module, seed: int) -> torch.nn.Module:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(0.05 * torch.randn(parameter.shape, generator=generator))
    return module.eval()


def test_each_guidance_route_adds_only_the_condition_its_mask_keeps():
    """The decoder layer skips the cross-attentions a route masks out, which must equal running every route on every condition and masking the sums."""
    torch.manual_seed(0)
    layer = randomized(DecoderLayer(), 1)
    decoder = GestureDecoder()
    decoder.rope.inv_freq.copy_(10000 ** (-torch.arange(32) * 2 / 64))
    cos, sin = decoder.rotary(torch.float32)
    batch = 2
    x = torch.randn(ROUTES * batch, CHUNK_FRAMES, LATENT_DIM)
    time_embedding = torch.randn(ROUTES * batch, LATENT_DIM)
    keypoint = torch.randn(batch, 1, LATENT_DIM)
    past_context, past_last = torch.randn(batch, 70, LATENT_DIM), torch.randn(
        batch, 5, LATENT_DIM
    )
    audio_self, audio_other = torch.randn(batch, 85, LATENT_DIM), torch.randn(
        batch, 85, LATENT_DIM
    )
    keys_values = layer.condition_keys_values(
        past_context, past_last, audio_self, audio_other, cos, sin
    )
    with torch.no_grad():
        pruned = layer(x, time_embedding, keypoint, keys_values, cos, sin)
        repeated = [
            tuple(t.repeat(ROUTES, 1, 1, 1) for t in pair) for pair in keys_values
        ]
        masks = torch.tensor(
            [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]],
            dtype=torch.float32,
        )
        masks = masks.repeat_interleave(batch, dim=0)[:, :, None, None]
        reference = x + layer.self_attn(layer.adaln1(x, time_embedding), cos, sin)
        modulated = layer.adaln2(reference, time_embedding)
        past = layer.multihead_attn_past.attend(modulated, repeated[0], cos, sin)
        last = layer.multihead_attn_last_past.attend(modulated, repeated[1], cos, sin)
        own = layer.multihead_attn_audio_self.attend(modulated, repeated[2], cos, sin)
        other = layer.multihead_attn_audio_other.attend(
            modulated, repeated[3], cos, sin
        )
        reference = reference + (
            masks[:, 0] * (last + past)
            + masks[:, 1] * own
            + masks[:, 2] * other
            + masks[:, 3] * layer.kp_cross(keypoint.repeat(ROUTES, 1, 1))
        )
        reference = reference + layer.linear2(
            torch.nn.functional.gelu(
                layer.linear1(layer.adaln3(reference, time_embedding))
            )
        )
    assert torch.allclose(pruned, reference, atol=1e-5)


def test_the_final_layer_divides_each_group_by_its_rms_over_the_chunks_frames():
    final = FinalLayer()
    blocks = [
        torch.full((size, size), 1 / (CHUNK_FRAMES * size))
        for size in FINAL_GROUP_SIZES
    ]
    final.rms_proj.copy_(torch.block_diag(*blocks))
    final.weight.copy_(torch.randn(MOTION_FEATURES, LATENT_DIM))
    x = torch.randn(1, CHUNK_FRAMES, LATENT_DIM)
    scaled = x * torch.tensor([1.0] * 36 + [3.0] * 109 + [0.5] * 219 + [7.0] * 148)
    groups = scaled.split(list(FINAL_GROUP_SIZES), dim=-1)
    normalized = torch.cat(
        [group / (group.square().mean().sqrt() + 1e-8) for group in groups], dim=-1
    )
    assert torch.allclose(
        final(scaled), normalized @ final.weight.T + final.bias, atol=1e-4
    )


def test_the_starting_noise_stays_inside_its_truncation_and_continues_the_previous_chunk():
    generator = torch.Generator().manual_seed(0)
    previous = None
    for _ in range(50):
        noise = chunk_noise(
            previous, generator, alpha=2.0, truncation=1.2, device=torch.device("cpu")
        )
        assert noise.shape == (1, CHUNK_FRAMES, MOTION_FEATURES)
        assert noise.abs().max() <= 1.2 + 1e-5
        previous = noise[:, -1]
    first = chunk_noise(
        torch.full((1, MOTION_FEATURES), 1.1),
        torch.Generator().manual_seed(1),
        alpha=2.0,
        truncation=1.2,
        device=torch.device("cpu"),
    )
    second = chunk_noise(
        torch.full((1, MOTION_FEATURES), -1.1),
        torch.Generator().manual_seed(1),
        alpha=2.0,
        truncation=1.2,
        device=torch.device("cpu"),
    )
    # Note (Junnan Li): the same uniform draws from opposite previous frames pull the first frame apart.
    assert (first[:, 0] > second[:, 0]).all()
    independent = chunk_noise(
        torch.full((1, MOTION_FEATURES), 1.1),
        torch.Generator().manual_seed(1),
        alpha=0.0,
        truncation=1.2,
        device=torch.device("cpu"),
    )
    unanchored = chunk_noise(
        None,
        torch.Generator().manual_seed(1),
        alpha=0.0,
        truncation=1.2,
        device=torch.device("cpu"),
    )
    assert torch.allclose(independent, unanchored, atol=1e-6)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_chunks_noise_on_the_gpu_is_the_global_generators_frame_by_frame():
    """A seed gives the uniforms a run that draws each frame from the global CUDA generator gets."""
    device = torch.device("cuda")
    noise = chunk_noise(
        None,
        torch.Generator(device=device).manual_seed(3),
        alpha=0.0,
        truncation=1.2,
        device=device,
    )
    torch.manual_seed(3)
    bound = torch.full((1, MOTION_FEATURES), 1.2, device=device)
    frames = [
        truncated_normal(torch.rand((1, MOTION_FEATURES), device=device), -bound, bound)
        for _ in range(CHUNK_FRAMES)
    ]
    assert torch.allclose(noise, torch.stack(frames, dim=1), atol=1e-6)


@pytest.mark.parametrize("angle", [0.0, 1e-9, 0.7, math.pi - 1e-4])
def test_a_rotation_vector_survives_the_matrix_round_trip(angle: float):
    axis = torch.tensor([0.3, -0.5, 0.8], dtype=torch.float64)
    rotvec = (axis / axis.norm() * angle)[None]
    assert torch.allclose(rotmat_to_rotvec(rotvec_to_rotmat(rotvec)), rotvec, atol=1e-7)
