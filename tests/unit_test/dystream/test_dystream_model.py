# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
from torch import nn
from transformers import Wav2Vec2FeatureExtractor

from sglang_omni.models.dystream.animator import animator_weights
from sglang_omni.models.dystream.model import DyStreamModel, Portrait, normalized
from sglang_omni.models.dystream.motion import (
    HIDDEN_SIZE,
    HISTORY_FRAMES,
    MOTION_DIM,
    MotionBlock,
    motion_weights,
    rotary_angles,
    rotate,
    sinusoidal_positions,
)

CPU = torch.device("cpu")


def official_rotary(x: torch.Tensor) -> torch.Tensor:
    """The release's RoPEEncoding in eval mode."""
    theta = 10000 ** (
        -2 * torch.arange(0, HIDDEN_SIZE // 2, dtype=torch.float) / HIDDEN_SIZE
    )
    angles = torch.arange(0, 1024, dtype=torch.float).unsqueeze(1) * theta
    cos, sin = angles.cos()[: x.size(1)], angles.sin()[: x.size(1)]
    rotated = x.clone()
    rotated[:, :, 0::2] = x[:, :, 0::2] * cos - x[:, :, 1::2] * sin
    rotated[:, :, 1::2] = x[:, :, 0::2] * sin + x[:, :, 1::2] * cos
    return rotated


def official_positions() -> torch.Tensor:
    """The release's PositionalEncoding table."""
    table = torch.zeros(1024, HIDDEN_SIZE)
    position = torch.arange(0, 1024, dtype=torch.float).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, HIDDEN_SIZE, 2).float() * (-np.log(10000.0) / HIDDEN_SIZE)
    )
    table[:, 0::2] = torch.sin(position * frequencies)
    table[:, 1::2] = torch.cos(position * frequencies)
    return table


def test_the_rotary_embedding_is_the_official_one():
    x = torch.randn(2, HISTORY_FRAMES, HIDDEN_SIZE)
    angles = rotary_angles(HISTORY_FRAMES)
    assert torch.equal(rotate(x, angles.cos(), angles.sin()), official_rotary(x))


def test_the_position_table_is_the_official_one():
    assert torch.allclose(
        sinusoidal_positions(HISTORY_FRAMES),
        official_positions()[:HISTORY_FRAMES],
        rtol=0,
        atol=1e-6,
    )


@torch.no_grad()
def test_a_block_reads_no_token_after_the_one_it_computes():
    torch.manual_seed(0)
    block = MotionBlock().eval()
    frames = 6
    angles = rotary_angles(frames)
    mask = torch.full((frames, frames), float("-inf")).triu(1)
    positions = sinusoidal_positions(frames)[None]
    motion = torch.randn(1, frames, HIDDEN_SIZE)
    audio = torch.randn(1, frames, HIDDEN_SIZE)
    anchor = torch.randn(1, 1, HIDDEN_SIZE)
    changed_motion, changed_audio = motion.clone(), audio.clone()
    changed_motion[:, 4:] += 1
    changed_audio[:, 4:] += 1
    outputs = [
        block(x, heard, anchor, mask, angles.cos(), angles.sin(), positions)
        for x, heard in ((motion, audio), (changed_motion, changed_audio))
    ]
    assert torch.allclose(outputs[0][:, :4], outputs[1][:, :4], atol=1e-5)
    assert not torch.allclose(outputs[0][:, 4:], outputs[1][:, 4:], atol=1e-2)


def test_the_ema_weights_take_their_names_from_the_state_dict_order():
    """The buffers have no EMA weight, the layers inference never runs are left out, and the rest take this module's names."""
    state_dict = {
        "model.audio_proj.weight": torch.zeros(2, 3),
        "model.blocks.0.norm2.weight": torch.zeros(4),
        "model.blocks.0.self_attn_rope.self_attn.in_proj_weight": torch.zeros(5),
        "model.blocks.0.self_attn_rope.rope.cos_angles": torch.zeros(6),
        "model.blocks.0.cross_attn_rope.cross_attn.in_proj_weight": torch.zeros(5),
        "model.blocks.0.self_attn_pos.pe.pe": torch.zeros(7),
        "model.blocks.0.cross_attn_anchor.cross_attn.out_proj.bias": torch.zeros(8),
        "model.diffusion_head.past_proj.weight": torch.zeros(9),
    }
    shadow_params = [
        torch.full(shape, float(index))
        for index, shape in enumerate([(2, 3), (4,), (5,), (5,), (8,), (9,)])
    ]
    weights = motion_weights(state_dict, shadow_params)
    assert {name: weight.max().item() for name, weight in weights.items()} == {
        "audio_proj.weight": 0,
        "blocks.0.self_attn_rope.in_proj_weight": 2,
        "blocks.0.cross_attn_anchor.out_proj.bias": 4,
    }


def test_ema_weights_out_of_line_with_the_state_dict_are_refused():
    state_dict = {"model.a": torch.zeros(2), "model.b": torch.zeros(3)}
    with pytest.raises(ValueError, match="do not line up"):
        motion_weights(state_dict, [torch.zeros(3), torch.zeros(2)])
    with pytest.raises(ValueError, match="do not line up"):
        motion_weights(state_dict, [torch.zeros(2)])


def official_standardized_conv3d(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The release's WSConv3d."""
    mean = (
        weight.mean(dim=1, keepdim=True)
        .mean(dim=2, keepdim=True)
        .mean(dim=3, keepdim=True)
        .mean(dim=4, keepdim=True)
    )
    weight = weight - mean
    std = weight.view(weight.size(0), -1).std(dim=1).view(-1, 1, 1, 1, 1) + 1e-5
    return nn.functional.conv3d(x, weight / std.expand_as(weight), padding=1)


def test_the_weights_derived_at_load_are_those_the_release_derives_on_every_call():
    torch.manual_seed(0)
    conv = nn.utils.spectral_norm(nn.Conv2d(4, 6, kernel_size=3, padding=1))
    for _ in range(3):
        conv(torch.randn(1, 4, 8, 8))
    conv.eval()
    plain = torch.randn(6, 4, 3, 3, 3)
    direction = torch.randn(512, 64)
    state_dict = {
        **{
            f"face_generator.G_middle_3.conv_0.{name}": value.detach()
            for name, value in conv.state_dict().items()
        },
        "face_generator.resblock2.conv1.weight": plain,
        "face_generator.resblock2.conv2.weight": plain,
        "face_encoder.resblocks_3d.3dr4.conv1.weight": plain,
        "flow_estimator.direction.weight": direction,
        "discriminator.convs.0.0.weight": plain,
    }
    weights = animator_weights(state_dict, CPU)
    assert set(weights) == {
        "face_generator.middle.3.conv_0.weight",
        "face_generator.middle.3.conv_0.bias",
        "face_generator.resblock2.conv1.weight",
        "face_generator.resblock2.conv2.weight",
        "face_encoder.resblocks_3d.4.conv1.weight",
        "flow_estimator.directions",
    }
    picture = torch.randn(1, 4, 8, 8)
    assert torch.allclose(
        nn.functional.conv2d(
            picture,
            weights["face_generator.middle.3.conv_0.weight"],
            weights["face_generator.middle.3.conv_0.bias"],
            padding=1,
        ),
        conv(picture),
        atol=1e-6,
    )
    volume = torch.randn(1, 4, 5, 5, 5)
    assert torch.allclose(
        nn.functional.conv3d(
            volume, weights["face_generator.resblock2.conv1.weight"], padding=1
        ),
        official_standardized_conv3d(volume, plain),
        atol=1e-6,
    )
    assert torch.equal(weights["face_generator.resblock2.conv2.weight"], plain)
    assert torch.equal(weights["face_encoder.resblocks_3d.4.conv1.weight"], plain)
    directions = weights["flow_estimator.directions"]
    assert torch.allclose(directions.T @ directions, torch.eye(64), atol=1e-5)


def test_the_audio_is_normalized_as_the_wav2vec_processor_does():
    samples = 0.3 * np.random.default_rng(0).standard_normal(16000).astype(np.float32)
    samples += 0.05
    processor = Wav2Vec2FeatureExtractor(do_normalize=True)
    (expected,) = processor(samples, sampling_rate=16000).input_values
    values = normalized(samples)
    assert values.dtype == np.float32
    assert np.allclose(values, expected, atol=1e-6)
    assert not normalized(np.zeros(16000, dtype=np.float32)).any()


class MotionStub:
    """Stands in for the motion generator: a hidden vector is the latent it embeds, and a token's output is the audio it hears."""

    def time_embed(self, timestep: torch.Tensor) -> torch.Tensor:
        return timestep[:, None].float()

    def face_embed(self, history: torch.Tensor) -> torch.Tensor:
        return history


class Model(DyStreamModel):
    """The inference recipe over stub networks, whose audio rows count frames: 100 * branch + frame."""

    def __init__(self) -> None:
        self.device = CPU
        self.motion = MotionStub()
        self.prepare_steps()
        self.histories: list[torch.Tensor] = []
        self.audio: list[torch.Tensor] = []
        self.timesteps: list[float] = []

    def audio_rows(self, speech: np.ndarray, listen: np.ndarray) -> torch.Tensor:
        frames = torch.arange(len(speech), dtype=torch.float32)
        return (100 * torch.arange(4)[:, None] + frames)[:, :, None]

    def transformer_forward(
        self, motion: torch.Tensor, audio: torch.Tensor, anchor: torch.Tensor
    ) -> torch.Tensor:
        self.histories.append(motion)
        self.audio.append(audio[:, :, 0])
        return audio[:, -1:]

    def head_forward(
        self,
        latent: torch.Tensor,
        condition: torch.Tensor,
        timestep_embedding: torch.Tensor,
    ) -> torch.Tensor:
        self.timesteps.append(timestep_embedding.item())
        return condition.expand(-1, -1, MOTION_DIM)


def test_the_next_latents_hear_their_own_frames_and_follow_each_other():
    model = Model()
    window = np.zeros(HISTORY_FRAMES + 5, dtype=np.float32)
    history = torch.zeros(1, HISTORY_FRAMES, MOTION_DIM)
    portrait = Portrait(
        latent=history[:, :1], anchor_rows=torch.zeros(4, 1, 1), appearance=history
    )
    latents = model.next_latents(
        history, window, window, 3, portrait, torch.Generator().manual_seed(0)
    )
    assert latents.shape == (1, HISTORY_FRAMES + 3, MOTION_DIM)
    for index, (motion, audio) in enumerate(zip(model.histories, model.audio)):
        assert motion.shape == (4, HISTORY_FRAMES, MOTION_DIM)
        assert torch.equal(motion[0], latents[0, index : index + HISTORY_FRAMES])
        assert audio[0].tolist() == list(range(index + 1, index + 1 + HISTORY_FRAMES))
    # Note (Junnan Li): The last of the five steps ends on the guided prediction itself: u + 0.5 (own - u) + 0.5 (other - u) + (all - u), with rows 100 apart.
    for frame in range(HISTORY_FRAMES, HISTORY_FRAMES + 3):
        assert torch.allclose(
            latents[0, frame],
            torch.full((MOTION_DIM,), frame + 50.0 + 100.0 + 300.0),
            atol=1e-2,
        )


def test_a_frame_takes_the_five_official_steps():
    model = Model()
    history = torch.zeros(1, HISTORY_FRAMES, MOTION_DIM)
    model.next_latent(
        history,
        torch.zeros(4, HISTORY_FRAMES, 1),
        torch.zeros(4, 1, 1),
        torch.Generator().manual_seed(0),
    )
    assert model.timesteps == [1000, 750, 500, 250, 1]
