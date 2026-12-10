# SPDX-License-Identifier: Apache-2.0

import io

import numpy as np
import pytest
import torch
from diffusers.models.autoencoders.vae import (
    DecoderOutput,
    DiagonalGaussianDistribution,
)
from diffusers.models.modeling_outputs import AutoencoderKLOutput
from PIL import Image

from sglang_omni.models.flashhead import renderer as flashhead_renderer
from sglang_omni.models.flashhead.model import (
    SEED,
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
from sglang_omni.models.speech_video_common.session import ChunkGeometry
from tests.unit_test.fixtures.accelerator import require_device_streams

EXIF_ORIENTATION = 0x0112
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


def test_a_portrait_stored_on_its_side_is_turned_upright():
    """A picture whose orientation tag says it is stored turned is animated the way it is shown."""
    stored = np.zeros((300, 600, 3), dtype=np.uint8)
    stored[:, 250:350] = 255
    picture = Image.fromarray(stored)
    picture.getexif()[EXIF_ORIENTATION] = 6
    tensor = portrait_tensor(picture)
    assert tensor.shape == (1, 3, 1, 512, 512)
    assert tensor[0, 0, 0, 256].min() == 255
    assert tensor[0, 0, 0, 0, 256] == 0 and tensor[0, 0, 0, -1, 256] == 0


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
    dtype = torch.float32

    def __init__(self, device: torch.device = torch.device("cpu")) -> None:
        self.device = device
        self.motion_in: list[torch.Tensor] = []
        self.noise: list[float] = []
        self.posterior: list[float] = []
        self.audio_shapes: list[tuple[int, ...]] = []

    def reference(self, picture, posterior_generator):
        torch.rand(1, device=self.device, generator=posterior_generator)
        portrait = (
            portrait_tensor(picture).to(self.device, dtype=self.dtype) / 255 - 0.5
        ) * 2
        return portrait, torch.zeros(128, 3, 16, 16, device=self.device)

    def audio_features(self, speech):
        frames = int(len(speech) * 25 / 16000)
        return torch.full(
            (frames, 12, 768), float(np.abs(speech).max()), device=self.device
        )

    def generate(
        self,
        audio,
        motion_latents,
        reference_latents,
        portrait_colors,
        noise_generator,
        posterior_generator,
    ):
        self.audio_shapes.append(tuple(audio.shape))
        self.motion_in.append(motion_latents)
        self.noise.append(
            torch.rand(1, device=self.device, generator=noise_generator).item()
        )
        self.posterior.append(
            torch.rand(1, device=self.device, generator=posterior_generator).item()
        )
        level = audio.max() * 2 - 1
        video = torch.full(
            (1, 3, GENERATED_FRAMES, 512, 512), float(level), device=self.device
        )
        return video, motion_latents + 1


def test_the_renderer_starts_a_session_from_the_portrait_and_carries_its_state():
    model = StubModel()
    picture = Image.fromarray(np.full((512, 512, 3), 200, dtype=np.uint8))
    renderer = FlashHeadRenderer(model, picture, GEOMETRY)
    assert np.asarray(
        Image.open(io.BytesIO(renderer.idle_picture))
    ).mean() == pytest.approx(200, abs=1)
    loud = np.ones(GEOMETRY.window_samples, dtype=np.float32)
    state, first = renderer.render(renderer.create_state(), loud)
    _, second = renderer.render(state, loud)
    again, _ = renderer.render(renderer.create_state(), loud)
    assert len(first) == len(second) == GEOMETRY.chunk_frames
    assert model.audio_shapes[0] == (1, GENERATED_FRAMES, 5, 12, 768)
    assert model.motion_in[0].shape[1] == 1
    assert torch.equal(model.motion_in[1], model.motion_in[0] + 1)
    assert model.noise[2] == model.noise[0] != model.noise[1]
    seeded = torch.Generator().manual_seed(SEED)
    drawn = [torch.rand(1, generator=seeded).item() for _ in range(3)]
    assert model.noise[:2] == drawn[:2]
    assert model.posterior == [drawn[1], drawn[2], drawn[1]]
    assert np.asarray(Image.open(io.BytesIO(first[0]))).mean() > 250
    assert torch.equal(again.motion_latents, state.motion_latents)


@pytest.mark.accelerator
def test_a_chunks_frames_reach_the_jpeg_encoder_on_a_device_it_can_encode_on(
    monkeypatch,
):
    """A chunk rendered on an accelerator whose runtime has no JPEG encoder published nothing, because the frames were handed to the encoder on the device."""
    device = require_device_streams()
    picture = Image.fromarray(np.full((512, 512, 3), 200, dtype=np.uint8))
    renderer = FlashHeadRenderer(StubModel(device), picture, GEOMETRY)
    encoder_devices: list[str] = []
    encode_jpeg = flashhead_renderer.encode_jpeg

    def recording_encode_jpeg(images, quality):
        encoder_devices.extend(image.device.type for image in images)
        return encode_jpeg(images, quality)

    monkeypatch.setattr(flashhead_renderer, "encode_jpeg", recording_encode_jpeg)
    state, jpegs = renderer.render(
        renderer.create_state(), np.ones(GEOMETRY.window_samples, dtype=np.float32)
    )
    assert set(encoder_devices) <= {"cpu", "cuda"}
    assert len(jpegs) == GEOMETRY.chunk_frames
    assert np.asarray(Image.open(io.BytesIO(jpegs[0]))).shape == (512, 512, 3)
    assert state.motion_latents.device.type == device.type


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


class TinyTransformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.linspace(0.5, 1.5, 4).view(1, 4, 1, 1, 1)
        )

    def forward(self, x, timestep, audio, reference, rope):
        return torch.tanh(
            x * self.weight
            + reference
            + audio.mean()
            + timestep.view(-1, 1, 1, 1, 1) / 1000
        )


def tiny_decode(latents):
    return DecoderOutput(sample=torch.tanh(latents[:, :3]).repeat_interleave(4, dim=2))


def tiny_encode(video):
    mean = torch.cat([video[:, :, -2:], video[:, :1, -2:] * 0.5], dim=1)
    return AutoencoderKLOutput(
        latent_dist=DiagonalGaussianDistribution(
            torch.cat([mean, torch.full_like(mean, -4.0)], dim=1)
        )
    )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_a_sessions_chunks_do_not_change_when_another_session_replays_the_cuda_graphs_between_them():
    device = torch.device("cuda", torch.cuda.current_device())
    model = object.__new__(FlashHeadModel)
    model.device = device
    model.dtype = torch.float32
    model.latent_shape = (4, 3, 8, 8)
    model.rope = None
    model.latents_mean = torch.zeros(1, 4, 1, 1, 1, device=device)
    model.latents_std = torch.ones(1, 4, 1, 1, 1, device=device)
    model.timesteps = [
        shifted_timestep(torch.tensor([t], device=device)) for t in TIMESTEPS
    ]
    torch.compiler.reset()
    model.transformer_forward = torch.compile(
        TinyTransformer().to(device), mode="reduce-overhead"
    )
    model.vae_encode = torch.compile(tiny_encode, mode="reduce-overhead")
    model.vae_decode = torch.compile(tiny_decode, mode="reduce-overhead")
    torch.manual_seed(0)
    reference_latents = torch.randn(4, 3, 8, 8, device=device)
    colors = lab_statistics(torch.rand(1, 3, 1, 8, 8, device=device) * 2 - 1)
    speech = {
        name: torch.randn(1, 33, 5, 12, 768, device=device) for name in ("a", "b")
    }

    def session(seed):
        return (
            torch.Generator(device=device).manual_seed(seed),
            torch.Generator(device=device).manual_seed(seed + 100),
        )

    def chunk(name, motion_latents, generators):
        return model.generate(
            speech[name], motion_latents, reference_latents, colors, *generators
        )

    warm = session(0)
    motion = reference_latents[:, :1]
    for _ in range(3):
        _, motion = chunk("b", motion, warm)
    alone = session(1)
    first_alone = chunk("a", reference_latents[:, :1], alone)
    second_alone = chunk("a", first_alone[1], alone)

    a, b = session(1), session(2)
    first = chunk("a", reference_latents[:, :1], a)
    other = chunk("b", reference_latents[:, :1], b)
    second = chunk("a", first[1], a)
    for held, expected in ((first, first_alone), (second, second_alone)):
        assert torch.equal(held[0], expected[0])
        assert torch.equal(held[1], expected[1])
    assert not torch.equal(other[0], first[0])
