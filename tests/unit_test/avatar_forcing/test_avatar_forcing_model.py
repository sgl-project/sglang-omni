# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from einops import rearrange

from sglang_omni.models.avatar_forcing import transformer
from sglang_omni.models.avatar_forcing.model import (
    LORA_SCALE,
    Avatar,
    AvatarForcingModel,
    merge_lora,
    noise_schedule,
)
from sglang_omni.models.avatar_forcing.transformer import (
    AUDIO_DIM,
    AudioPack,
    AvatarForcingTransformer,
    apply_rope,
    rope_frequencies,
    rope_table,
)


def authors_levels() -> torch.Tensor:
    """The authors' FlowMatchScheduler(shift=5, sigma_min=0, extra_one_step=True) and warped denoise_steps."""
    sigmas = torch.linspace(1.0, 0.0, 1001)[:-1]
    timesteps = 5.0 * sigmas / (1 + (5.0 - 1) * sigmas) * 1000
    steps = torch.tensor([1000, 800, 400, 200], dtype=torch.long)
    return torch.cat((timesteps, torch.tensor([0], dtype=torch.float32)))[1000 - steps]


def test_the_noise_levels_are_the_authors_warped_steps():
    timesteps, sigmas = noise_schedule()
    assert torch.equal(timesteps, authors_levels())
    assert torch.allclose(
        timesteps, torch.tensor([1000.0, 952.381, 769.231, 555.556]), atol=1e-3
    )
    assert torch.equal(timesteps, sigmas * 1000)


def authors_rope(x: torch.Tensor, frames, height, width, start_frame) -> torch.Tensor:
    """The authors' causal_rope_apply on one sample."""

    def frequencies(dim: int) -> torch.Tensor:
        angles = torch.outer(
            torch.arange(1024),
            1.0 / torch.pow(10000, torch.arange(0, dim, 2).to(torch.float64).div(dim)),
        )
        return torch.polar(torch.ones_like(angles), angles)

    head_dim = x.size(3)
    side = 2 * (head_dim // 6)
    tokens = frames * height * width
    table = torch.cat(
        [
            frequencies(head_dim - 2 * side)[start_frame : start_frame + frames]
            .view(frames, 1, 1, -1)
            .expand(frames, height, width, -1),
            frequencies(side)[:height]
            .view(1, height, 1, -1)
            .expand(frames, height, width, -1),
            frequencies(side)[:width]
            .view(1, 1, width, -1)
            .expand(frames, height, width, -1),
        ],
        dim=-1,
    ).reshape(tokens, 1, -1)
    pairs = torch.view_as_complex(
        x[0].to(torch.float64).reshape(tokens, x.size(2), -1, 2)
    )
    return torch.view_as_real(pairs * table).flatten(2)[None].type_as(x)


def test_rope_is_the_authors_causal_rope():
    x = torch.randn(1, 2 * 3 * 4, 2, transformer.HEAD_DIM)
    table = rope_table(rope_frequencies(), 7, 2, 3, 4)
    assert torch.allclose(apply_rope(x, table), authors_rope(x, 2, 3, 4, 7), atol=1e-6)


def test_a_lora_is_added_to_its_base_layer_and_the_rest_keeps_its_name():
    base, down, up = torch.randn(4, 3), torch.randn(2, 3), torch.randn(4, 2)
    merged = merge_lora(
        {
            "model.blocks.0.ffn.0.base_layer.weight": base,
            "model.blocks.0.ffn.0.base_layer.bias": torch.ones(4),
            "model.blocks.0.ffn.0.lora_A.default.weight": down,
            "model.blocks.0.ffn.0.lora_B.default.weight": up,
            "model.head.modulation": torch.zeros(1, 2, 3),
        }
    )
    assert merged.keys() == {
        "blocks.0.ffn.0.weight",
        "blocks.0.ffn.0.bias",
        "head.modulation",
    }
    assert torch.allclose(
        merged["blocks.0.ffn.0.weight"], base + LORA_SCALE * (up @ down)
    )


def test_audio_rows_pack_into_one_token_per_latent_frame_as_the_authors_pack_them():
    pack = AudioPack()
    rows = torch.randn(1, 8, AUDIO_DIM)
    authors = rearrange(
        rows.permute(0, 2, 1)[:, :, :, None, None],
        "b c (T t) (H h) (W w) -> b T H W (t h w c)",
        t=4,
        h=1,
        w=1,
    )
    assert torch.equal(pack(rows), pack.norm_out(pack.proj(authors))[:, :, 0, 0])


HEIGHT, WIDTH = 4, 6


@pytest.fixture
def small_model(monkeypatch) -> AvatarForcingModel:
    """The model's windows over a narrow random transformer, without its checkpoints."""
    monkeypatch.setattr(transformer, "DIM", 48)
    monkeypatch.setattr(transformer, "FFN_DIM", 64)
    monkeypatch.setattr(transformer, "NUM_HEADS", 2)
    monkeypatch.setattr(transformer, "HEAD_DIM", 24)
    monkeypatch.setattr(transformer, "NUM_LAYERS", 4)
    monkeypatch.setattr(transformer, "AUDIO_BLOCKS", range(2, 3))
    torch.manual_seed(0)
    model = object.__new__(AvatarForcingModel)
    model.device = torch.device("cpu")
    model.dtype = torch.float32
    model.transformer = AvatarForcingTransformer().eval().requires_grad_(False)
    model.steady_transformer = model.transformer
    for name, parameter in model.transformer.named_parameters():
        if name.endswith("modulation"):
            parameter.copy_(torch.randn_like(parameter))
        else:
            pass
    model.rope_frequencies = rope_frequencies()
    model.level_timesteps, model.level_sigmas = noise_schedule()
    model.frame_timesteps = model.level_timesteps.flip(0).repeat_interleave(4)
    model.frame_sigmas = model.level_sigmas.flip(0).repeat_interleave(4)
    return model


def small_avatar(model: AvatarForcingModel) -> Avatar:
    prompt = model.transformer.prompt_keys(torch.randn(1, 5, 4096))
    _, sink = model.transformer(
        torch.randn(1, 1, 16, HEIGHT, WIDTH),
        torch.randn(1, 17, 1, HEIGHT, WIDTH),
        torch.zeros(1),
        torch.zeros(1, 4, AUDIO_DIM),
        rope_table(model.rope_frequencies, 0, 1, HEIGHT // 2, WIDTH // 2),
        prompt,
        (),
        None,
        1,
    )
    return Avatar(
        condition=torch.randn(1, 17, 1, HEIGHT, WIDTH), sink=sink, prompt=prompt
    )


def block_noise(count: int) -> list[torch.Tensor]:
    return [torch.randn(1, 4, 16, HEIGHT, WIDTH) for _ in range(count)]


def test_a_block_is_finished_by_its_fourth_window(small_model):
    avatar = small_avatar(small_model)
    audio = torch.randn(64, AUDIO_DIM)
    pending = ()
    for blocks in (1, 2, 3):
        finished, pending = small_model.denoise(
            avatar, pending, block_noise(1 + blocks), audio[: blocks * 16], 1, None
        )
        assert finished is None
        assert len(pending) == blocks
    finished, pending = small_model.denoise(
        avatar, pending, block_noise(4), audio, 1, None
    )
    assert finished.shape == (1, 4, 16, HEIGHT, WIDTH)
    assert len(pending) == 3
    recent = small_model.remember(avatar, finished, audio[:16], 1, None)
    frame_tokens = (HEIGHT // 2) * (WIDTH // 2)
    assert len(recent) == 4
    assert all(key.shape == (1, 2 * frame_tokens, 2, 24) for key, _ in recent)


def test_each_pending_block_is_noised_to_its_next_level(small_model):
    """With noise in place of the prediction's share, a block one level down is (1 - sigma) clean + sigma noise."""
    small_model.steady_transformer = lambda latents, *_: (torch.zeros_like(latents), [])
    avatar = Avatar(condition=None, sink=[], prompt=[])
    pending = tuple(block_noise(3))
    noise = block_noise(4)
    finished, renoised = small_model.denoise(
        avatar, pending, noise, torch.zeros(64, AUDIO_DIM), 5, []
    )
    assert torch.equal(finished, pending[0])
    clean = (*pending[1:], noise[0])
    for index, level in enumerate((3, 2, 1)):
        sigma = small_model.level_sigmas[level]
        assert torch.allclose(
            renoised[index],
            (1 - sigma) * clean[index] + sigma * noise[1 + index],
            atol=1e-6,
        )


def test_a_window_is_the_same_wherever_it_starts(small_model):
    """Attention reads positions only by their distance, so a Session may move its frames back before the authors' table ends."""
    avatar = small_avatar(small_model)
    audio = torch.randn(64, AUDIO_DIM)
    noise, finished = block_noise(4), block_noise(1)[0]
    pending = tuple(block_noise(3))
    recent = small_model.remember(avatar, finished, audio[:16], 1, None)
    near, _ = small_model.denoise(avatar, pending, noise, audio, 5, recent)
    far, _ = small_model.denoise(avatar, pending, noise, audio, 1005, recent)
    assert torch.allclose(near, far, rtol=1e-3, atol=1e-3)


def test_only_the_forwards_every_later_chunk_repeats_run_compiled(small_model):
    """A window still filling, or one with nothing but the portrait to attend to, runs the plain transformer."""
    avatar = small_avatar(small_model)
    audio = torch.randn(64, AUDIO_DIM)
    compiled = []

    def steady(*args):
        compiled.append((args[0].shape[1], args[-1]))
        return small_model.transformer(*args)

    small_model.steady_transformer = steady
    pending = tuple(block_noise(3))
    finished, _ = small_model.denoise(avatar, pending, block_noise(4), audio, 1, None)
    recent = small_model.remember(avatar, finished, audio[:16], 1, None)
    small_model.denoise(avatar, (), block_noise(2), audio[:16], 5, recent)
    assert compiled == []
    finished, _ = small_model.denoise(avatar, pending, block_noise(4), audio, 5, recent)
    small_model.remember(avatar, finished, audio[:16], 5, recent)
    assert compiled == [(16, 0), (4, 2)]
