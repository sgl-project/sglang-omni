# SPDX-License-Identifier: Apache-2.0

import io
import threading
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image

from sglang_omni.models.avatar_forcing.renderer import GEOMETRY, AvatarForcingRenderer
from sglang_omni.models.speech_video_common.session import SessionSettings

WIDTH, HEIGHT = 32, 48
CONTEXT, CHUNK = GEOMETRY.context_samples, GEOMETRY.chunk_samples
WAIT_S = 5


class Decoder:
    def decode(
        self, latents: torch.Tensor, cache: list[int]
    ) -> tuple[torch.Tensor, list[int]]:
        return torch.zeros(16, 3, HEIGHT, WIDTH), [*cache, len(cache)]


class Model:
    """Stands in for AvatarForcingModel: an audio row is its frame's loudest sample, and every window is recorded."""

    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self) -> None:
        self.decoder = Decoder()
        self.prompts: list[str] = []
        self.pictures: list[torch.Tensor] = []
        self.windows: list[dict] = []
        self.remembered: list[tuple[torch.Tensor, int]] = []
        self.encoding = threading.Event()
        self.may_encode = threading.Event()
        self.may_encode.set()

    def encode_prompt(self, prompt: str) -> str:
        self.encoding.set()
        assert self.may_encode.wait(WAIT_S)
        self.prompts.append(prompt)
        return prompt

    def open_avatar(self, pixels: torch.Tensor, prompt: str) -> tuple[str, list[int]]:
        self.pictures.append(pixels)
        return prompt, []

    def audio_rows(self, speech: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(speech.reshape(-1, 640).max(axis=1))[:, None]

    def denoise(self, avatar, pending, noise, audio, start_frame, recent):
        blocks = len(pending) + 1
        self.windows.append(
            {
                "avatar": avatar,
                "blocks": blocks,
                "audio": audio[:, 0].tolist(),
                "start_frame": start_frame,
                "recent": recent,
                "noise": noise,
            }
        )
        return (noise[0], tuple(noise[1:])) if blocks == 4 else (None, tuple(noise[1:]))

    def remember(self, avatar, finished, audio, start_frame, recent):
        self.remembered.append((audio, start_frame))
        return [start_frame]


def window(first_frame: int, reply_start: int, reply_end: int) -> np.ndarray:
    """The speech window of the chunk at first_frame with a reply over [reply_start, reply_end) frames."""
    frames = np.arange(GEOMETRY.window_samples // 640) + first_frame - CONTEXT // 640
    heard = (frames >= reply_start) & (frames < reply_end)
    return np.repeat(heard, 640).astype(np.float32) * 0.5


@pytest.fixture
def renderer():
    renderer = AvatarForcingRenderer(
        Model(),
        Image.new("RGB", (64, 64), "red"),
        "stage prompt",
        width=WIDTH,
        height=HEIGHT,
        max_open_sessions=2,
    )
    yield renderer
    renderer.close()


def blocks(model: Model) -> list[int]:
    return [window["blocks"] for window in model.windows]


def test_a_session_starts_with_the_three_windows_that_fill_the_first_full_one(renderer):
    assert [
        (window["blocks"], window["start_frame"], len(window["audio"]))
        for window in renderer.model.windows
    ] == [(1, 1, 16), (2, 1, 32), (3, 1, 48)]
    assert renderer.model.prompts == ["stage prompt"]
    state = renderer.prepare_state(SessionSettings()).result(0)
    assert state is renderer.first_state
    assert len(state.pending) == 3


def test_a_silent_chunk_runs_one_window_and_remembers_the_block_it_finished(renderer):
    model = renderer.model
    model.windows.clear()
    state, jpegs = renderer.render(renderer.first_state, window(0, 0, 0))
    state, _ = renderer.render(state, window(16, 0, 0))
    assert blocks(model) == [4, 4]
    assert [w["start_frame"] for w in model.windows] == [1, 5]
    assert [w["recent"] for w in model.windows] == [None, [1]]
    assert [start for _, start in model.remembered] == [1, 5]
    assert len(jpegs) == 16
    assert state.decoder_cache == [0, 1]


def test_a_reply_that_starts_among_the_pending_blocks_has_them_denoised_again(renderer):
    """The blocks pending when a reply is placed were denoised for silence; its first chunk denoises them for the reply, and the chunks after it go on one window each."""
    model = renderer.model
    state, _ = renderer.render(renderer.first_state, window(0, 0, 0))
    model.windows.clear()
    state, _ = renderer.render(state, window(16, 20, 200))
    assert blocks(model) == [1, 2, 3, 4]
    assert {w["start_frame"] for w in model.windows} == {5}
    assert model.windows[-1]["audio"] == [0.0] * 4 + [0.5] * 60
    assert model.windows[0]["audio"] == model.windows[-1]["audio"][:16]
    state, _ = renderer.render(state, window(32, 20, 200))
    assert blocks(model) == [1, 2, 3, 4, 4]


def test_a_reply_cut_among_the_pending_blocks_has_them_denoised_again(renderer):
    model = renderer.model
    speaking, _ = renderer.render(renderer.first_state, window(0, 0, 200))
    model.windows.clear()
    renderer.render(speaking, window(16, 0, 30))
    assert blocks(model) == [1, 2, 3, 4]
    assert model.windows[-1]["audio"] == [0.5] * 14 + [0.0] * 50


def test_a_chunk_rendered_again_from_its_state_draws_the_same_noise(renderer):
    model = renderer.model
    state, _ = renderer.render(renderer.first_state, window(0, 0, 0))
    once, _ = renderer.render(state, window(16, 0, 0))
    first = model.windows[-1]["noise"]
    again, _ = renderer.render(state, window(16, 0, 0))
    assert all(
        torch.equal(a, b)
        for a, b in zip(first, model.windows[-1]["noise"], strict=True)
    )
    assert once.decoder_cache == again.decoder_cache == [0, 1]
    assert state.decoder_cache == [0]


def test_a_session_at_the_end_of_the_rope_table_goes_back_to_its_start(renderer):
    model = renderer.model
    state, _ = renderer.render(renderer.first_state, window(0, 0, 0))
    renderer.render(replace(state, start_frame=1008), window(16, 0, 0))
    assert model.windows[-1]["start_frame"] == 1008
    state, _ = renderer.render(replace(state, start_frame=1009), window(16, 0, 0))
    assert model.windows[-1]["start_frame"] == 5
    assert state.start_frame == 9


def test_a_sessions_noise_is_drawn_from_its_seed_or_42(renderer):
    model = renderer.model

    def first_noise(settings: SessionSettings) -> torch.Tensor:
        model.windows.clear()
        renderer.preparing.submit(renderer.prepare, settings).result(WAIT_S)
        return model.windows[0]["noise"][0]

    default = first_noise(SessionSettings())
    assert torch.equal(first_noise(SessionSettings(seed=42)), default)
    assert torch.equal(
        first_noise(SessionSettings(seed=7)), first_noise(SessionSettings(seed=7))
    )
    assert not torch.equal(first_noise(SessionSettings(seed=7)), default)
    assert len(model.pictures) == 1


def test_a_session_renders_its_own_picture_and_prompt(renderer):
    model = renderer.model
    image = io.BytesIO()
    Image.new("RGB", (300, 100), "blue").save(image, format="PNG")
    own = SessionSettings(image=image.getvalue(), prompt="smile")
    assert renderer.prepare_state(own).result(WAIT_S).avatar == "smile"
    assert model.pictures[-1].shape == (1, 3, HEIGHT, WIDTH)
    assert model.pictures[-1][0, :, 0, 0].tolist() == [-1.0, -1.0, 1.0]
    with Image.open(io.BytesIO(renderer.idle_picture_for(own))) as shown:
        assert shown.size == (WIDTH, HEIGHT)
        red, _, blue = shown.convert("RGB").getpixel((16, 24))
    assert blue > 240 and red < 16
    plain = SessionSettings(image=image.getvalue())
    assert renderer.prepare_state(plain).result(WAIT_S).avatar == "stage prompt"
    assert renderer.idle_picture_for(SessionSettings()) == renderer.idle_picture


def test_another_sessions_chunk_renders_while_a_prompt_is_encoded(renderer):
    model = renderer.model
    model.encoding.clear()
    model.may_encode.clear()
    opening = renderer.prepare_state(SessionSettings(prompt="smile"))
    assert model.encoding.wait(WAIT_S)
    _, jpegs = renderer.render(renderer.first_state, window(0, 0, 0))
    assert len(jpegs) == 16
    assert not opening.done()
    model.may_encode.set()
    assert opening.result(WAIT_S).avatar == "smile"


def test_a_session_whose_avatar_fails_fails_alone(renderer):
    broken = renderer.prepare_state(SessionSettings(image=b"not a picture"))
    assert broken.exception(WAIT_S) is not None
    _, jpegs = renderer.render(renderer.first_state, window(0, 0, 0))
    assert len(jpegs) == 16
