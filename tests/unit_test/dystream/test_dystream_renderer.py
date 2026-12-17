# SPDX-License-Identifier: Apache-2.0

import io
import threading

import numpy as np
import pytest
import torch
from PIL import Image

from sglang_omni.models.dystream.model import Portrait
from sglang_omni.models.dystream.motion import HISTORY_FRAMES, MOTION_DIM
from sglang_omni.models.dystream.renderer import GEOMETRY, SEED, DyStreamRenderer
from sglang_omni.models.speech_video_common.session import (
    SessionSettings,
    SpeechVideoHooks,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import AUDIO, INTERRUPT, PCM16, PCM_F32
from sglang_omni.scheduling.session import SessionContext
from tests.unit_test.fixtures.session_outputs import WAIT_S, control_chunk

CHUNK_FRAMES = GEOMETRY.chunk_frames
SPEECH_RATE_HZ = 16000
USER_LEVEL = 8192


class Detector:
    """Stands in for FaceDetector: a picture that is not black has a face in its middle."""

    def detect(self, image: np.ndarray) -> tuple[int, int, int, int] | None:
        return (22, 22, 42, 42) if image.any() else None


class Model:
    """Stands in for DyStreamModel: a portrait's latent is its brightness, and a frame is as bright as its portrait."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        self.windows: list[tuple[np.ndarray, np.ndarray]] = []
        self.histories: list[torch.Tensor] = []
        self.references: list[torch.Tensor] = []
        self.noise: list[torch.Tensor] = []

    def open_portrait(self, pixels: np.ndarray) -> Portrait:
        level = torch.full((1, 1, MOTION_DIM), float(pixels[256, 256, 0]))
        return Portrait(latent=level, anchor_rows=level, appearance=level)

    def next_latents(
        self, history, speech, listen, frames, portrait, generator
    ) -> torch.Tensor:
        self.histories.append(history)
        self.windows.append((speech.copy(), listen.copy()))
        latents = torch.randn((1, frames, MOTION_DIM), generator=generator)
        self.noise.append(latents)
        return torch.cat([history, latents], dim=1)

    def draw(self, reference_latent, motion_latents, portrait) -> torch.Tensor:
        self.references.append(reference_latent)
        level = int(portrait.appearance[0, 0, 0])
        return torch.full((len(motion_latents), 3, 16, 16), level, dtype=torch.uint8)


def png(level: int) -> bytes:
    data = io.BytesIO()
    Image.new("RGB", (64, 64), (level, level, level)).save(data, format="PNG")
    return data.getvalue()


def brightness(jpeg: bytes) -> float:
    return float(np.asarray(Image.open(io.BytesIO(jpeg))).mean())


@pytest.fixture
def renderer():
    renderer = DyStreamRenderer(
        Model(), Image.new("RGB", (64, 64), (200, 200, 200)), Detector()
    )
    yield renderer
    renderer.close()


def silence() -> np.ndarray:
    return np.zeros(GEOMETRY.window_samples, dtype=np.float32)


def prepared(renderer: DyStreamRenderer, settings: SessionSettings):
    return renderer.prepare_state(settings).result(WAIT_S)


def test_a_session_starts_from_its_portrait_and_carries_its_motion(renderer):
    model = renderer.model
    state = prepared(renderer, SessionSettings())
    state, first = renderer.render_listening(state, silence(), silence())
    state, second = renderer.render_listening(state, silence(), silence())
    assert len(first) == len(second) == CHUNK_FRAMES
    assert model.histories[0].shape == (1, HISTORY_FRAMES, MOTION_DIM)
    assert (model.histories[0] == model.histories[0][0, 0, 0]).all()
    expected = torch.cat([model.histories[0], model.noise[0]], dim=1)
    assert torch.equal(model.histories[1], expected[:, CHUNK_FRAMES:])
    # Note (Junnan Li): Every frame is drawn against the Session's first generated latent.
    assert torch.equal(model.references[0], model.noise[0][0, :1])
    assert torch.equal(model.references[1], model.references[0])
    generator = torch.Generator().manual_seed(SEED)
    for noise in model.noise:
        assert torch.equal(noise, torch.randn(noise.shape, generator=generator))


def test_a_chunk_rendered_again_from_its_state_is_the_same_chunk(renderer):
    model = renderer.model
    state = prepared(renderer, SessionSettings())
    later, _ = renderer.render_listening(state, silence(), silence())
    renderer.render_listening(later, silence(), silence())
    renderer.render_listening(later, silence(), silence())
    assert torch.equal(model.noise[1], model.noise[2])
    assert torch.equal(model.histories[1], model.histories[2])
    assert not torch.equal(model.noise[0], model.noise[1])


def test_a_session_renders_by_its_own_picture_and_seed(renderer):
    model = renderer.model
    settings = SessionSettings(image=png(80), seed=7)
    assert abs(brightness(renderer.idle_picture_for(settings)) - 80) <= 2
    assert abs(brightness(renderer.idle_picture_for(SessionSettings())) - 200) <= 2
    _, jpegs = renderer.render_listening(
        prepared(renderer, settings), silence(), silence()
    )
    assert abs(brightness(jpegs[0]) - 80) <= 2
    assert torch.equal(
        model.noise[0],
        torch.randn(model.noise[0].shape, generator=torch.Generator().manual_seed(7)),
    )
    _, jpegs = renderer.render_listening(
        prepared(renderer, SessionSettings()), silence(), silence()
    )
    assert abs(brightness(jpegs[0]) - 200) <= 2


class Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


class Session:
    """One Session of the stage's hooks, whose packets and clock the test moves."""

    def __init__(self, hooks: SpeechVideoHooks, request: OmniRequest) -> None:
        self.hooks = hooks
        self.identity = SessionIdentity("session")
        self.outputs: list[TimedChunk] = []
        self.changed = threading.Condition()
        self.context = SessionContext(
            session_identity=self.identity, cancelled=threading.Event(), emit=self.emit
        )
        hooks.open(self.identity, request)
        hooks.attach_output_error_handler(self.identity, self.fail)
        hooks.attach_output_stream(self.identity, self.emit)

    def emit(self, chunk: TimedChunk) -> None:
        with self.changed:
            self.outputs.append(chunk)
            self.changed.notify_all()

    def fail(self, error: BaseException) -> None:
        raise AssertionError(f"the Session failed: {error}")

    def wait_frames(self, count: int) -> None:
        with self.changed:
            arrived = self.changed.wait_for(
                lambda: len(self.outputs) >= count, timeout=WAIT_S
            )
        assert arrived

    def append(self, chunk: TimedChunk) -> None:
        self.hooks.append(
            chunk, StagePayload("x", OmniRequest(None), None), self.context
        )

    def user(self, t_ms: float, ms: float) -> None:
        pcm = np.full(int(ms * 16), USER_LEVEL, dtype="<i2").tobytes()
        self.append(TimedChunk(AUDIO, t_ms, ms, 0, pcm, format=PCM16))

    def speech(self, ms: float, turn: int) -> None:
        pcm = np.full(int(ms * 16), 0.5, dtype="<f4").tobytes()
        self.append(TimedChunk(AUDIO, 0, ms, 0, pcm, format=PCM_F32, turn=turn))


@pytest.fixture
def hooks(renderer):
    hooks = SpeechVideoHooks(
        renderer,
        SPEECH_RATE_HZ,
        render_lead_ms=400,
        max_output_lead_ms=1000,
        clock=Clock(),
    )
    yield hooks
    thread = hooks.thread
    for session_identity in list(hooks.sessions):
        hooks.close(session_identity)
    if thread is not None:
        thread.join(WAIT_S)
    else:
        pass


def test_the_avatar_hears_the_user_while_the_agent_is_silent(renderer, hooks):
    session = Session(hooks, OmniRequest(None))
    # Note (Junnan Li): The chunks at 0, 400 and 800 ms hear the user up to a render lead before them, -400, 0 and 400 ms.
    session.user(0, 20)
    session.wait_frames(2 * CHUNK_FRAMES)
    session.user(20, 380)
    session.wait_frames(3 * CHUNK_FRAMES)
    assert all(chunk.payload for chunk in session.outputs)
    speeches, listens = zip(*renderer.model.windows)
    assert len(listens) == 3
    assert not any(speech.any() for speech in speeches)
    assert not listens[0].any() and not listens[1].any()
    assert not listens[2][: -GEOMETRY.chunk_samples].any()
    assert np.allclose(listens[2][-GEOMETRY.chunk_samples :], USER_LEVEL / 32768)


def test_a_chunk_taken_back_by_an_interrupt_hears_the_same_user_and_draws_the_same_noise(
    renderer, hooks
):
    """The reply's chunk rendered ahead is rendered again from the state it started from, with the reply cut and the user's audio unchanged."""
    model = renderer.model
    session = Session(hooks, OmniRequest(None))
    session.user(0, 20)
    session.wait_frames(2 * CHUNK_FRAMES)
    session.user(20, 380)
    session.wait_frames(3 * CHUNK_FRAMES)
    session.speech(2000, turn=1)
    session.user(400, 400)
    session.wait_frames(4 * CHUNK_FRAMES)
    assert model.windows[3][0].any()
    hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    session.wait_frames(5 * CHUNK_FRAMES)
    assert len(model.windows) == 5
    assert (
        session.outputs[-1].t_start_ms
        == session.outputs[4 * CHUNK_FRAMES - 1].t_start_ms
    )
    assert all(
        chunk.turn == 1
        for chunk in session.outputs[3 * CHUNK_FRAMES : 4 * CHUNK_FRAMES]
    )
    assert all(chunk.turn is None for chunk in session.outputs[4 * CHUNK_FRAMES :])
    assert not model.windows[4][0].any()
    assert np.array_equal(model.windows[4][1], model.windows[3][1])
    assert torch.equal(model.noise[4], model.noise[3])
    assert torch.equal(model.histories[4], model.histories[3])


def test_a_session_whose_picture_shows_no_face_is_refused_and_the_next_one_is_served(
    renderer, hooks
):
    def avatar(level: int) -> OmniRequest:
        image = {"media_type": "image/png", "data": png(level)}
        return OmniRequest(None, params={"avatar": {"image": image}})

    with pytest.raises(ValueError, match="shows no face"):
        hooks.open(SessionIdentity("faceless"), avatar(0))
    session = Session(hooks, avatar(80))
    session.user(0, 20)
    session.wait_frames(CHUNK_FRAMES)
    assert abs(brightness(session.outputs[0].payload) - 80) <= 2
