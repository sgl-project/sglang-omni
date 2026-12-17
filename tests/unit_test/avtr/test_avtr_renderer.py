# SPDX-License-Identifier: Apache-2.0

import io
from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("onnx")

from sglang_omni.models.avtr import renderer as avtr_renderer
from sglang_omni.models.avtr.node import (
    CHUNK_FRAMES,
    CONTEXT_SAMPLES,
    FPS,
    LOOKAHEAD_SAMPLES,
)
from sglang_omni.models.avtr.renderer import (
    Avatar,
    AvtrRenderer,
    AvtrState,
    Guidance,
    Noise,
)
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkInput,
    SessionSettings,
)
from sglang_omni.proto.avatar import AvatarGuidance, AvatarNoise

WINDOW_SAMPLES = CONTEXT_SAMPLES + CHUNK_FRAMES * 16000 // FPS + LOOKAHEAD_SAMPLES
GEOMETRY = ChunkGeometry(
    fps=FPS,
    chunk_frames=CHUNK_FRAMES,
    context_samples=CONTEXT_SAMPLES,
    lookahead_samples=LOOKAHEAD_SAMPLES,
    listen_samples=WINDOW_SAMPLES,
)


class CarryingMotion:
    """Motion that depends on the noise, the motion history and both speakers' audio, as the checkpoint's does."""

    offset_so3 = torch.zeros(3)
    scale_so3 = torch.ones(3)
    offset_kp = torch.zeros(21, 3)
    scale_kp = torch.ones(21, 3)
    offset_exp = torch.zeros(21, 3)
    scale_exp = torch.ones(21, 3)
    motion_offset = torch.zeros(42)
    motion_scale = torch.ones(42)
    lipsync_coords = torch.arange(39)

    def sample(
        self,
        noise,
        past_motion,
        audio_features_window,
        keypoint_condition,
        guidance,
        steps,
    ):
        speech, listen = audio_features_window.chunk(2, dim=-1)
        return (
            0.1 * noise
            + 0.5 * past_motion[:, -CHUNK_FRAMES:]
            + guidance[0] * speech.mean(dim=(1, 2), keepdim=True)
            - 0.5 * guidance[1] * listen.mean(dim=(1, 2), keepdim=True)
        )


def fake_model(device: str = "cpu") -> SimpleNamespace:
    return SimpleNamespace(
        device=torch.device(device),
        motion=CarryingMotion(),
        hubert=lambda audio: audio.mean(dim=1)[:, None, None].expand(-1, 26, 1024),
        stitch=lambda source, driving: driving,
        warp=lambda volume, driving, source: driving.mean(dim=(1, 2)),
        decoder=lambda warped: torch.sigmoid(warped)[:, None, None, None].expand(
            -1, 3, 512, 512
        ),
    )


def fake_avatar(level: float = 0.0) -> Avatar:
    return Avatar(
        source=torch.full((3, 720, 1280), level),
        mask=torch.ones(1, 720, 1280),
        paste_affine=torch.eye(2, 3),
        feature_volume=torch.zeros(1, 1, 1, 1, 1),
        keypoints=torch.zeros(1, 21, 3),
        expression=torch.zeros(1, 21, 3),
        scale=torch.ones(1, 1),
        translation=torch.zeros(1, 3),
        rotation=torch.eye(3)[None],
        has_matting=False,
    )


def renderer_at(width: int, height: int) -> AvtrRenderer:
    return AvtrRenderer(
        fake_model(),
        fake_avatar(),
        torch.zeros(1, 3, 720, 1280),
        GEOMETRY,
        portraits={"white": fake_avatar(1.0)},
        backgrounds={"office": torch.ones(1, 3, 720, 1280)},
        guidance=Guidance(own_speech=2.0, other_speech=2.0, identity=4.0),
        noise=Noise(alpha=2.0, truncation=1.2),
        width=width,
        height=height,
        jpeg_quality=80,
        precision="fp16",
        max_batch_size=4,
    )


@pytest.fixture
def renderer():
    renderer = renderer_at(320, 180)
    yield renderer
    renderer.close()


def picture_size(jpeg: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(jpeg)) as picture:
        return picture.size


def audio(level: float) -> np.ndarray:
    return np.full(WINDOW_SAMPLES, level, dtype=np.float32)


def render_one(
    renderer: AvtrRenderer,
    state: AvtrState,
    speech: np.ndarray,
    listen: np.ndarray | None,
) -> tuple[AvtrState, list[bytes]]:
    ((next_state, jpegs),) = renderer.render_batch(
        [ChunkInput(state=state, speech=speech, listen=listen)]
    )
    return next_state, jpegs


def opened(renderer: AvtrRenderer, seed: int | None = None) -> AvtrState:
    state = renderer.prepare_state(SessionSettings(seed=seed)).result()
    assert isinstance(state, AvtrState)
    return state


def test_a_chunk_rendered_again_from_its_state_is_the_same_chunk(renderer):
    """An interrupt hands a chunk's state back, and what was rendered after it must leave no trace."""
    first, _ = render_one(renderer, opened(renderer), audio(0.2), audio(0.1))
    second, jpegs = render_one(renderer, first, audio(0.4), audio(0.0))
    render_one(renderer, second, audio(0.9), audio(0.3))
    again, jpegs_again = render_one(renderer, first, audio(0.4), audio(0.0))
    assert len(jpegs) == CHUNK_FRAMES
    assert jpegs_again == jpegs
    assert torch.equal(again.past_motion, second.past_motion)
    assert torch.equal(again.noise_tail, second.noise_tail)
    assert torch.equal(again.generator_state, second.generator_state)


def test_sessions_rendered_in_turn_are_the_sessions_rendered_alone(renderer):
    def chunks(levels, states):
        for level in levels:
            for index, state in enumerate(states):
                states[index], _ = render_one(
                    renderer, state, audio(level * (index + 1)), audio(0.0)
                )
        return states

    levels = (0.1, 0.3, 0.2)
    together = chunks(levels, [opened(renderer, 1), opened(renderer, 2)])
    (alone,) = chunks(levels, [opened(renderer, 1)])
    assert torch.equal(together[0].past_motion, alone.past_motion)


def test_a_sessions_seed_sets_its_motion_and_the_global_generator_does_not(renderer):
    def motion(seed):
        state, _ = render_one(renderer, opened(renderer, seed), audio(0.2), audio(0.0))
        return state.past_motion

    default = motion(None)
    seeded = motion(7)
    global_state = torch.get_rng_state()
    assert torch.equal(motion(7), seeded)
    assert torch.equal(torch.get_rng_state(), global_state)
    torch.rand(10)
    assert torch.equal(motion(7), seeded)
    assert torch.equal(motion(None), default)
    assert not torch.equal(seeded, default)


def test_an_avatar_that_does_not_listen_hears_silence(renderer):
    state = opened(renderer)
    plain, _ = render_one(renderer, state, audio(0.2), None)
    silent, _ = render_one(renderer, state, audio(0.2), audio(0.0))
    heard, _ = render_one(renderer, state, audio(0.2), audio(0.4))
    assert torch.equal(plain.past_motion, silent.past_motion)
    assert not torch.equal(heard.past_motion, silent.past_motion)


def scheduler_on(
    monkeypatch, model: SimpleNamespace, matted_portraits: tuple[str, ...] = ()
):
    monkeypatch.setattr(
        avtr_renderer,
        "resolve_concrete_device",
        lambda device, gpu_id: torch.device("cpu"),
    )
    monkeypatch.setattr(avtr_renderer, "AvtrModel", lambda device: model)
    monkeypatch.setattr(
        Avatar,
        "load",
        lambda directory, device: replace(
            fake_avatar(), has_matting=directory in matted_portraits
        ),
    )
    return avtr_renderer.create_scheduler(
        avatar_dir="avatar",
        portraits={name: name for name in matted_portraits},
        speech_sample_rate_hz=24000,
        max_output_lead_ms=1000,
        background="transparent",
        width=1280,
        height=720,
        listen=True,
    )


def test_a_stopped_stage_renders_no_more(monkeypatch):
    scheduler = scheduler_on(monkeypatch, fake_model())
    renderer = scheduler.session_hooks.renderer
    scheduler.shutdown_callback()
    with pytest.raises(RuntimeError, match="after shutdown"):
        render_one(renderer, renderer.create_state(), audio(0.0), None)


def test_a_stage_whose_warm_up_fails_does_not_start(monkeypatch):
    def out_of_memory(volume, driving, source):
        raise RuntimeError("out of memory")

    model = fake_model()
    model.warp = out_of_memory
    with pytest.raises(RuntimeError, match="out of memory"):
        scheduler_on(monkeypatch, model)


def test_a_stage_whose_named_portrait_cannot_be_matted_does_not_start(monkeypatch):
    """A matted portrait beside a default without a matte renders its first chunk as the stage starts, not in a Session."""

    def matte(pictures):
        if pictures.shape[0] == CHUNK_FRAMES:
            raise RuntimeError("out of memory")
        else:
            return torch.ones(pictures.shape[0], 1, 288, 512)

    model = fake_model()
    model.modnet = matte
    with pytest.raises(RuntimeError, match="out of memory"):
        scheduler_on(monkeypatch, model, matted_portraits=("cutout",))


@pytest.mark.parametrize("size", [(1280, 720), (640, 360)])
def test_the_pictures_have_the_stages_size(size):
    renderer = renderer_at(*size)
    _, jpegs = render_one(renderer, opened(renderer), audio(0.2), None)
    renderer.close()
    assert {picture_size(jpeg) for jpeg in [renderer.idle_picture, *jpegs]} == {size}


def test_a_batch_renders_each_sessions_chunk_as_alone(renderer):
    """Sessions of different seeds, portraits, guidance and histories share a batch, and no one's chunk reads another's."""
    settings = (
        SessionSettings(seed=1),
        SessionSettings(seed=2, portrait="white", guidance={"own_speech": 5.0}),
        SessionSettings(seed=3, background="office", noise={"alpha": 0.0}),
    )
    states = [renderer.prepare_state(setting).result() for setting in settings]
    states[0], _ = render_one(renderer, states[0], audio(0.1), None)
    chunks = [
        ChunkInput(state=state, speech=audio(0.1 * index), listen=audio(0.3))
        for index, state in enumerate(states)
    ]
    together = renderer.render_batch(chunks)
    for chunk, (state, jpegs) in zip(chunks, together, strict=True):
        ((alone, alone_jpegs),) = renderer.render_batch([chunk])
        assert torch.allclose(state.past_motion, alone.past_motion, atol=1e-6)
        assert torch.equal(state.generator_state, alone.generator_state)
        assert state.look is chunk.state.look
        assert [picture_size(jpeg) for jpeg in jpegs] == [(320, 180)] * CHUNK_FRAMES
        assert len(alone_jpegs) == CHUNK_FRAMES


def test_a_session_picks_a_portrait_and_a_background_the_stage_has(renderer):
    assert renderer.idle_picture_for(SessionSettings()) == renderer.idle_picture
    assert (
        renderer.idle_picture_for(SessionSettings(portrait="white"))
        != renderer.idle_picture
    )
    with pytest.raises(ValueError, match="portrait 'nobody'"):
        renderer.idle_picture_for(SessionSettings(portrait="nobody"))
    with pytest.raises(ValueError, match="background 'beach'"):
        renderer.idle_picture_for(SessionSettings(background="beach"))


def test_a_session_sets_some_guidance_and_noise_and_keeps_the_stages_others(renderer):
    state = renderer.prepare_state(
        SessionSettings(guidance={"other_speech": 0.0}, noise={"truncation": 0.5})
    ).result()
    assert state.look.guidance == Guidance(
        own_speech=2.0, other_speech=0.0, identity=4.0
    )
    assert state.look.noise == Noise(alpha=2.0, truncation=0.5)


@pytest.mark.parametrize(
    "wire_type, renderer_type", [(AvatarGuidance, Guidance), (AvatarNoise, Noise)]
)
def test_a_sessions_guidance_and_noise_name_the_renderers_fields(
    wire_type, renderer_type
):
    assert set(wire_type.__annotations__) == {
        field.name for field in fields(renderer_type)
    }


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_recorded_motion_step_is_the_step_run_and_leaves_earlier_results_alone():
    """A replay writes the tensors of the last one, so what a Session keeps must be its own."""
    renderer = renderer_at(320, 180)
    renderer.close()
    renderer.model = fake_model("cuda")
    renderer.is_fp16 = True
    with torch.inference_mode():
        renderer.record_motion_graphs()
        assert sorted(renderer.motion_graphs) == [1, 2, 3, 4]

        def inputs(level: float) -> list[torch.Tensor]:
            return [
                torch.full_like(held, level * (index + 1))
                for index, held in enumerate(renderer.motion_graphs[2].inputs)
            ]

        first = renderer.run_motion(*inputs(0.1))
        kept = [tensor.clone() for tensor in first]
        renderer.run_motion(*inputs(0.7))
        for tensor, before, stepped in zip(
            first, kept, renderer.motion_step(*inputs(0.1)), strict=True
        ):
            assert torch.equal(tensor, before)
            assert torch.equal(tensor, stepped)
