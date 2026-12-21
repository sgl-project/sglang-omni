# SPDX-License-Identifier: Apache-2.0

import io
import math
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from sglang_omni.models.musetalk.avatar import PreparedAvatar
from sglang_omni.models.musetalk.model import frame_audio_features, positional_encoding
from sglang_omni.models.musetalk.renderer import MuseTalkRenderer, create_scheduler
from sglang_omni.models.speech_video_common.session import ChunkGeometry

GEOMETRY = ChunkGeometry(
    fps=25, chunk_frames=5, context_samples=16000, lookahead_samples=1280
)


def official_whisper_chunk(hidden_states, samples: int) -> torch.Tensor:
    """MuseTalk's AudioProcessor.get_whisper_chunk after its Whisper encoder, at 25 fps with two frames of padding to each side."""
    features = torch.stack(hidden_states, dim=2)
    features = features[:, : math.floor(samples / 16000 * 50)]
    features = torch.cat(
        [
            torch.zeros_like(features[:, :4]),
            features,
            torch.zeros_like(features[:, :12]),
        ],
        1,
    )
    prompts = [
        features[:, 2 * frame : 2 * frame + 10]
        for frame in range(math.floor(samples / 16000 * 25))
    ]
    prompts = torch.cat(prompts)
    return prompts.reshape(prompts.shape[0], -1, prompts.shape[-1])


def test_a_chunks_audio_prompts_are_the_official_windows_of_its_frames():
    hidden_states = tuple(torch.randn(1, 1500, 6) for _ in range(5))
    official = official_whisper_chunk(hidden_states, GEOMETRY.window_samples)
    native = frame_audio_features(hidden_states, 50, 5)
    assert native.shape == (5, 50, 6)
    assert torch.equal(native, official[25:30])


def test_the_positional_encoding_is_the_official_one():
    encoding = positional_encoding(50)
    position = torch.arange(50, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, 384, 2).float() * (-math.log(10000.0) / 384))
    assert torch.equal(encoding[:, 0::2], torch.sin(position * div_term))
    assert torch.equal(encoding[:, 1::2], torch.cos(position * div_term))


def official_image_blending(image, face, face_box, mask_array, crop_box):
    """MuseTalk's get_image_blending, on BGR arrays."""
    body = Image.fromarray(image[:, :, ::-1])
    face = Image.fromarray(face[:, :, ::-1])
    x, y, x1, y1 = face_box
    x_s, y_s, x_e, y_e = crop_box
    face_large = body.crop(crop_box)
    mask_image = Image.fromarray(mask_array).convert("L")
    face_large.paste(face, (x - x_s, y - y_s, x1 - x_s, y1 - y_s))
    body.paste(face_large, crop_box[:2], mask_image)
    return np.array(body)[:, :, ::-1]


def write_avatar(directory: Path, frames: int = 2, size: int = 64) -> dict:
    rng = np.random.default_rng(0)
    (directory / "full_imgs").mkdir(parents=True)
    (directory / "mask").mkdir()
    pictures, masks = [], []
    face_boxes = [[16, 20, 48, 52]] * frames
    crop_boxes = [[8, 12, 56, 60]] * frames
    for index in range(frames):
        picture = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        mask = rng.integers(0, 256, (48, 48), dtype=np.uint8)
        Image.fromarray(picture).save(directory / "full_imgs" / f"{index:08d}.png")
        Image.fromarray(mask).save(directory / "mask" / f"{index:08d}.png")
        pictures.append(picture)
        masks.append(mask)
    with open(directory / "coords.pkl", "wb") as out:
        pickle.dump(face_boxes, out)
    with open(directory / "mask_coords.pkl", "wb") as out:
        pickle.dump(crop_boxes, out)
    torch.save(
        [torch.randn(1, 8, 4, 4) for _ in range(frames)], directory / "latents.pt"
    )
    return {
        "pictures": pictures,
        "masks": masks,
        "face_boxes": face_boxes,
        "crop_boxes": crop_boxes,
    }


def test_a_prepared_avatar_blends_a_face_as_the_official_realtime_mode_does(
    tmp_path,
):
    written = write_avatar(tmp_path)
    avatar = PreparedAvatar.load(tmp_path, 64)
    assert len(avatar) == 2 and avatar.size == (64, 64)
    assert avatar.latents.shape == (2, 8, 4, 4)
    face = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    official = official_image_blending(
        written["pictures"][1][:, :, ::-1].copy(),
        face[:, :, ::-1].copy(),
        written["face_boxes"][1],
        np.repeat(written["masks"][1][:, :, None], 3, axis=2),
        written["crop_boxes"][1],
    )[:, :, ::-1]
    assert np.array_equal(np.asarray(avatar.blend(1, face)), official)


def test_an_avatar_scaled_to_the_output_width_scales_its_boxes_and_masks(tmp_path):
    write_avatar(tmp_path)
    avatar = PreparedAvatar.load(tmp_path, 32)
    assert avatar.size == (32, 32)
    assert avatar.face_boxes[0] == (8, 10, 24, 26)
    assert avatar.crop_boxes[0] == (4, 6, 28, 30)
    assert avatar.masks[0].size == (24, 24)


def test_an_avatar_missing_a_frames_latents_is_refused(tmp_path):
    write_avatar(tmp_path)
    torch.save([torch.randn(1, 8, 4, 4)], tmp_path / "latents.pt")
    with pytest.raises(ValueError, match="not a complete prepared MuseTalk avatar"):
        PreparedAvatar.load(tmp_path, 64)


def test_a_file_beside_an_avatars_frames_is_not_read_as_a_frame(tmp_path):
    """A file that a file browser left beside the frames stopped the avatar from loading."""
    write_avatar(tmp_path)
    (tmp_path / "full_imgs" / ".DS_Store").write_bytes(b"")
    assert len(PreparedAvatar.load(tmp_path, 64)) == 2


class RunsOnLoad:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (Path.touch, (self.marker,))


def test_an_avatar_whose_boxes_name_a_function_is_refused_and_the_function_does_not_run(
    tmp_path,
):
    """A box file that named a function ran it when the stage loaded the avatar."""
    write_avatar(tmp_path)
    with open(tmp_path / "coords.pkl", "wb") as out:
        pickle.dump([RunsOnLoad(tmp_path / "ran")], out)
    with pytest.raises(pickle.UnpicklingError, match="plain integers"):
        PreparedAvatar.load(tmp_path, 64)
    assert not (tmp_path / "ran").exists()


class StubModel:
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def compile(self) -> None:
        pass

    def audio_prompts(self, speech, first_feature, frames):
        self.calls.append((first_feature, frames))
        return torch.full((frames, 50, 384), float(np.abs(speech).max()))

    def predict_latents(self, latents, prompts):
        return latents[:, :4] * 0 + prompts[:, :1, :1, None]

    def decode(self, latents):
        return (
            (latents[:, :3].mean(dim=(2, 3), keepdim=True) * 255)
            .expand(-1, 3, 256, 256)
            .round()
            .to(torch.uint8)
        )


def test_the_renderer_draws_a_chunk_of_jpegs_and_fades_a_sessions_first_chunk_in(
    tmp_path: Path,
) -> None:
    write_avatar(tmp_path)
    model = StubModel()
    renderer = MuseTalkRenderer(
        model, PreparedAvatar.load(tmp_path, 64), GEOMETRY, idle_mode="hold"
    )
    assert model.calls == [(50, 5)]
    assert Image.open(io.BytesIO(renderer.idle_picture)).size == (64, 64)
    loud = np.ones(GEOMETRY.window_samples, dtype=np.float32)
    state, first = renderer.render(renderer.create_state(), loud)
    _, later = renderer.render(state, loud)
    assert len(first) == len(later) == 5
    pictures = [np.asarray(Image.open(io.BytesIO(jpeg)), dtype=float) for jpeg in first]
    faces = [picture[30:40, 25:40].mean() for picture in pictures]
    idle = np.asarray(Image.open(io.BytesIO(renderer.idle_picture)), dtype=float)
    assert idle[30:40, 25:40].mean() < faces[0] < faces[2] < faces[3]
    assert later[1] == first[4]


def test_loop_shares_cached_frames_and_keeps_the_pose_across_speech(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The speech video stage failed to start because the renderer never received the configured idle mode."""
    write_avatar(tmp_path, frames=4)
    model = StubModel()
    monkeypatch.setattr(
        "sglang_omni.models.musetalk.renderer.MuseTalkModel", lambda device: model
    )
    scheduler = create_scheduler(
        avatar_dir=str(tmp_path),
        speech_sample_rate_hz=24000,
        max_output_lead_ms=1000,
        width=64,
        height=64,
        idle_mode="loop",
    )
    renderer = scheduler.session_hooks.renderer
    try:
        avatar = renderer.avatar
        model.calls.clear()
        original_encode = renderer.encode
        encode_calls: list[Image.Image] = []

        def count_encode(picture: Image.Image) -> bytes:
            encode_calls.append(picture)
            return original_encode(picture)

        monkeypatch.setattr(renderer, "encode", count_encode)
        state = renderer.create_state()
        idle_indices: list[int] = []
        for _ in range(6):
            index = len(idle_indices) % len(avatar)
            state, jpeg = renderer.advance_idle(state)
            idle_indices.append(index)
            assert jpeg == renderer.idle_loop[index]
        _, other = renderer.advance_idle(renderer.create_state())
        assert other == renderer.idle_picture
        assert not model.calls
        assert not encode_calls

        speech = np.ones(GEOMETRY.window_samples, dtype=np.float32)
        expected_first_frame = (idle_indices[-1] + 1) % len(avatar)
        expected_frames = renderer.frames(expected_first_frame, speech)
        expected_pictures = []
        for index, picture in enumerate(expected_frames):
            if index < 3:
                picture = Image.blend(
                    avatar.frames[(expected_first_frame + index) % len(avatar)],
                    picture,
                    (index + 1) / 4,
                )
            expected_pictures.append(original_encode(picture))
        model.calls.clear()

        state, pictures = renderer.render(state, speech)
        assert len(pictures) == GEOMETRY.chunk_frames
        assert len(model.calls) == 1
        assert len(encode_calls) == GEOMETRY.chunk_frames
        for picture, expected in zip(pictures[:3], expected_pictures[:3]):
            with Image.open(io.BytesIO(picture)) as actual_image:
                with Image.open(io.BytesIO(expected)) as expected_image:
                    assert np.array_equal(
                        np.asarray(actual_image), np.asarray(expected_image)
                    )
        assert pictures[3:] == expected_pictures[3:]

        _, resumed = renderer.advance_idle(state)
        expected_resumed = (expected_first_frame + GEOMETRY.chunk_frames) % len(avatar)
        assert resumed == renderer.idle_loop[expected_resumed]
        assert len(model.calls) == 1
        assert len(encode_calls) == GEOMETRY.chunk_frames
    finally:
        renderer.device_thread.shutdown()
        renderer.pool.shutdown()


def test_loop_holds_a_prepared_still_portrait(tmp_path: Path) -> None:
    write_avatar(tmp_path)
    avatar = PreparedAvatar.load(tmp_path, 64)
    avatar.frames[1] = avatar.frames[0].copy()
    renderer = MuseTalkRenderer(StubModel(), avatar, GEOMETRY, idle_mode="loop")
    try:
        state = renderer.create_state()
        assert renderer.advance_idle(state) == (state, b"")
    finally:
        renderer.device_thread.shutdown()
        renderer.pool.shutdown()
