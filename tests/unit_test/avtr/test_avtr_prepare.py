# SPDX-License-Identifier: Apache-2.0

import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("ai_edge_litert")
pytest.importorskip("onnx")

from sglang_omni.models.avtr import face_mediapipe, prepare
from sglang_omni.models.avtr.renderer import load_background


class Landmarks203:
    """Stands in for LivePortrait's landmark model: records its crop and answers with the crop's center."""

    def __init__(self) -> None:
        self.crops: list[np.ndarray] = []

    def get_inputs(self):
        return [type("Input", (), {"name": "input"})]

    def run(self, _, inputs):
        self.crops.append(inputs["input"])
        return [np.full((1, 2 * 203), 0.5, dtype=np.float32)]


def test_the_landmark_crop_is_centered_on_the_face_below_the_forehead(monkeypatch):
    mesh = np.full((478, 2), np.nan)
    mesh[face_mediapipe.MESH_OUTLINE] = (300, 400)
    mesh[234], mesh[454], mesh[152] = (200, 300), (400, 300), (300, 450)
    mesh[face_mediapipe.MESH_BROWS] = (300, 250)
    mesh[face_mediapipe.MESH_EYES[0]] = (250, 300)
    mesh[face_mediapipe.MESH_EYES[1]] = (350, 300)
    mesh[face_mediapipe.MESH_LIPS] = (300, 400)
    monkeypatch.setattr(face_mediapipe, "face_mesh", lambda picture: mesh)
    session = Landmarks203()
    points = prepare.landmarks203(session, np.zeros((720, 1280, 3)), "mediapipe")
    assert points.shape == (203, 2)
    assert session.crops[0].shape == (1, 3, 224, 224)
    # Note (Junnan Li): the box spans x 200 to 400 and y 250 to 450, and LivePortrait raises its center by a tenth of the 300-pixel crop.
    assert np.allclose(points, (300, 350 - 30), atol=1e-3)


@pytest.mark.parametrize("face_finder", sorted(prepare.FACE_FINDERS))
def test_each_face_finder_names_its_eyes_and_mouth(face_finder):
    finder = prepare.FACE_FINDERS[face_finder]
    assert callable(finder.crop_landmarks)
    assert [len(eye) for eye in finder.EYES] == [4, 4] and len(finder.LIPS) == 2


def detector_outputs(faces: dict[int, float]):
    """BlazeFace's outputs with a face at these anchors, each as wide and tall as given, its eyes level around its center."""
    regressors = np.zeros((1, 896, 16), dtype=np.float32)
    scores = np.full((1, 896, 1), -100, dtype=np.float32)
    for anchor, size in faces.items():
        regressors[0, anchor, 2:4] = size
        regressors[0, anchor, 4:8] = (-size / 4, 0, size / 4, 0)
        scores[0, anchor] = 5
    return lambda model, pixels: {"regressors": regressors, "classificators": scores}


def test_a_face_is_found_in_picture_pixels(monkeypatch):
    # Note (Junnan Li): Anchor 272 sits in cell (8, 8) of the 16-cell grid, two to a cell.
    monkeypatch.setattr(face_mediapipe, "run_model", detector_outputs({272: 32}))
    face = face_mediapipe.detect_face(b"", np.zeros((720, 1280, 3)), 1280)
    # Note (Junnan Li): The 1280-pixel square is ten times the 128-pixel input and starts 280 pixels above the picture.
    center = np.array([8.5 * 8 * 10, 8.5 * 8 * 10 - 280])
    expected = [center - 160, center + 160, center - (80, 0), center + (80, 0)]
    assert np.allclose(face, expected, atol=1e-3)


def test_the_squares_cover_the_picture_and_overlap_by_half():
    assert face_mediapipe.square_starts(720, 1280) == [-280]
    assert face_mediapipe.square_starts(1280, 720) == [0, 280, 560]
    assert face_mediapipe.square_starts(720, 720) == [0]


def test_a_picture_without_a_face_is_refused(monkeypatch, tmp_path):
    path = tmp_path / "models.task"
    with zipfile.ZipFile(path, "w") as models:
        models.writestr("face_detector.tflite", b"")
        models.writestr("face_landmarks_detector.tflite", b"")
    monkeypatch.setattr(face_mediapipe, "hf_hub_download", lambda *_, **__: str(path))
    monkeypatch.setattr(face_mediapipe, "run_model", detector_outputs({}))
    with pytest.raises(ValueError, match="no face found"):
        face_mediapipe.face_mesh(np.zeros((720, 1280, 3)))


EXIF_ORIENTATION = 0x0112


def test_a_phone_portrait_is_turned_upright_and_keeps_its_shape(tmp_path, monkeypatch):
    stored = np.zeros((720, 1280, 3), dtype=np.uint8)
    stored[:, :640] = 255
    picture = Image.fromarray(stored)
    exif = picture.getexif()
    exif[EXIF_ORIENTATION] = 6
    path = tmp_path / "phone.jpg"
    picture.save(path, exif=exif)
    seen = []

    def stop(session, picture, face_finder):
        seen.append(picture)
        raise InterruptedError

    monkeypatch.setattr(prepare, "landmarks203", stop)
    monkeypatch.setattr(prepare, "hf_hub_download", lambda *_, **__: "model")
    monkeypatch.setattr(prepare.onnxruntime, "InferenceSession", lambda *_, **__: None)
    with pytest.raises(InterruptedError):
        prepare.prepare(
            path,
            tmp_path / "avatar",
            torch.device("cpu"),
            face_finder="mediapipe",
            pasteback_mask=None,
        )
    (frame,) = seen
    assert frame.shape == (720, 1280, 3)
    # Note (Junnan Li): The upright 720x1280 picture is 405 pixels wide in the frame, its white half on top.
    assert frame[:340, 450:830].min() > 200 and frame[380:, 450:830].max() < 50
    assert frame[:, :430].max() < 10 and frame[:, 850:].max() < 10


def test_a_background_of_another_shape_is_cropped_at_its_center(tmp_path):
    pixels = np.zeros((1280, 1280, 3), dtype=np.uint8)
    pixels[:, 320:960] = 255
    path = tmp_path / "square.png"
    Image.fromarray(pixels).save(path)
    background = load_background(str(path), torch.device("cpu"))
    assert background.shape == (1, 3, 720, 1280)
    assert background[..., 330:950].min() == 1 and background[..., :310].max() == 0
