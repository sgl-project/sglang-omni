# SPDX-License-Identifier: Apache-2.0

import hashlib
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from sglang_omni.models.musetalk.avatar import PreparedAvatar
from sglang_omni.models.musetalk.face_detection import S3FD
from sglang_omni.models.musetalk.face_parsing import BiSeNet, FaceParser
from sglang_omni.models.musetalk.image_ops import (
    affine_transform,
    gaussian_blur,
    resize_lanczos4,
    warp_affine,
)
from sglang_omni.models.musetalk.pose import PoseEstimator
from sglang_omni.models.musetalk.prepare import (
    AvatarPreparer,
    face_box,
    prepare_avatar,
    read_frames,
)


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


IMAGE = (np.arange(37 * 29 * 3) * 37 % 256).reshape(37, 29, 3).astype(np.uint8)
MASK = (np.arange(53 * 47) * 53 % 256).reshape(53, 47).astype(np.uint8)


# Note (Junnan Li): the digests are of cv2 4.9.0's outputs on the same inputs.
def test_resize_lanczos4_matches_opencv():
    assert digest(resize_lanczos4(IMAGE, (16, 20))) == "871261fb05267924"
    assert digest(resize_lanczos4(IMAGE, (64, 80))) == "c5044bfbb80c5d40"
    assert np.array_equal(resize_lanczos4(IMAGE, (29, 37)), IMAGE)


def test_warp_affine_matches_opencv():
    matrix = np.array([[0.8, 0.1, 1.3], [-0.05, 1.2, -0.7]])
    assert digest(warp_affine(IMAGE, matrix, (30, 41))) == "5a7cda160658dc43"
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert np.array_equal(warp_affine(IMAGE, identity, (29, 37)), IMAGE)


@pytest.mark.parametrize(
    "size, expected",
    [
        (3, "8fa31d78b4fc4b7e"),
        (9, "5876afad0bd6bb46"),
        (11, "95728ca85ed1e10d"),
        (21, "eb89103cd3071271"),
    ],
)
def test_gaussian_blur_matches_opencv(size, expected):
    assert digest(gaussian_blur(MASK, size)) == expected


def test_affine_transform_matches_opencv():
    src = np.float32([[10, 20], [10, 5], [-5, 5]])
    dst = np.float32([[144, 192], [144, 48], [0, 48]])
    assert np.array_equal(
        affine_transform(src, dst), [[9.6, 0.0, 48.0], [0.0, 9.6, 0.0]]
    )


def test_face_box_spans_nose_to_chin_with_margin():
    landmarks = np.zeros((68, 2))
    landmarks[:, 0] = np.linspace(40.7, 90.2, 68)
    landmarks[:, 1] = 100.0
    landmarks[29, 1] = 80.9
    landmarks[8, 1] = 130.6
    assert face_box(landmarks, (0, 0, 1, 1), 300) == [40, 30, 90, 140]
    assert face_box(landmarks, (0, 0, 1, 1), 135) == [40, 30, 90, 135]


def test_face_box_falls_back_to_the_detection():
    landmarks = np.full((68, 2), 50.0)
    assert face_box(landmarks, (10, 20, 60, 70), 300) == [10, 20, 60, 80]


def test_read_frames_takes_the_pngs_of_a_directory_in_name_order(tmp_path):
    for name, value in (("00000001.png", 1), ("00000000.png", 0), ("skip.jpg", 9)):
        Image.fromarray(np.full((4, 6, 3), value, dtype=np.uint8)).save(tmp_path / name)
    frames = read_frames(tmp_path)
    assert [int(frame[0, 0, 0]) for frame in frames] == [0, 1]
    assert read_frames(tmp_path / "skip.jpg")[0].shape == (4, 6, 3)


def test_network_layouts_match_the_released_checkpoints():
    # Note (Junnan Li): key counts of dw-ll_ucoco_384.pth's state_dict and 79999_iter.pth without its two unused auxiliary heads.
    assert len(PoseEstimator().state_dict()) == 470
    assert len(BiSeNet().state_dict()) == 191 - 14
    assert len(S3FD().state_dict()) == 65


def test_pose_estimator_simcc_shapes():
    x, y = PoseEstimator().eval()(torch.zeros(1, 3, 384, 288))
    assert x.shape == (1, 133, 576) and y.shape == (1, 133, 768)


def fake_parser() -> FaceParser:
    parser = FaceParser.__new__(FaceParser)
    parser.parse = lambda image: Image.new("L", (512, 512), 255)
    return parser


def test_blend_mask_keeps_the_lower_half_of_the_face_box():
    frame = Image.new("RGB", (200, 160))
    mask, crop_box = fake_parser().blend_mask(frame, [60, 40, 120, 110])
    assert crop_box == [38, 23, 142, 127]
    assert mask.shape == (104, 104)
    assert mask[:40].max() == 0
    assert mask[70, 52] == 255
    assert mask[70, 5] == 0


class FakeLatents:
    def sample(self, generator):
        return torch.randn(1, 4, 32, 32, generator=generator)


def fake_preparer() -> AvatarPreparer:
    preparer = AvatarPreparer.__new__(AvatarPreparer)
    preparer.device = torch.device("cpu")
    preparer.detector = SimpleNamespace(detect=lambda frame: (20, 20, 60, 60))
    landmarks = np.zeros((68, 2))
    landmarks[:, 0] = np.linspace(25, 55, 68)
    landmarks[:, 1] = 40
    landmarks[29, 1] = 35
    landmarks[8, 1] = 55
    preparer.landmarker = SimpleNamespace(landmarks=lambda frame: landmarks)
    preparer.parser = fake_parser()
    preparer.vae = SimpleNamespace(
        dtype=torch.float32,
        config=SimpleNamespace(scaling_factor=0.18215),
        encode=lambda pixels: SimpleNamespace(latent_dist=FakeLatents()),
    )
    preparer.upper_half = torch.zeros(256, 256, dtype=torch.bool)
    preparer.upper_half[:128] = True
    return preparer


def test_prepared_directory_loads_as_a_prepared_avatar(tmp_path):
    source = tmp_path / "frames"
    source.mkdir()
    for index in range(3):
        Image.fromarray(np.full((96, 80, 3), 40 * index, dtype=np.uint8)).save(
            source / f"{index:08d}.png"
        )
    fake_preparer().prepare(source, tmp_path / "avatar")
    with open(tmp_path / "avatar" / "coords.pkl", "rb") as boxes:
        assert pickle.load(boxes) == [[25, 15, 55, 65]] * 6
    avatar = PreparedAvatar.load(tmp_path / "avatar", 80)
    assert len(avatar) == 6
    assert avatar.latents.shape == (6, 8, 32, 32)
    assert [int(np.array(frame)[0, 0, 0]) for frame in avatar.frames] == [
        0,
        40,
        80,
        80,
        40,
        0,
    ]
    assert avatar.crop_boxes[0] == (3, 3, 77, 77)


def test_prepare_refuses_a_non_empty_directory(tmp_path):
    (tmp_path / "avatar").mkdir()
    (tmp_path / "avatar" / "coords.pkl").write_bytes(b"")
    with pytest.raises(FileExistsError):
        fake_preparer().prepare(tmp_path, tmp_path / "avatar")


def prepared_on(
    monkeypatch: pytest.MonkeyPatch,
    platform_device_type: str,
    device: torch.device | None = None,
) -> torch.device:
    monkeypatch.setattr(
        "sglang_omni.platforms.current_platform",
        SimpleNamespace(device_type=platform_device_type),
    )
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda spec: SimpleNamespace(current_device=lambda: 3),
    )
    devices: list[torch.device] = []
    monkeypatch.setattr(
        "sglang_omni.models.musetalk.prepare.AvatarPreparer",
        lambda resolved: SimpleNamespace(
            prepare=lambda source, output_dir: devices.append(resolved)
        ),
    )
    prepare_avatar("portrait.png", "avatar", device)
    return devices[0]


def test_prepare_avatar_defaults_to_the_host_accelerator(monkeypatch):
    assert prepared_on(monkeypatch, "xpu") == torch.device("xpu", 3)
    assert prepared_on(monkeypatch, "cuda") == torch.device("cuda", 3)


def test_prepare_avatar_falls_back_to_cpu_without_an_accelerator(monkeypatch):
    assert prepared_on(monkeypatch, "cpu") == torch.device("cpu")


def test_prepare_avatar_keeps_an_explicit_device(monkeypatch):
    assert prepared_on(monkeypatch, "xpu", torch.device("cpu")) == torch.device("cpu")
    assert prepared_on(monkeypatch, "cpu", torch.device("xpu", 1)) == torch.device(
        "xpu", 1
    )
