# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-SentiPulse-NC-1.0
# Inference recipe adapted from SentiAvatar/SentiAvatar (SentiPulse Non-Commercial Source License v1.0, see LICENSE).
"""Decoded motion codes to bvh_motion frames: 6D rotations to the BVH skeleton's quaternions, the root, and the face."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import CubicSpline

from sglang_omni.models.sentiavatar.assets import ReleaseMeta
from sglang_omni.models.sentiavatar.codecs import BodyCodec, FaceCodec
from sglang_omni.models.sentiavatar.formats import FACE_CHANNELS, JOINTS, SKELETON

ROOT_FEATURES = 3
BODY_JOINTS = 25
HAND_JOINTS = 20
# Note (Junnan Li): Each hand's first joint is the wrist, which the body carries.
LEFT_HAND_JOINTS = [23, *range(25, 44)]
RIGHT_HAND_JOINTS = [24, *range(44, 63)]
# Note (Junnan Li): The release integrates the root velocity from this standing position, z up, in cm.
ROOT_START = (0.0, 0.0, 102.0)
SMOOTHING_KERNEL = 7
SMOOTHING_SIGMA = 2.0
PELVIS_TURN_INVERSE = (0.7071, 0.0, 0.0, -0.7071)
SIXD_EPS = 1e-6
QUATERNION_EPS = 1e-6
# Note (Junnan Li): The face codec's silent code, with its edge code on the first two and the last positions.
FACE_SILENT_CODE = 1009
FACE_EDGE_CODE = 878
ARKIT_CHANNELS = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
    "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]  # fmt: skip
LIP_CHANNELS = [24, 26, 31, 33, 34, 42, 47, 48, 37, 39, 40, 41]
CONTOUR_CHANNELS = [
    *range(24),
    *range(27, 31),
    25,
    32,
    35,
    36,
    38,
    43,
    44,
    45,
    46,
    49,
    50,
]
# Note (Junnan Li): The release then clears these channels of the decoded sum, so only the lips, without mouthPucker, follow the speech.
CONTOUR_CHANNELS_AFTER_DECODE = [*CONTOUR_CHANNELS, 37]


def gaussian_smooth(frames: torch.Tensor) -> torch.Tensor:
    """Smooth [frames, channels] over time with reflected edges."""
    half = SMOOTHING_KERNEL // 2
    x = torch.arange(-half, half + 1, device=frames.device, dtype=frames.dtype)
    kernel = torch.exp(-0.5 * (x / SMOOTHING_SIGMA) ** 2)
    kernel = kernel / (kernel.sum() + 1e-12)
    channels = frames.shape[1]
    padded = F.pad(frames.T[None], (half, half), mode="reflect")
    return F.conv1d(
        padded, kernel.view(1, 1, -1).repeat(channels, 1, 1), groups=channels
    )[0].T


def sixd_to_quaternion(sixd: torch.Tensor) -> torch.Tensor:
    """(w, x, y, z) of the rotation whose first two matrix columns the 6D vectors [..., 6] hold."""
    first = F.normalize(sixd[..., :3], dim=-1, eps=SIXD_EPS)
    second = sixd[..., 3:]
    second = F.normalize(
        second - (first * second).sum(-1, keepdim=True) * first, dim=-1, eps=SIXD_EPS
    )
    matrix = torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-1)
    m00, m11, m22 = matrix[..., 0, 0], matrix[..., 1, 1], matrix[..., 2, 2]
    trace = m00 + m11 + m22

    def safe_sqrt(x: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.clamp(x, min=QUATERNION_EPS))

    s1 = safe_sqrt(trace + 1.0) * 0.5
    q1 = torch.stack(
        [
            s1,
            (matrix[..., 2, 1] - matrix[..., 1, 2]) / (4 * s1 + QUATERNION_EPS),
            (matrix[..., 0, 2] - matrix[..., 2, 0]) / (4 * s1 + QUATERNION_EPS),
            (matrix[..., 1, 0] - matrix[..., 0, 1]) / (4 * s1 + QUATERNION_EPS),
        ],
        dim=-1,
    )
    s2 = safe_sqrt(1.0 + m00 - m11 - m22) * 0.5
    q2 = torch.stack(
        [
            (matrix[..., 2, 1] - matrix[..., 1, 2]) / (4 * s2 + QUATERNION_EPS),
            s2,
            (matrix[..., 0, 1] + matrix[..., 1, 0]) / (4 * s2 + QUATERNION_EPS),
            (matrix[..., 0, 2] + matrix[..., 2, 0]) / (4 * s2 + QUATERNION_EPS),
        ],
        dim=-1,
    )
    s3 = safe_sqrt(1.0 + m11 - m00 - m22) * 0.5
    q3 = torch.stack(
        [
            (matrix[..., 0, 2] - matrix[..., 2, 0]) / (4 * s3 + QUATERNION_EPS),
            (matrix[..., 0, 1] + matrix[..., 1, 0]) / (4 * s3 + QUATERNION_EPS),
            s3,
            (matrix[..., 1, 2] + matrix[..., 2, 1]) / (4 * s3 + QUATERNION_EPS),
        ],
        dim=-1,
    )
    s4 = safe_sqrt(1.0 + m22 - m00 - m11) * 0.5
    q4 = torch.stack(
        [
            (matrix[..., 1, 0] - matrix[..., 0, 1]) / (4 * s4 + QUATERNION_EPS),
            (matrix[..., 0, 2] + matrix[..., 2, 0]) / (4 * s4 + QUATERNION_EPS),
            (matrix[..., 1, 2] + matrix[..., 2, 1]) / (4 * s4 + QUATERNION_EPS),
            s4,
        ],
        dim=-1,
    )
    quaternion = torch.where(
        trace.unsqueeze(-1) > 0,
        q1,
        torch.where(
            ((m00 > m11) & (m00 > m22)).unsqueeze(-1),
            q2,
            torch.where((m11 > m22).unsqueeze(-1), q3, q4),
        ),
    )
    return F.normalize(quaternion, dim=-1)


def to_bvh_rotations(model_quaternions: torch.Tensor) -> torch.Tensor:
    """The release's conversion of model-order (w, x, y, z) rotations [frames, 63, 4] into the BVH template's joints and axes."""
    # Note (Junnan Li): The release reorders to (x, y, z, w) and then multiplies the pelvis as if that were (w, x, y, z); the BVH it writes depends on exactly this.
    reordered = model_quaternions[..., [1, 2, 3, 0]].clone()
    w1, x1, y1, z1 = reordered[:, 0].unbind(-1)
    w2, x2, y2, z2 = PELVIS_TURN_INVERSE
    reordered[:, 0] = torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )
    x, y, z, w = reordered.unbind(-1)
    swizzled = torch.stack((w, -x, y, -z), dim=-1)
    model_joints = SKELETON["model_joints"]
    return swizzled[:, [model_joints.index(name) for name in JOINTS]]


class MotionDecoder:
    """Turns a window's dense codes and speech features into bvh_motion frames at 20 fps."""

    def __init__(
        self,
        body_codec: BodyCodec,
        face_codec: FaceCodec,
        meta: ReleaseMeta,
        window_frames: int,
        device: torch.device,
    ) -> None:
        self.body_codec = body_codec
        self.face_codec = face_codec
        self.window_frames = window_frames
        self.mean = torch.from_numpy(meta.mean).to(device)
        self.std = torch.from_numpy(meta.std).to(device)
        self.root_start = torch.tensor(ROOT_START, device=device)
        self.left_hand = self.hand_track(meta.left_hand_clip, device)
        self.right_hand = self.hand_track(meta.right_hand_clip, device)
        self.neutral_face = torch.from_numpy(
            self.neutral_face_track(meta.neutral_face)
        ).to(device)
        face_codes = [FACE_SILENT_CODE] * math.ceil(window_frames / 2)
        face_codes[0] = face_codes[1] = face_codes[-1] = FACE_EDGE_CODE
        self.face_codes = torch.tensor(face_codes, device=device)
        arkit = [name.lower() for name in ARKIT_CHANNELS]
        self.face_order = torch.tensor(
            [
                arkit.index(name.lower()) if name.lower() in arkit else -1
                for name in FACE_CHANNELS
            ],
            device=device,
        )

    def hand_track(self, clip: np.ndarray, device: torch.device) -> torch.Tensor:
        """The release's placeholder hand clip over the window, its last frame held."""
        frames = np.concatenate(
            [clip, np.repeat(clip[-1:], max(0, self.window_frames - len(clip)), axis=0)]
        )[: self.window_frames]
        return gaussian_smooth(torch.from_numpy(frames).to(device)).view(
            -1, HAND_JOINTS, 6
        )

    def neutral_face_track(self, neutral_face: np.ndarray) -> np.ndarray:
        frames = len(neutral_face)
        if frames == self.window_frames:
            track = neutral_face.copy()
        elif frames < 2:
            track = np.repeat(neutral_face[:1], self.window_frames, axis=0)
        elif frames > self.window_frames:
            track = neutral_face[: self.window_frames].copy()
        else:
            track = CubicSpline(np.arange(frames), neutral_face, axis=0)(
                np.linspace(0, frames - 1, self.window_frames)
            )
        track[:, LIP_CHANNELS] = 0.0
        return track.astype(np.float32)

    @torch.inference_mode()
    def decode(
        self, codes: torch.Tensor, face_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Root positions [frames, 3] (y up), BVH rotations [frames, 63, 4] and face channels [frames, 52] of the window."""
        body = (
            self.body_codec.decode(codes)[: self.window_frames] * self.std + self.mean
        )
        root = torch.cumsum(body[:, :ROOT_FEATURES], dim=0) + self.root_start
        root = gaussian_smooth(root)
        body_rotations = gaussian_smooth(body[:, ROOT_FEATURES:]).view(
            -1, BODY_JOINTS, 6
        )
        quaternions = torch.zeros(body.shape[0], len(JOINTS), 4, device=body.device)
        quaternions[:, :BODY_JOINTS] = sixd_to_quaternion(body_rotations)
        quaternions[:, LEFT_HAND_JOINTS[1:]] = sixd_to_quaternion(self.left_hand)[:, 1:]
        quaternions[:, RIGHT_HAND_JOINTS[1:]] = sixd_to_quaternion(self.right_hand)[
            :, 1:
        ]
        face = self.face_codec.decode(self.face_codes, face_features)[
            : self.window_frames
        ]
        contour, lips = (
            face[:, : len(ARKIT_CHANNELS)].clone(),
            face[:, len(ARKIT_CHANNELS) :].clone(),
        )
        contour[:, LIP_CHANNELS] = 0.0
        lips[:, CONTOUR_CHANNELS] = 0.0
        speech_driven = contour + lips
        speech_driven[:, CONTOUR_CHANNELS_AFTER_DECODE] = 0.0
        arkit = speech_driven + self.neutral_face
        face_channels = torch.where(
            self.face_order >= 0, arkit[:, self.face_order.clamp(min=0)], 0.0
        )
        return root[:, [0, 2, 1]], to_bvh_rotations(quaternions), face_channels


__all__ = ["MotionDecoder", "sixd_to_quaternion", "to_bvh_rotations"]
