# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional

from sglang_omni.models.miburi.formats import POSE_FEATURES, ROOT_FEATURES

ROTATION_6D_FEATURES = 6
AXIS_ANGLE_FEATURES = 3
# Note (Junnan Li): The checkpoint's demo starts the root here, in meters with y up.
ROOT_START_POSITION_M = (0.0, 1.3, 0.0)
# Note (Junnan Li): Each codec emits its joints in SMPL-X order, the order a boolean mask scatters them in. No codec drives the eyes (23, 24).
UPPER_BODY_JOINTS = (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, *range(25, 55))
LOWER_BODY_JOINTS = (0, 1, 2, 4, 5, 7, 8, 10, 11)
FACE_JOINTS = (22,)
SMALL_ANGLE_RAD = 1e-6


@dataclass(frozen=True, kw_only=True)
class BodyPartMasks:
    upper: torch.Tensor
    lower: torch.Tensor
    face: torch.Tensor

    @classmethod
    def smplx(cls) -> BodyPartMasks:
        def mask(joints: tuple[int, ...]) -> torch.Tensor:
            features = torch.zeros(POSE_FEATURES, dtype=torch.bool)
            for joint in joints:
                features[
                    AXIS_ANGLE_FEATURES * joint : AXIS_ANGLE_FEATURES * (joint + 1)
                ] = True
            return features

        return cls(
            upper=mask(UPPER_BODY_JOINTS),
            lower=mask(LOWER_BODY_JOINTS),
            face=mask(FACE_JOINTS),
        )


def rotation_matrices(rotations_6d: torch.Tensor) -> torch.Tensor:
    first = functional.normalize(rotations_6d[..., :3], dim=-1)
    second = rotations_6d[..., 3:]
    second = functional.normalize(
        second - (first * second).sum(dim=-1, keepdim=True) * first, dim=-1
    )
    return torch.stack(
        (first, second, torch.linalg.cross(first, second, dim=-1)), dim=-2
    )


def matrix_axis_angles(matrices: torch.Tensor) -> torch.Tensor:
    m00, m01, m02 = matrices[..., 0, 0], matrices[..., 0, 1], matrices[..., 0, 2]
    m10, m11, m12 = matrices[..., 1, 0], matrices[..., 1, 1], matrices[..., 1, 2]
    m20, m21, m22 = matrices[..., 2, 0], matrices[..., 2, 1], matrices[..., 2, 2]
    # note (ratish): Row i is 4 q_i (w, x, y, z). The row of the largest q_i keeps float32 accuracy; the root of each diagonal entry alone leaves a component near zero as the root of rounding noise, 4e-4 off.
    scaled_quaternions = torch.stack(
        [
            torch.stack([1 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, 1 + m00 - m11 - m22, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, 1 - m00 + m11 - m22, m12 + m21], dim=-1),
            torch.stack([m10 - m01, m02 + m20, m12 + m21, 1 - m00 - m11 + m22], dim=-1),
        ],
        dim=-2,
    )
    squares = scaled_quaternions.diagonal(dim1=-2, dim2=-1)
    largest = squares.argmax(dim=-1, keepdim=True)
    quaternions = scaled_quaternions.gather(
        -2, largest[..., None].expand(*largest.shape, 4)
    ).squeeze(-2) / (2 * torch.sqrt(squares.gather(-1, largest)))
    quaternions = torch.where(quaternions[..., :1] < 0, -quaternions, quaternions)
    half_angles = torch.atan2(
        torch.linalg.vector_norm(quaternions[..., 1:], dim=-1, keepdim=True),
        quaternions[..., :1],
    )
    angles = 2 * half_angles
    sin_half_angle_over_angle = torch.where(
        angles.abs() < SMALL_ANGLE_RAD,
        0.5 - angles * angles / 48,
        torch.sin(half_angles) / angles,
    )
    return quaternions[..., 1:] / sin_half_angle_over_angle


def axis_angles(rotations_6d: torch.Tensor, num_joints: int) -> torch.Tensor:
    num_frames = rotations_6d.shape[1]
    matrices = rotation_matrices(
        rotations_6d.reshape(1, num_frames, num_joints, ROTATION_6D_FEATURES)
    )
    return matrix_axis_angles(matrices).reshape(1, num_frames, num_joints * 3)[0]


def scatter_pose(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pose = values.new_zeros(values.shape[0], POSE_FEATURES)
    pose[:, mask] = values
    return pose


def smplx_frames(
    upper: torch.Tensor,
    lower: torch.Tensor,
    face: torch.Tensor,
    masks: BodyPartMasks,
    root_position_m: torch.Tensor,
    frame_seconds: float,
) -> tuple[np.ndarray, torch.Tensor]:
    num_frames = upper.shape[1]
    num_upper_joints = int(masks.upper.sum()) // AXIS_ANGLE_FEATURES
    num_lower_joints = int(masks.lower.sum()) // AXIS_ANGLE_FEATURES
    num_face_joints = int(masks.face.sum()) // AXIS_ANGLE_FEATURES
    lower_rotation_features = num_lower_joints * ROTATION_6D_FEATURES
    face_rotation_features = num_face_joints * ROTATION_6D_FEATURES
    # Note (Junnan Li): The lower codec emits its joint rotations, then the root velocity, then foot contacts the format leaves out.
    root_velocity = lower[
        :, :, lower_rotation_features : lower_rotation_features + ROOT_FEATURES
    ]
    root_positions = [root_position_m.reshape(1, ROOT_FEATURES)]
    for frame in range(num_frames):
        root_positions.append(
            root_positions[-1] + root_velocity[:, frame] * frame_seconds
        )
    pose = (
        scatter_pose(axis_angles(upper, num_upper_joints), masks.upper)
        + scatter_pose(
            axis_angles(face[:, :, :face_rotation_features], num_face_joints),
            masks.face,
        )
        + scatter_pose(
            axis_angles(lower[:, :, :lower_rotation_features], num_lower_joints),
            masks.lower,
        )
    )
    rows = torch.cat(
        [
            pose,
            face[0, :, face_rotation_features:],
            torch.cat(root_positions[:-1]),
            root_velocity[0],
        ],
        dim=-1,
    )
    return rows.numpy().astype("<f4"), root_positions[-1]


__all__ = [
    "ROOT_START_POSITION_M",
    "BodyPartMasks",
    "smplx_frames",
]
