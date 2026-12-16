# SPDX-License-Identifier: Apache-2.0
# Inference recipe adapted from Xiangyue-Zhang/StreamTalk (MIT).

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

SMPLX_NUM_JOINTS = 55
SMPLX_PARENTS = (
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15,
    15, 15, 20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 20, 37, 38, 21, 40,
    41, 21, 43, 44, 21, 46, 47, 21, 49, 50, 21, 52, 53,
)  # fmt: skip


def normalize_rotation_6d(values: torch.Tensor) -> torch.Tensor:
    pairs = values.reshape(-1, 6)
    first = F.normalize(pairs[:, :3], dim=-1)
    second = pairs[:, 3:] - (first * pairs[:, 3:]).sum(-1, keepdim=True) * first
    second = F.normalize(second, dim=-1)
    return torch.cat([first, second], dim=-1).reshape(values.shape)


def rotation_6d_to_matrix(values: torch.Tensor) -> torch.Tensor:
    first = F.normalize(values[..., :3], dim=-1)
    second = values[..., 3:] - (first * values[..., 3:]).sum(-1, keepdim=True) * first
    second = F.normalize(second, dim=-1)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-2)


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    return matrix[..., :2, :].reshape(matrix.shape[:-2] + (6,))


def matrix_to_axis_angle(matrix: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    # Note (Junnan Li): The release's conversion, with its clamped angle, computed for every branch and selected, so it reads no mask back to the host.
    trace = matrix[..., 0, 0] + matrix[..., 1, 1] + matrix[..., 2, 2]
    theta = torch.acos(torch.clamp((trace - 1) / 2, -1 + eps, 1 - eps))
    skew = torch.stack(
        [
            matrix[..., 2, 1] - matrix[..., 1, 2],
            matrix[..., 0, 2] - matrix[..., 2, 0],
            matrix[..., 1, 0] - matrix[..., 0, 1],
        ],
        dim=-1,
    )
    regular_axis = skew / (2 * torch.sin(theta.unsqueeze(-1)))
    near_pi_axis = torch.sqrt(
        torch.clip((matrix.diagonal(dim1=-2, dim2=-1) + 1) / 2, min=0.0)
    ) * torch.where(skew > 0, 1.0, -1.0).to(matrix.dtype)
    zero_axis = torch.zeros_like(skew)
    zero_axis[..., 0] = 1.0
    is_zero = (theta < eps).unsqueeze(-1)
    is_near_pi = (theta > math.acos(-1 + 2 * eps)).unsqueeze(-1)
    axis = torch.where(
        is_zero, zero_axis, torch.where(is_near_pi, near_pi_axis, regular_axis)
    )
    return axis * theta.unsqueeze(-1)


def skew_matrix(vector: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(vector[..., 0])
    x, y, z = vector.unbind(-1)
    return torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(
        vector.shape[:-1] + (3, 3)
    )


def axis_angle_to_matrix(axis_angle: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    theta = torch.norm(axis_angle, dim=-1, keepdim=True)
    identity = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device).expand(
        axis_angle.shape[:-1] + (3, 3)
    )

    small = skew_matrix(axis_angle)
    unit = skew_matrix(axis_angle / (theta + 1e-12))
    angle = theta.unsqueeze(-1)
    rodrigues = (
        identity + torch.sin(angle) * unit + (1 - torch.cos(angle)) * (unit @ unit)
    )
    approximation = identity + small + 0.5 * (small @ small)
    return torch.where(
        (theta.squeeze(-1) < eps)[..., None, None], approximation, rodrigues
    )


def global_to_local(global_rotations: torch.Tensor) -> torch.Tensor:
    parents = torch.tensor(SMPLX_PARENTS[1:], device=global_rotations.device)
    children = global_rotations[:, 1:]
    local = global_rotations[:, parents].transpose(-1, -2) @ children
    return torch.cat([global_rotations[:, :1], local], dim=1)


def local_to_global_axis_angle(poses: np.ndarray) -> np.ndarray:
    frames = poses.shape[0]
    local = Rotation.from_rotvec(poses.reshape(-1, 3)).as_matrix()
    local = local.reshape(frames, SMPLX_NUM_JOINTS, 3, 3)
    world = np.zeros_like(local)
    for joint, parent in enumerate(SMPLX_PARENTS):
        world[:, joint] = (
            local[:, joint] if parent < 0 else world[:, parent] @ local[:, joint]
        )
    return (
        Rotation.from_matrix(world.reshape(-1, 3, 3)).as_rotvec().reshape(poses.shape)
    )


def smplx_rodrigues(axis_angle: torch.Tensor) -> torch.Tensor:
    # Note (Junnan Li): SMPL-X's own conversion, which the release's forward kinematics applies to the axis-angle pose.
    angle = torch.norm(axis_angle + 1e-8, dim=1, keepdim=True)
    direction = axis_angle / angle
    cos = torch.unsqueeze(torch.cos(angle), dim=1)
    sin = torch.unsqueeze(torch.sin(angle), dim=1)
    x, y, z = torch.split(direction, 1, dim=1)
    zeros = torch.zeros_like(x)
    skew = torch.cat([zeros, -z, y, z, zeros, -x, -y, x, zeros], dim=1).view(-1, 3, 3)
    identity = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device)[None]
    return identity + sin * skew + (1 - cos) * torch.bmm(skew, skew)


def posed_joints(
    rest_joints: torch.Tensor, local_axis_angle: torch.Tensor
) -> torch.Tensor:
    """[frames, 55, 3] joint positions of SMPL-X with the root unrotated, as the release retrieves key poses by them."""
    frames = local_axis_angle.shape[0]
    axis_angle = local_axis_angle.reshape(frames, SMPLX_NUM_JOINTS, 3).clone()
    axis_angle[:, 0] = 0
    rotations = smplx_rodrigues(axis_angle.reshape(-1, 3)).reshape(
        frames, SMPLX_NUM_JOINTS, 3, 3
    )
    joints = rest_joints.expand(frames, -1, -1).unsqueeze(-1)
    parents = torch.tensor(SMPLX_PARENTS[1:], device=joints.device)
    relative = torch.cat([joints[:, :1], joints[:, 1:] - joints[:, parents]], dim=1)
    transforms = torch.cat(
        [F.pad(rotations, [0, 0, 0, 1]), F.pad(relative, [0, 0, 0, 1], value=1)], dim=3
    )
    chain = [transforms[:, 0]]
    for joint in range(1, SMPLX_NUM_JOINTS):
        chain.append(torch.matmul(chain[SMPLX_PARENTS[joint]], transforms[:, joint]))
    return torch.stack(chain, dim=1)[:, :, :3, 3]


__all__ = [
    "SMPLX_NUM_JOINTS",
    "axis_angle_to_matrix",
    "global_to_local",
    "local_to_global_axis_angle",
    "matrix_to_axis_angle",
    "matrix_to_rotation_6d",
    "normalize_rotation_6d",
    "posed_joints",
    "rotation_6d_to_matrix",
]
