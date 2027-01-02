# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-SentiPulse-NC-1.0
# Skeleton adapted from SentiAvatar/SentiAvatar (SentiPulse Non-Commercial Source License v1.0, see LICENSE).
from __future__ import annotations

import json
from pathlib import Path

from sglang_omni.proto.avatar import AvatarSetting
from sglang_omni.proto.streams import PluginPort

MOTION = "motion"
# Note (Junnan Li): Each frame is float32 little-endian [3 + 4 * joints + face]: the BVH root position in cm with y up, each joint's rotation relative to its parent as a unit quaternion (w, x, y, z) in the port's joint order, then the face channels the port names; an empty payload keeps the previous pose.
BVH_MOTION = "bvh_motion"
ROOT_FEATURES = 3
QUATERNION_FEATURES = 4
SKELETON = json.loads((Path(__file__).parent / "skeleton.json").read_text())
JOINTS: list[str] = SKELETON["joints"]
PARENTS: list[int] = SKELETON["parents"]
OFFSETS: list[list[float]] = SKELETON["offsets"]
FACE_CHANNELS: list[str] = SKELETON["face"]
FEATURES_PER_FRAME = (
    ROOT_FEATURES + QUATERNION_FEATURES * len(JOINTS) + len(FACE_CHANNELS)
)


def bvh_motion_port(
    *,
    fps: int,
    chunk_ms: float,
    lookahead_ms: float,
    render_lead_ms: float,
    avatar_settings: tuple[AvatarSetting, ...],
) -> PluginPort:
    return PluginPort(
        MOTION,
        BVH_MOTION,
        {
            "fps": fps,
            # Note (Junnan Li): A reply's first frame is due a chunk and the look-ahead of its audio plus the render lead after its first audio.
            "reply_media_wait_ms": round(chunk_ms + lookahead_ms + render_lead_ms),
            "chunk_ms": chunk_ms,
            "joints": tuple(JOINTS),
            "parents": tuple(PARENTS),
            "offsets": tuple(tuple(offset) for offset in OFFSETS),
            "up": "y",
            "face": tuple(FACE_CHANNELS),
            "features": FEATURES_PER_FRAME,
            # Note (Junnan Li): The fields of a Session's avatar the node renders by; a deployment refuses the others.
            "avatar_settings": list(avatar_settings),
        },
    )


__all__ = [
    "BVH_MOTION",
    "FACE_CHANNELS",
    "FEATURES_PER_FRAME",
    "JOINTS",
    "MOTION",
    "OFFSETS",
    "PARENTS",
    "QUATERNION_FEATURES",
    "ROOT_FEATURES",
    "SKELETON",
    "bvh_motion_port",
]
