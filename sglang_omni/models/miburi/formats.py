# SPDX-License-Identifier: Apache-2.0
from sglang_omni.proto.streams import PluginPort

MOTION = "motion"
# Note (Junnan Li): Each chunk is float32 little-endian [frames, 271]: the SMPL-X axis-angle pose in joint order, the expression coefficients, the root translation in meters and the root velocity in meters per second.
SMPLX_MOTION = "smplx_motion"
SMPLX_NUM_JOINTS = 55
POSE_FEATURES = 3 * SMPLX_NUM_JOINTS
EXPRESSION_FEATURES = 100
ROOT_FEATURES = 3
FEATURES_PER_FRAME = POSE_FEATURES + EXPRESSION_FEATURES + 2 * ROOT_FEATURES
MOTION_FPS = 25
SMPLX_MOTION_PORT = PluginPort(MOTION, SMPLX_MOTION, {"fps": MOTION_FPS})

__all__ = [
    "EXPRESSION_FEATURES",
    "FEATURES_PER_FRAME",
    "MOTION",
    "MOTION_FPS",
    "POSE_FEATURES",
    "ROOT_FEATURES",
    "SMPLX_MOTION",
    "SMPLX_MOTION_PORT",
    "SMPLX_NUM_JOINTS",
]
