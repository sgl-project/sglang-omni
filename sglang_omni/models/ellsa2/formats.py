# SPDX-License-Identifier: Apache-2.0
from sglang_omni.proto.streams import PluginPort

MOTION = "motion"
SMPLH_FLAME_MOTION = "smplh_flame_motion"
SMPLH_NUM_JOINTS = 52
POSE_FEATURES = 3 * SMPLH_NUM_JOINTS
FLAME_FEATURES = 108
FEATURES_PER_FRAME = POSE_FEATURES + FLAME_FEATURES
MOTION_FPS = 30
# Note (Junnan Li): A reply's first motion frame trails its audio by at most one block plus its compute; a client holding the audio stops waiting a little past that.
REPLY_MEDIA_WAIT_MS = 1000
SMPLH_FLAME_MOTION_PORT = PluginPort(
    MOTION,
    SMPLH_FLAME_MOTION,
    {
        "fps": MOTION_FPS,
        "follows_replies": True,
        "reply_media_wait_ms": REPLY_MEDIA_WAIT_MS,
    },
)

__all__ = [
    "FEATURES_PER_FRAME",
    "FLAME_FEATURES",
    "MOTION",
    "MOTION_FPS",
    "POSE_FEATURES",
    "REPLY_MEDIA_WAIT_MS",
    "SMPLH_FLAME_MOTION",
    "SMPLH_FLAME_MOTION_PORT",
    "SMPLH_NUM_JOINTS",
]
