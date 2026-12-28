# SPDX-License-Identifier: Apache-2.0
from sglang_omni.proto.avatar import AvatarSetting
from sglang_omni.proto.streams import PluginPort

MOTION = "motion"
# Note (Junnan Li): Each chunk is float32 little-endian [frames, 271]: the SMPL-X axis-angle pose in joint order, the expression coefficients, the root translation in meters and the root velocity in meters per second.
SMPLX_MOTION = "smplx_motion"
FEATURES_PER_FRAME = 271
FPS = 30
WINDOW_FRAMES = 60
# Note (Junnan Li): The release slides its window by 52 frames, so each window's first 8 frames are the previous window's last 8, generated again and averaged with them.
RELEASE_BLOCK_FRAMES = 52
# Note (Junnan Li): StreamTalk draws no picture and reads no text, so a Session sets only its seed.
AVATAR_SETTINGS: tuple[AvatarSetting, ...] = ("seed",)


def lookahead_frames(block_frames: int) -> int:
    # Note (Junnan Li): At the release's stride a block's last 8 frames wait for the next window to average them; a smaller block publishes its window's newest frames.
    return (
        WINDOW_FRAMES - RELEASE_BLOCK_FRAMES
        if block_frames == RELEASE_BLOCK_FRAMES
        else 0
    )


def block_ms(frames: int) -> float:
    return frames * 1000 / FPS


# Note (Junnan Li): A block's motion comes after its audio and look-ahead arrived and at most one more block's time to generate it at real time; the release's stride is the longest block.
REPLY_MEDIA_WAIT_MS = round(
    2 * block_ms(RELEASE_BLOCK_FRAMES)
    + block_ms(lookahead_frames(RELEASE_BLOCK_FRAMES))
)
SMPLX_MOTION_PORT = PluginPort(
    MOTION,
    SMPLX_MOTION,
    {
        "fps": FPS,
        "follows_replies": True,
        "reply_media_wait_ms": REPLY_MEDIA_WAIT_MS,
        "avatar_settings": list(AVATAR_SETTINGS),
    },
)

__all__ = [
    "AVATAR_SETTINGS",
    "FEATURES_PER_FRAME",
    "FPS",
    "MOTION",
    "RELEASE_BLOCK_FRAMES",
    "REPLY_MEDIA_WAIT_MS",
    "SMPLX_MOTION",
    "SMPLX_MOTION_PORT",
    "WINDOW_FRAMES",
    "block_ms",
    "lookahead_frames",
]
