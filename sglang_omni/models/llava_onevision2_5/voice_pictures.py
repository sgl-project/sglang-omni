# SPDX-License-Identifier: Apache-2.0
"""The pictures of a camera on their way to a LLaVA-OneVision-2.5 session."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from sglang_omni.models.llava_onevision2_5.pictures import (
    LIVE_PICTURE_FORMATS,
    LIVE_PICTURE_MAX_PIXELS,
    read_picture,
)

# note (Yanchuan): a decode that has begun cannot be stopped, also when its conversation is over, so all conversations of the stage share these few.
PICTURE_CHECKS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="voice-picture")
# note (Yanchuan): the newest and one to fall back on, for the camera and for each question.
MAX_WAITING_FRAMES = 2
# note (Yanchuan): the image processor of the model refuses a longer or higher picture, which would end the session.
MAX_PICTURE_ASPECT_RATIO = 200


@dataclass(kw_only=True, eq=False)
class Frame:
    """A picture of the camera. What the model says to a muted one by itself is not spoken, because the user was speaking when it came or has spoken since. is_usable is None until the picture has been decoded."""

    picture: bytes
    milliseconds: float
    is_muted: bool
    is_usable: bool | None = None


def newest_frames(frames: list[Frame], *, since_ms: float = -math.inf) -> list[Frame]:
    """The few of these pictures that are kept for the model, the newest one last, and none from before since_ms."""
    recent_frames = [frame for frame in frames if frame.milliseconds >= since_ms]
    recent_frames.sort(key=lambda frame: frame.milliseconds)
    return recent_frames[-MAX_WAITING_FRAMES:]


def find_picture_fault(frame: Frame) -> str | None:
    """Why the model would end its session over this picture, or None. The server has looked at the first bytes only, so the picture is decoded here, and once more by the model, which takes encoded pictures."""
    try:
        decoded = read_picture(
            frame.picture,
            formats=LIVE_PICTURE_FORMATS,
            max_pixels=LIVE_PICTURE_MAX_PIXELS,
        )
    except ValueError as error:
        return str(error)
    short_side, long_side = sorted(decoded.size)
    if long_side > MAX_PICTURE_ASPECT_RATIO * short_side:
        return f"one side of {decoded.width}x{decoded.height} is more than {MAX_PICTURE_ASPECT_RATIO} times the other"
    else:
        return None
