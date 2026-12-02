# SPDX-License-Identifier: Apache-2.0
from sglang_omni.proto.streams import PluginPort

VIDEO = "video"
# Note (Junnan Li): One JPEG per frame; an empty payload keeps the previous picture.
JPEG_FRAME = "jpeg_frame"


def jpeg_frame_port(
    *,
    fps: int,
    width: int,
    height: int,
    chunk_ms: float,
    lookahead_ms: float,
    render_lead_ms: float,
) -> PluginPort:
    return PluginPort(
        VIDEO,
        JPEG_FRAME,
        {
            "fps": fps,
            "follows_replies": True,
            # Note (Junnan Li): A reply's first frame is due a chunk and the look-ahead of its audio plus the render lead after its first audio.
            "reply_media_wait_ms": round(chunk_ms + lookahead_ms + render_lead_ms),
            "chunk_ms": chunk_ms,
            "width": width,
            "height": height,
        },
    )


__all__ = ["JPEG_FRAME", "VIDEO", "jpeg_frame_port"]
