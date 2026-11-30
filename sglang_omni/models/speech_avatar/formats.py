# SPDX-License-Identifier: Apache-2.0
"""The video format the speech_video node publishes; its layout needs no model code, so configs and clients import it alone."""

from sglang_omni.proto.streams import INPUT_TIMELINE, TIMELINE, PluginPort

VIDEO = "video"
# bytes, one baseline JPEG per frame at the port's width and height; an empty payload keeps the previous picture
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
    """Each frame is stamped with its 1/fps on the Session input timeline, listening frames included, and carries the turn of the reply audio it shows.

    A reply's first frame is due once a chunk of its audio and the look-ahead
    arrived, the node placed it `render_lead_ms` past the frame it has
    reached, and that lead passed; a client holding the reply's audio waits
    that long for it.
    """
    return PluginPort(
        VIDEO,
        JPEG_FRAME,
        {
            "fps": fps,
            TIMELINE: INPUT_TIMELINE,
            "follows_replies": True,
            "reply_media_wait_ms": round(chunk_ms + lookahead_ms + render_lead_ms),
            "chunk_ms": chunk_ms,
            "width": width,
            "height": height,
        },
    )


__all__ = ["JPEG_FRAME", "VIDEO", "jpeg_frame_port"]
