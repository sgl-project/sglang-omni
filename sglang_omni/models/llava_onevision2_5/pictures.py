# SPDX-License-Identifier: Apache-2.0
"""Decode the pictures of LLaVA-OneVision-2.5 requests within a size that is checked first."""

from __future__ import annotations

import io
import math
from pathlib import Path

from PIL import Image
from PIL.TiffImagePlugin import TILELENGTH, TILEWIDTH

from sglang_omni.models.llava_onevision2_5.constants import INVALID_REQUEST_PREFIX

# note (Yanchuan): of the picture as it was sent; a 4K camera and a 12 megapixel photo fit.
LIVE_PICTURE_MAX_PIXELS = 4096 * 4096
# note (Yanchuan): some formats, such as IPTC and icons, can state one size and hold a larger picture, or are decoded as they are opened, so their size cannot be checked first.
LIVE_PICTURE_FORMATS = ("JPEG", "PNG", "WEBP")
CHAT_PICTURE_FORMATS = (*LIVE_PICTURE_FORMATS, "GIF", "BMP", "TIFF")


def read_picture(
    picture: Path | bytes,
    *,
    formats: tuple[str, ...] | None = None,
    max_pixels: int | None = None,
) -> Image.Image:
    """Decode an encoded picture; one that cannot be decoded, is in none of the formats or has more than max_pixels is a request error."""
    try:
        opened = Image.open(
            io.BytesIO(picture) if isinstance(picture, bytes) else picture,
            formats=formats,
        )
        width, height = opened.size
        if opened.format == "TIFF":
            # note (Yanchuan): a tile is decoded whole, however small the picture that is stored in it.
            tile = (opened.tag_v2.get(TILEWIDTH, 0), opened.tag_v2.get(TILELENGTH, 0))
            width, height = max((width, height), tile, key=math.prod)
        else:
            pass
        # note (Yanchuan): max_pixels bounds the decoding only for formats that state the size of the very picture they hold.
        if max_pixels is None or width * height <= max_pixels:
            return opened.convert("RGB")
        else:
            pass
    except Exception as error:
        # note (Yanchuan): only the file can fail here, and Pillow's decoders raise many different types for a damaged one. Their messages can name a server path, so they stay in the exception chain only.
        format_hint = (
            "" if formats is None else f"; it must be one of {', '.join(formats)}"
        )
        raise ValueError(
            f"{INVALID_REQUEST_PREFIX} the image could not be read{format_hint}"
        ) from error
    raise ValueError(
        f"{INVALID_REQUEST_PREFIX} the image has {width}x{height} pixels, and at most {max_pixels} are allowed"
    )
