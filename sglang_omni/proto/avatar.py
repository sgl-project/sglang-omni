# SPDX-License-Identifier: Apache-2.0
"""The avatar a Session sets for a node that renders a talking picture."""

import base64
import binascii
import io
import math
from typing import Literal

from PIL import Image

AvatarSetting = Literal[
    "image", "prompt", "seed", "portrait", "background", "guidance", "noise"
]
# Note (Junnan Li): The numbers each setting takes, all of them optional.
AVATAR_NUMBERS = {
    "guidance": ("own_speech", "other_speech", "identity"),
    "noise": ("alpha", "truncation"),
}
AVATAR_IMAGE_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG"}
# Note (Junnan Li): A node scales the picture down to its frame, so the limits only have to hold a phone camera's photo.
MAX_AVATAR_IMAGE_BYTES = 8 * 1024 * 1024
MAX_AVATAR_IMAGE_PIXELS = 50_000_000
# note (ratish): A stage scales a picture to cover its frame before it crops it, so a picture with one side many times the other would be scaled to many times its own size.
MAX_AVATAR_IMAGE_ASPECT_RATIO = 4
# note (ratish): T5 reads at most 512 tokens of a prompt, so a longer one only costs its encoding.
MAX_AVATAR_PROMPT_CHARACTERS = 2000
# note (ratish): torch.Generator.manual_seed raises on a larger seed, which on two GPUs ends the other GPU's process.
MAX_AVATAR_SEED = 2**64 - 1


def check_avatar_image(image: bytes, media_type: str) -> bytes:
    """The picture as it came, once it decodes as the PNG or JPEG its media type names, within the limits."""
    if media_type not in AVATAR_IMAGE_FORMATS:
        raise ValueError("avatar image media_type must be image/png or image/jpeg")
    elif len(image) > MAX_AVATAR_IMAGE_BYTES:
        raise ValueError("avatar image exceeds byte limit")
    else:
        pass
    try:
        with Image.open(
            io.BytesIO(image), formats=(AVATAR_IMAGE_FORMATS[media_type],)
        ) as picture:
            if picture.width * picture.height > MAX_AVATAR_IMAGE_PIXELS:
                raise ValueError("avatar image exceeds pixel limit")
            elif (
                max(picture.width, picture.height)
                > min(picture.width, picture.height) * MAX_AVATAR_IMAGE_ASPECT_RATIO
            ):
                raise ValueError(
                    f"avatar image's longer side exceeds {MAX_AVATAR_IMAGE_ASPECT_RATIO} times its shorter side"
                )
            else:
                picture.load()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"avatar image is not the {media_type} it names") from exc
    return image


def decode_avatar_image(text: str) -> bytes:
    """The picture's bytes from base64 text within the byte limit."""
    if len(text) > (MAX_AVATAR_IMAGE_BYTES + 2) // 3 * 4:
        raise ValueError("avatar image exceeds byte limit")
    else:
        pass
    try:
        return base64.b64decode(text, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("invalid base64 avatar image") from exc


def avatar_image(image: object) -> bytes:
    """The picture of an avatar's image, {"media_type", "data"} with data as bytes or base64 text, checked."""
    if not isinstance(image, dict) or set(image) != {"media_type", "data"}:
        raise ValueError("avatar.image must be an object of media_type and data")
    elif isinstance(image["data"], str):
        data = decode_avatar_image(image["data"])
    elif isinstance(image["data"], bytes):
        data = image["data"]
    else:
        raise ValueError("avatar.image.data must be bytes or base64 text")
    return check_avatar_image(data, image["media_type"])


def avatar_numbers(setting: str, value: object) -> dict[str, float]:
    """A setting's numbers, finite and not negative, with the noise truncation above zero."""
    names = AVATAR_NUMBERS[setting]
    if not isinstance(value, dict) or not set(value) <= set(names):
        raise ValueError(f"avatar.{setting} must be an object of {', '.join(names)}")
    else:
        pass
    for name, number in value.items():
        if type(number) not in (int, float) or not math.isfinite(number) or number < 0:
            raise ValueError(
                f"avatar.{setting}.{name} must be a finite number, not negative"
            )
        elif name == "truncation" and number == 0:
            raise ValueError("avatar.noise.truncation must be above 0")
        else:
            pass
    return {name: float(number) for name, number in value.items()}


def params_without_avatar_image(params: dict[str, object]) -> dict[str, object]:
    """The params with the avatar's picture left out and every other setting kept."""
    avatar = params.get("avatar")
    if isinstance(avatar, dict) and "image" in avatar:
        return {
            **params,
            "avatar": {key: value for key, value in avatar.items() if key != "image"},
        }
    else:
        return params


__all__ = [
    "AVATAR_IMAGE_FORMATS",
    "AVATAR_NUMBERS",
    "AvatarSetting",
    "MAX_AVATAR_IMAGE_ASPECT_RATIO",
    "MAX_AVATAR_IMAGE_BYTES",
    "MAX_AVATAR_IMAGE_PIXELS",
    "MAX_AVATAR_PROMPT_CHARACTERS",
    "MAX_AVATAR_SEED",
    "avatar_image",
    "avatar_numbers",
    "check_avatar_image",
    "decode_avatar_image",
    "params_without_avatar_image",
]
