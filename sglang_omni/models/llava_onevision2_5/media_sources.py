# SPDX-License-Identifier: Apache-2.0
"""Fetch the images and videos a LLaVA-OneVision-2.5 chat request names, within limits on what one request may bring."""

from __future__ import annotations

import asyncio
import base64
import math
import stat
import threading
import time
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

import httpx

from sglang_omni.models.llava_onevision2_5.constants import INVALID_REQUEST_PREFIX
from sglang_omni.preprocessing.base import MediaIO, is_url
from sglang_omni.preprocessing.resource_connector import get_global_resource_connector

MediaKind = Literal["image", "video"]

# note (Yanchuan): encoded bytes. An hour of 720p video at a usual rate takes about 700 MB, and the engine's own media loader stops at 64 MiB for a picture.
MAX_MEDIA_BYTES: dict[MediaKind, int] = {"image": 64 * 1024**2, "video": 1024**3}
MAX_REQUEST_MEDIA_BYTES = 2 * 1024**3
# note (Yanchuan): of the picture as it was sent; a 108 megapixel photo fits, which takes about 330 MB once it is decoded.
MAX_PICTURE_PIXELS = 128 * 1024**2
# note (Yanchuan): of a URL or a path, and of what stands before the data in a data URL.
MAX_LOCATION_CHARACTERS = 16 * 1024
# note (Yanchuan): lines of 76 characters add up to 3 percent to Base64 data; an eighth and this many are allowed.
LINE_BREAK_ALLOWANCE = 1024
# note (Yanchuan): for fetching and decoding everything one request names, which holds one of the few workers of the stage.
MAX_MEDIA_SECONDS = 300.0

DOWNLOAD_LOOP_LOCK = threading.Lock()


@cache
def start_download_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    threading.Thread(
        target=loop.run_forever, name="media-download", daemon=True
    ).start()
    return loop


def download_loop() -> asyncio.AbstractEventLoop:
    """The event loop of every download in this process. A download on a loop can be ended from another thread, unlike a blocking read, and the connector keeps its open connections on one loop."""
    with DOWNLOAD_LOOP_LOCK:
        return start_download_loop()


class MediaLimitError(ValueError):
    """Media over a limit; the message says nothing about where they came from."""


class MediaFile(MediaIO[Path | bytes]):
    """An encoded image or video of a limited size: a local path, or the bytes that were sent or downloaded."""

    def __init__(self, kind: MediaKind, max_bytes: int) -> None:
        self.kind = kind
        self.max_bytes = max_bytes
        self.byte_count = 0

    def count_bytes(self, byte_count: int) -> None:
        if byte_count > self.max_bytes:
            raise MediaLimitError(
                f"{INVALID_REQUEST_PREFIX} the {self.kind} is larger than {self.max_bytes} bytes"
            )
        else:
            self.byte_count = byte_count

    def load_bytes(self, data: bytes) -> bytes:
        self.count_bytes(len(data))
        return data

    def load_base64(self, media_type: str, data: str) -> bytes:
        return self.load_bytes(base64.b64decode(data))

    def load_data_url(self, data_url: str) -> bytes:
        header, separator, _ = data_url[:MAX_LOCATION_CHARACTERS].partition(",")
        if separator and ";base64" in header.lower():
            data_start = len(header) + 1
        else:
            raise ValueError("inline media must be a data URL with base64 data")
        character_count = len(data_url) - data_start
        largest_count = 4 * math.ceil(self.max_bytes / 3)
        if (
            largest_count
            < character_count
            <= largest_count + largest_count // 8 + LINE_BREAK_ALLOWANCE
        ):
            # note (Yanchuan): the data may be wrapped into lines, which add no bytes. Data that is longer still is refused however it is wrapped.
            character_count -= sum(
                data_url.count(space, data_start) for space in " \t\r\n"
            )
        else:
            pass
        # note (Yanchuan): four characters hold three bytes, less up to two of padding, so this is checked before the data is copied.
        self.count_bytes(max(0, character_count // 4 * 3 - 2))
        return self.load_base64(header, data_url[data_start:])

    def load_file(self, filepath: Path) -> Path:
        file_status = filepath.stat()
        if not stat.S_ISREG(file_status.st_mode):
            # note (Yanchuan): reading a pipe or a device can wait forever.
            raise OSError(f"{filepath} is not an ordinary file")
        else:
            self.count_bytes(file_status.st_size)
        return filepath


def media_timeout_error() -> MediaLimitError:
    return MediaLimitError(
        f"{INVALID_REQUEST_PREFIX} its images and videos took longer than {MAX_MEDIA_SECONDS} seconds"
    )


@dataclass(frozen=True, kw_only=True)
class MediaSource:
    """An image or video of a message; location is a URL, a data URL or a local path."""

    kind: MediaKind
    location: str


class RequestMedia:
    """Loads the media of one request under the access policy of the server, and stops at what one request may bring or take in total."""

    def __init__(self) -> None:
        self.remaining_bytes = MAX_REQUEST_MEDIA_BYTES
        self.deadline = time.monotonic() + MAX_MEDIA_SECONDS
        self.is_cancelled = False
        self.download: Future[Path | bytes] | None = None

    def cancel(self) -> None:
        """End the work on these media from another thread: a download at once, decoding at its next check."""
        self.is_cancelled = True
        download = self.download
        if download is None:
            pass
        else:
            download.cancel()

    def check(self) -> None:
        """Raise if the request was aborted or its media have taken too long."""
        if self.is_cancelled:
            raise CancelledError("the request was aborted")
        elif time.monotonic() > self.deadline:
            raise media_timeout_error()
        else:
            pass

    def fetch(self, url: str, media_file: MediaFile) -> Path | bytes:
        """Download from an http or https address while this thread waits."""
        download = asyncio.run_coroutine_threadsafe(
            get_global_resource_connector().load_resource_async(
                url, media_file, max_bytes=media_file.max_bytes
            ),
            download_loop(),
        )
        self.download = download
        try:
            # note (Yanchuan): an abort that came before the download was stored did not end it.
            self.check()
            return download.result(timeout=self.deadline - time.monotonic())
        except TimeoutError as error:
            raise media_timeout_error() from error
        finally:
            download.cancel()
            self.download = None

    def load(self, source: MediaSource) -> Path | bytes:
        self.check()
        media_file = MediaFile(
            source.kind, min(MAX_MEDIA_BYTES[source.kind], self.remaining_bytes)
        )
        connector = get_global_resource_connector()
        location_start = source.location[:MAX_LOCATION_CHARACTERS].lstrip().lower()
        is_inline = location_start.startswith("data:")
        is_remote = location_start.startswith(("http:", "https:"))
        # note (Yanchuan): the URL parser of Python, which the connector uses, remembers its last 128 arguments. Inline media stay away from it, and nothing else may be long, or they would all stay in memory after their requests.
        if not is_inline and len(source.location) > MAX_LOCATION_CHARACTERS:
            raise MediaLimitError(
                f"{INVALID_REQUEST_PREFIX} the address of the {source.kind} is longer than {MAX_LOCATION_CHARACTERS} characters"
            )
        else:
            pass
        try:
            if is_inline:
                media = media_file.load_data_url(source.location)
            elif is_remote:
                media = self.fetch(source.location, media_file)
            elif is_url(source.location):
                media = connector.load_resource(source.location, media_file)
            else:
                media = connector.load_local_path(source.location, media_file)
        except MediaLimitError:
            raise
        except (OSError, RuntimeError, ValueError, httpx.InvalidURL) as error:
            if is_remote:
                reason = str(error)
            else:
                # note (Yanchuan): the message for a local file can name another server path, so it stays in the exception chain only.
                reason = f"the {source.kind} could not be read"
            raise ValueError(f"{INVALID_REQUEST_PREFIX} {reason}") from error
        self.remaining_bytes -= media_file.byte_count
        return media
