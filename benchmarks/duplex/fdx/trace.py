# SPDX-License-Identifier: Apache-2.0
"""Session trace: every wire event with media hashed, input chunks, playback and the result."""

from __future__ import annotations

import base64
import hashlib
import json
import time
from pathlib import Path
from typing import Literal

from pydantic import JsonValue

from benchmarks.duplex.fdx.endpoints import WireDirection

TraceKind = Literal[
    "header",
    "wire",
    "unsupported",
    "session_ready",
    "stream_origin",
    "armed",
    "inject",
    "untriggered",
    "input_chunk",
    "input_end",
    "output_audio",
    "output_text",
    "output_cancel",
    "output_cancel_repeat",
    "output_end",
    "error",
    "result",
]
TRACE_TIME_DECIMALS = 6
DIGEST_HEX_CHARS = 16


def media_digest(encoded: str) -> dict[str, JsonValue]:
    raw = base64.b64decode(encoded)
    return dict(
        n_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()[:DIGEST_HEX_CHARS]
    )


def hash_media_blobs(value: JsonValue) -> JsonValue:
    """Nested media blobs ({"mimeType": "audio/...", "data": base64}) replaced by digests."""
    if isinstance(value, list):
        return [hash_media_blobs(element) for element in value]
    elif not isinstance(value, dict):
        return value
    elif str(value.get("mimeType", "")).startswith("audio/") and isinstance(
        value.get("data"), str
    ):
        return dict(value, data=media_digest(value["data"]))
    else:
        return {name: hash_media_blobs(nested) for name, nested in value.items()}


class Trace:
    """One JSON line per event on the session clock: seconds since the trace opened."""

    def __init__(self, path: Path) -> None:
        self.file = path.open("w", buffering=1)
        self.opened_at_s = time.perf_counter()

    def now_s(self) -> float:
        return time.perf_counter() - self.opened_at_s

    def record(self, kind: TraceKind, **fields: JsonValue) -> None:
        event = dict(kind=kind, t_s=round(self.now_s(), TRACE_TIME_DECIMALS), **fields)
        self.file.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    def record_wire(
        self, direction: WireDirection, message: dict[str, JsonValue]
    ) -> None:
        message_type = message.get("type", "")
        is_audio_delta = "audio" in message_type and "transcript" not in message_type
        slim_message: dict[str, JsonValue] = {}
        for name, value in message.items():
            if (
                name in ("audio", "delta")
                and isinstance(value, str)
                and (name == "audio" or is_audio_delta)
            ):
                slim_message[name] = media_digest(value)
            else:
                slim_message[name] = hash_media_blobs(value)
        self.record("wire", dir=direction, event=slim_message)

    def close(self) -> None:
        self.file.close()
