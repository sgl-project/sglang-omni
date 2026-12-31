# SPDX-License-Identifier: Apache-2.0
"""Shared primitives for the GA OpenAI Realtime wire adapter."""

from __future__ import annotations

from typing import Protocol

REALTIME_SAMPLE_RATE = 24000
REALTIME_AUDIO_CHUNK_MS = 100


class WireSender(Protocol):
    async def send(self, event: dict[str, object]) -> None: ...


class EventIdGenerator:
    """Monotonic server event ids unique within one WebSocket connection."""

    def __init__(self) -> None:
        self.value = 0

    def next_id(self) -> str:
        self.value += 1
        return f"evt_{self.value}"


def pcm_format_dict() -> dict[str, object]:
    return {"type": "audio/pcm", "rate": REALTIME_SAMPLE_RATE}


def optional_string(value: object) -> str | None:
    if isinstance(value, str):
        return value
    else:
        return None
