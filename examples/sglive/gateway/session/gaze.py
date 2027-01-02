"""Optional, per-utterance attention hints for the macOS visual executor."""

import asyncio
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field


class Fixation(BaseModel):
    x: float = Field(ge=0, le=1, strict=True)
    y: float = Field(ge=0, le=1, strict=True)
    age_ms: int = Field(ge=0, strict=True)

    def describe(self) -> str:
        return f"({self.x:.0%}, {self.y:.0%}), {self.age_ms} ms ago"


class Attention(BaseModel):
    current: Fixation | None
    previous: Fixation | None


async def gaze_hint() -> str:
    # The companion serves only while calibrated and explicitly opted in.
    path = Path(tempfile.gettempdir()) / f"sglive-gaze-{os.getuid()}.sock"
    try:
        if not path.is_socket():
            return ""
        else:
            pass
        async with asyncio.timeout(0.03):
            reader, writer = await asyncio.open_unix_connection(path, limit=512)
            try:
                attention = Attention.model_validate_json(await reader.readline())
            finally:
                writer.close()
    except (OSError, ValueError):
        return ""

    current, previous = attention.current, attention.previous
    # Match the companion's expiry windows for the two stable fixations.
    if current is None or current.age_ms >= 1500:
        return ""
    hint = f"Approximate gaze at speech end (x from left, y from top): current {current.describe()}"
    if previous is not None and current.age_ms <= previous.age_ms < 8000:
        hint += f", previous {previous.describe()}"
        hint += ". For a comparison, bind 这里 to current and 刚才那里 to previous, preserving the order in the question"
    else:
        hint += ". No earlier fixation is available. Ask which earlier item the user means if needed"
    return (
        hint + ". Use only to resolve spoken references on the original screen. "
        "For questions about what is visible, answer without clicking or typing. Check the visible target. If ambiguous, ask rather than act. "
        "Gaze alone never authorizes an action.\n"
    )
