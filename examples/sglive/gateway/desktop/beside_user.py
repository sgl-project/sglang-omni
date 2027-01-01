"""How long SGLive lets the user finish what it cannot do at the same time. It works beside them otherwise."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Protocol

# After an action met the user's own input: the quiet it needs, and the longest wait for that.
USER_PAUSE_S = 0.5
USER_WAIT_S = 10


class InputTimes(Protocol):
    """When the user last did anything, and when they last clicked or pressed a key that can press a button."""

    acted_at: float
    pressed_at: float


async def wait_beside_user(
    monitor: InputTimes, holds_button: Callable[[], bool], *, shares_keys: bool
) -> None:
    """Waits while the user holds a mouse button, before keys until they pause, and until the screen shows their last press."""
    deadline = time.monotonic() + USER_WAIT_S
    while (now := time.monotonic()) < deadline and (
        holds_button()
        # Note (Jiaxin Deng): the user may have pressed Send a moment ago. Without this it was pressed again.
        or now - (monitor.acted_at if shares_keys else monitor.pressed_at)
        < USER_PAUSE_S
    ):
        await asyncio.sleep(0.05)
