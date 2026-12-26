# SPDX-License-Identifier: Apache-2.0
"""Whose turn it is on a device that stages of one LLaVA-OneVision-2.5 process share."""

from __future__ import annotations

import threading


class DeviceTurn:
    """The lock is held by the stage whose work is on the device."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stage_count = 0

    @property
    def is_shared(self) -> bool:
        """Whether a second stage has joined; it may do so after the first one was built, but before either serves a request."""
        return self.stage_count > 1


class DeviceTurns:
    """The turns of a pipeline's stages, one for every device. The arguments of stages are pickled for their process, which a lock cannot be, so a copy starts empty; pickle keeps one object for the stages that are sent to a process together."""

    def __init__(self) -> None:
        self.turns: dict[str, DeviceTurn] = {}
        self.join_lock = threading.Lock()

    def __reduce__(self) -> tuple[type[DeviceTurns], tuple[()]]:
        return DeviceTurns, ()

    def join(self, device: str) -> DeviceTurn:
        """The turn of a stage on this device, which has to be the concrete one: a missing id and 0 can mean the same."""
        with self.join_lock:
            turn = self.turns.setdefault(device, DeviceTurn())
            turn.stage_count += 1
        return turn
