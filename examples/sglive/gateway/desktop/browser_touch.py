"""Supplement the Windows desktop hooks when a browser consumes a tap."""

from __future__ import annotations

import asyncio
import logging
import threading

from gateway.desktop.windows import InputListeners, window_process_id
from gateway.session.gateway import Gateway

logger = logging.getLogger(__name__)
BROWSERS = frozenset({"chrome.exe", "msedge.exe"})

try:
    from gateway.desktop import win_digitizer
except (ImportError, OSError, AttributeError) as error:
    logger.warning(f"Windows digitizer unavailable: {error}")
    win_digitizer = None


class BrowserInput:
    """Keep the original input monitor responsible for prompt exemptions."""

    @staticmethod
    def available() -> bool:
        return win_digitizer is not None and win_digitizer.is_ready()

    def __init__(self, gateway: Gateway, loop: asyncio.AbstractEventLoop) -> None:
        self.gateway = gateway
        self.loop = loop
        self.receiver: win_digitizer.Receiver | None = None
        self.monitor: InputListeners | None = None
        self.order = threading.Lock()
        self.input_generation = 0

    def start(self, monitor: InputListeners) -> win_digitizer.Receiver | None:
        self.monitor = monitor
        if win_digitizer is None:
            return None
        try:
            self.receiver = win_digitizer.start_receiver(
                self.active_task, self.contact, BROWSERS
            )
            if self.receiver is not None:
                self.receiver.monitor = monitor
        except (OSError, RuntimeError) as error:
            logger.warning(f"Windows digitizer unavailable: {error}")
        return self.receiver

    def native(self, is_escape: bool, is_client_input: bool = False) -> None:
        """Forward every native event. Only the supplementary contact can be superseded."""
        with self.order:
            self.loop.call_soon_threadsafe(
                self.gateway.on_input, is_escape, is_client_input
            )
            if is_escape or not is_client_input:
                self.input_generation += 1

    def active_task(self) -> asyncio.Task | None:
        """Exclude prompt replies before a packet is read and until its tap is delivered."""
        task = self.gateway.task
        monitor = self.monitor
        # A non-activating prompt can leave the browser in the foreground.
        if task is None or monitor is None or monitor.client_process_id is not None:
            return None
        owner = self.gateway.question_owner
        if (
            owner is not None
            and owner[1] is task
            and owner[0] is self.gateway.executor
            and not self.gateway.native_controls_active
            and self.gateway.client_process_id is None
            and self.gateway.pending_confirm is None
        ):
            return None
        return task

    def contact(self, task: asyncio.Task, window: int) -> None:
        if task is not self.active_task():
            return
        process = window_process_id(window)
        if not process:
            return
        # A native notification already in the queue needs one turn to start its stop.
        self.loop.call_soon_threadsafe(
            self.loop.call_soon,
            self.deliver,
            task,
            window,
            process,
            self.input_generation,
        )

    def deliver(
        self, task: asyncio.Task, window: int, process: int, generation: int
    ) -> None:
        if (
            task is not self.active_task()
            or task.done()
            or self.receiver is None
            or not self.receiver.matches(window)
            or window_process_id(window) != process
        ):
            return
        # Order the final check and stop scheduling against a concurrent mouse hook.
        with self.order:
            if generation == self.input_generation:
                self.gateway.on_input(False)
                self.input_generation += 1
