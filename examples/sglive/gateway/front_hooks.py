"""Hooks for a voice front that does more than talk (--front-hooks module:Class).

The gateway calls these at fixed points; the default does nothing, so without --front-hooks the gateway behaves as before.
A front with hooks can hear and decide for the user (hears_user: the gateway then runs no ASR and no router), be told
what the executor does, and hold the executor until it has decided. gateway/sophon.py is one.

Hooks may use these members of the gateway: front, front_send, broadcast, stop, release, begin_task, executor, task,
task_text, pending, pending_confirm, speech, silence_s, memory and record.
"""

from __future__ import annotations

import importlib

from gateway.config import settings

# "module:Class" of the hooks to load; empty for none.
HOOKS = settings.front_hooks


class FrontHooks:
    # The front hears and decides for the user: the gateway runs no ASR and no router on the microphone.
    hears_user = False
    # A stop cancels the front's reply (a front that decided to stop says so itself, so it keeps its reply).
    cancel_on_stop = True
    # Set to have the front see the screen as it is now, also when it has not changed.
    wants_frame = False

    def __init__(self, gateway) -> None:
        self.gateway = gateway

    def connect_options(self) -> dict:
        """Extra keyword arguments for websockets.connect, for example additional_headers."""
        return {}

    def session_update(self) -> dict | None:
        """The front session's first event; None keeps the gateway's own."""
        return None

    async def on_front_event(self, event: dict) -> bool:
        """Every server event of the front session, first; True when the hook handled it."""
        return False

    async def on_front_ready(self) -> None:
        """A front session is ready (once per session)."""

    def on_front_lost(self) -> None:
        """The front session closed or failed."""

    def on_speech_start(self) -> None:
        """The user started to speak."""

    def on_utterance_end(self, since: float) -> None:
        """hears_user: the user paused after speaking (since: perf_counter time of the end of the words)."""

    def on_speech_end(self) -> None:
        """The silence after the user's words is long enough to end the utterance; called before release()."""

    def may_release(self) -> bool:
        """False holds the executor, for example while the front decides on what the user said."""
        return True

    def on_task(self, text: str, since: float | None) -> None:
        """A task begins (begin_task)."""

    async def on_executor_event(self, event: dict) -> None:
        """An executor event, before it is broadcast."""

    async def on_confirm_request(self, action: dict) -> None:
        """The executor asks to confirm action, before the page is asked."""

    async def on_question(self, text: str) -> None:
        """The executor asks the user something, after the page is asked."""

    async def on_stop(self, reason: str) -> None:
        """The gateway stopped the task (reason as in the stopped event), before the page is told."""

    async def on_task_error(self, message: str) -> None:
        """A request ended with an error (the message of its error event), before the page is told."""


def load(gateway) -> FrontHooks:
    """The hooks named by --front-hooks ("module:Class"), or the default."""
    name = HOOKS.strip()
    if not name:
        return FrontHooks(gateway)
    module, _, attribute = name.partition(":")
    return getattr(importlib.import_module(module), attribute)(gateway)
