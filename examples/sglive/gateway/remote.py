"""The screen of the connected client, which reads and operates it for the gateway. Behind --client-screen."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Awaitable, Callable

ACTIONS = {"type_text": "type", "press_key": "key"}
MAX_APP_CHARACTERS = 100
# Why the client did not act, when the reason is the user and not the screen.
USER_REFUSALS = ("declined", "stopped", "user_input", "user_spoke")


def client_result(output: dict) -> tuple[str, str]:
    """What an act of the client came to, and a sentence about it.

    done, unchanged, view_changed, failed and unsure are about the action. The other values say that the client refused it
    for the user: declined, stopped, user_input and user_spoke.
    """
    result, reason = output.get("result"), output.get("reason")
    message = str(output.get("message") or "")[:200]
    if result == "done":
        return (
            ("done", "")
            if output.get("change") == "seen"
            else ("unchanged", "no change seen")
        )
    elif result == "refused" and reason in USER_REFUSALS:
        return reason, message
    elif result in ("refused", "failed"):
        return "failed", message or "The client did not do it."
    elif result == "view_changed":
        return result, message or "The window, the focus or the target changed."
    else:
        return "unsure", message or "This may have been done."


class ClientScreen:
    """Stands in for the page of a browser. Each call to the client has an id, and the client answers it once."""

    url = "desktop://client"

    def __init__(self, send: Callable[[dict], Awaitable[None]]) -> None:
        self.send = send
        # Whether the client said that it answers calls.
        self.ready = False
        # The app where the user began to speak.
        self.app = ""
        self.call_ids = itertools.count(1)
        self.waiting: dict[str, asyncio.Future[dict]] = {}

    async def title(self) -> str:
        return self.app or "unknown"

    async def act(self, action: dict) -> dict:
        """Has no timeout: the client may ask the user first."""
        name = ACTIONS.get(action["action"], action["action"])
        return await self.call("act", {**action, "action": name})

    async def call(self, name: str, arguments: dict) -> dict:
        call_id = f"call-{next(self.call_ids)}"
        result = self.waiting[call_id] = asyncio.get_running_loop().create_future()
        try:
            await self.send(
                {
                    "type": "call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                }
            )
            return await result
        finally:
            del self.waiting[call_id]

    def answer(self, call_id: object, output: object) -> None:
        """Ignores a result that nothing waits for: a stop leaves its call at once, and the client still answers."""
        result = self.waiting.get(call_id) if isinstance(call_id, str) else None
        if result is not None and not result.done():
            result.set_result(output if isinstance(output, dict) else {})
