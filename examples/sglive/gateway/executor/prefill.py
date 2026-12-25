"""Sends the next step's request early, while a click settles."""

from __future__ import annotations

import asyncio
import collections
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx
from gateway.config import settings
from gateway.executor.requests import (
    executor_headers,
    request_key,
    screen_upload,
    sse_lines,
    sse_payload,
)

# Send a screenshot taken while a click settles. A step that would send the same request then uses the finished reply, and one with the same screenshot only decodes.
DRAFT_STEPS = settings.draft_steps
# Note (Jiaxin Deng): one early frame a settle. A second one is still prefilling when the step starts and slows it
# down whenever the screen has changed again.
PREFILL_AT_S = 0.125
LOADS_TIMEOUT_S = 0.2
# Note (Jiaxin Deng): a request between two chunks of its prefill is in none of the request counts, only in the tokens.
LOAD_COUNTS = (
    "num_running_reqs",
    "num_waiting_reqs",
    "num_unreceived_reqs",
    "num_total_tokens",
)


async def server_busy(
    client: httpx.AsyncClient,
    base_url: str,
    key_variable: str,
    *,
    waiting_only: bool = False,
) -> bool:
    """Whether any rank reports a nonzero count. Missing load reports count as idle."""
    reply = await client.get(
        f"{base_url}/loads",
        headers=executor_headers(key_variable),
        timeout=LOADS_TIMEOUT_S,
        extensions={"skip_retries": waiting_only},
    )
    try:
        loads = reply.json()["loads"] if reply.is_success else []
        counts = ("num_waiting_reqs",) if waiting_only else LOAD_COUNTS
        return any(
            load.get(count)
            for load in loads
            if isinstance(load, dict)
            for count in counts
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def finished(lines: list[str]) -> bool:
    payloads = [sse_payload(line) for line in lines]
    if "[DONE]" not in payloads:
        return False
    else:
        try:
            chunks = [
                json.loads(payload) for payload in payloads if payload.startswith("{")
            ]
        except json.JSONDecodeError:
            return False
    reasons = [
        choice.get("finish_reason")
        for data in chunks
        for choice in data.get("choices", [])
    ]
    return reasons[-1:] == ["stop"] and not any(data.get("error") for data in chunks)


@dataclass
class FramePrefill:
    """Sends a screenshot ahead of the step that will read it, when the server has nothing else to do."""

    base_url: str
    client: httpx.AsyncClient
    emit: Callable[[dict], Awaitable[None]]
    key_variable: str = "EXECUTOR_API_KEY"
    inflight: dict[bytes, asyncio.Task] = field(default_factory=dict)
    warmed: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=4)
    )
    sent: int = 0
    replies: dict[bytes, list[str]] = field(default_factory=dict)
    # Whether the request may write its whole reply, for a step that turns out to send the same one.
    drafts = True

    def warm(self, body: dict) -> None:
        key = request_key(body)
        if key in self.inflight or key in self.warmed:
            return
        self.inflight[key] = asyncio.create_task(self.send(key, body))

    async def busy(self) -> bool:
        return await server_busy(self.client, self.base_url, self.key_variable)

    async def send(self, key: bytes, body: dict) -> None:
        lines = []
        try:
            # Note (Jiaxin Deng): on a shared server a prefill delays the steps of every session more than it saves.
            if await self.busy():
                return
            self.sent += 1
            # Streamed, so closing the connection aborts a cancelled prefill on the server.
            async with (
                screen_upload(self.emit),
                self.client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    json=body if self.drafts else {**body, "max_tokens": 1},
                    headers=executor_headers(self.key_variable),
                ) as reply,
            ):
                reply.raise_for_status()
                async for raw in sse_lines(reply):
                    lines.append(raw)
            self.warmed.append(key)
            # Note (Jiaxin Deng): the server also sends [DONE] after an error or an abort.
            if self.drafts and finished(lines):
                self.replies[key] = lines
        except httpx.HTTPError:
            pass
        finally:
            if self.inflight.get(key) is asyncio.current_task():
                del self.inflight[key]

    async def claim(self, body: dict) -> bool:
        """Called before a step sends body: waits for its own prefill and cancels the rest, which nobody will read."""
        key = request_key(body)
        own = self.inflight.pop(key, None)
        for task in self.inflight.values():
            task.cancel()
        self.inflight.clear()
        if own:
            try:
                await asyncio.shield(own)
            except asyncio.CancelledError:
                own.cancel()
                raise
        return key in self.warmed

    def take(self, body: dict) -> list[str]:
        """The finished reply to exactly this request, or nothing; the others are dropped."""
        replies, self.replies = self.replies, {}
        return replies.get(request_key(body), [])

    def close(self) -> None:
        for task in self.inflight.values():
            task.cancel()
        self.inflight.clear()
