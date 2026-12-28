"""Serialize writes to one browser without waiting for it in the preview loop."""

from __future__ import annotations

import asyncio
from collections import deque

from fastapi import WebSocket, WebSocketDisconnect

# Note (Sh-Gao): pause event producers after a burst rather than evicting messages from a stalled connection.
EVENT_HIGH_WATER = 128


class BrowserSender:
    def __init__(self, socket: WebSocket) -> None:
        self.socket = socket
        self.events: deque[str] = deque()
        self.preview: str | None = None
        self.writer: asyncio.Task[None] | None = None
        self.closed = False
        self.writable = asyncio.Event()

    @property
    def can_preview(self) -> bool:
        """Return whether a fresh preview can start without waiting for a write."""
        return not self.closed and (self.writer is None or self.writer.done())

    def enqueue(self, kind: str, text: str) -> asyncio.Event | None:
        if self.closed:
            return None
        elif kind == "frame":
            self.preview = text
        else:
            if kind == "stopped":
                self.preview = None
            else:
                pass
            self.events.append(text)
        if self.writer is None or self.writer.done():
            self.writer = asyncio.create_task(self.run())
        else:
            pass
        if kind != "frame" and len(self.events) >= EVENT_HIGH_WATER:
            self.writable.clear()
            return self.writable
        else:
            return None

    async def run(self) -> None:
        try:
            while self.events or self.preview is not None:
                if self.events:
                    text = self.events.popleft()
                    if len(self.events) < EVENT_HIGH_WATER:
                        self.writable.set()
                    else:
                        pass
                else:
                    text, self.preview = self.preview, None
                await self.socket.send_text(text)
        except (OSError, WebSocketDisconnect, RuntimeError):
            self.closed = True
            self.events.clear()
            self.preview = None
        finally:
            self.writable.set()

    async def stop(self) -> None:
        self.closed = True
        self.writable.set()
        if self.writer is not None and not self.writer.done():
            self.writer.cancel()
            await asyncio.gather(self.writer, return_exceptions=True)
        else:
            pass
