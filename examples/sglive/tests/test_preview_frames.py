"""Preview subscriptions on the gateway WebSocket."""

import asyncio
import json
import os
import unittest
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, Mock, patch

from gateway import server
from gateway.executor import Tabs


class PreviewTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.gateway = server.Gateway()
        self.addAsyncCleanup(self.gateway.http.aclose)
        self.page = AsyncMock(url="about:blank")
        self.page.title.return_value = "Mail"
        self.page.screenshot.return_value = b"image"
        self.gateway.tabs = Tabs([self.page])
        self.socket = AsyncMock(headers={})
        self.enterContext(patch.object(server, "gateway", self.gateway))
        self.enterContext(patch.object(server, "FRONT_WS", ""))
        self.enterContext(patch.object(server, "DESKTOP", False))
        self.enterContext(patch.object(server, "SESSION_LOG", os.devnull))

    async def tick(self, count: int = 1) -> None:
        with patch.object(server, "asyncio", wraps=asyncio) as clock:
            clock.sleep = AsyncMock(side_effect=[None] * count)
            with self.assertRaises(StopAsyncIteration):
                await self.gateway.frame_loop()
        await asyncio.sleep(0)

    async def connect(self, events: AsyncIterator[dict]) -> None:
        async def receive():
            event = await anext(events, None)
            if event is None:
                return {"type": "websocket.disconnect"}
            return {"type": "websocket.receive", "text": json.dumps(event)}

        self.socket.receive.side_effect = receive
        await asyncio.wait_for(server.client_socket(self.socket), timeout=2)

    async def test_slow_client_opts_out_and_resumes(self) -> None:
        other = AsyncMock()
        self.gateway.clients.add(other)
        received = []

        async def send(text: str) -> None:
            kind = json.loads(text)["type"]
            if kind == "frame" and received == ["ready"]:
                await asyncio.Event().wait()
            received.append(kind)

        async def messages():
            yield {"type": "hello", "pid": 12, "frames": False}
            await self.tick()
            await self.gateway.broadcast({"type": "stopped"})
            await asyncio.sleep(0)
            self.assertEqual(received, ["ready", "stopped"])
            self.assertEqual(
                [
                    json.loads(c.args[0])["type"]
                    for c in other.send_text.await_args_list
                ],
                ["frame", "stopped"],
            )
            yield {"type": "hello", "frames": True}
            self.assertEqual(self.gateway.client_process_id, 12)
            await self.tick()
            self.assertEqual(received, ["ready", "stopped", "frame"])
            yield {"type": "hello", "frames": False}

        self.socket.send_text.side_effect = send
        await self.connect(messages())
        self.assertNotIn(self.socket, self.gateway.without_frames)

    async def test_only_the_executor_and_front_need_a_screenshot(self) -> None:
        async def messages():
            self.socket.send_text.reset_mock()
            yield {"type": "hello", "frames": False}
            with patch.object(self.gateway.tabs, "follow") as follow:
                await self.tick()
                follow.assert_called_once()
            self.page.screenshot.assert_not_awaited()
            executor = self.gateway.make_executor(True, AsyncMock())
            self.assertEqual(await executor.screenshot(), b"image")
            self.page.screenshot.assert_awaited_once()
            self.page.screenshot.reset_mock()
            self.gateway.front = AsyncMock()
            with patch.object(server, "time", Mock(monotonic=Mock(return_value=100))):
                await self.tick(2)
            self.page.screenshot.assert_awaited_once()
            self.page.title.assert_not_awaited()
            self.gateway.front.send.assert_awaited_once()
            self.socket.send_text.assert_not_awaited()

        await self.connect(messages())

    async def test_only_boolean_preferences_change_the_subscription(self) -> None:
        async def messages():
            self.socket.send_text.reset_mock()
            yield {"type": "hello", "frames": 0}
            await self.tick()
            self.socket.send_text.assert_awaited_once()
            yield {"type": "hello", "frames": False}
            yield {"type": "hello", "pid": 42}
            yield {"type": "hello", "frames": "true"}
            await self.tick()
            self.page.screenshot.assert_awaited_once()

        await self.connect(messages())
