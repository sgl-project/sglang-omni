"""Preview subscriptions on the gateway WebSocket."""

import asyncio
import base64
import json
import os
import unittest
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, Mock, patch

from gateway import server
from gateway.executor.tabs import Tabs
from gateway.session import gateway
from gateway.session.gateway import Gateway
from patching import patched

SILENCE_100_MS = bytes(1600 * 2)


class PreviewTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.gateway = Gateway()
        self.addAsyncCleanup(self.gateway.http.aclose)
        self.page = AsyncMock(url="about:blank")
        self.page.title.return_value = "Mail"
        self.page.screenshot.return_value = b"image"
        self.gateway.tabs = Tabs([self.page])
        self.socket = AsyncMock(headers={})
        self.enterContext(patch.object(server, "gateway", self.gateway))
        self.enterContext(patched("session", "FRONT_WS", ""))
        self.enterContext(patched("session", "DESKTOP", False))
        self.enterContext(patch.object(gateway, "SESSION_LOG", os.devnull))

    async def tick(self, count: int = 1) -> None:
        with patched("session", "asyncio", wraps=asyncio) as clock:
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
            self.gateway.mic_ms = 100
            with patched(
                "session", "time", Mock(monotonic=lambda: 100, time=lambda: 0)
            ):
                await self.tick(2)
            self.page.screenshot.assert_awaited_once()
            self.page.title.assert_not_awaited()
            self.gateway.front.send.assert_awaited_once()
            events = [json.loads(c.args[0]) for c in self.socket.send_text.mock_calls]
            upload = {"type": "screen_upload", "id": events[0]["id"]}
            self.assertEqual(
                events, [{**upload, "state": "start"}, {**upload, "state": "end"}]
            )

        await self.connect(messages())

    async def test_tab_switch_while_reading_titles_drops_the_old_frame(self) -> None:
        """Two tabs can share a URL while showing different content."""
        self.page.is_closed = Mock(return_value=False)
        other = AsyncMock(url=self.page.url, is_closed=Mock(return_value=False))
        other.title.return_value = "Draft"
        other.screenshot.return_value = b"draft"
        self.gateway.tabs.pages.append(other)
        self.gateway.clients.add(self.socket)

        async def switch_tab() -> str:
            self.gateway.tabs.index = 1
            return "Mail"

        self.page.title.side_effect = switch_tab
        await self.tick(2)
        self.socket.send_text.assert_awaited_once()
        frame = json.loads(self.socket.send_text.await_args.args[0])
        self.assertEqual(frame["active"], 1)
        self.assertEqual(frame["tabs"], ["Mail", "Draft"])
        self.assertEqual(base64.b64decode(frame["jpeg"]), b"draft")

    async def test_navigation_during_capture_skips_the_stale_front_frame(self) -> None:
        """A stale screenshot must not delay the next image sent to the front."""
        self.gateway.clients.add(self.socket)
        self.gateway.without_frames.add(self.socket)
        self.gateway.front = AsyncMock()
        self.gateway.mic_ms = 100

        async def navigate(*, type: str, quality: int, timeout: int) -> bytes:
            self.gateway.mic_ms += 200
            self.page.url = "https://example.org/inbox"
            self.page.screenshot.side_effect = None
            return b"stale"

        self.page.screenshot.side_effect = navigate
        with patched("session", "time", Mock(monotonic=lambda: 100, time=lambda: 0)):
            await self.tick(2)
        self.gateway.front.send.assert_awaited_once()
        frame = json.loads(self.gateway.front.send.await_args.args[0])
        self.assertEqual(base64.b64decode(frame["image"]), b"image")

    async def check_new_front_clock(self, replacement: AsyncMock) -> None:
        self.gateway.clients.add(self.socket)
        await self.gateway.on_mic(SILENCE_100_MS)
        with patched("session", "FRONT_FRAME_PERIOD_S", 0):
            await self.tick()
        audio, frame = [
            json.loads(call.args[0]) for call in replacement.send.await_args_list
        ]
        self.assertEqual(audio["type"], "input_audio_buffer.append")
        self.assertEqual(frame["type"], "sglang.input_image.append")
        self.assertEqual((audio["sglang"]["seq"], frame["sglang"]["t_ms"]), (0, 100))

    async def test_disconnected_audio_does_not_advance_the_new_front_clock(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        await self.gateway.on_mic(SILENCE_100_MS)
        self.gateway.reset_front()
        for _ in range(20):
            await self.gateway.on_mic(SILENCE_100_MS)
        self.gateway.front = AsyncMock()
        await self.check_new_front_clock(self.gateway.front)

    async def test_late_audio_send_does_not_advance_the_new_front_clock(self) -> None:
        for send_fails in (True, False):
            with self.subTest(send_fails=send_fails):
                replacement = AsyncMock()

                async def reconnect(message: str) -> None:
                    self.gateway.reset_front()
                    self.gateway.front = replacement
                    if send_fails:
                        raise OSError("old connection closed")
                    else:
                        pass

                self.gateway.front = AsyncMock()
                self.gateway.front.send.side_effect = reconnect
                await self.gateway.on_mic(SILENCE_100_MS)
                await self.check_new_front_clock(replacement)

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
