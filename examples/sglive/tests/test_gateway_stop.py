"""Regression tests for stopping input before the first browser action."""

import asyncio
import json
import unittest
from array import array
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, patch

import httpx
from gateway import server
from gateway.executor import Tabs


class GatewayStopTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.gateway = server.Gateway()
        await self.gateway.http.aclose()
        self.page = AsyncMock()
        self.gateway.tabs = Tabs([self.page])
        self.gateway.broadcast = AsyncMock()
        self.started = asyncio.Event()
        self.resume = asyncio.Event()

        async def respond(request: httpx.Request) -> httpx.Response:
            self.started.set()
            await self.resume.wait()
            if request.url.path.endswith("/audio/transcriptions"):
                return httpx.Response(200, json={"text": "全选"})
            else:
                command = (
                    "<function=press_key><parameter=key>Enter</parameter></function>"
                )
                return httpx.Response(
                    200, json={"choices": [{"message": {"content": command}}]}
                )

        self.gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        self.addAsyncCleanup(self.gateway.http.aclose)

    async def send_text(self, text: str) -> None:
        socket = AsyncMock()
        socket.receive.side_effect = [
            {
                "type": "websocket.receive",
                "text": json.dumps({"type": "text", "text": text}),
            },
            {"type": "websocket.disconnect"},
        ]
        with (
            patch.object(server, "gateway", self.gateway),
            patch.object(server, "FRONT_WS", ""),
        ):
            await server.client_socket(socket)

    async def test_stop_during_routing(self) -> None:
        """A late router response used to press a key after the stop acknowledgement."""
        await self.send_text("press enter")
        await asyncio.wait_for(self.started.wait(), timeout=5)
        request = self.gateway.pending
        await self.gateway.stop("button")
        self.assertTrue(request.cancelled())
        self.resume.set()
        await asyncio.sleep(0)
        self.page.keyboard.press.assert_not_awaited()

    async def test_stop_before_route_starts(self) -> None:
        """A queued command could run after stop, but new commands must still work."""
        await self.send_text("全选")
        await self.gateway.stop("button")
        await self.send_text("换行")
        await asyncio.sleep(0)
        self.page.keyboard.press.assert_awaited_once_with("Enter")

    async def test_stop_during_transcription(self) -> None:
        """A finalized recording used to trigger a key press after the user stopped it."""
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        for _ in range(5):
            await self.gateway.on_mic(bytes(4096))
        await asyncio.wait_for(self.started.wait(), timeout=5)
        request = self.gateway.pending
        await self.gateway.stop("button")
        self.assertTrue(request.cancelled())
        self.resume.set()
        await asyncio.sleep(0)
        self.page.keyboard.press.assert_not_awaited()

    async def test_stop_discards_buffered_speech(self) -> None:
        """Silence after stop used to submit audio from before stop for recognition."""
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        await self.gateway.stop("button")
        for _ in range(5):
            await self.gateway.on_mic(bytes(4096))
        await asyncio.sleep(0)
        self.assertFalse(self.started.is_set())

    async def test_stop_while_announcing_speech(self) -> None:
        """A slow client must not let the first chunk reappear after STOP."""

        async def notify(event: dict[str, str]) -> None:
            if event["type"] == "speech_started":
                self.started.set()
                await self.resume.wait()

        self.gateway.broadcast.side_effect = notify
        audio = asyncio.create_task(
            self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        )
        await asyncio.wait_for(self.started.wait(), timeout=5)
        await self.gateway.stop("button")
        self.resume.set()
        await audio
        self.assertEqual(len(self.gateway.speech), 0)
        for _ in range(5):
            await self.gateway.on_mic(bytes(4096))
        self.assertIsNone(self.gateway.pending)

    async def test_voice_stop_never_awaits_itself(self) -> None:
        await self.send_text("停下来")
        await asyncio.wait_for(self.gateway.pending, timeout=5)
        self.assertIsNone(self.gateway.pending)
        self.assertEqual(self.gateway.broadcast.await_args.args[0]["type"], "stopped")
        self.page.keyboard.press.assert_not_awaited()

    async def test_stop_drops_in_flight_audio(self) -> None:
        """Audio already sent by the front could restart playback after a stop."""
        self.gateway.clients.add(AsyncMock())

        async def messages() -> AsyncIterator[str]:
            yield '{"type":"session.updated"}'
            yield '{"type":"response.created","response":{"id":"A"}}'
            yield '{"type":"response.output_audio.delta","response_id":"A","delta":"first"}'
            yield '{"type":"response.done","response":{"id":"previous"}}'
            await self.gateway.stop("voice")
            yield '{"type":"response.output_audio.delta","response_id":"A","delta":"late"}'
            yield '{"type":"response.done","response":{"id":"A","status":"cancelled"}}'
            yield '{"type":"response.created","response":{"id":"B"}}'
            yield '{"type":"response.output_audio.delta","response_id":"B","delta":"next"}'
            yield '{"type":"response.output_audio.delta","delta":"untagged"}'
            raise asyncio.CancelledError

        with patch.object(server.websockets, "connect") as connect:
            front = connect.return_value.__aenter__.return_value
            front.__aiter__.side_effect = messages
            with self.assertRaises(asyncio.CancelledError):
                await self.gateway.front_loop()

        events = [call.args[0] for call in self.gateway.broadcast.await_args_list]
        self.assertEqual(
            [event["pcm"] for event in events if event["type"] == "front_audio"],
            ["first", "next", "untagged"],
        )

    async def test_stop_during_partial_route(self) -> None:
        """A transport may deliver its reply even after receiving cancellation."""

        async def late_reply(request: httpx.Request) -> httpx.Response:
            self.started.set()
            try:
                await self.resume.wait()
            except asyncio.CancelledError:
                command = (
                    "<function=press_key><parameter=key>Enter</parameter></function>"
                )
                return httpx.Response(
                    200, json={"choices": [{"message": {"content": command}}]}
                )
            else:
                self.fail(f"The pending route to {request.url} was not cancelled")

        with (
            patch.object(
                self.gateway, "transcribe", AsyncMock(return_value="press enter")
            ),
            patch.object(
                self.gateway,
                "http",
                httpx.AsyncClient(transport=httpx.MockTransport(late_reply)),
            ),
        ):
            self.addAsyncCleanup(self.gateway.http.aclose)
            await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
            for _ in range(2):
                await self.gateway.on_mic(bytes(4096))
            await asyncio.wait_for(self.started.wait(), timeout=5)
            request = self.gateway.pending
            self.assertFalse(self.gateway.utterance_final.is_set())
            await asyncio.wait_for(self.gateway.stop("button"), timeout=5)
            self.assertTrue(request.done())
            self.page.keyboard.press.assert_not_awaited()
