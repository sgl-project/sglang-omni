"""Regression tests for stopping input before and during browser actions."""

import asyncio
import json
import unittest
from array import array
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, Mock, patch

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

    async def test_hold_during_type(self) -> None:
        """Speech during select-all used to let typing start while still on hold."""
        await self.check_interrupted_write("type After", release=False)

    async def test_ignore_during_append(self) -> None:
        """A hold followed by release used to let append write into a new field."""
        await self.check_interrupted_write("append After", release=True)

    async def test_ignore_during_select(self) -> None:
        """A stale selection used to overwrite a choice made during a hold."""
        await self.check_interrupted_write("select 100 100 After", release=True)

    async def check_interrupted_write(self, command: str, *, release: bool) -> None:
        async def pause(first_call: str) -> list[str]:
            self.started.set()
            await self.resume.wait()
            return ["Before", "After"]

        if command.startswith("select"):
            selection = AsyncMock()
            self.page.evaluate_handle.return_value.as_element = Mock(
                return_value=selection
            )
            selection.evaluate.side_effect = pause
            write = selection.select_option
        else:
            self.page.keyboard.press.side_effect = pause
            write = self.page.keyboard.type

        async def deltas(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            yield "done checked\n" if write.await_count else command + "\n"

        self.page.screenshot.return_value = b""
        route = AsyncMock(return_value={"action": "look"})
        with (
            patch.object(server, "route_request", route),
            patch.object(server.Executor, "deltas", side_effect=deltas) as model,
        ):
            self.gateway.start_text(command, 0)
            original = self.gateway.pending
            await asyncio.wait_for(self.started.wait(), timeout=5)
            if release:
                route.return_value = {"action": "ignore"}
                self.gateway.start_text("um", 0)
                await asyncio.wait_for(self.gateway.pending, timeout=5)
                self.assertTrue(self.gateway.executor.may_act.is_set())
            else:
                await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
            self.resume.set()
            await asyncio.wait_for(original, timeout=5)
            write.assert_not_awaited()
            self.assertEqual(model.call_count, 1)
            events = [
                call.args[0]["type"] for call in self.gateway.broadcast.await_args_list
            ]
            self.assertEqual(events.count("stopped"), 1)
            stopped = self.gateway.broadcast.await_args.args[0]
            self.assertEqual(stopped["reason"], "interrupted_write")
            self.assertIn("summary", stopped)
            self.assertIn("gateway_ms", stopped)
            self.assertNotIn("action", events)
            self.assertNotIn("done", events)
            if not release:
                self.assertTrue(self.gateway.speech)
            else:
                self.assertIn("ignored", events)

            route.return_value = {"action": "look"}
            self.gateway.start_text(command, 0)
            await asyncio.wait_for(self.gateway.pending, timeout=5)
            write.assert_awaited_once()
            self.assertEqual(self.gateway.broadcast.await_args.args[0]["type"], "done")
