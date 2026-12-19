"""Regression tests for stopping input before the first browser action."""

import asyncio
import json
import unittest
from array import array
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


class CarriedUtteranceTest(unittest.IsolatedAsyncioTestCase):
    async def test_new_sound_keeps_an_utterance_still_being_transcribed(self) -> None:
        """A cough during transcription used to drop the sentence before it."""
        gateway = server.Gateway()
        await gateway.http.aclose()
        gateway.broadcast = AsyncMock()
        heard: list[int] = []
        release = asyncio.Event()

        async def transcribe(pcm: bytes) -> str:
            heard.append(len(pcm))
            await release.wait()
            return ""

        loud, silent = array("h", [2000] * 2048).tobytes(), bytes(4096)
        with patch.object(gateway, "transcribe", transcribe):
            await gateway.on_mic(loud)
            for _ in range(5):
                await gateway.on_mic(silent)
            await asyncio.sleep(0)
            first = heard[-1]
            await gateway.on_mic(loud)
            for _ in range(5):
                await gateway.on_mic(silent)
            await asyncio.sleep(0)
            self.assertGreater(heard[-1], first + len(loud))
            await gateway.stop("button")
            self.assertEqual(gateway.carried, b"")
            release.set()


def test_vocabulary_read_back_is_dropped(monkeypatch) -> None:
    monkeypatch.setattr(
        server, "VOCABULARY", "SGLang, vLLM, Slay the Spire 2, Steam, Safari"
    )
    assert server.only_vocabulary("SGLang, vLLM, Slay the Spire 2, Steam, Safari.")
    assert server.only_vocabulary("SGLang, vLLM.")
    assert not server.only_vocabulary("SGLang, vLLM, press Enter.")
    assert not server.only_vocabulary("Open Slay the Spire 2.")
    assert not server.only_vocabulary("打开 Safari，搜索 SGLang，然后点第一个结果")


def test_stop_phrases_stop_the_agent() -> None:
    for text in (
        "Okay, stop playing for me.",
        "Stop playing.",
        "停",
        "别玩了",
        "先停一下",
        "Open the next level. Stop.",
    ):
        assert server.is_stop(text), text
    for text in (
        "Go to the next level.",
        "停止播放音乐",
        "不要停，继续玩",
        "Don't stop playing",
        "Stop playing music",
        "输入停一下",
    ):
        assert not server.is_stop(text), text


class CarryLimitsTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.gateway = server.Gateway()
        await self.gateway.http.aclose()

    async def held(self, audio: bytes) -> bytes:
        self.gateway.pending = asyncio.create_task(asyncio.sleep(10))
        self.gateway.pending_audio = audio
        self.gateway.hold()
        return self.gateway.carried

    async def test_steady_noise_cannot_grow_the_carried_audio(self) -> None:
        self.assertEqual(await self.held(b"\0" * 64), b"\0" * 64)
        self.assertEqual(await self.held(bytes(server.MAX_CARRIED_BYTES + 2)), b"")

    async def test_the_last_client_leaving_drops_its_audio(self) -> None:
        self.gateway.carried = self.gateway.pending_audio = b"old"
        socket = AsyncMock()
        socket.receive.side_effect = [{"type": "websocket.disconnect"}]
        with (
            patch.object(server, "gateway", self.gateway),
            patch.object(server, "DESKTOP", False),
            patch.object(server, "local_client", return_value=True),
        ):
            await server.client_socket(socket)
        self.assertEqual(self.gateway.carried + self.gateway.pending_audio, b"")


def test_a_trace_that_cannot_be_written_is_ignored(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(server, "VAD_TRACE", str(tmp_path / "missing" / "vad.log"))
    server.trace("asr '停'")
