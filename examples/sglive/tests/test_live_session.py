from __future__ import annotations

import asyncio
import base64
import io
import json
import tempfile
import unittest
import wave
from array import array
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
from gateway import server
from gateway.executor import VIEWPORT, Executor, Tabs
from playwright.async_api import Error as PlaywrightError

LOUD = array("h", [2000] * 2048).tobytes()
QUIET = array("h", [0] * 2048).tobytes()


def recording(seconds: float, rate: int = 16000, width: int = 2) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(bytes(int(seconds * rate) * width))
    return out.getvalue()


class FakeFront:
    def __init__(self, events: list[dict]) -> None:
        self.events = events
        self.send = AsyncMock()
        self.closed = asyncio.Event()

    async def close(self) -> None:
        self.closed.set()

    async def __aenter__(self) -> FakeFront:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def __aiter__(self):
        for event in self.events:
            yield json.dumps(event)
        await self.closed.wait()


class LiveSessionTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.gateway = server.Gateway()
        await self.gateway.http.aclose()
        self.old_page = AsyncMock()
        self.old_browser = AsyncMock()
        self.gateway.tabs = Tabs([self.old_page])
        self.gateway.browser = self.old_browser
        self.gateway.browser_state = {
            "type": "browser",
            "engine": "chromium",
            "state": "connected",
        }
        self.gateway.launchable = ["chromium"]
        self.page = AsyncMock()
        self.context = AsyncMock(pages=[self.page])
        self.context.new_page.return_value = self.page
        self.browser = AsyncMock(contexts=[self.context])
        self.browser.on = Mock()
        self.old_browser.on = Mock()
        self.browser.new_context.return_value = self.context
        self.engine = AsyncMock()
        self.engine.launch.return_value = self.browser
        self.engine.connect_over_cdp.return_value = self.browser
        self.gateway.playwright = Mock(chromium=self.engine)
        self.gateway.broadcast = AsyncMock()
        self.transcript = "open the pricing page"

        async def respond(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/audio/transcriptions"):
                return httpx.Response(200, json={"text": self.transcript})
            command = "<function=press_key><parameter=key>Enter</parameter></function>"
            return httpx.Response(
                200, json={"choices": [{"message": {"content": command}}]}
            )

        self.gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        self.addAsyncCleanup(self.gateway.http.aclose)

    def events(self, kind: str) -> list[dict]:
        return [
            call.args[0]
            for call in self.gateway.broadcast.await_args_list
            if call.args[0]["type"] == kind
        ]

    async def client(self, *messages: dict) -> AsyncMock:
        socket = AsyncMock(
            client=Mock(host="127.0.0.1"), headers={}, url=Mock(hostname="localhost")
        )
        socket.receive.side_effect = [
            *(
                {"type": "websocket.receive", "text": json.dumps(message)}
                for message in messages
            ),
            {"type": "websocket.disconnect"},
        ]
        with (
            patch.object(server, "gateway", self.gateway),
            patch.object(server, "FRONT_WS", ""),
        ):
            await server.client_socket(socket)
        return socket

    async def test_connecting_client_gets_session_and_browser_choices(self) -> None:
        socket = await self.client()
        session = json.loads(socket.send_text.await_args_list[0].args[0])
        self.assertEqual(session["type"], "session")
        self.assertEqual(session["browsers"], ["chromium", "cdp"])
        self.assertEqual(session["browser"]["state"], "connected")
        self.assertFalse(session["front"])
        self.assertFalse(session["front_ready"])
        self.assertTrue(self.gateway.fresh_client)

    async def test_other_origins_are_refused_in_browser_mode(self) -> None:
        socket = AsyncMock(
            client=Mock(host="127.0.0.1"),
            headers={"host": "127.0.0.1:8900", "origin": "http://other.example"},
            url=Mock(hostname="127.0.0.1"),
        )
        socket.receive.return_value = {"type": "websocket.disconnect"}
        with patch.object(server, "gateway", self.gateway):
            await server.client_socket(socket)
        socket.close.assert_awaited_once_with(code=1008)
        socket.accept.assert_not_awaited()

    async def test_launching_a_browser_replaces_the_tabs(self) -> None:
        await self.client(
            {"type": "browser", "engine": "chromium", "address": "example.com"}
        )
        self.page.goto.assert_awaited_once_with("https://example.com")
        self.browser.new_context.assert_awaited_once_with(viewport=VIEWPORT)
        self.assertEqual(self.gateway.tabs.pages, [self.page])
        self.old_browser.close.assert_awaited_once()
        self.assertEqual(
            [event["state"] for event in self.events("browser")],
            ["connecting", "connected"],
        )
        self.assertEqual(self.gateway.browser_state["address"], "example.com")

    async def test_attaching_keeps_the_pages_of_the_running_browser(self) -> None:
        await self.gateway.open_browser("cdp", "http://127.0.0.1:9222")
        self.engine.connect_over_cdp.assert_awaited_once_with("http://127.0.0.1:9222")
        self.page.set_viewport_size.assert_awaited_once_with(VIEWPORT)
        self.browser.new_context.assert_not_awaited()
        self.assertEqual(self.gateway.tabs.pages, [self.page])

    async def test_attaching_to_another_host_is_refused(self) -> None:
        await self.gateway.open_browser("cdp", "http://10.0.0.5:9222")
        self.engine.connect_over_cdp.assert_not_awaited()
        self.assertIn("127.0.0.1", self.events("error")[0]["message"])
        self.assertEqual(self.gateway.tabs.pages, [self.old_page])
        self.assertEqual(self.events("browser")[-1]["state"], "connected")
        self.old_browser.close.assert_not_awaited()

    async def test_engine_that_is_not_installed_is_refused(self) -> None:
        await self.gateway.open_browser("firefox", "about:blank")
        self.assertIn(
            "unsupported browser 'firefox'", self.events("error")[0]["message"]
        )
        self.assertIs(self.gateway.browser, self.old_browser)

    async def test_failed_start_leaves_no_browser(self) -> None:
        self.gateway.browser = None
        self.engine.launch.side_effect = RuntimeError("no display")
        with self.assertRaises(RuntimeError):
            await self.gateway.open_browser("chromium", "about:blank", startup=True)

    async def test_failed_launch_closes_the_new_browser(self) -> None:
        self.page.goto.side_effect = RuntimeError("net::ERR_NAME_NOT_RESOLVED")
        await self.gateway.open_browser("chromium", "nowhere.invalid")
        self.browser.close.assert_awaited_once()
        self.old_browser.close.assert_not_awaited()
        self.assertIs(self.gateway.browser, self.old_browser)

    async def test_failed_navigation_keeps_the_session(self) -> None:
        self.old_page.goto.side_effect = RuntimeError("net::ERR_NAME_NOT_RESOLVED")
        await self.client(
            {"type": "goto", "url": "nowhere.invalid"},
            {"type": "goto", "url": "about:blank"},
        )
        self.assertEqual(
            [call.args[0] for call in self.old_page.goto.await_args_list],
            ["https://nowhere.invalid", "about:blank"],
        )
        self.assertEqual(len(self.events("error")), 2)

    async def test_tab_message_brings_that_tab_to_front(self) -> None:
        second = AsyncMock()
        self.gateway.tabs = Tabs([self.old_page, second])
        await self.client({"type": "tab", "index": 1}, {"type": "tab", "index": 5})
        self.assertEqual(self.gateway.tabs.index, 1)
        second.bring_to_front.assert_awaited_once()

    async def test_reset_stops_the_task_and_clears_the_memory(self) -> None:
        self.gateway.memory.reset = Mock()
        await self.client({"type": "reset"})
        self.assertEqual(self.events("stopped")[0]["reason"], "reset")
        self.assertGreaterEqual(self.gateway.memory.reset.call_count, 1)

    async def test_typed_request_reports_time_since_it_arrived(self) -> None:
        with patch.object(server, "gateway", self.gateway):
            self.gateway.start_text("press enter", server.time.perf_counter())
            await asyncio.wait_for(self.gateway.pending, timeout=5)
        heard = self.events("user_text")[0]
        self.assertFalse(heard["partial"])
        self.assertIsNone(heard["utterance"])
        self.assertGreaterEqual(heard["after_speech_ms"], 0)
        self.assertGreaterEqual(
            self.events("task")[0]["after_speech_ms"], heard["after_speech_ms"]
        )

    async def test_speech_is_captioned_while_it_continues(self) -> None:
        with patch.object(server, "LIVE_CAPTION_S", 0.2):
            for _ in range(3):
                await self.gateway.on_mic(LOUD)
            await asyncio.wait_for(self.gateway.captioning, timeout=5)
        self.assertEqual(
            self.events("user_text"),
            [
                {
                    "type": "user_text",
                    "text": self.transcript,
                    "partial": True,
                    "live": True,
                    "utterance": 1,
                }
            ],
        )
        self.assertEqual(self.gateway.samples["asr_ms"], [])
        self.assertIsNone(self.gateway.captioning)

    async def test_caption_is_dropped_once_the_utterance_ended(self) -> None:
        with patch.object(server, "LIVE_CAPTION_S", 0.2):
            for _ in range(3):
                await self.gateway.on_mic(LOUD)
            caption = self.gateway.captioning
            self.gateway.speech.clear()
            await asyncio.wait_for(caption, timeout=5)
        self.assertEqual(self.events("user_text"), [])

    async def test_captions_can_be_turned_off(self) -> None:
        with patch.object(server, "LIVE_CAPTION_S", 0):
            for _ in range(12):
                await self.gateway.on_mic(LOUD)
        self.assertIsNone(self.gateway.captioning)

    async def test_superseded_transcription_is_not_aborted(self) -> None:
        release = asyncio.Event()
        finished = []

        async def respond(request: httpx.Request) -> httpx.Response:
            await release.wait()
            finished.append(request.url.path)
            return httpx.Response(200, json={"text": "ignored"})

        await self.gateway.http.aclose()
        self.gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        waiting = asyncio.create_task(self.gateway.transcribe(LOUD))
        await asyncio.sleep(0.05)
        waiting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting
        self.assertEqual(finished, [])
        release.set()
        await asyncio.sleep(0.05)
        self.assertEqual(finished, ["/v1/audio/transcriptions"])
        self.assertEqual(self.gateway.samples["asr_ms"], [])

    async def test_two_microphones_never_reuse_an_audio_number(self) -> None:
        sent = []

        async def slow_send(raw: str) -> None:
            await asyncio.sleep(0.01)
            sent.append(json.loads(raw)["sglang"]["seq"])

        self.gateway.front = Mock(send=slow_send)
        await asyncio.gather(*(self.gateway.on_mic(QUIET) for _ in range(6)))
        self.assertEqual(sorted(sent), [0, 1, 2, 3, 4, 5])

    async def test_microphone_off_ends_the_utterance(self) -> None:
        with patch.object(server, "LIVE_CAPTION_S", 0):
            for _ in range(3):
                await self.gateway.on_mic(LOUD)
            await self.gateway.end_speech()
            utterance = self.gateway.pending
            await asyncio.wait_for(utterance, timeout=5)
        self.assertEqual(self.gateway.speech, [])
        self.assertEqual(len(self.events("speech_stopped")), 1)
        heard = self.events("user_text")[0]
        self.assertEqual(heard["text"], self.transcript)
        self.assertFalse(heard["partial"])

    async def test_microphone_off_without_speech_sends_nothing(self) -> None:
        self.gateway.front = Mock(send=AsyncMock())
        await self.gateway.end_speech()
        self.gateway.front.send.assert_not_awaited()
        self.assertEqual(self.events("speech_stopped"), [])

    async def test_microphone_off_message_reaches_the_gateway(self) -> None:
        self.gateway.end_speech = AsyncMock()
        await self.client({"type": "mic_off"})
        self.gateway.end_speech.assert_awaited_once()

    async def test_unchanged_screen_is_sent_once(self) -> None:
        self.old_page.screenshot.return_value = b"first"
        self.old_page.title.return_value = "Form"
        self.old_page.url = "file:///form.html"
        self.gateway.clients.add(Mock())
        self.gateway.fresh_client = True
        loop = asyncio.create_task(self.gateway.frame_loop())
        self.addAsyncCleanup(asyncio.gather, loop, return_exceptions=True)
        self.addCleanup(loop.cancel)
        await asyncio.sleep(0.7)
        self.assertEqual(len(self.events("frame")), 1)
        self.gateway.fresh_client = True
        await asyncio.sleep(0.3)
        self.assertEqual(len(self.events("frame")), 2)
        self.old_page.screenshot.return_value = b"second"
        await asyncio.sleep(0.3)
        self.assertEqual(len(self.events("frame")), 3)
        self.assertEqual(self.events("frame")[-1]["url"], "file:///form.html")

    async def test_front_frames_follow_audio_time(self) -> None:
        self.old_page.screenshot.return_value = b"\xff\xd8frame"
        self.old_page.title.return_value = "Form"
        self.old_page.url = "file:///form.html"
        self.gateway.clients.add(Mock())
        self.gateway.front = Mock(send=AsyncMock())
        loop = asyncio.create_task(self.gateway.frame_loop())
        self.addAsyncCleanup(asyncio.gather, loop, return_exceptions=True)
        self.addCleanup(loop.cancel)

        def stamps() -> list[float]:
            sent = (
                json.loads(c.args[0]) for c in self.gateway.front.send.await_args_list
            )
            return [
                e["sglang"]["t_ms"]
                for e in sent
                if e["type"] == "sglang.input_image.append"
            ]

        await asyncio.sleep(0.9)
        self.assertEqual(stamps(), [0.0])
        self.gateway.mic_ms = 4000.0
        await asyncio.sleep(0.3)
        self.assertEqual(stamps(), [0.0, 4000.0])
        self.gateway.mic_ms = 0.0
        await asyncio.sleep(0.3)
        self.assertEqual(stamps(), [0.0, 4000.0, 0.0])

    async def test_reopened_front_gets_the_screen_at_once(self) -> None:
        self.old_page.screenshot.return_value = b"\xff\xd8frame"
        self.old_page.title.return_value = "Form"
        self.gateway.clients.add(Mock())
        first = self.gateway.front = Mock(send=AsyncMock())
        loop = asyncio.create_task(self.gateway.frame_loop())
        self.addAsyncCleanup(asyncio.gather, loop, return_exceptions=True)
        self.addCleanup(loop.cancel)
        await self.until(lambda: first.send.await_count)
        second = self.gateway.front = Mock(send=AsyncMock())
        await self.until(lambda: second.send.await_count)
        self.assertEqual(self.gateway.mic_ms, 0.0)

    async def front_sessions(self, *fronts: FakeFront) -> None:
        self.gateway.clients.add(Mock())
        connect = patch.object(server.websockets, "connect", side_effect=fronts)
        address = patch.object(server, "FRONT_WS", "ws://front")
        connect.start()
        address.start()
        self.addCleanup(connect.stop)
        self.addCleanup(address.stop)
        loop = asyncio.create_task(self.gateway.front_loop())
        self.addAsyncCleanup(asyncio.gather, loop, return_exceptions=True)
        self.addCleanup(loop.cancel)

    async def until(self, condition) -> None:
        for _ in range(150):
            if condition():
                return
            await asyncio.sleep(0.02)
        self.fail("timed out")

    def references(self, front: FakeFront) -> dict:
        return json.loads(front.send.await_args_list[0].args[0])["session"]["sglang"]

    async def test_front_session_carries_the_chosen_voice(self) -> None:
        wav = recording(1)
        self.gateway.voices = {"me_16k": wav}
        self.gateway.voice = "me_16k"
        front = FakeFront([{"type": "session.updated"}])
        await self.front_sessions(front)
        await self.until(lambda: self.events("front_ready"))
        self.assertEqual(
            self.references(front),
            {
                "max_slice_nums": 1,
                "reference_audio": {
                    "media_type": "audio/wav",
                    "data": base64.b64encode(wav).decode(),
                },
            },
        )
        session = self.gateway.session_event()
        self.assertEqual(session["voice"], "me_16k")
        self.assertEqual(session["voices"], ["", "me_16k"])
        self.assertEqual(session["voice_state"], "ready")

    async def test_choosing_a_voice_reopens_the_front_with_it(self) -> None:
        self.gateway.voices = {"nezha": recording(1)}
        first = FakeFront([{"type": "session.updated"}])
        second = FakeFront([{"type": "session.updated"}])
        await self.front_sessions(first, second)
        await self.until(lambda: self.events("front_ready"))
        self.assertEqual(self.references(first), {"max_slice_nums": 1})
        await self.gateway.select_voice("nezha")
        self.assertTrue(first.closed.is_set())
        await self.until(lambda: len(self.events("front_ready")) == 2)
        self.assertIn("reference_audio", self.references(second))
        self.assertEqual(
            [event["state"] for event in self.events("voice")],
            ["ready", "applying", "ready"],
        )

    async def test_voice_the_front_refuses_is_undone(self) -> None:
        self.gateway.voices = {"odd": recording(1)}
        self.gateway.voice = "odd"
        refused = FakeFront(
            [
                {
                    "type": "error",
                    "error": {
                        "message": "invalid session configuration",
                        "param": "session.sglang.reference_audio.data",
                    },
                }
            ]
        )
        await self.front_sessions(refused, FakeFront([{"type": "session.updated"}]))
        await self.until(lambda: self.events("front_ready"))
        failed = self.events("voice")[0]
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(failed["refused"], "odd")
        self.assertEqual(failed["message"], "invalid session configuration")
        self.assertEqual(self.gateway.voice, "")

    async def test_other_front_errors_keep_the_chosen_voice(self) -> None:
        self.gateway.voices = {"odd": recording(1)}
        self.gateway.voice = "odd"
        await self.front_sessions(
            FakeFront(
                [{"type": "error", "error": {"message": "session capacity exhausted"}}]
            )
        )
        await self.until(lambda: self.events("front_event"))
        self.assertEqual(self.gateway.voice, "odd")
        self.assertEqual(self.events("voice"), [])

    async def test_unknown_voice_is_refused(self) -> None:
        with patch.object(server, "FRONT_WS", "ws://front"):
            await self.gateway.select_voice("nobody")
        self.assertIn("no voice 'nobody'", self.events("error")[0]["message"])
        self.assertEqual(self.gateway.voice, "")

    async def test_uploaded_recording_becomes_the_voice(self) -> None:
        with patch.object(server, "FRONT_WS", "ws://front"):
            await self.gateway.add_voice("C:/Users/me/abt.m4a", recording(2))
            await self.gateway.add_voice("long.wav", recording(31))
            await self.gateway.add_voice("eight-bit.wav", recording(1, width=1))
        self.assertEqual(self.gateway.voice, "abt (uploaded)")
        self.assertEqual(list(self.gateway.voices), ["abt (uploaded)"])
        self.assertEqual(
            [event["message"] for event in self.events("error")],
            [
                "voice: the recording lasts 31.0 s; a voice needs more than 0 and at most 30 s",
                "voice: the recording is not 16-bit PCM WAV at 8 to 48 kHz",
            ],
        )

    async def test_voices_come_from_the_voice_folder(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "nezha.wav").write_bytes(recording(1))
            (Path(folder) / "speech.mp3").write_bytes(b"ID3")
            (Path(folder) / "broken.wav").write_bytes(b"RIFF")
            with patch.object(server, "FRONT_VOICE_DIR", folder):
                self.assertEqual(list(server.load_voices()), ["nezha"])
            with patch.object(server, "FRONT_VOICE", str(Path(folder) / "broken.wav")):
                with self.assertRaisesRegex(ValueError, "is not a WAV file"):
                    server.load_voices()

    async def test_voice_sample_goes_only_to_the_client_that_asked(self) -> None:
        self.gateway.voices = {"nezha": recording(1)}
        socket = await self.client({"type": "voice_sample", "voice": "nezha"})
        sample = json.loads(socket.send_text.await_args_list[-1].args[0])
        self.assertEqual(sample["type"], "voice_sample")
        self.assertEqual(base64.b64decode(sample["wav"]), recording(1))
        self.assertEqual(self.events("voice_sample"), [])

    async def test_disconnected_browser_leaves_voice_conversation(self) -> None:
        await self.client({"type": "browser_close"})
        self.old_browser.close.assert_awaited_once()
        self.assertIsNone(self.gateway.tabs)
        self.assertEqual(self.events("browser")[-1]["state"], "disconnected")
        with patch.object(server, "gateway", self.gateway):
            self.gateway.start_text("open the pricing page", server.time.perf_counter())
            await asyncio.wait_for(self.gateway.pending, timeout=5)
        self.assertEqual(self.events("no_browser")[0]["text"], "open the pricing page")
        self.assertEqual(self.events("task"), [])

    async def test_browser_that_goes_away_is_reported(self) -> None:
        await self.gateway.open_browser("chromium", "example.com")
        lost = self.browser.on.call_args.args[1]
        lost(self.browser)
        await self.until(lambda: self.gateway.browser is None)
        self.assertEqual(self.events("browser")[-1]["reason"], "the browser closed")

    async def test_failed_connect_without_a_browser_keeps_the_socket(self) -> None:
        self.gateway.browser = self.gateway.tabs = None
        await self.client(
            {"type": "browser", "engine": "firefox", "address": "about:blank"},
            {"type": "goto", "url": "example.com"},
        )
        self.assertEqual(
            [event["message"] for event in self.events("error")],
            [
                "browser: ValueError: unsupported browser 'firefox'",
                "goto: no browser is connected",
            ],
        )

    async def test_screen_steps_use_the_vision_server(self) -> None:
        with patch.object(server, "VISION_URL", "http://127.0.0.1:28913/v1"):
            for vision, url in (
                (True, "http://127.0.0.1:28913/v1"),
                (False, server.EXECUTOR_URL),
            ):
                self.gateway.task = None
                self.gateway.pending = asyncio.current_task()
                await self.gateway.begin_task("read this page", None, vision=vision)
                self.assertEqual(self.gateway.executor.base_url, url)

    async def test_front_reply_boundaries_reach_the_client(self) -> None:
        front = FakeFront(
            [
                {"type": "session.updated"},
                {"type": "response.created"},
                {"type": "response.output_audio_transcript.delta", "delta": "Sure"},
                {"type": "response.output_audio.delta", "delta": "AAAA"},
                {"type": "response.done"},
            ]
        )
        self.gateway.clients.add(Mock())
        with (
            patch.object(server.websockets, "connect", return_value=front),
            patch.object(server, "FRONT_WS", "ws://front"),
        ):
            loop = asyncio.create_task(self.gateway.front_loop())
            self.addAsyncCleanup(asyncio.gather, loop, return_exceptions=True)
            self.addCleanup(loop.cancel)
            for _ in range(50):
                if len(self.events("front_response")) == 2:
                    break
                await asyncio.sleep(0.02)
        self.assertEqual(
            [
                event["type"]
                for event in (
                    call.args[0] for call in self.gateway.broadcast.await_args_list
                )
            ],
            [
                "front_ready",
                "voice",
                "front_response",
                "front_text",
                "front_audio",
                "front_response",
            ],
        )
        self.assertEqual(
            [event["state"] for event in self.events("front_response")],
            ["created", "done"],
        )

    async def test_events_carry_a_send_time(self) -> None:
        gateway = server.Gateway()
        await gateway.http.aclose()
        client = AsyncMock()
        gateway.clients.add(client)
        with patch.object(server, "DESKTOP", True):
            await gateway.broadcast({"type": "speech_started"})
        sent = json.loads(client.send_text.await_args.args[0])
        self.assertEqual(sent["type"], "speech_started")
        self.assertAlmostEqual(sent["ts"] / 1000, server.time.time(), delta=5)


class SelectOptionTest(unittest.IsolatedAsyncioTestCase):
    async def choose(self, option: str) -> AsyncMock:
        select = AsyncMock()
        select.evaluate.return_value = [
            "Choose a track",
            "Inference",
            "Training",
            "Agents",
        ]
        page = AsyncMock()
        page.evaluate_handle.return_value = Mock(as_element=Mock(return_value=select))
        executor = Executor("", "", Tabs([page]), AsyncMock(), AsyncMock())
        await executor.execute(
            {"action": "select", "x": 500, "y": 400, "option": option}
        )
        return select

    async def test_option_named_with_its_field_is_chosen(self) -> None:
        for option in ("agents", "Track Agents", "Track Agents."):
            select = await self.choose(option)
            select.select_option.assert_awaited_once_with(label="Agents")

    async def test_unknown_or_ambiguous_option_is_refused(self) -> None:
        for option in ("Agent", "Inference or Training"):
            with self.assertRaisesRegex(PlaywrightError, "no option"):
                await self.choose(option)
