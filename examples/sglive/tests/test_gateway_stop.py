"""Regression tests for stopping input before the first browser action, and for what counts as speech."""

import asyncio
import json
import unittest
from array import array
from collections.abc import AsyncIterator
from typing import Literal
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from gateway import router, server
from gateway.executor.executor import ActionPermission
from gateway.executor.tabs import Tabs
from gateway.session import front as session_front
from gateway.session import phrases, routing, speech
from gateway.session.failures import stopped_at
from gateway.session.gateway import Gateway
from gateway.session.memory import EventKind
from gateway.session.progress import TaskProgress
from patching import patch_all, patched


@pytest.mark.parametrize(
    ("allowed", "operation", "expected", "dictating"),
    [
        (True, "bottom", "voxt_captions", False),
        (True, "invalid", None, False),
        (False, "show", None, False),
        (True, "show", None, True),
    ],
)
def test_caption_tool_scope(
    allowed: bool, operation: str, expected: str | None, dictating: bool
) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert any(t["function"]["name"] == "voxt_captions" for t in body["tools"]) == (
            allowed and not dictating
        )
        if allowed and dictating:
            assert "把字幕关了 → dictate" in body["messages"][0]["content"]
        assert "挡住脸了" in body["messages"][-1]["content"]
        call = {
            "function": {"name": "voxt_captions", "arguments": {"operation": operation}}
        }
        return httpx.Response(
            200, json={"choices": [{"message": {"tool_calls": [call]}}]}
        )

    async def run() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            return await router.route_request(
                http,
                "http://model/v1",
                "model",
                "挡住脸了，往下挪吧",
                (
                    ['User: "输入会议纪要"', "  you: type_text 会议纪要"]
                    if dictating
                    else ["Requested Voxt captions: top"]
                ),
                "",
                "",
                allow_captions=allowed,
            )

    if expected:
        assert asyncio.run(run()) == {"action": expected, "operation": operation}
    else:
        with pytest.raises(ValueError):
            asyncio.run(run())


class GatewayStopTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.gateway = Gateway()
        await self.gateway.http.aclose()
        self.page = AsyncMock()
        # Nothing focused: no label, no form, not disabled.
        self.page.evaluate.return_value = ["", False, False]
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

    async def test_transcription_labels_only_nonempty_qwen_vocabulary(self) -> None:
        for model, vocabulary, expected in (
            ("Qwen3-ASR-0.6B", "Chrome, Safari", "Keywords: Chrome, Safari"),
            ("Qwen3-ASR-0.6B", "", None),
            ("whisper-1", "Chrome, Safari", None),
        ):
            with (
                self.subTest(model=model, vocabulary=vocabulary),
                patch.object(speech, "ASR_MODEL", model),
                patch.object(speech, "VOCABULARY", vocabulary),
                patch.object(self.gateway.http, "post") as post,
            ):
                post.return_value = httpx.Response(
                    200,
                    json={"text": "打开 Chrome"},
                    request=httpx.Request("POST", "http://asr"),
                )
                self.assertEqual(
                    await self.gateway.transcribe(bytes(3200)), "打开 Chrome"
                )
                post.assert_awaited_once()
                self.assertEqual(post.await_args.kwargs["data"].get("prompt"), expected)

    async def send(self, event: dict[str, str | int | bool]) -> None:
        socket = AsyncMock()
        socket.headers = {}
        socket.receive.side_effect = [
            {"type": "websocket.receive", "text": json.dumps(event)},
            {"type": "websocket.disconnect"},
        ]
        with (
            patch.object(server, "gateway", self.gateway),
            patched("session", "FRONT_WS", ""),
        ):
            await server.client_socket(socket)

    async def test_only_the_last_browser_leaving_drops_quiet_audio(self) -> None:
        """The next browser's first transcription included quiet audio from the previous visitor."""
        gateway = self.gateway
        first, last = AsyncMock(headers={}), AsyncMock(headers={})
        gateway.clients.add(last)
        quiet = array("h", [100] * 2048).tobytes()
        loud = array("h", [2000] * 2048).tobytes()
        transcribe = AsyncMock(return_value="")
        with (
            patched("session", "DESKTOP", False),
            patched("session", "FRONT_WS", ""),
            patch.object(server, "gateway", gateway),
            patch.object(gateway, "transcribe", transcribe),
        ):
            for client, prefix in ((first, quiet + loud), (last, loud)):
                await gateway.on_mic(quiet)
                client.receive.return_value = {"type": "websocket.disconnect"}
                await server.client_socket(client)
                await gateway.on_mic(loud)
                for _ in range(5):
                    await gateway.on_mic(bytes(4096))
                await gateway.pending
                self.assertTrue(transcribe.await_args.args[0].startswith(prefix))
                transcribe.reset_mock()

    async def test_only_the_last_browser_client_leaving_ends_dictation(self) -> None:
        """A new browser client's first command could be typed into the page."""
        gateway = self.gateway
        router = AsyncMock(return_value={"action": "ignore"})
        leaving_client = AsyncMock(headers={})
        remaining_client = AsyncMock(headers={})
        leaving_client.receive.return_value = {"type": "websocket.disconnect"}
        remaining_client.receive.return_value = {"type": "websocket.disconnect"}
        gateway.clients.add(remaining_client)

        with (
            patch.object(server, "gateway", gateway),
            patched("session", "DESKTOP", False),
            patched("session", "FRONT_WS", ""),
            patch.object(routing, "route_request", router),
            patch.object(
                routing, "answer_when_spoken_to", AsyncMock(return_value=None)
            ),
        ):
            gateway.start_text("Start dictation.", 0.0)
            await gateway.pending
            await server.client_socket(leaving_client)

            gateway.start_text("Still talking.", 0.0)
            await gateway.pending
            self.page.keyboard.type.assert_awaited_once_with("Still talking.")
            router.assert_not_awaited()

            await server.client_socket(remaining_client)
            gateway.start_text("Open settings.", 0.0)
            await gateway.pending

        self.page.keyboard.type.assert_awaited_once_with("Still talking.")
        router.assert_awaited_once()
        self.assertEqual(router.await_args.args[3], "Open settings.")

    async def test_late_transcript_cannot_start_dictation_after_disconnect(
        self,
    ) -> None:
        gateway = self.gateway

        async def transcribe(pcm: bytes) -> str:
            self.started.set()
            await self.resume.wait()
            return "开始听写"

        gateway.transcribe = transcribe
        await self.start_partial_utterance()
        await asyncio.wait_for(self.started.wait(), timeout=2)
        for _ in range(10):
            await gateway.on_mic(bytes(4096))
        self.assertTrue(gateway.utterance_final.is_set())
        self.assertFalse(gateway.speech)
        pending = gateway.pending

        with patched("session", "DESKTOP", False):
            await self.send({"type": "hello"})
        self.resume.set()
        await asyncio.gather(pending, return_exceptions=True)
        self.assertFalse(gateway.dictating)
        self.assertTrue(pending.cancelled())

        gateway.clients.add(AsyncMock())
        self.page.is_closed = Mock(return_value=False)
        gateway.tabs.pages.append(AsyncMock(is_closed=Mock(return_value=False)))
        gateway.start_text("切换到第二个标签页", 0.0)
        await gateway.pending
        self.assertEqual(gateway.tabs.index, 1)
        self.page.keyboard.type.assert_not_awaited()

    async def test_leaving_stops_the_running_task_only_after_unresolved_speech(
        self,
    ) -> None:
        """Speech dropped before its transcript came back could be a stop, and the task kept acting."""
        gateway = self.gateway
        for spoken in (False, True):
            with self.subTest(spoken=spoken):
                gateway.task = running = asyncio.create_task(asyncio.sleep(10))
                self.addCleanup(running.cancel)
                if spoken:
                    await self.start_partial_utterance()
                    for _ in range(10):
                        await gateway.on_mic(bytes(4096))
                    self.assertTrue(gateway.utterance_final.is_set())
                with patched("session", "DESKTOP", False):
                    await self.send({"type": "hello"})
                await asyncio.sleep(0)
                self.assertEqual(running.cancelled(), spoken)
                self.assertIsNone(gateway.pending)

    async def test_dictation_end_reports_new_browser_speech(self) -> None:
        """Both events from the old browser could reset the next utterance."""
        gateway = self.gateway

        async def during_cleanup() -> bool:
            if spoken:
                await gateway.on_mic(array("h", [2000] * 2048).tobytes())
            return False

        with patched("session", "DESKTOP", False):
            gateway.executor = gateway.make_executor(False, gateway.on_executor_event)
            for reason in ("button", "bar", "disconnect"):
                for spoken in (False, True):
                    with (
                        self.subTest(reason=reason, spoken=spoken),
                        patch.object(gateway.executor, "stop_loading", during_cleanup),
                        patch.object(gateway, "start_connecting"),
                    ):
                        gateway.dictating = True
                        if reason == "disconnect":
                            await self.send({"type": "hello"})
                        else:
                            await gateway.stop(reason)
                        off, stopped = gateway.broadcast.await_args_list[-2:]
                        self.assertEqual(off.args[0]["type"], "dictation")
                        self.assertFalse(off.args[0]["on"])
                        self.assertEqual(stopped.args[0]["reason"], reason)
                        for event in (stopped, off):
                            self.assertEqual(
                                event.args[0].get("new_speech"),
                                True if spoken else None,
                            )

    async def test_late_speech_does_not_stop_loading_after_the_task_ends(self) -> None:
        gateway = self.gateway
        gateway.executor = gateway.make_executor(False, gateway.on_executor_event)
        gateway.task = asyncio.create_task(asyncio.sleep(0))
        await gateway.task
        await self.start_partial_utterance()
        for _ in range(10):
            await gateway.on_mic(bytes(4096))
        self.assertTrue(gateway.utterance_final.is_set())
        pending = gateway.pending
        with (
            patched("session", "DESKTOP", False),
            patch.object(gateway.executor, "stop_loading") as stop_loading,
        ):
            await self.send({"type": "hello"})
        await asyncio.gather(pending, return_exceptions=True)
        self.assertTrue(pending.cancelled())
        stop_loading.assert_not_awaited()

    async def test_disconnect_clears_typed_correction_waiting_on_stop_check(
        self,
    ) -> None:
        """A typed correction waiting on a stop check must not leak to the next browser client after disconnect."""
        gateway = self.gateway
        task_done = asyncio.Event()

        async def connect_client() -> tuple[asyncio.Event, asyncio.Task[None]]:
            disconnect = asyncio.Event()
            socket = AsyncMock(headers={})

            async def receive() -> dict[str, str]:
                await disconnect.wait()
                return {"type": "websocket.disconnect"}

            socket.receive.side_effect = receive
            client_task = asyncio.create_task(server.client_socket(socket))
            while socket not in gateway.clients:
                await asyncio.sleep(0)
            return disconnect, client_task

        with (
            patch.object(server, "gateway", gateway),
            patched("session", "DESKTOP", False),
            patched("session", "FRONT_WS", ""),
            patch.object(
                speech,
                "settings",
                speech.settings.model_copy(update={"task_progress": True}),
            ),
        ):
            first_disconnect, first_client = await connect_client()
            gateway.task = asyncio.create_task(task_done.wait())
            gateway.task_progress = TaskProgress()
            await self.start_partial_utterance()
            for _ in range(5):
                await gateway.on_mic(bytes(4096))
            await asyncio.wait_for(self.started.wait(), timeout=2)
            self.assertTrue(gateway.checking_stop)

            pending = gateway.pending
            gateway.start_text("private typed correction", 0.0)
            self.assertEqual(gateway.pending_text, "private typed correction")
            self.assertTrue(gateway.checking_stop)

            task_done.set()
            await gateway.task
            first_disconnect.set()
            await asyncio.wait_for(first_client, timeout=2)

            self.assertIsNone(gateway.pending)
            self.assertIsNone(gateway.pending_asr)
            self.assertFalse(gateway.checking_stop)
            self.assertIsNone(gateway.pending_text)
            self.assertIsNone(gateway.pending_request)
            self.assertIsNone(gateway.utterance_final)
            await asyncio.gather(pending, return_exceptions=True)
            self.assertTrue(pending.cancelled())

            gateway.broadcast.reset_mock()
            second_disconnect, second_client = await connect_client()
            try:
                await gateway.on_mic(array("h", [2000] * 2048).tobytes())
                events = [call.args[0] for call in gateway.broadcast.await_args_list]
                self.assertEqual(events, [{"type": "speech_started"}])
            finally:
                second_disconnect.set()
                await asyncio.wait_for(second_client, timeout=2)

    async def test_disconnect_mid_sentence_clears_early_stop_check_state(
        self,
    ) -> None:
        """Disconnecting mid-sentence after early ASR begins must clear stop-check state while releasing the task."""
        gateway = self.gateway
        task_done = asyncio.Event()
        disconnect = asyncio.Event()
        socket = AsyncMock(headers={})

        async def receive() -> dict[str, str]:
            await disconnect.wait()
            return {"type": "websocket.disconnect"}

        socket.receive.side_effect = receive

        with (
            patch.object(server, "gateway", gateway),
            patched("session", "DESKTOP", False),
            patched("session", "FRONT_WS", ""),
            patch.object(
                speech,
                "settings",
                speech.settings.model_copy(update={"task_progress": True}),
            ),
        ):
            client_task = asyncio.create_task(server.client_socket(socket))
            while socket not in gateway.clients:
                await asyncio.sleep(0)
            gateway.executor = AsyncMock(may_act=ActionPermission())
            gateway.task = asyncio.create_task(task_done.wait())
            gateway.task_progress = TaskProgress()
            try:
                await self.start_partial_utterance()
                await asyncio.wait_for(self.started.wait(), timeout=2)
                self.assertTrue(gateway.speech)
                self.assertTrue(gateway.checking_stop)
                pending = gateway.pending

                disconnect.set()
                await asyncio.wait_for(client_task, timeout=2)

                self.assertFalse(gateway.task.done())
                self.assertTrue(gateway.executor.may_act.is_set())
                self.assertIsNone(gateway.pending)
                self.assertIsNone(gateway.pending_asr)
                self.assertFalse(gateway.checking_stop)
                self.assertIsNone(gateway.pending_text)
                self.assertIsNone(gateway.pending_request)
                self.assertIsNone(gateway.utterance_final)
                await asyncio.gather(pending, return_exceptions=True)
                self.assertTrue(pending.cancelled())
            finally:
                task_done.set()
                await gateway.task

    async def test_stop_marks_the_old_request_before_browser_cleanup(self) -> None:
        """A request that finished during stop_loading was remembered as interrupted."""
        gateway = self.gateway
        gateway.memory.record(EventKind.INSTRUCTION, "Find flights to Paris")
        gateway.task = asyncio.create_task(asyncio.Event().wait())
        gateway.executor = gateway.make_executor(True, gateway.on_executor_event)
        route = AsyncMock(return_value={"action": "look"})

        async def next_request() -> bool:
            gateway.start_text("Check the weather", 0.0)
            await gateway.pending
            return False

        async def answer(task: str) -> str:
            await gateway.on_executor_event({"type": "done", "answer": "Sunny"})
            return "Sunny"

        with (
            patch.object(gateway.executor, "stop_loading", side_effect=next_request),
            patch.object(routing, "route_request", route),
            patch.object(routing.Executor, "run", side_effect=answer),
        ):
            await gateway.stop("button")

        previous = ['User: "Find flights to Paris"', "  (interrupted: button)"]
        self.assertEqual(route.await_args.args[4], previous)
        expected = previous + ['User: "Check the weather"', "  you: done Sunny"]
        self.assertEqual(gateway.memory.lines(), expected)
        gateway.memory.record(EventKind.INSTRUCTION, "Fill the form")
        for step in range(30):
            gateway.memory.record(EventKind.ACTION, f"click field {step}")
        self.assertEqual(gateway.memory.lines()[:4], expected)

    async def test_browser_dictation_ends_before_disconnect_cleanup(self) -> None:
        """A reconnect during browser cleanup could still inherit dictation mode."""
        gateway = self.gateway
        router = AsyncMock(return_value={"action": "ignore"})

        async def reconnect_during_cleanup() -> bool:
            gateway.start_text("Open settings.", 0.0)
            await gateway.pending
            return False

        with (
            patched("session", "DESKTOP", False),
            patch.object(routing, "route_request", router),
            patch.object(
                routing, "answer_when_spoken_to", AsyncMock(return_value=None)
            ),
        ):
            gateway.start_text("Start dictation.", 0.0)
            await gateway.pending
            with patch.object(
                gateway.executor, "stop_loading", side_effect=reconnect_during_cleanup
            ):
                await self.send({"type": "hello"})

        self.page.keyboard.type.assert_not_awaited()
        router.assert_awaited_once()
        self.assertEqual(router.await_args.args[4], [])

    async def test_reconnect_during_speech_cleanup_starts_with_fresh_memory(
        self,
    ) -> None:
        """A new browser saw the previous visitor's words and then lost its own during TTS cleanup."""
        gateway = self.gateway
        gateway.tts = AsyncMock()
        route = AsyncMock(return_value={"action": "look"})

        async def reconnect(reason: str, **options: bool) -> None:
            if reason == "disconnect":
                gateway.start_text("Check the weather", 0.0)
                await gateway.pending
            else:
                pass

        async def answer(task: str) -> str:
            await gateway.on_executor_event({"type": "done", "answer": "Sunny"})
            return "Sunny"

        gateway.tts.cancel.side_effect = reconnect
        with (
            patched("session", "DESKTOP", False),
            patch.object(routing, "route_request", route),
            patch.object(routing.Executor, "run", side_effect=answer),
        ):
            for confirming in (False, True):
                gateway.memory.record(EventKind.INSTRUCTION, "Find flights to Paris")
                if confirming:
                    gateway.task = asyncio.create_task(asyncio.Event().wait())
                    gateway.pending_confirm = asyncio.get_running_loop().create_future()
                else:
                    pass
                await self.send({"type": "hello"})
                route.assert_awaited_once()
                self.assertEqual(route.await_args.args[4], [])
                self.assertEqual(
                    gateway.memory.lines(),
                    ['User: "Check the weather"', "  you: done Sunny"],
                )
                route.reset_mock()

    async def test_latency_summary_preserves_sample_order(self) -> None:
        self.assertIsNone(self.gateway.summary()["route_ms"])
        for value in (15, 2, 8):
            self.gateway.record("route_ms", value)
        self.assertEqual(
            self.gateway.summary()["route_ms"], {"n": 3, "p50": 8, "p90": 15}
        )
        self.gateway.record("route_ms", 5)
        self.assertEqual(
            self.gateway.summary()["route_ms"], {"n": 4, "p50": 6.5, "p90": 15}
        )
        self.assertEqual(self.gateway.samples["route_ms"], [15, 2, 8, 5])

    async def test_session_memory_keeps_no_positions(self) -> None:
        action = {"action": "drag", "x": 1, "y": 2, "to_x": 3, "to_y": 4, "name": "A"}
        await self.gateway.on_executor_event(
            {"type": "action", "model_ms": 1, "prompt_tokens": None, "action": action}
        )
        self.assertEqual(self.gateway.memory.lines(), ["  you: drag A"])

    async def hear_after_text(self, words: str) -> list[dict]:
        """A text is being routed when a sound comes. The events once both are handled."""
        gateway = self.gateway
        gateway.start_text("press enter", 0.0)
        await asyncio.wait_for(self.started.wait(), timeout=5)
        typed = gateway.pending
        loud = array("h", [2000] * 2048).tobytes()
        with patch.object(gateway, "transcribe", AsyncMock(return_value=words)):
            for chunk in [loud, loud] + [bytes(4096)] * 5:
                await gateway.on_mic(chunk)
            self.assertIs(gateway.pending, typed)
            self.assertFalse(typed.done())
            self.resume.set()
            while gateway.pending:
                # The next words may cancel a request that has acted and is only cleaning up.
                done, _ = await asyncio.wait([gateway.pending], timeout=5)
                self.assertTrue(done)
        return [call.args[0] for call in gateway.broadcast.await_args_list]

    async def test_a_sound_does_not_interrupt_a_routing_text(self) -> None:
        """Any sound after Enter used to drop the typed request."""
        events = await self.hear_after_text("")
        self.assertEqual(
            [event for event in events if event["type"] == "ignored"],
            [{"type": "ignored", "text": "", "reason": "no_speech"}],
        )
        self.page.keyboard.press.assert_awaited_once_with("Enter")

    async def test_words_after_a_routing_text_are_heard_after_it(self) -> None:
        events = await self.hear_after_text("换行")
        self.assertEqual([e for e in events if e["type"] == "ignored"], [])
        self.assertEqual(self.page.keyboard.press.await_count, 2)

    async def test_a_sound_leaves_the_pending_follow_up(self) -> None:
        gateway = self.gateway
        running = asyncio.create_task(self.resume.wait())
        gateway.task = running
        try:
            gateway.start_text("press enter", 0.0)
            await asyncio.wait_for(self.started.wait(), timeout=5)
            pending = gateway.pending
            await gateway.on_mic(array("h", [2000] * 2048).tobytes())
            await asyncio.sleep(0.05)
            self.assertIs(gateway.pending, pending)
            self.assertFalse(pending.done() or running.done())
            events = [call.args[0] for call in gateway.broadcast.await_args_list]
            self.assertNotIn("ignored", [event["type"] for event in events])
            self.assertEqual(self.errors(), [])
        finally:
            self.resume.set()
            await running

    async def test_stop_during_routing(self) -> None:
        """A late router response used to press a key after the stop acknowledgement."""
        await self.send({"type": "text", "text": "press enter"})
        await asyncio.wait_for(self.started.wait(), timeout=5)
        request = self.gateway.pending
        await self.gateway.stop("button")
        self.assertTrue(request.cancelled())
        self.resume.set()
        await asyncio.sleep(0)
        self.page.keyboard.press.assert_not_awaited()

    async def test_stop_before_route_starts(self) -> None:
        """A queued command could run after stop, but new commands must still work."""
        await self.send({"type": "text", "text": "全选"})
        await self.gateway.stop("button")
        await self.send({"type": "text", "text": "换行"})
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

    async def test_speech_holds_executor_while_front_audio_send_is_blocked(
        self,
    ) -> None:
        """A blocked voice-front send left the executor free to take another action."""
        gateway = self.gateway
        gateway.executor = routing.Executor(
            "", "local", gateway.tabs, AsyncMock(), AsyncMock()
        )
        gateway.executor.may_act.set()
        gateway.front = AsyncMock()
        send_started = asyncio.Event()
        allow_send = asyncio.Event()

        async def send(message: str) -> None:
            send_started.set()
            await allow_send.wait()

        gateway.front.send.side_effect = send
        pcm = array("h", [2000] * 2048).tobytes()
        audio = asyncio.create_task(gateway.on_mic(pcm))
        try:
            await asyncio.wait_for(send_started.wait(), timeout=5)
            self.assertFalse(gateway.executor.may_act.is_set())
            self.assertEqual(gateway.speech, [pcm])
        finally:
            allow_send.set()
            await audio
        self.assertFalse(gateway.executor.may_act.is_set())
        payload = json.loads(gateway.front.send.await_args.args[0])
        self.assertEqual(payload["type"], "input_audio_buffer.append")
        self.assertEqual(payload["sglang"], {"seq": 0})
        self.assertEqual(gateway.front_seq, 1)

    async def test_silent_audio_is_forwarded_without_holding_executor(self) -> None:
        """Forwarding quiet input must not pause a running task."""
        gateway = self.gateway
        gateway.executor = routing.Executor(
            "", "local", gateway.tabs, AsyncMock(), AsyncMock()
        )
        gateway.executor.may_act.set()
        gateway.front = AsyncMock()
        await gateway.on_mic(bytes(4096))
        self.assertTrue(gateway.executor.may_act.is_set())
        self.assertEqual(gateway.speech, [])
        gateway.front.send.assert_awaited_once()

    async def test_stop_during_blocked_front_send_does_not_restore_speech(self) -> None:
        """An audio send returning after STOP must not recreate the stopped utterance."""
        gateway = self.gateway
        gateway.front = AsyncMock()
        send_started = asyncio.Event()
        allow_send = asyncio.Event()

        async def send(message: str) -> None:
            if json.loads(message)["type"] == "input_audio_buffer.append":
                send_started.set()
                await allow_send.wait()
            else:
                pass

        gateway.front.send.side_effect = send
        audio = asyncio.create_task(gateway.on_mic(array("h", [2000] * 2048).tobytes()))
        try:
            await asyncio.wait_for(send_started.wait(), timeout=5)
            await gateway.stop("button")
        finally:
            allow_send.set()
            await audio
        self.assertEqual(gateway.speech, [])
        self.assertIsNone(gateway.pending)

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

    def slow_to_end(self, ended: asyncio.Event) -> asyncio.Task[None]:
        """A task whose cancellation takes a while, like a held button or the paste grace of a typed text."""

        async def holding() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                for _ in range(5):
                    await asyncio.sleep(0)
                ended.set()

        return asyncio.create_task(holding())

    async def test_a_burst_of_physical_input_stops_once(self) -> None:
        """A busy loop ran a burst of hook callbacks before the first stop began; every further stop reported
        stopped while the task was still ending."""
        ended = asyncio.Event()
        stopped: list[tuple[str, bool]] = []

        async def broadcast(event: dict) -> None:
            if event["type"] == "stopped":
                stopped.append((event["reason"], ended.is_set()))
            else:
                pass

        self.gateway.broadcast = broadcast
        self.gateway.task = self.slow_to_end(ended)
        await asyncio.sleep(0)
        for _ in range(5):
            self.gateway.on_input(False)
        await asyncio.wait_for(ended.wait(), timeout=5)
        for _ in range(20):
            await asyncio.sleep(0)
        self.assertEqual(stopped, [("user input", True)])

    async def test_escape_in_a_burst_still_reports_the_key(self) -> None:
        """One stop covers a burst; with an Escape in it, the client is told the stop key was pressed."""
        reasons: list[str] = []

        async def broadcast(event: dict) -> None:
            if event["type"] == "stopped":
                reasons.append(event["reason"])
            else:
                pass

        ended = asyncio.Event()
        self.gateway.broadcast = broadcast
        self.gateway.task = self.slow_to_end(ended)
        await asyncio.sleep(0)
        self.gateway.on_input(False)
        self.gateway.on_input(True)
        self.gateway.on_input(False)
        await asyncio.wait_for(ended.wait(), timeout=5)
        for _ in range(20):
            await asyncio.sleep(0)
        self.assertEqual(reasons, ["key"])

    async def test_input_during_a_stop_still_stops_the_next_task(self) -> None:
        ended = asyncio.Event()
        self.gateway.task = self.slow_to_end(ended)
        await asyncio.sleep(0)
        self.gateway.on_input(False)
        await asyncio.sleep(0)
        # The first stop has begun and is waiting for the old task; the user starts something new and taps.
        follow_up = self.gateway.task = self.slow_to_end(asyncio.Event())
        self.gateway.on_input(False)
        await asyncio.wait_for(ended.wait(), timeout=5)
        await asyncio.wait([follow_up], timeout=5)
        self.assertTrue(follow_up.cancelled())

    async def test_a_stop_cancelled_before_it_began_does_not_block_the_next(
        self,
    ) -> None:
        """Only loop shutdown cancels a queued stop before it begins; the finished task it leaves must not block later input."""
        self.gateway.task = self.slow_to_end(asyncio.Event())
        self.gateway.on_input(False)
        queued = self.gateway.input_stop
        self.assertIsNotNone(queued)
        queued.cancel()
        await asyncio.gather(queued, return_exceptions=True)
        self.gateway.on_input(False)
        self.assertIsNot(self.gateway.input_stop, queued)
        self.assertIsNotNone(self.gateway.input_stop)
        await self.gateway.input_stop
        self.assertIsNone(self.gateway.task)

    def cleaning_task(
        self, cleaning: asyncio.Event, release: asyncio.Event, *, fail: bool = False
    ) -> asyncio.Task[None]:
        """A task that stays in its cleanup until released, like one releasing a held button."""

        async def holding() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await release.wait()
                if fail:
                    raise RuntimeError("cleanup failed")
                else:
                    pass

        return asyncio.create_task(holding())

    async def test_escape_during_cleanup_reports_once_after_the_task_ends(
        self,
    ) -> None:
        """Escape while the stopped task was still releasing a button reported stopped at once, then the first stop
        reported again."""
        gateway = self.gateway
        for presses, fail in ((1, False), (3, True)):
            with self.subTest(presses=presses, fail=fail):
                gateway.broadcast.reset_mock()
                cleaning, release = asyncio.Event(), asyncio.Event()
                task = gateway.task = self.cleaning_task(cleaning, release, fail=fail)
                await asyncio.sleep(0)
                gateway.on_input(False)
                first = gateway.input_stop
                await asyncio.wait_for(cleaning.wait(), timeout=5)
                escapes = []
                for _ in range(presses):
                    gateway.on_input(True)
                    escapes.append(gateway.input_stop)
                    for _ in range(5):
                        await asyncio.sleep(0)
                gateway.broadcast.assert_not_awaited()
                release.set()
                await asyncio.wait_for(asyncio.gather(first, *escapes), timeout=5)
                if fail:
                    self.assertIsInstance(task.exception(), RuntimeError)
                else:
                    self.assertTrue(task.cancelled())
                gateway.broadcast.assert_awaited_once()
                stopped = gateway.broadcast.await_args.args[0]
                self.assertEqual(
                    (stopped["type"], stopped["reason"]), ("stopped", "key")
                )

    async def test_escape_during_cleanup_still_stops_new_work_at_once(self) -> None:
        """A task started while the previous one was still cleaning up must not wait for that cleanup to be stopped."""
        gateway = self.gateway
        cleaning, release = asyncio.Event(), asyncio.Event()
        gateway.task = self.cleaning_task(cleaning, release)
        await asyncio.sleep(0)
        gateway.on_input(False)
        first = gateway.input_stop
        await asyncio.wait_for(cleaning.wait(), timeout=5)
        follow_up = gateway.task = self.slow_to_end(asyncio.Event())
        await asyncio.sleep(0)
        gateway.on_input(True)
        second = gateway.input_stop
        try:
            await asyncio.wait([follow_up], timeout=5)
            self.assertTrue(follow_up.cancelled())
            self.assertFalse(first.done())
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=5)

    async def test_escape_during_cleanup_still_drops_new_speech(self) -> None:
        gateway = self.gateway
        cleaning, release = asyncio.Event(), asyncio.Event()
        gateway.task = self.cleaning_task(cleaning, release)
        await asyncio.sleep(0)
        gateway.on_input(False)
        first = gateway.input_stop
        await asyncio.wait_for(cleaning.wait(), timeout=5)
        gateway.speech.append(bytes(640))
        gateway.on_input(True)
        second = gateway.input_stop
        try:
            await asyncio.sleep(0)
            self.assertFalse(gateway.speech)
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=5)

    async def test_escape_during_cleanup_still_silences_a_new_reply(self) -> None:
        """Escape during the cleanup only waited, so a reply that began meanwhile kept talking."""
        gateway = self.gateway
        gateway.tts = AsyncMock()
        cleaning, release = asyncio.Event(), asyncio.Event()
        gateway.task = self.cleaning_task(cleaning, release)
        await asyncio.sleep(0)
        gateway.on_input(False)
        first = gateway.input_stop
        await asyncio.wait_for(cleaning.wait(), timeout=5)
        gateway.tts.cancel.reset_mock()
        gateway.on_input(True)
        second = gateway.input_stop
        try:
            for _ in range(5):
                await asyncio.sleep(0)
            gateway.tts.cancel.assert_awaited_once()
            self.assertEqual(gateway.tts.cancel.await_args.args[0], "key")
            gateway.broadcast.assert_not_awaited()
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=5)
        gateway.broadcast.assert_awaited_once()
        self.assertEqual(gateway.broadcast.await_args.args[0]["reason"], "key")

    async def test_escape_slower_than_the_first_stop_reports_nothing_more(
        self,
    ) -> None:
        gateway = self.gateway
        audio = asyncio.Event()

        async def cancel_audio(reason: str, **options: bool) -> None:
            if reason == "key":
                await audio.wait()
            else:
                pass

        gateway.tts = AsyncMock()
        gateway.tts.cancel.side_effect = cancel_audio
        cleaning, release = asyncio.Event(), asyncio.Event()
        gateway.task = self.cleaning_task(cleaning, release)
        await asyncio.sleep(0)
        gateway.on_input(False)
        first = gateway.input_stop
        await asyncio.wait_for(cleaning.wait(), timeout=5)
        gateway.on_input(True)
        second = gateway.input_stop
        try:
            await asyncio.sleep(0)
            release.set()
            await asyncio.wait_for(first, timeout=5)
            gateway.broadcast.assert_awaited_once()
            self.assertEqual(gateway.broadcast.await_args.args[0]["reason"], "key")
        finally:
            release.set()
            audio.set()
            await asyncio.wait_for(second, timeout=5)
        gateway.broadcast.assert_awaited_once()

    async def test_escape_during_disconnect_cleanup_keeps_its_reason(self) -> None:
        gateway = self.gateway
        cleaning, release = asyncio.Event(), asyncio.Event()
        gateway.task = self.cleaning_task(cleaning, release)
        await asyncio.sleep(0)
        first = asyncio.create_task(gateway.stop("disconnect"))
        await asyncio.wait_for(cleaning.wait(), timeout=5)
        gateway.on_input(True)
        second = gateway.input_stop
        try:
            for _ in range(5):
                await asyncio.sleep(0)
            self.assertFalse(second.done())
            gateway.broadcast.assert_not_awaited()
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=5)
        gateway.broadcast.assert_awaited_once()
        self.assertEqual(gateway.broadcast.await_args.args[0]["reason"], "disconnect")

    async def test_voice_stop_never_awaits_itself(self) -> None:
        await self.send({"type": "text", "text": "停下来"})
        await asyncio.wait_for(self.gateway.pending, timeout=5)
        self.assertIsNone(self.gateway.pending)
        self.assertEqual(self.gateway.broadcast.await_args.args[0]["type"], "stopped")
        self.page.keyboard.press.assert_not_awaited()

    async def test_stop_drops_in_flight_audio_and_transcript(self) -> None:
        """Late chunks could restart playback or display stale captions after a stop."""

        async def messages() -> AsyncIterator[str]:
            yield '{"type":"session.updated"}'
            yield '{"type":"response.created","response":{"id":"A"}}'
            yield '{"type":"response.output_audio.delta","response_id":"A","delta":"first"}'
            yield '{"type":"response.output_audio_transcript.delta","response_id":"A","delta":"first caption"}'
            yield '{"type":"response.done","response":{"id":"previous"}}'
            await self.gateway.stop("voice")
            yield '{"type":"response.output_audio.delta","response_id":"A","delta":"late"}'
            yield '{"type":"response.output_audio_transcript.delta","response_id":"A","delta":"late caption"}'
            yield '{"type":"response.done","response":{"id":"A","status":"cancelled"}}'
            yield '{"type":"response.created","response":{"id":"B"}}'
            yield '{"type":"response.output_audio.delta","response_id":"B","delta":"next"}'
            yield '{"type":"response.output_audio_transcript.delta","response_id":"A","delta":"another late caption"}'
            yield '{"type":"response.output_audio_transcript.delta","response_id":"B","delta":"next caption"}'
            yield '{"type":"response.output_audio.delta","delta":"untagged"}'
            yield '{"type":"response.output_audio_transcript.delta","delta":"untagged caption"}'
            raise asyncio.CancelledError

        self.assertEqual(
            await self.forwarded_audio(messages()), ["first", "next", "untagged"]
        )
        self.assertEqual(
            [
                call.args[0]["text"]
                for call in self.gateway.broadcast.await_args_list
                if call.args[0]["type"] == "front_text"
            ],
            ["first caption", "next caption", "untagged caption"],
        )

    async def test_stop_before_response_created(self) -> None:
        """Only the delayed reply is muted, even when its audio spans several chunks."""

        async def messages() -> AsyncIterator[str]:
            yield '{"type":"session.updated"}'
            await self.gateway.stop("voice")
            await self.gateway.on_mic(bytes(4096))
            yield '{"type":"response.created","response":{"id":"A"}}'
            for _ in range(3):
                yield '{"type":"response.output_audio.delta","response_id":"A","delta":"late"}'
            yield '{"type":"response.done","response":{"id":"A"}}'
            yield '{"type":"response.created","response":{"id":"B"}}'
            yield '{"type":"response.output_audio.delta","response_id":"B","delta":"next"}'
            raise asyncio.CancelledError

        self.assertEqual(await self.forwarded_audio(messages()), ["next"])

    async def test_new_input_after_idle_stop(self) -> None:
        """A stop while idle must not suppress the next spoken or typed turn."""

        async def messages() -> AsyncIterator[str]:
            yield '{"type":"session.updated"}'
            await self.gateway.stop("button")
            await self.gateway.on_mic(array("h", [3000] * 2048).tobytes())
            yield '{"type":"response.created","response":{"id":"A"}}'
            yield '{"type":"response.output_audio.delta","response_id":"A","delta":"spoken"}'
            yield '{"type":"response.done","response":{"id":"A"}}'
            await self.gateway.stop("button")
            self.gateway.start_text("press enter", 0.0)
            yield '{"type":"response.created","response":{"id":"B"}}'
            yield '{"type":"response.output_audio.delta","response_id":"B","delta":"typed"}'
            await self.gateway.stop("button")
            raise asyncio.CancelledError

        self.assertEqual(await self.forwarded_audio(messages()), ["spoken", "typed"])

    async def test_repeated_stops_keep_cancelled_ids(self) -> None:
        async def messages() -> AsyncIterator[str]:
            yield '{"type":"session.updated"}'
            yield '{"type":"response.created","response":{"id":"A"}}'
            await self.gateway.stop("button")
            yield '{"type":"response.done","response":{"id":"A"}}'
            await self.gateway.stop("button")
            yield '{"type":"response.output_audio.delta","response_id":"A","delta":"late"}'
            await self.gateway.on_mic(array("h", [3000] * 2048).tobytes())
            yield '{"type":"response.created","response":{"id":"B"}}'
            await self.gateway.stop("button")
            yield '{"type":"response.output_audio.delta","response_id":"A","delta":"older"}'
            yield '{"type":"response.output_audio.delta","response_id":"B","delta":"late"}'
            raise asyncio.CancelledError

        self.assertEqual(await self.forwarded_audio(messages()), [])

    async def test_cancel_history_evicts_only_the_oldest_response(self) -> None:
        async def messages() -> AsyncIterator[str]:
            yield '{"type":"session.updated"}'
            for index in range(session_front.MAX_CANCELLED_RESPONSES + 1):
                yield json.dumps(
                    {"type": "response.created", "response": {"id": str(index)}}
                )
                await self.gateway.stop("button")
            await self.gateway.stop("button")
            yield '{"type":"response.output_audio.delta","response_id":"0","delta":"evicted"}'
            yield '{"type":"response.output_audio.delta","response_id":"1","delta":"retained"}'
            raise asyncio.CancelledError

        self.assertEqual(await self.forwarded_audio(messages()), ["evicted"])

    async def forwarded_audio(self, messages: AsyncIterator[str]) -> list[str]:
        self.gateway.clients.add(AsyncMock())
        with patch.object(session_front.websockets, "connect") as connect:
            front = connect.return_value.__aenter__.return_value
            front.__aiter__.side_effect = lambda: messages
            with self.assertRaises(asyncio.CancelledError):
                await self.gateway.front_loop()

        events = [call.args[0] for call in self.gateway.broadcast.await_args_list]
        return [event["pcm"] for event in events if event["type"] == "front_audio"]

    async def start_partial_utterance(self) -> None:
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        for _ in range(2):
            await self.gateway.on_mic(bytes(4096))
        await asyncio.sleep(0)
        self.assertFalse(self.gateway.utterance_final.is_set())

    def errors(self) -> list[dict]:
        return [
            call.args[0]
            for call in self.gateway.broadcast.await_args_list
            if call.args[0]["type"] == "error"
        ]

    def final_captions(self) -> list[dict]:
        return [
            event
            for call in self.gateway.broadcast.await_args_list
            if (event := call.args[0])["type"] == "user_text" and not event["partial"]
        ]

    async def test_button_stop_keeps_only_finished_speech(self) -> None:
        """Stop lost a complete sentence if ASR finished before silence but routing was slow."""
        gateway = self.gateway

        async def route(*args, **kwargs):
            self.started.set()
            await asyncio.Future()

        loud = array("h", [2000] * 2048).tobytes()
        with (
            patched("session", "SPECULATE", False),
            patch.object(routing, "route_request", route),
            patch.object(
                gateway,
                "transcribe",
                side_effect=["Still", "Discard", "Read this.", "Next."],
            ),
        ):
            for case in ("speaking", "discard", "early", "late"):
                self.started.clear()
                if case == "late":
                    for chunk in [loud] + [bytes(4096)] * 5:
                        await gateway.on_mic(chunk)
                else:
                    await self.start_partial_utterance()
                await asyncio.wait_for(self.started.wait(), 2)
                if case in ("early", "discard"):
                    for _ in range(3):
                        await gateway.on_mic(bytes(4096))
                if case == "discard":
                    await gateway.discard_speech(is_recognizing_discarded=True)
                elif case == "early":
                    self.assertEqual(self.final_captions()[-1]["text"], "Read this.")
                else:
                    pass
                await gateway.stop("button")
                await gateway.stop("button")
        finals = self.final_captions()
        self.assertEqual(
            [e["text"] for e in finals], ["Discard", "Read this.", "Next."]
        )
        withdrawn = [
            call.args[0]["discarded_caption_id"]
            for call in gateway.broadcast.await_args_list
            if "discarded_caption_id" in call.args[0]
        ]
        self.assertEqual(withdrawn, [finals[0]["caption_id"]])
        self.assertEqual(len({e["caption_id"] for e in finals}), 3)

    async def test_stop_mid_continuation_keeps_completed_words(self) -> None:
        """Stopping a continuation lost the finished words when ASR beat the endpoint."""
        gateway = self.gateway
        first = "Read the title."
        second = "Then read the date."
        joined = f"{first} {second}"

        with (
            patched("session", "SPECULATE", False),
            patch.object(gateway, "start_connecting"),
            patch.object(
                gateway,
                "transcribe",
                side_effect=[first, second, joined, "And", joined + " And", "Next."],
            ) as transcribe,
        ):
            for finished in (True, True, False, True):
                self.started.clear()
                await self.start_partial_utterance()
                await asyncio.wait_for(self.started.wait(), 2)
                if finished:
                    for _ in range(3):
                        await gateway.on_mic(bytes(4096))
                else:
                    await gateway.stop("button")
                    await gateway.stop("button")
            await gateway.stop("bar")
        finals = self.final_captions()
        self.assertEqual(transcribe.await_count, 6)
        self.assertEqual([event["text"] for event in finals], [first, joined, "Next."])
        self.assertEqual(finals[0]["caption_id"], finals[1]["caption_id"])
        self.assertNotEqual(finals[1]["caption_id"], finals[2]["caption_id"])

    async def test_carried_caption_keeps_the_id_of_the_interrupted_route(self) -> None:
        gateway = self.gateway
        routing_started = asyncio.Event()

        async def route(*args, **kwargs):
            if not routing_started.is_set():
                routing_started.set()
                await asyncio.Future()
            return {"action": "ignore"}

        loud = array("h", [2000] * 2048).tobytes()
        with (
            patched("session", "SPECULATE", False),
            patch.object(gateway, "transcribe", AsyncMock(return_value="Scroll down.")),
            patch.object(routing, "route_request", route),
            patch.object(
                routing, "answer_when_spoken_to", AsyncMock(return_value=None)
            ),
        ):
            # A finishes ASR after the endpoint. B carries A. C repeats the same request independently.
            for i in range(3):
                for chunk in [loud] + [bytes(4096)] * 5:
                    await gateway.on_mic(chunk)
                if i == 0:
                    await asyncio.wait_for(routing_started.wait(), 2)
                else:
                    await asyncio.wait_for(gateway.pending, 2)
        ids = [
            event["caption_id"]
            for call in gateway.broadcast.await_args_list
            if (event := call.args[0])["type"] == "user_text" and not event["partial"]
        ]
        self.assertEqual(len(ids), 3)
        self.assertEqual(ids[0], ids[1])
        self.assertNotEqual(ids[1], ids[2])

    async def test_lost_verdict_withdraws_only_its_caption(self) -> None:
        """Words the running task could not judge left a permanent line after silence."""
        gateway = self.gateway
        gateway.task_words = ["Read the page."]
        gateway.task = asyncio.create_task(self.resume.wait())
        self.addCleanup(gateway.task.cancel)
        with (
            patched("session", "SPECULATE", False),
            patch.object(gateway, "start_connecting"),
            patch.object(gateway, "transcribe", return_value="Read the title."),
            patch.object(
                routing, "judge_for_task", side_effect=httpx.ReadTimeout("late")
            ),
        ):
            await self.start_partial_utterance()
            for _ in range(3):
                await gateway.on_mic(bytes(4096))
            await asyncio.wait_for(gateway.pending, 2)
        self.assertFalse(gateway.task.done())
        [caption] = self.final_captions()
        gateway.broadcast.assert_any_await(
            {
                "type": "ignored",
                "reason": "not_heard",
                "text": "",
                "discarded_caption_id": caption["caption_id"],
            }
        )

    async def test_resumed_speech_cannot_finish_the_previous_partial(self) -> None:
        """Stopping before the new recognition finished kept the words from a short pause."""
        with (
            patched("session", "SPECULATE", False),
            patch.object(self.gateway, "start_connecting"),
            patch.object(self.gateway, "transcribe", return_value="Read the"),
        ):
            await self.start_partial_utterance()
            await asyncio.wait_for(self.started.wait(), 2)
            for chunk in [array("h", [2000] * 2048).tobytes()] + [bytes(4096)] * 5:
                await self.gateway.on_mic(chunk)
            await self.gateway.stop("button")
        self.assertFalse(self.final_captions())

    async def test_resuming_speech_discards_a_partial_transcription_error(self) -> None:
        transcribe = AsyncMock(side_effect=[httpx.ReadTimeout("early ASR"), "换行"])
        with patch.object(self.gateway, "transcribe", transcribe):
            await self.start_partial_utterance()
            transcribe.assert_awaited_once()
            await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
            for _ in range(5):
                await self.gateway.on_mic(bytes(4096))
            await asyncio.wait_for(self.gateway.pending, timeout=5)
        self.assertEqual(self.errors(), [])
        self.page.keyboard.press.assert_awaited_once_with("Enter")

    async def test_partial_route_error_waits_for_final_silence(self) -> None:
        route = AsyncMock(side_effect=httpx.ReadTimeout("routing"))
        with (
            patch.object(
                self.gateway, "transcribe", AsyncMock(return_value="press enter")
            ),
            patch.object(routing, "route_request", route),
        ):
            await self.start_partial_utterance()
            route.assert_awaited_once()
            self.assertEqual(self.errors(), [])
            pending = self.gateway.pending
            for _ in range(3):
                await self.gateway.on_mic(bytes(4096))
            await asyncio.wait_for(pending, timeout=5)
        self.assertEqual(
            self.errors(),
            [
                {
                    "type": "error",
                    "message": "ReadTimeout: routing",
                    "code": "model",
                    "terminal": True,
                }
            ],
        )
        self.assertIsNone(self.gateway.pending)

    async def test_stop_discards_a_late_partial_error(self) -> None:
        async def transcribe(pcm: bytes) -> str:
            self.started.set()
            try:
                await self.resume.wait()
            except asyncio.CancelledError:
                raise httpx.ReadError("stream closed")
            return "press enter"

        with patch.object(self.gateway, "transcribe", transcribe):
            await self.start_partial_utterance()
            await asyncio.wait_for(self.started.wait(), timeout=5)
            await asyncio.wait_for(self.gateway.stop("button"), timeout=5)
        self.assertEqual(self.errors(), [])
        self.assertEqual(self.gateway.broadcast.await_args.args[0]["type"], "stopped")

    async def test_stop_discards_a_late_final_route_error(self) -> None:
        """A router can report a closed stream when a stop cancels the final transcript."""

        async def route(request: httpx.Request) -> httpx.Response:
            self.started.set()
            try:
                await self.resume.wait()
            except asyncio.CancelledError:
                raise httpx.ReadError("stream closed", request=request)
            else:
                self.fail("The router was not cancelled")

        async with httpx.AsyncClient(transport=httpx.MockTransport(route)) as client:
            with (
                patch.object(self.gateway, "http", client),
                patch.object(
                    self.gateway, "transcribe", AsyncMock(return_value="press enter")
                ),
            ):
                await self.start_partial_utterance()
                await asyncio.wait_for(self.started.wait(), timeout=5)
                for _ in range(3):
                    await self.gateway.on_mic(bytes(4096))
                self.assertTrue(self.gateway.utterance_final.is_set())
                await asyncio.wait_for(self.gateway.stop("button"), timeout=5)
        self.assertEqual(self.errors(), [])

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

    async def test_only_the_last_browser_disconnect_declines_confirmation(self) -> None:
        gateway = self.gateway
        browser = AsyncMock(headers={})
        browser.receive.return_value = {"type": "websocket.disconnect"}
        gateway.clients.add(browser)
        with (
            patch.object(server, "gateway", gateway),
            patched("session", "DESKTOP", False),
            patched("session", "FRONT_WS", ""),
        ):
            answer = asyncio.create_task(gateway.ask_confirm({"action": "click"}))
            await asyncio.sleep(0)
            await self.send({"type": "hello"})
            self.assertFalse(answer.done())
            await server.client_socket(browser)
            await asyncio.sleep(0)
            self.assertTrue(answer.done())
            self.assertFalse(await answer)
            self.assertIsNone(gateway.pending_confirm)

    async def test_late_confirmation_without_a_browser_is_declined(self) -> None:
        with patched("session", "DESKTOP", False):
            answer = asyncio.create_task(self.gateway.ask_confirm({"action": "click"}))
            await asyncio.sleep(0)
            self.assertIsNone(self.gateway.pending_confirm)
            self.assertFalse(await answer)
            self.gateway.broadcast.assert_not_awaited()

    async def test_click_on_a_stopped_confirmation(self) -> None:
        """In browser mode a click on a confirmation that a stop had declined approved the next one."""
        self.gateway.clients.add(AsyncMock())
        first = asyncio.create_task(self.gateway.ask_confirm({"action": "click"}))
        await asyncio.sleep(0)
        await self.gateway.stop("button")
        self.assertFalse(await first)
        second = asyncio.create_task(self.gateway.ask_confirm({"action": "click"}))
        await asyncio.sleep(0)
        await self.send({"type": "confirm", "id": 1, "ok": True})
        await asyncio.sleep(0)
        self.assertFalse(second.done())
        await self.send({"type": "confirm", "id": 2, "ok": True})
        self.assertTrue(await second)


class CarriedUtteranceTest(unittest.IsolatedAsyncioTestCase):
    async def test_new_sound_keeps_an_utterance_still_being_transcribed(self) -> None:
        """A cough during transcription used to drop the sentence before it."""
        gateway = Gateway()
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
            for _ in range(3):
                await asyncio.sleep(0)
            self.assertGreater(max(heard), first + len(loud))
            self.assertFalse(
                any(
                    call.args[0]["type"] == "ignored"
                    for call in gateway.broadcast.await_args_list
                )
            )
            await gateway.stop("button")
            self.assertEqual(gateway.pending_audio, b"")
            release.set()


def test_vocabulary_read_back_is_dropped(monkeypatch) -> None:
    patch_all(
        monkeypatch,
        "session",
        "VOCABULARY",
        "SGLang, vLLM, Slay the Spire 2, Steam, Safari",
    )
    assert phrases.only_vocabulary("SGLang, vLLM, Slay the Spire 2, Steam, Safari.")
    assert phrases.only_vocabulary("SGLang, vLLM.")
    assert not phrases.only_vocabulary("SGLang, vLLM, press Enter.")
    assert not phrases.only_vocabulary("Open Slay the Spire 2.")
    assert not phrases.only_vocabulary("打开 Safari，搜索 SGLang，然后点第一个结果")


def test_labeled_vocabulary_echo(monkeypatch) -> None:
    patch_all(monkeypatch, "session", "VOCABULARY", "SGLang, SGLive, vLLM")
    assert phrases.only_vocabulary("Keywords: SGLang, SGLive, vLLM")
    assert phrases.only_vocabulary("keywords：SGLang、SGLive、vLLM。")
    assert not phrases.only_vocabulary("Keywords: SGLang, SGLive, vLLM，停。")
    assert not phrases.only_vocabulary("SGLang")


def test_stop_phrases_stop_the_agent() -> None:
    for text in (
        "Okay, stop playing for me.",
        "Stop playing.",
        "停",
        "听。",
        "听一下。",
        "听，听一下",
        "别玩了",
        "先停一下",
        "Open the next level. Stop.",
        "Okay, stop.",
        "please stop",
        "Stop it!",
        "Stop now.",
        "请stop it！",
        "Stop please.",
        "Stop, please.",
        "Stop,please!",
        "Stop，please.",
        "Stop playing, please.",
        "好，停",
        "好的，停",
        "好的，停下",
        "好的，停止",
        "停住",
        "停住！",
        "对，停下",
        "对对，停",
        "你们俩都停下",
        "你们都停住",
        "都停下",
        "两个都停",
        "大家停一下",
        "快停下",
        "全部停止",
        "立即停止",
        "马上停",
        "赶快停下",
        "停吧",
        "停手！",
        "住手！",
        "别点了",
        "不要按了",
        "不对，停下",
        "不是，停一下",
        "好了，停下",
        "行了，别玩了",
        "够了，停",
        "停下來",
        "別動",
        "馬上停",
        "趕快停",
        "別點了",
        "別玩了",
        "聽。",
        "聽一下。",
        "不對，停",
        "哎，停一下",
        "No, stop.",
        "SGLive, stop.",
        "S G Live stop",
        "小助手，停。",
        "小助手停一下",
        "Nora, I left your lunch in the fridge. SGLive, stop.",
        "Nora, I left your lunch in the fridge, SGLive stop",
        "Nora, I left your lunch in the fridge. SGLive. Stop.",
        "妈，你们先吃吧，不用等我，小助手，停。",
        "你们先吃吧。小助手，先停一下！",
        "停下来",
        "停下来。",
        "停下来吧",
        "急停",
        "急停！",
        "快停下来",
        "快急停",
        "馬上停下來",
        "你们都停下来",
        "好了停下来",
        "好的，停下来",
        "请停下来",
        "停下来停下来",
        "停下来，停下来",
        "先停一下，停下来",
        "继续。停下来。",
        "不。停下来。",
        "小助手，停下来",
        "小助手，急停",
        "Stop it",
        "STOP NOW",
        "Stop it now!",
        "OK, stop it",
        "Okay, stop now.",
        "No, stop it.",
        "stop it please",
        "Stop now, please.",
        "Stop it, stop it!",
        # "Wait" leads a stop as 等等 does in Chinese.
        "Wait, stop!",
        "Wait wait, stop it.",
        "Keep going. Stop it.",
        "Don't. Stop it.",
        "Don't. Stop now.",
        "SGLive, stop it.",
        "S G Live, stop now.",
        "急停急停",
        "stop it stop it",
        "紧急停止",
        "緊急停下",
        "急停下来",
        # 请 is a filler like "please", so it goes before any of these phrases.
        "请停",
        "请先停一下",
        "请住手",
    ):
        assert phrases.is_stop(text), text
    for text in (
        "听歌",
        "听一下这首歌",
        "打开第一首歌。听一下。",
        "Go to the next level.",
        "停止播放音乐",
        "不要停，继续玩",
        "Don't stop playing",
        "Stop playing music",
        "Search for how to stop itching.",
        "What a pitstop it was.",
        "Why did the bus stop nowhere near the hotel?",
        "Stop, please play music.",
        "输入停一下",
        "停。改搜 vLLM。",
        "等一下。先打开设置。",
        "Wait, stop the music",
        "Wait.",
        "Stop. Open Safari instead.",
        "对，继续",
        "好的，别停",
        "好的，继续",
        "让音乐停下",
        "别停住",
        "不要都停下",
        "停住以后往左跳",
        "对，停止播放音乐",
        "输入停住",
        "不对",
        "够了",
        "马上停止播放音乐",
        "别点了保存以后再点",
        "别点第一个，点第二个",
        "写住手两个字",
        "聽歌",
        "別點第一個，點第二個",
        "停手以后告诉我",
        "No, stop the music",
        "SGLive, stop clicking the blue button. Use red instead.",
        "SGLive, stop. Use red instead.",
        "Nora, I am late. SGLive, stop clicking the blue button",
        "小助手，停止播放音乐",
        "小助手，别点第一个，点第二个",
        "SGLive, don't stop",
        "Search for SGLive stop",
        "The bus to SGLive stop.",
        "Nora, tell the kids to stop.",
        "I told him he should stop, so he did",
        "Nora, the bus did not stop.",
        "妈，你让他停，别玩了行不行",
        # 急停, 停下来 and "stop it|now" in a longer sentence are left to the model.
        "不要停下来",
        "不要停下来，继续玩",
        "好的，别停下来",
        "不用停下来",
        "不要急停",
        "不要停下來",
        "让音乐停下来",
        "视频怎么停下来",
        "停下来以后往左跳",
        "输入停下来",
        "按一下急停按钮",
        "写急停两个字",
        "停下来。改搜 vLLM。",
        "小助手，别停下来",
        "小助手，让音乐停下来",
        "小助手，你听得见吗，先停下来",
        "不，停下来",
        "别，停下来",
        "Don't stop it",
        "Never stop it.",
        "Please don't stop now",
        "Search for how to stop it",
        "Make it stop now",
        "Can you stop it from playing?",
        "I can't stop now, keep going",
        "Stop now and open Safari",
        "Stop it. Open Safari instead.",
        "Don't, stop now.",
        "SGLive, don't stop now",
        "SGLive, stop it from playing",
        "别急停",
        "不要紧急停止",
        "请别停下来",
        "请不要停",
    ):
        assert not phrases.is_stop(text), text


# A recognizer drops the spoken pause: "别，停下来" and "别停下来" both arrive as "别停下来。", and "Don't. Stop now." arrives
# as "Don't stop now.". The words alone cannot tell the two apart, so these are left to the model. The punctuated cases
# above only cover text that still has its pause.
@pytest.mark.parametrize(
    "transcript",
    [
        "别停下来。",
        "別停下來。",
        "不要停下来。",
        "Don't stop now.",
        "Do not stop now.",
        "Do not stop it.",
    ],
)
def test_a_pause_lost_in_recognition_is_left_to_the_model(transcript: str) -> None:
    assert not phrases.is_stop(transcript), transcript


class CarryLimitsTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.gateway = Gateway()
        await self.gateway.http.aclose()

    async def test_a_stop_after_carried_speech_is_heard_alone(self) -> None:
        """Joined to the sentence before it, the stop came back after a comma and the task ran on."""
        gateway, routed, cut = self.gateway, AsyncMock(), []

        async def transcribe(pcm: bytes) -> str:
            if len(pcm) < 8 * 4096:
                await asyncio.sleep(0)
                return "停。"
            try:
                await asyncio.sleep(10)
            finally:
                cut.append(True)
            return "打开下一关，停。"

        loud, silent = array("h", [2000] * 2048).tobytes(), bytes(4096)
        gateway.broadcast = AsyncMock()
        gateway.task = running = asyncio.create_task(asyncio.sleep(10))
        with (
            patch.object(gateway, "transcribe", transcribe),
            patch.object(routing, "route_request", routed),
        ):
            for chunk in [loud] * 8 + [silent] * 5 + [loud] + [silent] * 5:
                await gateway.on_mic(chunk)
                await asyncio.sleep(0)
            for _ in range(20):
                await asyncio.sleep(0)
        self.assertTrue(running.cancelled())
        routed.assert_not_awaited()
        self.assertEqual(cut, [True, True])

    async def test_leaving_mid_sentence_releases_the_running_task(self) -> None:
        gateway = self.gateway
        gateway.executor = AsyncMock(may_act=ActionPermission())
        gateway.speech = [b"\0" * 64]
        gateway.pending = waiting = asyncio.create_task(asyncio.sleep(10))
        socket = AsyncMock()
        socket.headers = {}
        socket.receive.side_effect = [{"type": "websocket.disconnect"}]
        with (
            patch.object(server, "gateway", gateway),
            patched("session", "DESKTOP", False),
            patch.object(server, "local_client", return_value=True),
        ):
            await server.client_socket(socket)
        await asyncio.gather(waiting, return_exceptions=True)
        self.assertTrue(waiting.cancelled())
        self.assertTrue(gateway.executor.may_act.is_set())

    async def test_steady_noise_cannot_grow_the_carried_audio(self) -> None:
        """A sound every 5 s, each before the last one is transcribed, is cut once the limit is passed."""
        gateway, sizes = self.gateway, []
        loud, silent = array("h", [2000] * 2048).tobytes(), bytes(4096)
        gateway.broadcast = AsyncMock()

        async def transcribe(pcm: bytes) -> str:
            sizes.append(len(pcm))
            await asyncio.sleep(10)
            return ""

        with patch.object(gateway, "transcribe", transcribe):
            for chunk in ([loud] * 39 + [silent] * 5) * 12:
                await gateway.on_mic(chunk)
                await asyncio.sleep(0)
        gateway.pending.cancel()
        self.assertGreater(max(sizes), speech.MAX_CARRIED_BYTES)
        self.assertLess(max(sizes), 2 * speech.MAX_CARRIED_BYTES)

    async def test_a_long_sentence_survives_the_sounds_right_after_it(self) -> None:
        """64 s of speech were dropped without a message when one cough, or two, came before the transcript."""
        gateway, sizes = self.gateway, []
        loud, silent = array("h", [2000] * 2048).tobytes(), bytes(4096)
        gateway.broadcast = AsyncMock()

        async def transcribe(pcm: bytes) -> str:
            sizes.append(len(pcm))
            await asyncio.sleep(10)
            return ""

        said = ([loud] * 9 + [silent]) * 50
        with patch.object(gateway, "transcribe", transcribe):
            for chunk in said + [silent] * 5:
                await gateway.on_mic(chunk)
                await asyncio.sleep(0)
            for _ in range(3):
                sizes.clear()
                for chunk in [loud] + [silent] * 5:
                    await gateway.on_mic(chunk)
                    await asyncio.sleep(0)
                self.assertGreater(max(sizes), len(b"".join(said)) + len(loud))
        gateway.pending.cancel()
        self.assertGreater(len(b"".join(said)), speech.MAX_CARRIED_BYTES)

    async def test_a_long_request_with_pauses_is_heard_whole(self) -> None:
        """ "Find the Thai place ... , book it for four", then a breath: the booking was dropped after 13 s of speech."""
        gateway, sizes = self.gateway, []
        loud, silent = array("h", [2000] * 2048).tobytes(), bytes(4096)
        gateway.broadcast = AsyncMock()

        async def transcribe(pcm: bytes) -> str:
            sizes.append(len(pcm))
            await asyncio.sleep(10)
            return ""

        pause = [silent] * 5
        place, booking = ([loud] * 9 + [silent]) * 10, [loud] * 30
        with patch.object(gateway, "transcribe", transcribe):
            for part in (place, booking, [loud]):
                sizes.clear()
                for chunk in part + pause:
                    await gateway.on_mic(chunk)
                    await asyncio.sleep(0)
        gateway.pending.cancel()
        self.assertGreater(max(sizes), len(b"".join(place + booking)))

    async def test_the_last_client_leaving_drops_its_audio(self) -> None:
        self.gateway.pending_audio = b"old"
        part = speech.Heard(
            progress=None,
            confirmation_id=0,
            question_id=None,
            conversation_generation=0,
            lead=0,
            caption=None,
            before=None,
        )
        self.gateway.heard.append(part)
        socket = AsyncMock()
        socket.headers = {}
        socket.receive.side_effect = [{"type": "websocket.disconnect"}]
        with (
            patch.object(server, "gateway", self.gateway),
            patched("session", "DESKTOP", False),
            patch.object(server, "local_client", return_value=True),
        ):
            await server.client_socket(socket)
        self.assertEqual(self.gateway.pending_audio, b"")
        self.assertFalse(self.gateway.heard)


@pytest.mark.parametrize("ending", ["empty", "error", "disconnect"])
def test_late_partial_stop_cannot_pause_a_resumed_task(
    ending: Literal["empty", "error", "disconnect"],
) -> None:
    """A late partial 'stop' held the executor again after speech ended without a route."""

    async def run() -> None:
        started, resume = asyncio.Event(), asyncio.Event()

        async def transcribe(pcm: bytes, sample: str = "asr_ms") -> str:
            if sample == "partial_asr_ms":
                started.set()
                try:
                    await resume.wait()
                except asyncio.CancelledError:
                    pass
                return "stop"
            elif ending == "error":
                raise httpx.ReadTimeout("final transcription")
            else:
                return ""

        with patched("session", "LISTEN_AHEAD", True):
            gateway = Gateway()
        await gateway.http.aclose()
        gateway.broadcast = AsyncMock()
        gateway.transcribe = transcribe
        gateway.executor = gateway.make_executor(True, gateway.on_executor_event)
        gateway.executor.may_act.set()
        loud = array("h", [2000] * 2048).tobytes()
        for _ in range(8):
            await gateway.on_mic(loud)
        await asyncio.wait_for(started.wait(), timeout=5)
        partial = gateway.partials.job
        assert not gateway.executor.may_act.is_set()
        if ending == "disconnect":
            socket = AsyncMock(headers={})
            socket.receive.return_value = {"type": "websocket.disconnect"}
            with patch.object(server, "gateway", gateway):
                await server.client_socket(socket)
        else:
            for _ in range(5):
                await gateway.on_mic(bytes(4096))
            await asyncio.wait_for(gateway.pending, timeout=5)
        assert gateway.executor.may_act.is_set()
        resume.set()
        await asyncio.wait_for(partial, timeout=5)
        assert gateway.executor.may_act.is_set()

    asyncio.run(run())


def test_a_trace_that_cannot_be_written_is_ignored(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(speech, "VAD_TRACE", str(tmp_path / "missing" / "vad.log"))
    speech.trace("asr '停'")


def speech_events(
    rms_levels: list[int],
    interrupt: Literal["stop", "typed", "leave", "mute"] | None = None,
    later_rms_levels: tuple[int, ...] = (),
) -> list[str]:
    """What the page is told about speech; with an interrupt, only what follows it."""

    async def run() -> list[str]:
        gateway = Gateway()
        await gateway.http.aclose()
        gateway.broadcast = AsyncMock()
        gateway.handle_utterance = AsyncMock()
        for rms in rms_levels:
            await gateway.on_mic(array("h", [rms] * 2048).tobytes())
        if interrupt == "stop":
            gateway.broadcast.reset_mock()
            await gateway.stop("button")
        elif interrupt == "typed":
            gateway.broadcast.reset_mock()
            gateway.start_text("open the form", 0.0)
        elif interrupt == "mute":
            await gateway.receive_mic_state({"active": False})
            await gateway.receive_mic_state({"active": True})
            gateway.broadcast.reset_mock()
        elif interrupt == "leave":
            gateway.broadcast.reset_mock()
            socket = AsyncMock(headers={})
            socket.receive.return_value = {"type": "websocket.disconnect"}
            with (
                patch.object(server, "gateway", gateway),
                patched("session", "DESKTOP", False),
            ):
                await server.client_socket(socket)
        else:
            pass
        for rms in later_rms_levels:
            await gateway.on_mic(array("h", [rms] * 2048).tobytes())
        event_types = [
            call.args[0]["type"] for call in gateway.broadcast.await_args_list
        ]
        return [name for name in event_types if name.startswith("speech_")]

    return asyncio.run(run())


# note (Haoling Pu): chunk levels of 16 background talkers, recorded after the browser's noise suppression.
TALKERS_RMS = [570, 780, 509, 619, 760, 1596, 1143, 1069, 671, 421]
TALKERS_RMS += [640, 494, 559, 576, 723, 998, 855, 635, 1037, 682]


def test_a_request_spoken_among_talking_people_ends() -> None:
    """People talking nearby kept the utterance open: the request was not sent and the agent stayed paused."""
    before = speech_events(TALKERS_RMS * 6)
    assert before[-1] == "speech_stopped"
    request = [6000] + [2000] * 6 + [6000]
    events = speech_events(TALKERS_RMS * 6 + request + TALKERS_RMS)
    assert events[len(before) :] == ["speech_started", "speech_stopped"]


def test_quiet_speech_over_a_fan_is_heard_to_its_end() -> None:
    """A fan below VAD_RMS must not raise the level that a quiet request of 10 s has to reach."""
    fan = [250] * 100
    assert speech_events(fan + [900] + fan) == ["speech_started", "speech_stopped"]
    ten_seconds = ([700] * 6 + [250]) * 12
    assert speech_events(fan + ten_seconds) == ["speech_started"]


@pytest.mark.parametrize("interrupt", ["stop", "typed", "leave", "mute"])
def test_an_interrupt_keeps_talkers_out_and_the_user_in(
    interrupt: Literal["stop", "typed", "leave", "mute"],
) -> None:
    """Speech that is cut off must not count as noise for the next words, and people talking must not become speech."""
    own_speech = [2500, 1800, 900, 2600, 1200, 700, 550] * 20
    assert speech_events(own_speech, interrupt, (900,)) == ["speech_started"]
    assert speech_events(TALKERS_RMS * 10, interrupt, tuple(TALKERS_RMS)) == []
    spoken_stop = TALKERS_RMS * 10 + [6000]
    assert speech_events(spoken_stop, interrupt, tuple(TALKERS_RMS)) == []


def test_a_long_dictation_stays_one_utterance() -> None:
    """The user's own voice must not become the noise level that speech is compared with."""
    dictation = [2500, 1800, 900, 2600, 1200, 700, 150] * 60
    assert speech_events(dictation) == ["speech_started"]


class TestStopSummarySteps(unittest.IsolatedAsyncioTestCase):
    async def test_failed_actions_count_in_the_stop_summary(self) -> None:
        gateway = Gateway()
        await gateway.http.aclose()
        for status in ("failed", "succeeded"):
            await gateway.on_executor_event(
                {
                    "type": "action",
                    "status": status,
                    "action": {"action": "click"},
                    "model_ms": 0,
                    "prompt_tokens": 0,
                }
            )
        self.assertEqual(len(gateway.task_steps), 2)


class TestStopSummaryDetails(unittest.IsolatedAsyncioTestCase):
    async def test_two_actions_in_one_reply_count_separately(self) -> None:
        gateway = Gateway()
        await gateway.http.aclose()
        for step in (0, 1):
            await gateway.on_executor_event(
                {
                    "type": "action",
                    "status": "succeeded",
                    "action": {"action": "click"},
                    "step": step,
                    "model_ms": 0,
                    "prompt_tokens": 0,
                }
            )
        summary = stopped_at(gateway.task_steps, False, True)
        self.assertIn("执行 2 步", summary)

    async def test_no_action_reply_has_no_steps(self) -> None:
        self.assertIn("未完成任何操作", stopped_at([], False, True))

    async def test_a_failed_last_action_is_reported_as_failed(self) -> None:
        gateway = Gateway()
        await gateway.http.aclose()
        await gateway.on_executor_event(
            {
                "type": "action",
                "status": "failed",
                "action": {"action": "click"},
                "step": 0,
                "model_ms": 0,
                "prompt_tokens": 0,
            }
        )
        summary = stopped_at(gateway.task_steps, False, True)
        self.assertIn("（失败）", summary)
