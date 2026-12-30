"""A stalled browser must not hold up another browser's previews or lose ordered events."""

import asyncio
import base64
import json
import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

from gateway import server
from gateway.executor.tabs import Tabs
from gateway.session import gateway
from gateway.session.gateway import Gateway
from patching import patched


class BrowserDeliveryTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.gateway = Gateway()
        self.addAsyncCleanup(self.gateway.http.aclose)
        self.enterContext(patch.object(server, "gateway", self.gateway))
        self.enterContext(patched("session", "DESKTOP", False))
        self.enterContext(patched("session", "FRONT_WS", ""))
        self.enterContext(patch.object(gateway, "SESSION_LOG", os.devnull))
        self.blocked = asyncio.Event()
        self.release = asyncio.Event()
        self.slow = await self.connect(slow=True)
        self.fast = await self.connect(slow=False)

    async def connect(self, slow: bool) -> AsyncMock:
        socket = AsyncMock(headers={})
        socket.sent = asyncio.Queue()
        socket.incoming = asyncio.Queue()
        listening = asyncio.Event()
        writing = asyncio.Lock()

        async def receive() -> dict[str, str]:
            listening.set()
            return await socket.incoming.get()

        async def send(text: str) -> None:
            self.assertFalse(writing.locked())
            async with writing:
                if slow and json.loads(text)["type"] != "ready":
                    self.blocked.set()
                    await self.release.wait()
                else:
                    pass
                socket.sent.put_nowait(json.loads(text))

        socket.send_text.side_effect = send
        socket.receive.side_effect = receive
        socket.task = asyncio.create_task(server.client_socket(socket))

        async def disconnect() -> None:
            socket.incoming.put_nowait({"type": "websocket.disconnect"})
            await asyncio.wait_for(socket.task, 2)
            self.assertFalse(writing.locked())

        self.addAsyncCleanup(disconnect)
        await asyncio.wait_for(listening.wait(), 2)
        self.assertEqual(socket.sent.get_nowait()["type"], "ready")
        return socket

    async def stall(self) -> None:
        first = {"type": "frame", "jpeg": "first"}
        await asyncio.wait_for(self.gateway.broadcast(first), 1)
        await asyncio.wait_for(self.blocked.wait(), 1)
        self.assertEqual(await asyncio.wait_for(self.fast.sent.get(), 1), first)

    async def preview_ticks(self, count: int) -> None:
        with patched("session", "asyncio", wraps=asyncio) as clock:
            clock.sleep = AsyncMock(side_effect=[None] * count)
            with self.assertRaises(StopAsyncIteration):
                await self.gateway.frame_loop()

    async def test_only_the_joining_browser_gets_the_running_task(self) -> None:
        """A page that joined before the first action missed the title and progress."""
        self.release.set()
        self.gateway.task = asyncio.current_task()
        task = {"type": "task", "route": "look", "text": "Next slide"}
        await self.gateway.broadcast(task)
        self.assertEqual(await asyncio.wait_for(self.fast.sent.get(), 1), task)
        joined = await self.connect(slow=False)
        progress = {"type": "assistant_message", "kind": "progress", "text": "Looking"}
        await self.gateway.broadcast(progress)
        self.assertEqual(await asyncio.wait_for(joined.sent.get(), 1), task)
        self.assertEqual(await asyncio.wait_for(joined.sent.get(), 1), progress)
        self.assertEqual(await asyncio.wait_for(self.fast.sent.get(), 1), progress)

        await self.gateway.broadcast({"type": "done", "answer": "Slide two"})
        after = await self.connect(slow=False)
        speech = {"type": "speech_started"}
        await self.gateway.broadcast(speech)
        self.assertEqual(await asyncio.wait_for(after.sent.get(), 1), speech)

    async def test_a_joining_page_never_gets_the_task_being_stopped(self) -> None:
        """A page joining during a handoff showed the stopped task as running."""
        self.release.set()
        session = self.gateway
        session.task = asyncio.create_task(asyncio.Event().wait())
        session.executor = session.make_executor(True, session.on_executor_event)
        await session.broadcast(
            {"type": "task", "route": "look", "text": "First slide"}
        )
        replacement = {"type": "task", "route": "look", "text": "Last slide"}

        async def replace_during_cleanup() -> bool:
            session.pending = asyncio.current_task()
            await session.begin_task(replacement["text"], None, vision=True)
            joined = await self.connect(slow=False)
            await session.broadcast(replacement)
            self.assertEqual(await asyncio.wait_for(joined.sent.get(), 1), replacement)
            return False

        with patch.object(session.executor, "stop_loading", replace_during_cleanup):
            await session.stop("button")
        after = await self.connect(slow=False)
        self.assertEqual(await asyncio.wait_for(after.sent.get(), 1), replacement)

    async def test_resume_capture_when_the_only_subscriber_drains(self) -> None:
        """A blocked subscriber kept triggering captures while the other viewer opted out."""
        page = AsyncMock(url="about:blank")
        page.title.return_value = "Mail"
        page.screenshot.return_value = b"first"
        self.gateway.tabs = Tabs([page])
        self.gateway.without_frames.add(self.fast)
        await self.preview_ticks(1)
        await asyncio.wait_for(self.blocked.wait(), 1)
        page.screenshot.return_value = b"obsolete"
        await self.preview_ticks(3)
        page.screenshot.assert_awaited_once()
        page.title.assert_awaited_once()
        self.release.set()
        await asyncio.wait_for(self.slow.sent.get(), 1)
        page.screenshot.return_value = b"new"
        await self.preview_ticks(1)
        resumed = await asyncio.wait_for(self.slow.sent.get(), 1)
        self.assertEqual(base64.b64decode(resumed["jpeg"]), b"new")
        self.assertTrue(self.fast.sent.empty())

    async def test_busy_viewer_preserves_other_viewers_front_and_executor(self) -> None:
        page = AsyncMock(url="about:blank")
        page.title.return_value = "Mail"
        page.screenshot.return_value = b"image"
        self.gateway.tabs = Tabs([page])
        await self.stall()
        await self.preview_ticks(1)
        frame = await asyncio.wait_for(self.fast.sent.get(), 1)
        self.assertEqual(base64.b64decode(frame["jpeg"]), b"image")
        self.fast.incoming.put_nowait({"type": "websocket.disconnect"})
        await asyncio.wait_for(self.fast.task, 1)
        page.screenshot.reset_mock()
        page.title.reset_mock()
        self.gateway.front = AsyncMock()
        self.gateway.mic_ms = 100
        with patched("session", "time", Mock(monotonic=lambda: 100, time=lambda: 0)):
            await self.preview_ticks(3)
        page.screenshot.assert_awaited_once()
        page.title.assert_not_awaited()
        self.gateway.front.send.assert_awaited_once()
        image = json.loads(self.gateway.front.send.await_args.args[0])
        self.assertEqual(image["type"], "sglang.input_image.append")
        self.assertEqual(base64.b64decode(image["image"]), b"image")
        executor = self.gateway.make_executor(True, AsyncMock())
        page.screenshot.return_value = b"executor"
        self.assertEqual(await executor.screenshot(), b"executor")

    async def test_slow_browser_only_skips_intermediate_frames(self) -> None:
        """A blocked write used to stall the next preview for every viewer."""
        await self.stall()
        for index in range(5):
            frame = {"type": "frame", "jpeg": str(index)}
            await self.gateway.broadcast(frame)
            self.assertEqual(await asyncio.wait_for(self.fast.sent.get(), 1), frame)
        self.release.set()
        self.assertEqual(
            (await asyncio.wait_for(self.slow.sent.get(), 1))["jpeg"], "first"
        )
        self.assertEqual((await asyncio.wait_for(self.slow.sent.get(), 1))["jpeg"], "4")

    async def test_stop_preserves_audio_text_and_control_order(self) -> None:
        await self.stall()
        events = [
            {"type": "task", "id": 1},
            {"type": "front_audio", "pcm": "one"},
            {"type": "front_text", "text": "two"},
            {"type": "front_audio", "pcm": "three"},
            {"type": "done"},
        ]
        for event in events:
            await self.gateway.broadcast(event)
        await self.gateway.broadcast({"type": "frame", "jpeg": "stale"})
        fast = [await asyncio.wait_for(self.fast.sent.get(), 1) for _ in events]
        self.assertEqual(fast, events)
        self.assertEqual(
            (await asyncio.wait_for(self.fast.sent.get(), 1))["jpeg"], "stale"
        )
        await self.gateway.stop("button")
        stopped = await asyncio.wait_for(self.fast.sent.get(), 1)
        self.assertEqual(stopped["type"], "stopped")
        self.release.set()
        slow = [
            await asyncio.wait_for(self.slow.sent.get(), 1)
            for _ in range(len(events) + 2)
        ]
        self.assertEqual(slow[1:], [*events, stopped])
        await self.gateway.broadcast({"type": "done"})
        self.assertEqual(
            (await asyncio.wait_for(self.slow.sent.get(), 1))["type"], "done"
        )

    async def test_full_queue_preserves_order_and_allows_previews(self) -> None:
        await self.stall()
        first = {"type": "action", "id": 1}
        second = {"type": "action", "id": 2}
        with patch("gateway.browser_sender.EVENT_HIGH_WATER", 2):
            await self.gateway.broadcast(first)
            pending = asyncio.create_task(self.gateway.broadcast(second))
            for event in (first, second):
                self.assertEqual(await asyncio.wait_for(self.fast.sent.get(), 1), event)
            self.assertFalse(pending.done())
            frame = {"type": "frame", "jpeg": "latest"}
            await asyncio.wait_for(self.gateway.broadcast(frame), 1)
            self.assertEqual(await asyncio.wait_for(self.fast.sent.get(), 1), frame)
            self.release.set()
            await asyncio.wait_for(pending, 1)
            delivered = [
                await asyncio.wait_for(self.slow.sent.get(), 1) for _ in range(4)
            ]
            self.assertEqual(delivered[1:], [first, second, frame])

    async def test_disconnect_releases_waiting_producer(self) -> None:
        await self.stall()
        with patch("gateway.browser_sender.EVENT_HIGH_WATER", 1):
            pending = asyncio.create_task(self.gateway.broadcast({"type": "done"}))
            self.assertEqual(
                (await asyncio.wait_for(self.fast.sent.get(), 1))["type"], "done"
            )
            self.slow.incoming.put_nowait({"type": "websocket.disconnect"})
            await asyncio.wait_for(self.slow.task, 1)
            await asyncio.wait_for(pending, 1)
        self.assertNotIn(self.slow, self.gateway.clients)

    async def test_tts_stop_skips_only_unsent_audio_for_that_reply(self) -> None:
        await self.stall()
        audio = {"type": "tts_audio", "speech_id": 1, "pcm": "old"}
        front = {"type": "front_audio", "pcm": "front"}
        done = {"type": "tts_done", "speech_id": 1}
        newer = {"type": "tts_audio", "speech_id": 2, "pcm": "new"}
        stop = {"type": "tts_stop", "speech_id": 1, "reason": "speech_started"}
        for event in (audio, front, audio, done, newer, stop):
            await self.gateway.broadcast(event)
            self.assertEqual(await asyncio.wait_for(self.fast.sent.get(), 1), event)
        self.release.set()
        await asyncio.wait_for(self.slow.sent.get(), 1)  # The frame in flight.
        for event in (front, done, newer, stop):
            self.assertEqual(await asyncio.wait_for(self.slow.sent.get(), 1), event)

    async def test_tts_stop_releases_a_blocked_producer_before_the_write_finishes(
        self,
    ) -> None:
        await self.stall()
        audio = {"type": "tts_audio", "speech_id": 1, "pcm": "old"}
        with patch("gateway.browser_sender.EVENT_HIGH_WATER", 3):
            await self.gateway.broadcast(audio)
            await self.gateway.broadcast(audio)
            pending = asyncio.create_task(self.gateway.broadcast({"type": "done"}))
            for event in (audio, audio, {"type": "done"}):
                self.assertEqual(await asyncio.wait_for(self.fast.sent.get(), 1), event)
            self.assertFalse(pending.done())
            await asyncio.wait_for(
                self.gateway.broadcast({"type": "tts_stop", "speech_id": 1}), 1
            )
            await asyncio.wait_for(pending, 1)
        self.release.set()

    async def test_stop_does_not_wait_for_a_browser_to_read_the_transcript(
        self,
    ) -> None:
        """A slow viewer kept the active task running after another viewer saw the stop command."""
        await self.stall()
        audio = {"type": "tts_audio", "speech_id": 1, "pcm": "old"}
        transcript = {"type": "user_text", "text": "Stop now", "partial": False}
        active = self.gateway.task = asyncio.create_task(asyncio.Event().wait())
        with patch("gateway.browser_sender.EVENT_HIGH_WATER", 2):
            await self.gateway.broadcast(audio)
            self.gateway.start_text("Stop now", 0)
            for event in (audio, transcript):
                self.assertEqual(await asyncio.wait_for(self.fast.sent.get(), 1), event)
            try:
                await asyncio.wait([active], timeout=1)
                self.assertTrue(active.cancelled())
            finally:
                self.release.set()
        stopped = await asyncio.wait_for(self.fast.sent.get(), 1)
        self.assertEqual(stopped["type"], "stopped")
        delivered = [await asyncio.wait_for(self.slow.sent.get(), 1) for _ in range(4)]
        self.assertEqual(delivered[1:], [audio, transcript, stopped])

    async def test_stop_reports_speech_started_by_another_page_during_cleanup(
        self,
    ) -> None:
        """A delayed Stop from one page reset the other page's new listening state."""
        cleaning = asyncio.Event()

        async def on_stop(reason):
            cleaning.set()
            await self.release.wait()

        with (
            patch.object(self.gateway.hooks, "on_stop", on_stop),
            patch.object(self.gateway, "start_connecting"),
        ):
            self.fast.incoming.put_nowait(
                {"type": "websocket.receive", "text": '{"type":"stop"}'}
            )
            await asyncio.wait_for(cleaning.wait(), 1)
            self.slow.incoming.put_nowait(
                {"type": "websocket.receive", "bytes": b"\xd0\x07" * 2048}
            )
            try:
                heard = await asyncio.wait_for(self.fast.sent.get(), 1)
                self.assertEqual(heard["type"], "speech_started")
            finally:
                self.release.set()
            stopped = await asyncio.wait_for(self.fast.sent.get(), 1)
            self.assertEqual(stopped["type"], "stopped")
            self.assertTrue(stopped.get("new_speech"))

    async def test_microphone_packet_cannot_replace_a_queued_stop(self) -> None:
        """A sound arriving with a typed stop made the browser report the stop as ignored."""
        active = self.gateway.task = asyncio.create_task(asyncio.Event().wait())
        command = {"type": "text", "text": "Stop now", "id": "cancel"}
        self.fast.incoming.put_nowait(
            {"type": "websocket.receive", "text": json.dumps(command)}
        )
        first_pcm, second_pcm = b"\xd0\x07" * 2048, b"\x34\x08" * 2048
        for socket, pcm in ((self.fast, first_pcm), (self.slow, second_pcm)):
            socket.incoming.put_nowait({"type": "websocket.receive", "bytes": pcm})
        self.release.set()
        with patch.object(self.gateway, "start_connecting"):
            first = await asyncio.wait_for(self.fast.sent.get(), 1)
            self.assertEqual(first["type"], "user_text")
            self.assertEqual(first["request"], "cancel")
            events = [await asyncio.wait_for(self.fast.sent.get(), 1) for _ in range(3)]
        self.assertTrue(active.cancelled())
        self.assertCountEqual(
            [event["type"] for event in events], ["speech_started", "stopped", "ended"]
        )
        self.assertEqual(
            [event["request"] for event in events if event["type"] == "ended"],
            ["cancel"],
        )
        self.assertEqual(len(self.gateway.speech), 2)
        self.assertEqual(self.gateway.speech, [first_pcm, second_pcm])
