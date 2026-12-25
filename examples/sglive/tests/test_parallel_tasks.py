"""A single gateway with independent task lifetimes and native action scheduling."""

import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gateway import server
from gateway.parallel import manager as tasks
from gateway.parallel.scheduler import ActionScheduler
from gateway.parallel.session import ParallelGateway
from gateway.session import routing
from starlette.websockets import WebSocket


class ClientAssets(unittest.IsolatedAsyncioTestCase):
    async def test_only_parallel_clients_can_load_the_extension(self):
        with patch.object(server, "PARALLEL", False):
            self.assertEqual((await server.parallel_script()).status_code, 404)
        with patch.object(server, "PARALLEL", True):
            script = await server.parallel_script()
            self.assertEqual(script.media_type, "text/javascript")
            self.assertTrue(Path(script.path).is_file())


class ParallelTasks(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.events = []
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.release = asyncio.Event()
        self.second_ready = asyncio.Event()
        self.entered = asyncio.Event()
        self.late_reply = asyncio.Event()

        async def route(http, url, model, text, *context):
            if text == "late":
                self.entered.set()
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    self.late_reply.set()
                return {"action": "type_text", "text": "too late"}
            if text == "hold":
                self.entered.set()
                await self.release.wait()
            if text == "second":
                await self.second_ready.wait()
            return {"action": "type_text", "text": text}

        async def send(message):
            if message["type"] == "websocket.send":
                self.outgoing.put_nowait(json.loads(message["text"]))

        async def warm(*args):
            pass

        self.gateway = ParallelGateway()
        form = Path(self.enterContext(TemporaryDirectory())) / "form.html"
        form.write_text("<textarea autofocus></textarea>", encoding="utf-8")
        for location, name, value in [
            (server, "PARALLEL", True),
            (server, "gateway", self.gateway),
            (
                server,
                "settings",
                server.settings.model_copy(update={"max_active_tasks": 2}),
            ),
            (server, "warm_up", warm),
            (server, "START_URL", form.as_uri()),
            (routing, "SPECULATE", False),
            (routing, "route_request", route),
        ]:
            self.enterContext(patch.object(location, name, value))
        scope = {
            "type": "websocket",
            "path": "/ws",
            "scheme": "ws",
            "headers": [(b"host", b"127.0.0.1")],
            "client": ("127.0.0.1", 1234),
        }
        self.socket = WebSocket(scope, self.incoming.get, send)
        try:
            await self.enterAsyncContext(server.lifespan(server.app))
        except Exception as exc:
            if "Executable doesn't exist" in str(exc):
                self.skipTest(str(exc))
            raise
        self.incoming.put_nowait({"type": "websocket.connect"})
        self.connection = asyncio.create_task(server.client_socket(self.socket))
        self.addAsyncCleanup(self.disconnect)
        await self.until("ready")
        self.send("hello", multi_task=True, frames=False)

    async def disconnect(self):
        if self.connection.done():
            await self.connection
            return
        self.incoming.put_nowait({"type": "websocket.disconnect"})
        await asyncio.wait_for(self.connection, 5)

    def send(self, kind, **fields):
        self.incoming.put_nowait(
            {"type": "websocket.receive", "text": json.dumps({"type": kind, **fields})}
        )

    async def until(self, kind, **fields):
        async with asyncio.timeout(8):
            while True:
                event = await self.outgoing.get()
                self.events.append(event)
                if event["type"] == "error":
                    self.fail(event)
                if event["type"] == kind and all(
                    event.get(k) == v for k, v in fields.items()
                ):
                    return event

    async def test_batch_shares_one_submission_and_streams_both_frames(self):
        self.send("hello", multi_task=True, frames=True)
        self.send(
            "task_batch",
            tasks=[{"text": "hold", "id": "one"}, {"text": "hold", "id": "two"}],
        )
        first = await self.until("task_created")
        second = await self.until("task_created")
        self.assertEqual(first["pair"], second["pair"])
        self.assertLess(second["session_ms"] - first["session_ms"], 100)
        seen = set()
        async with asyncio.timeout(6):
            while len(seen) < 2:
                frame = await self.until("frame")
                self.assertTrue(frame["jpeg"])
                seen.add(frame["task_id"])
        self.assertEqual(seen, {"t1", "t2"})
        self.send("stop", task_id="t1")
        await self.until("task_state", task_id="t1", state="cancelled")
        await self.until("frame", task_id="t2")
        self.assertEqual(self.gateway.tasks.previews, {"t2"})

    async def test_batch_rejects_both_if_either_is_invalid(self):
        for second in [
            {"text": " "},
            {"id": "same", "text": "duplicate"},
            {"text": "bad", "target": {"pid": 1}},
        ]:
            self.send("task_batch", tasks=[{"text": "hold", "id": "same"}, second])
            await self.until("task_error")
            self.assertFalse(self.gateway.tasks.active)
            self.assertFalse(self.gateway.tasks.seen)
        self.enterContext(patch.object(tasks, "MACOS", True))
        for pair in [({}, {}), ({"pid": 1, "window": 2}, {"pid": 1, "window": 3})]:
            self.send("task_batch", tasks=[{"target": t, "text": "hold"} for t in pair])
            await self.until("task_error")
            self.assertFalse(self.gateway.tasks.active)

    async def test_background_wait_needs_no_foreground(self):
        self.enterContext(patch.object(tasks, "MACOS", True))
        self.send("text", new_task=True, text="hold", target={"pid": 1, "window": 2})
        await self.until("task_state", state="running")
        task = self.gateway.tasks.active["t1"]
        await asyncio.wait_for(
            task.broadcast({"type": "action_started", "action": {"action": "wait"}}), 1
        )
        await self.until("action_started")
        self.assertEqual(task.state, "running")

    async def test_overlap(self):
        self.send("text", id="a", new_task=True, text="hold")
        await self.until("task_state", task_id="t1", state="running")
        await asyncio.wait_for(self.entered.wait(), 3)
        first = self.gateway.tasks.active["t1"]
        page = first.tabs.page
        await page.fill("textarea", "first")
        await page.context.add_cookies(
            [{"name": "private", "value": "a", "url": "https://example.org"}]
        )
        self.send("text", id="b", new_task=True, text="second")
        await self.until("task_state", task_id="t2", state="running")
        second = self.gateway.tasks.active["t2"]
        self.assertIs(page.context.browser, second.tabs.page.context.browser)
        self.assertIsNot(page.context, second.tabs.page.context)
        self.assertEqual(await second.tabs.page.context.cookies(), [])
        self.second_ready.set()
        await self.until("task_state", task_id="t2", state="succeeded")
        self.assertEqual(await page.input_value("textarea"), "first")
        self.assertNotIn("second", first.session_text())
        self.assertNotIn("hold", second.session_text())
        self.assertFalse(first.worker.done())
        self.release.set()
        await self.until("task_state", task_id="t1", state="succeeded")
        self.assertEqual(
            [e["request"] for e in self.events if e["type"] == "ended"], ["b", "a"]
        )
        self.assertTrue(page.is_closed())

    async def test_real_dictation_and_speech_selection(self):
        for request, value in [("a", "Alpha"), ("b", "Bravo")]:
            self.send(
                "text", id=request, new_task=True, text=f"Start dictation. {value}"
            )
            await self.until("ended", request=request)
        first, second = self.gateway.tasks.active.values()
        self.assertEqual(await first.tabs.page.input_value("textarea"), "Alpha")
        self.assertEqual(await second.tabs.page.input_value("textarea"), "Bravo")
        self.gateway.tasks.begin_speech()
        self.send("task_select", task_id="t1")
        await self.until("task_selected", task_id="t1")
        await self.gateway.tasks.transcript("Charlie")
        self.gateway.tasks.end_speech()
        await self.until("ended", task_id="t2")
        self.assertEqual(await second.tabs.page.input_value("textarea"), "BravoCharlie")
        self.assertEqual(await first.tabs.page.input_value("textarea"), "Alpha")
        await self.gateway.tasks.transcript("停止第二个任务")
        await self.until("task_state", task_id="t2", state="cancelled")
        self.send("text", id="c", task_id="t1", text="Stop dictation.")
        await self.until("task_state", task_id="t1", state="succeeded")

    async def test_cancel_queued_and_running(self):
        for request in ["a", "b", "c"]:
            self.send("text", id=request, new_task=True, text="hold")
        await self.until("task_created", task_id="t3")
        self.send("stop", task_id="t3")
        await self.until("task_state", task_id="t3", state="cancelled")
        self.send("stop", task_id="t1")
        await self.until("task_state", task_id="t1", state="cancelled")
        self.assertEqual(list(self.gateway.tasks.active), ["t2"])
        self.send("stop")
        await self.until("stopped")
        self.assertFalse(self.gateway.tasks.active)
        self.assertCountEqual(
            [e["request"] for e in self.events if e["type"] == "ended"], ["a", "b", "c"]
        )

    async def test_same_process_waits_without_blocking_another_process(self):
        # Only exercise the reservation logic. The page fixture stays in headless Chromium.
        self.enterContext(patch.object(tasks, "MACOS", True))
        for window, pid in enumerate((11, 11, 22), 1):
            self.send(
                "text",
                new_task=True,
                text="hold",
                target={"pid": pid, "window": window},
            )
        await self.until("task_state", task_id="t3", state="running")
        manager = self.gateway.tasks
        first, waiting, third = manager.active.values()
        self.assertIsNone(waiting.tabs)
        self.assertIsNotNone(third.tabs)
        self.send("stop", task_id=first.task_id)
        await self.until("task_state", task_id="t2", state="running")
        self.assertIsNotNone(waiting.tabs)
        self.send("stop")
        await self.until("stopped")
        self.assertFalse(manager.process_locks)

    async def test_background_shortcut_requires_foreground(self):
        self.enterContext(patch.object(tasks, "MACOS", True))
        self.send("text", new_task=True, text="hold", target={"pid": 1, "window": 2})
        await self.until("task_state", state="running")
        task = self.gateway.tasks.active["t1"]
        attempt = asyncio.create_task(
            task.broadcast(
                {"type": "action_started", "action": {"action": "press_key"}}
            )
        )
        await self.until("needs_foreground", task_id="t1")
        self.assertFalse(attempt.done())
        self.assertEqual(task.state, "waiting_user")
        self.send("stop", task_id="t1")
        await self.until("task_state", state="cancelled")
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(attempt, 2)

    async def test_pause_before_route_returns(self):
        self.send("text", id="a", new_task=True, text="hold")
        await self.until("task_state", state="running")
        task = self.gateway.tasks.active["t1"]
        self.send("task_pause", task_id="t1")
        await self.until("task_state", state="paused")
        self.release.set()
        await self.until("action_started", task_id="t1")
        self.assertFalse(task.executor.may_act.is_set())
        self.assertEqual(await task.tabs.page.input_value("textarea"), "")
        self.send("task_resume", task_id="t1")
        await self.until("task_state", state="succeeded")

    async def test_cancel_drops_a_late_route(self):
        self.send("text", id="a", new_task=True, text="late")
        await asyncio.wait_for(self.entered.wait(), 5)
        self.send("text", id="b", new_task=True, text="Start dictation. Bravo")
        await self.until("ended", request="b")
        self.send("stop", task_id="t1")
        await self.until("task_state", task_id="t1", state="cancelled")
        self.assertTrue(self.late_reply.is_set())
        first = [event["type"] for event in self.events if event.get("task_id") == "t1"]
        self.assertNotIn("action_started", first)
        self.assertEqual(first.count("ended"), 1)
        second = self.gateway.tasks.active["t2"]
        self.assertEqual(await second.tabs.page.input_value("textarea"), "Bravo")

    async def test_disconnect_closes_every_context(self):
        for key in ("t1", "t2"):
            self.send("text", new_task=True, text="hold")
            await self.until("task_state", task_id=key, state="running")
        manager = self.gateway.tasks
        pages = [t.tabs.page for t in manager.active.values()]
        await self.disconnect()
        self.assertFalse(manager.active)
        self.assertTrue(all(page.is_closed() for page in pages))

    async def test_duplicate_controller_and_replay(self):
        messages = []

        async def send(message):
            messages.append(message)

        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "websocket.connect"})
        other = WebSocket(self.socket.scope, incoming.get, send)
        await asyncio.wait_for(server.client_socket(other), 2)
        self.assertEqual(messages[-1]["code"], server.DUPLICATE_PAGE)
        self.send("text", id="a", new_task=True, text="hold")
        await self.until("task_state", state="running")
        self.send("text", id="a", new_task=True, text="repeat")
        await self.until("task_error")
        self.send("stop", task_id="t1")
        await self.until("task_state", state="cancelled")
        self.send("confirm", task_id="t1", id=1, ok=True)
        await self.until("task_error")
        self.assertFalse(self.gateway.tasks.active)

    async def test_confirmation_is_scoped(self):
        for request in ["a", "b"]:
            self.send("text", id=request, new_task=True, text="hold")
            await self.until("task_state", request=None, state="running")
        first, second = self.gateway.tasks.active.values()
        self.gateway.tasks.begin_speech()
        answers = [
            asyncio.create_task(task.ask_confirm({"action": "click"}))
            for task in (first, second)
        ]
        prompt = await self.until("confirm_request", task_id="t1")
        await self.until("confirm_request", task_id="t2")
        await self.gateway.tasks.transcript("yes")
        await self.until("task_error")
        self.gateway.tasks.end_speech()
        self.gateway.tasks.begin_speech()
        await self.gateway.tasks.transcript("yes")
        await self.until("task_error")
        self.gateway.tasks.end_speech()
        self.send("confirm", task_id="t2", id=prompt["id"], ok=True)
        await self.until("task_error")
        self.assertFalse(any(answer.done() for answer in answers))
        self.send("confirm", task_id="t1", id=prompt["id"], ok=True)
        self.assertTrue(await asyncio.wait_for(answers[0], 3))
        self.send("stop", task_id="t2")
        self.assertFalse(await asyncio.wait_for(answers[1], 3))


class ActionScheduling(unittest.IsolatedAsyncioTestCase):
    async def test_foreground_cannot_overtake_or_be_starved(self):
        scheduler = ActionScheduler()
        order = []

        async def action(pid):
            async with scheduler.acquire(pid):
                order.append(pid)

        async with scheduler.acquire(1):
            waiting = asyncio.create_task(action(1))
            await action(2)
            await asyncio.sleep(0)
            foreground = asyncio.create_task(action(None))
            other = asyncio.create_task(action(3))
            await asyncio.sleep(0)
            self.assertEqual(order, [2])
        await asyncio.gather(waiting, foreground, other)
        self.assertEqual(order, [2, 1, None, 3])

    async def test_cancel_releases_waiters(self):
        scheduler = ActionScheduler()
        async with scheduler.acquire(1):

            async def wait():
                async with scheduler.acquire(None):
                    self.fail("A cancelled action ran")

            task = asyncio.create_task(wait())
            await asyncio.sleep(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            async with asyncio.timeout(1), scheduler.acquire(2):
                pass
