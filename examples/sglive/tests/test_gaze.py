"""Test the desktop voice path without a camera, microphone, or model account."""

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from gateway import config
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.session import routing
from gateway.session.gateway import Gateway
from gateway.session.gaze import gaze_hint


@unittest.skipUnless(hasattr(os, "getuid"), "Unix companion")
class GazeTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory(dir="/tmp"))
        self.enterContext(
            patch("gateway.session.gaze.tempfile.gettempdir", return_value=directory)
        )
        path = Path(directory) / f"sglive-gaze-{os.getuid()}.sock"
        self.sample = b'{"current":{"x":0.8,"y":0.2,"age_ms":60},"previous":{"x":0.1,"y":0.5,"age_ms":2500}}\n'

        def reply(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            writer.write(self.sample)
            writer.close()

        self.socket = await asyncio.start_unix_server(reply, path)
        self.addCleanup(self.socket.close)

    async def test_drop_invalid_or_expired(self) -> None:
        valid = self.sample
        self.sample = valid.replace(b"2500", b"8000")
        hint = await gaze_hint()
        self.assertNotIn("previous", hint)
        self.assertIn("No earlier fixation", hint)
        for sample in (
            b"bad\n",
            valid.replace(b"60", b"1500"),
            valid.replace(b"0.8", b"1.8"),
        ):
            self.sample = sample
            self.assertEqual(await gaze_hint(), "")

    async def test_default_does_not_read_socket(self) -> None:
        gateway = Gateway()
        self.addAsyncCleanup(gateway.http.aclose)
        gateway.broadcast = AsyncMock()
        gateway.transcribe = AsyncMock(return_value="hello")
        gateway.input_target = SimpleNamespace(display=(0, 0, 800, 600))
        gateway.route_utterance = AsyncMock()
        with (
            patch.object(routing, "settings", config.from_command_line(["--desktop"])),
            patch.object(routing, "MACOS", True),
            patch.object(routing, "gaze_hint") as read,
        ):
            gateway.pending = asyncio.create_task(
                gateway.handle_utterance(b"audio", None, asyncio.Event())
            )
            await gateway.pending
            gateway.route_utterance.assert_awaited_once()
            read.assert_not_awaited()

    async def test_voice_only_on_original_display(self) -> None:
        gateway = Gateway()
        self.addAsyncCleanup(gateway.http.aclose)
        self.enterContext(
            patch.object(
                routing, "settings", config.from_command_line(["--desktop", "--gaze"])
            )
        )
        self.enterContext(patch.object(routing, "POLISH", False))
        page = Mock()
        gateway.tabs = Tabs([page])
        gateway.broadcast = AsyncMock()
        page.title = AsyncMock(return_value="Desktop")
        gateway.transcribe = AsyncMock(return_value="比较这里和刚才那个")
        self.enterContext(patch.object(routing, "MACOS", True))
        self.enterContext(
            patch.object(routing, "route_request", return_value={"action": "look"})
        )
        run = self.enterContext(patch.object(Executor, "run", new_callable=AsyncMock))
        final = asyncio.Event()
        final.set()
        target = SimpleNamespace(display=(0, 0, 1000, 700))
        other = SimpleNamespace(display=(1000, 0, 1600, 700))
        changed = SimpleNamespace(display=target.display, window=2)
        for utterance, start, end, expected in (
            (b"audio", target, target, True),
            ("typed", target, target, False),
            (b"audio", target, other, False),
            (b"audio", target, changed, False),
            (b"audio", other, other, False),
        ):
            gateway.input_target = start
            page.foreground.return_value = end
            with patch.object(routing, "SPECULATE", expected):
                gateway.pending = asyncio.create_task(
                    gateway.handle_utterance(utterance, None, final)
                )
                await gateway.pending
            run.assert_awaited_once()
            task = run.await_args.args[0]
            if expected:
                self.assertTrue(
                    task.startswith(gateway.look_head([]) + "比较这里和刚才那个")
                )
            self.assertEqual("current (80%, 20%)" in task, expected)
            self.assertEqual("previous (10%, 50%)" in task, expected)
            self.assertEqual("answer without clicking or typing" in task, expected)
            self.assertEqual("刚才那里 to previous" in task, expected)
            self.assertNotIn("gaze", str(gateway.memory.lines()))
            run.reset_mock()

        gateway.input_target = target
        page.foreground.return_value = target
        # Typed input can replace speech while recognition is pending.
        route = self.enterContext(
            patch.object(gateway, "route_utterance", wraps=gateway.route_utterance)
        )
        gateway.pending_text = "typed replacement"
        gateway.pending_text_received = None
        gateway.pending = asyncio.create_task(
            gateway.handle_utterance(b"audio", None, final)
        )
        await gateway.pending
        run.assert_awaited_once()
        task = run.await_args.args[0]
        route.assert_awaited_once()
        self.assertIsNone(route.await_args.kwargs["gaze"])
        self.assertIn("typed replacement", task)
        self.assertNotIn("current (80%, 20%)", task)
        self.assertNotIn("previous (10%, 50%)", task)
