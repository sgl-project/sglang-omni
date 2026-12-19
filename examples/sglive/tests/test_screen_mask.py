"""SCREEN_MASK keeps the masked area out of everything a screenshot reaches."""

import asyncio
import base64
import io
import tempfile
import unittest
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from gateway import executor, server
from gateway.executor import Executor, Tabs
from PIL import Image

# A secret drawn at 20..60 x 10..30 on a 200 x 100 screen, which is 100..300 thousandths on both axes.
MASK = [(100, 100, 300, 300)]


def marked_screen() -> bytes:
    image = Image.new("RGB", (200, 100), "white")
    image.paste((255, 0, 0), (20, 10, 60, 30))
    output = io.BytesIO()
    image.save(output, "JPEG", quality=95)
    return output.getvalue()


def assert_masked(test: unittest.TestCase, shot: bytes) -> None:
    image = Image.open(io.BytesIO(shot)).convert("RGB")
    test.assertLess(max(image.getpixel((40, 20))), 30)
    test.assertGreater(min(image.getpixel((150, 70))), 225)


class ScreenMaskTest(unittest.IsolatedAsyncioTestCase):
    async def test_model_and_dump_get_the_masked_screen(self) -> None:
        """The vision model and DUMP_DIR received the whole screen, with nothing to hide part of it."""
        page = AsyncMock()
        page.screenshot.return_value = marked_screen()
        agent = Executor(
            "https://example.org/v1", "test", Tabs([page]), AsyncMock(), AsyncMock()
        )
        sent: list[bytes] = []

        async def ask_model(
            client: httpx.AsyncClient,
            task: str,
            history: list[str],
            outcome: str,
            shot: bytes,
        ) -> AsyncIterator[tuple[dict[str, str], str]]:
            sent.append(shot)
            yield {"action": "done"}, "done"

        with (
            tempfile.TemporaryDirectory() as dump,
            patch.object(executor, "SCREEN_MASK", MASK),
            patch.object(executor, "DUMP_DIR", dump),
            patch.object(agent, "ask_model", ask_model),
        ):
            await agent.run("read the page")
            saved = [path.read_bytes() for path in Path(dump).glob("*.jpg")]
        self.assertEqual(len(sent), 1)
        self.assertEqual(len(saved), 1)
        assert_masked(self, sent[0])
        assert_masked(self, saved[0])

    async def test_streamed_frames_are_masked(self) -> None:
        """The frames streamed to the client page, and the same frames to the realtime front, showed the whole screen."""
        gateway = server.Gateway()
        await gateway.http.aclose()
        page = AsyncMock()
        page.screenshot.return_value = marked_screen()
        gateway.tabs = Tabs([page])
        gateway.clients.add(AsyncMock())
        frames: list[bytes] = []

        async def broadcast(event: dict[str, str | int | list[str]]) -> None:
            frames.append(base64.b64decode(event["jpeg"]))
            raise asyncio.CancelledError

        gateway.broadcast = broadcast
        with (
            patch.object(executor, "SCREEN_MASK", MASK),
            self.assertRaises(asyncio.CancelledError),
        ):
            await gateway.frame_loop()
        assert_masked(self, frames[0])
