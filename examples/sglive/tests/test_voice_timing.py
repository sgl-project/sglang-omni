"""The gateway's latency samples follow a spoken request from the end of speech to its first action."""

import io
import time
import unittest
from array import array
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, patch

import httpx
from gateway import server
from gateway.executor import Executor, Tabs
from PIL import Image

LOUD = array("h", [2000] * 2048).tobytes()
QUIET = bytes(4096)


def screen() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(output, "JPEG")
    return output.getvalue()


class VoiceTimingTest(unittest.IsolatedAsyncioTestCase):
    async def test_first_action_is_sampled_by_route(self) -> None:
        """Fast commands and screen tasks shared one first-action sample, and the transcript had none; a typed request has none either."""
        routes = {
            "speech_end_to_first_fast_action_ms": "<function=press_key><parameter=key>Enter</parameter></function>",
            "speech_end_to_first_screen_action_ms": "<function=look></function>",
        }
        for sample, route in routes.items():
            with self.subTest(sample=sample):

                def respond(request: httpx.Request) -> httpx.Response:
                    if request.url.path.endswith("/audio/transcriptions"):
                        return httpx.Response(200, json={"text": "press enter"})
                    else:
                        return httpx.Response(
                            200, json={"choices": [{"message": {"content": route}}]}
                        )

                steps: list[str] = []

                async def ask_model(
                    agent: Executor,
                    client: httpx.AsyncClient,
                    task: str,
                    history: list[str],
                    outcome: str,
                    shot: bytes,
                ) -> AsyncIterator[tuple[dict[str, str], str]]:
                    steps.append(task)
                    if len(steps) == 1:
                        yield {"action": "key", "key": "Enter"}, "key Enter"
                    else:
                        yield {"action": "done"}, "done"

                gateway = server.Gateway()
                await gateway.http.aclose()
                gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
                self.addAsyncCleanup(gateway.http.aclose)
                gateway.tabs = Tabs([AsyncMock()])
                gateway.broadcast = AsyncMock()
                with (
                    patch.object(
                        Executor, "screenshot", AsyncMock(return_value=screen())
                    ),
                    patch.object(Executor, "ask_model", ask_model),
                ):
                    await gateway.on_mic(LOUD)
                    for _ in range(2):
                        await gateway.on_mic(QUIET)
                    request = gateway.pending
                    for _ in range(3):
                        await gateway.on_mic(QUIET)
                    await request
                    steps.clear()
                    gateway.start_text("press enter", time.perf_counter())
                    await gateway.pending
                summary = gateway.summary()
                self.assertEqual(summary[sample]["n"], 2)
                self.assertEqual(summary["speech_end_to_transcript_ms"]["n"], 1)
                other = next(name for name in routes if name != sample)
                self.assertIsNone(summary[other])
