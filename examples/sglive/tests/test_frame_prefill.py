"""Prefill of screenshots while a step settles, against a mock model server."""

import asyncio
import io
import json
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from gateway import executor
from gateway.executor import Executor, FramePrefill, Tabs, line_body
from PIL import Image


def jpeg(shade: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (128, 80), (shade, shade, shade)).save(buffer, "JPEG")
    return buffer.getvalue()


def body(shade: int) -> dict:
    return line_body("test", executor.data_url(jpeg(shade)), "text")


def reply(text: str) -> httpx.Response:
    chunk = {"choices": [{"index": 0, "delta": {"content": text}}]}
    return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")


class FramePrefillTest(unittest.IsolatedAsyncioTestCase):
    async def run_task(
        self, *, prefill: bool, **fields: str
    ) -> tuple[list[dict], list]:
        page = MagicMock()
        page.screenshot = AsyncMock(return_value=jpeg(200))
        page.wait_for_load_state = AsyncMock()
        page.evaluate_handle = AsyncMock()
        page.evaluate = AsyncMock(
            side_effect=lambda script, *args: (
                ["", False, False] if script.startswith("([x,y])=>") else None
            )
        )
        page.mouse.click = AsyncMock()
        bodies: list[dict] = []
        self.bearers: list[str | None] = []
        steps = iter(
            ["click 10 10 name field\n", "click 20 20 next\n", "done filled\n"]
        )

        def handle(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            self.bearers.append(request.headers.get("authorization"))
            return reply("x" if bodies[-1]["max_tokens"] == 1 else next(steps))

        transport = httpx.MockTransport(handle)
        client = httpx.AsyncClient
        agent = Executor(
            "https://example.org/v1",
            "test",
            Tabs([page]),
            AsyncMock(),
            AsyncMock(),
            **fields,
        )
        agent.may_act.set()
        with (
            patch.object(executor, "PREFILL", prefill),
            patch.object(
                executor.httpx,
                "AsyncClient",
                lambda **kwargs: client(transport=transport),
            ),
        ):
            self.assertEqual(await agent.run("fill the name"), "filled")
        return bodies, agent.metrics

    async def test_settle_prefills_the_next_step(self) -> None:
        bodies, metrics = await self.run_task(prefill=True)
        warm = [body for body in bodies if body["max_tokens"] == 1]
        steps = [body for body in bodies if body["max_tokens"] != 1]
        # One warm request a settle, since the page shows the same frame all through it.
        self.assertEqual(len(warm), 2)
        self.assertEqual(len(steps), 3)
        for before, after in zip(warm, steps[1:]):
            self.assertLess(bodies.index(before), bodies.index(after))
            self.assertEqual(before["messages"], after["messages"])
        self.assertIn("NO EFFECT", steps[1]["messages"][1]["content"][1]["text"])
        self.assertEqual([metric.prefilled for metric in metrics], [False, True])

    async def test_prefill_uses_the_vision_key_and_reasoning_body(self) -> None:
        with patch.dict(
            os.environ, EXECUTOR_API_KEY="executor-key", VISION_API_KEY="vision-key"
        ):
            bodies, metrics = await self.run_task(
                prefill=True, key_variable="VISION_API_KEY", reasoning="low"
            )
        warm = [body for body in bodies if body["max_tokens"] == 1]
        steps = [body for body in bodies if body["max_tokens"] != 1]
        self.assertEqual(self.bearers, ["Bearer vision-key"] * 5)
        self.assertEqual(len(warm), 2)
        for before, after in zip(warm, steps[1:]):
            self.assertEqual(after["reasoning_effort"], "low")
            self.assertEqual(after["max_tokens"], 300 + executor.REASONING_TOKENS)
            self.assertEqual({**before, "max_tokens": after["max_tokens"]}, after)
        self.assertEqual([metric.prefilled for metric in metrics], [False, True])

    async def test_prefill_is_off_by_default(self) -> None:
        bodies, metrics = await self.run_task(prefill=False)
        self.assertEqual([body["max_tokens"] for body in bodies], [300] * 3)
        self.assertEqual([metric.prefilled for metric in metrics], [None, None])

    async def test_newest_frames_win_and_a_step_cancels_the_rest(self) -> None:
        started: list[bytes] = []
        gate = asyncio.Event()

        async def handle(request: httpx.Request) -> httpx.Response:
            started.append(request.content)
            await gate.wait()
            return reply("x")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            prefill = FramePrefill("https://example.org/v1", client)
            tasks = []
            for shade in (10, 20, 30):
                prefill.warm(body(shade))
                tasks.append(next(reversed(prefill.inflight.values())))
                await asyncio.sleep(0)
            prefill.warm(body(30))
            await asyncio.sleep(0.01)
            self.assertEqual(len(prefill.inflight), executor.PREFILL_INFLIGHT)
            self.assertTrue(tasks[0].cancelled())
            gate.set()
            self.assertTrue(await prefill.claim(body(30)))
            await asyncio.sleep(0.01)
            self.assertTrue(tasks[1].cancelled())
            self.assertFalse(await prefill.claim(body(40)))
            self.assertEqual(prefill.inflight, {})
            self.assertEqual(prefill.sent, 3)
