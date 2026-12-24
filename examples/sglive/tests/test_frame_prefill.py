"""Prefill of screenshots while a step settles, against a mock model server."""

import asyncio
import io
import json
import os
import unittest
from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from gateway.executor import browser, executor
from gateway.executor import prefill as executor_prefill
from gateway.executor import requests as executor_requests
from gateway.executor.executor import Executor
from gateway.executor.prefill import FramePrefill
from gateway.executor.requests import line_body
from gateway.executor.tabs import Tabs
from PIL import Image


def jpeg(shade: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (128, 80), (shade, shade, shade)).save(buffer, "JPEG")
    return buffer.getvalue()


def body(shade: int) -> dict:
    return line_body("test", executor_requests.data_url(jpeg(shade)), "text")


def reply(text: str) -> httpx.Response:
    chunk = {"choices": [{"index": 0, "delta": {"content": text}}]}
    return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")


class FramePrefillTest(unittest.IsolatedAsyncioTestCase):
    async def run_task(
        self,
        *,
        prefill: bool,
        loads: httpx.Response = httpx.Response(404),
        shots: Iterator[bytes] | None = None,
        **fields: str,
    ) -> tuple[list[dict], list]:
        page = MagicMock()
        page.screenshot = AsyncMock(
            side_effect=lambda **kwargs: next(shots) if shots else jpeg(200)
        )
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
            self.bearers.append(request.headers.get("authorization"))
            if request.method == "GET":
                self.assertEqual(request.url.path, "/v1/loads")
                return loads
            bodies.append(json.loads(request.content))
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
            patch.object(browser, "PREFILL", prefill),
            patch.dict("os.environ", {"EXECUTOR_API_KEY": "key"}),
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
        self.assertEqual(self.bearers, ["Bearer key"] * 7)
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
        # Note (Jiaxin Deng): a load check with the wrong key gets a 401, which counts as idle.
        self.assertEqual(self.bearers, ["Bearer vision-key"] * 7)
        self.assertEqual(len(warm), 2)
        for before, after in zip(warm, steps[1:]):
            self.assertEqual(after["reasoning_effort"], "low")
            self.assertEqual(
                after["max_tokens"],
                executor_requests.LINE_MAX_TOKENS + executor_requests.REASONING_TOKENS,
            )
            self.assertEqual({**before, "max_tokens": after["max_tokens"]}, after)
        self.assertEqual([metric.prefilled for metric in metrics], [False, True])

    async def test_prefill_is_off_by_default(self) -> None:
        bodies, metrics = await self.run_task(prefill=False)
        self.assertEqual(
            [body["max_tokens"] for body in bodies],
            [executor_requests.LINE_MAX_TOKENS] * 3,
        )
        self.assertEqual([metric.prefilled for metric in metrics], [None, None])

    async def test_moving_screen_costs_one_prefill_a_settle(self) -> None:
        # Each screen is seen by the step and again right before its click; the early frame between two is of neither.
        shots = iter([jpeg(shade) for shade in (0, 0, 25, 50, 50, 75, 100)])
        bodies, metrics = await self.run_task(prefill=True, shots=shots)
        limit = executor_requests.LINE_MAX_TOKENS
        self.assertEqual(
            [body["max_tokens"] for body in bodies], [limit, 1, limit, 1, limit]
        )
        self.assertEqual([metric.prefilled for metric in metrics], [False, False])

    async def test_busy_server_gets_no_prefill(self) -> None:
        for count in executor_prefill.LOAD_COUNTS:
            with self.subTest(count):
                # The second rank is the busy one.
                loads = httpx.Response(200, json={"loads": [{count: 0}, {count: 1}]})
                bodies, metrics = await self.run_task(prefill=True, loads=loads)
                self.assertEqual(
                    [body["max_tokens"] for body in bodies],
                    [executor_requests.LINE_MAX_TOKENS] * 3,
                )
                self.assertEqual(
                    [metric.prefilled for metric in metrics], [False, False]
                )

    async def test_idle_or_unknown_load_prefills(self) -> None:
        for loads in (
            httpx.Response(200, json={"loads": [{"num_running_reqs": 0}]}),
            httpx.Response(200, json={"status": "ok"}),
            httpx.Response(200, json=[]),
            httpx.Response(200, json={"loads": None}),
            httpx.Response(200, json={"loads": [None]}),
            httpx.Response(200, text="<html></html>"),
            httpx.Response(500),
        ):
            with self.subTest(loads.text):
                bodies, _ = await self.run_task(prefill=True, loads=loads)
                self.assertEqual(sum(body["max_tokens"] == 1 for body in bodies), 2)

    async def test_failed_load_check_does_not_fail_the_step(self) -> None:
        def handle(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            prefill = FramePrefill("https://example.org/v1", client)
            prefill.warm(body(10))
            self.assertFalse(await prefill.claim(body(10)))
            self.assertEqual(prefill.sent, 0)

    async def test_slow_load_check_sends_nothing(self) -> None:
        # A real socket, since a mock transport does not enforce timeouts.
        requests: list[bytes] = []

        async def silent(reader: asyncio.StreamReader, writer) -> None:
            requests.append(await reader.readuntil(b"\r\n\r\n"))
            await reader.read()
            writer.close()

        server = await asyncio.start_server(silent, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server, httpx.AsyncClient(timeout=60) as client:
            prefill = FramePrefill(f"http://127.0.0.1:{port}/v1", client)
            prefill.warm(body(10))
            async with asyncio.timeout(5):
                self.assertFalse(await prefill.claim(body(10)))
        self.assertEqual(len(requests), 1)
        self.assertTrue(requests[0].startswith(b"GET /v1/loads "))

    async def test_close_cancels_a_prefill(self) -> None:
        async def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(404)
            await asyncio.Event().wait()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            prefill = FramePrefill("https://example.org/v1", client)
            prefill.warm(body(10))
            task = next(iter(prefill.inflight.values()))
            await asyncio.sleep(0.01)
            prefill.close()
            await asyncio.sleep(0.01)
            self.assertTrue(task.cancelled())

    async def test_a_step_cancels_a_prefill_of_another_frame(self) -> None:
        gate = asyncio.Event()

        async def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(404)
            await gate.wait()
            return reply("x")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            prefill = FramePrefill("https://example.org/v1", client)
            prefill.warm(body(10))
            task = next(iter(prefill.inflight.values()))
            await asyncio.sleep(0.01)
            self.assertFalse(await prefill.claim(body(20)))
            await asyncio.sleep(0.01)
            self.assertTrue(task.cancelled())
            self.assertEqual(prefill.inflight, {})
            prefill.warm(body(30))
            prefill.warm(body(30))
            await asyncio.sleep(0.01)
            gate.set()
            self.assertTrue(await prefill.claim(body(30)))
            self.assertEqual(prefill.sent, 2)
