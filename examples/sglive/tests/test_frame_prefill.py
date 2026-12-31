"""Prefill of screenshots while a step settles, against a mock model server."""

import asyncio
import io
import json
import os
import unittest
from collections.abc import AsyncIterator, Iterator, Sequence
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from gateway.executor import browser, executor
from gateway.executor import prefill as executor_prefill
from gateway.executor import requests as executor_requests
from gateway.executor import tabs as tabs_module
from gateway.executor.executor import Executor
from gateway.executor.prefill import (
    FramePrefill,
    prefix_request,
    supports_listen_prefill,
)
from gateway.executor.requests import line_body
from gateway.executor.screen import ScreenSample
from gateway.executor.tabs import Tabs
from gateway.session.gateway import ModelClient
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
    async def test_claim_does_not_cancel_a_running_prefix(self) -> None:
        started, release = asyncio.Event(), asyncio.Event()
        events = AsyncMock()

        async def respond(request):
            started.set()
            await release.wait()
            return reply("x")

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            owner = executor.ScreenPrefill("http://localhost/v1", client, events)
            owner.busy = AsyncMock(return_value=False)
            frame = body(10)
            owner.warm(frame, origin="listen_prefill")
            await started.wait()
            claim = asyncio.create_task(owner.claim(frame))
            await asyncio.sleep(0)
            release.set()
            self.assertTrue(await claim)
            await asyncio.sleep(0)
            states = [
                call.args[0]["state"]
                for call in events.await_args_list
                if call.args[0]["type"] == "draft_timing"
            ]
            self.assertEqual(states, ["scheduled", "sent", "completed"])

    async def test_only_the_full_draft_has_a_call_id(self) -> None:
        sent = []
        record = AsyncMock()
        executor_requests.start_turn(record, "phone-3")

        def respond(request: httpx.Request) -> httpx.Response:
            sent.append(json.loads(request.content))
            chunk = {
                "choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]
            }
            return httpx.Response(
                200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            for kind in (executor.ScreenPrefill, FramePrefill):
                prefill = kind("http://localhost/v1", client, AsyncMock())
                prefill.busy = AsyncMock(return_value=False)
                frame = body(10)
                prefill.warm(frame)
                self.assertTrue(await prefill.claim(frame))
                self.assertEqual(prefill.take(frame) is not None, kind is FramePrefill)
                self.assertNotIn("rid", frame)
        screen, draft = sent
        self.assertEqual(screen["max_tokens"], 1)
        self.assertNotIn("rid", screen)
        record.assert_awaited_once()
        call = record.await_args.args[0]
        self.assertEqual(
            (call["kind"], call["turn"], call["id"]), ("draft", "phone-3", draft["rid"])
        )

    async def test_busy_admission_rechecks_only_for_confirmed_idle(self) -> None:
        busy = httpx.Response(200, json={"loads": [{"num_running_reqs": 1}]})
        idle = httpx.Response(
            200,
            json={
                "loads": [
                    {
                        "num_running_reqs": 0,
                        "num_waiting_reqs": 0,
                        "num_total_tokens": 0,
                    }
                ]
            },
        )
        for outcome in ("idle", "busy", "unknown", "timeout", "no_budget"):
            with self.subTest(outcome=outcome):
                methods: list[str] = []

                async def handle(request: httpx.Request) -> httpx.Response:
                    methods.append(request.method)
                    if request.method == "POST":
                        chunk = {
                            "choices": [
                                {"delta": {"content": "x"}, "finish_reason": "stop"}
                            ]
                        }
                        return httpx.Response(
                            200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
                        )
                    if len(methods) == 1:
                        return busy
                    if outcome == "timeout":
                        await asyncio.Event().wait()
                    if outcome == "idle":
                        return idle
                    if outcome == "busy":
                        return busy
                    return httpx.Response(200, json={"loads": [{}]})

                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(handle)
                ) as client:
                    prefill = FramePrefill(
                        "https://example.org/v1", client, AsyncMock()
                    )
                    frame = body(10)
                    deadline = asyncio.get_running_loop().time() + (
                        0.01 if outcome == "no_budget" else 1
                    )
                    prefill.warm(frame, retry_until=deadline)
                    self.assertEqual(await prefill.claim(frame), outcome == "idle")
                    if outcome == "idle":
                        self.assertIsNotNone(prefill.take(frame))
                    else:
                        await client.post("https://example.org/v1/chat/completions")
                    self.assertEqual(
                        methods,
                        ["GET"] * (1 if outcome == "no_budget" else 2) + ["POST"],
                    )
                    self.assertEqual(prefill.sent, int(outcome == "idle"))
                    prefill.close()

    async def test_cancel_during_admission_recheck(self) -> None:
        checking = asyncio.Event()
        methods: list[str] = []

        async def handle(request: httpx.Request) -> httpx.Response:
            methods.append(request.method)
            if len(methods) == 1:
                return httpx.Response(200, json={"loads": [{"num_running_reqs": 1}]})
            checking.set()
            await asyncio.Event().wait()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            prefill = FramePrefill("https://example.org/v1", client, AsyncMock())
            prefill.warm(body(10), retry_until=asyncio.get_running_loop().time() + 1)
            writing = next(iter(prefill.inflight.values()))
            await checking.wait()
            prefill.close()
            await asyncio.wait([writing])
            self.assertTrue(writing.cancelled())
            self.assertEqual(prefill.inflight, {})
            self.assertEqual(prefill.replies, {})
            self.assertEqual(methods, ["GET", "GET"])

    async def run_task(
        self,
        *,
        event_driven: bool = False,
        loads: httpx.Response = httpx.Response(404),
        shots: Iterator[bytes] | None = None,
        **fields: str,
    ) -> tuple[list[dict], list[dict], list]:
        page = MagicMock(url="http://site/", title=AsyncMock(return_value=""))
        page.screenshot = AsyncMock(
            side_effect=lambda **kwargs: next(shots) if shots else jpeg(200)
        )
        page.wait_for_load_state = AsyncMock()
        page.evaluate_handle = AsyncMock(
            return_value=MagicMock(
                as_element=MagicMock(return_value=None), dispose=AsyncMock()
            )
        )
        page.evaluate = AsyncMock(
            side_effect=lambda script, *args: (
                ["", False, False] if script.startswith("([x,y])=>") else None
            )
        )
        page.mouse.click = AsyncMock()
        early: list[dict] = []
        steps: list[dict] = []
        self.bearers: list[str | None] = []
        replies = iter(
            ["click 10 10 name field\n", "click 20 20 next\n", "done filled\n"]
        )

        def handle(request: httpx.Request) -> httpx.Response:
            self.bearers.append(request.headers.get("authorization"))
            if request.method == "GET":
                self.assertEqual(request.url.path, "/v1/loads")
                return loads
            # A step's request has an id of its own; the rest of an early request is the step's.
            body = json.loads(request.content)
            body.pop("rid", None)
            # The executor counts an early request before it sends it.
            if agent.prefill.sent > len(early):
                early.append(body)
                return reply("x")
            steps.append(body)
            return reply(next(replies))

        transport = httpx.MockTransport(handle)
        client = httpx.AsyncClient
        agent = Executor(
            "http://127.0.0.1:1/v1",
            "test",
            Tabs([page]),
            AsyncMock(),
            AsyncMock(),
            **fields,
        )
        agent.may_act.set()
        with (
            patch.object(browser, "DRAFT_STEPS", True),
            patch.object(executor, "EVENT_DRIVEN", event_driven),
            patch.dict("os.environ", {"EXECUTOR_API_KEY": "key"}),
            patch.object(
                executor.httpx,
                "AsyncClient",
                lambda **kwargs: client(transport=transport),
            ),
        ):
            self.assertEqual(await agent.run("fill the name"), "filled")
        return early, steps, agent.metrics

    async def test_settle_prefills_the_next_step(self) -> None:
        for event_driven in (False, True):
            with self.subTest(event_driven=event_driven):
                early, steps, metrics = await self.run_task(event_driven=event_driven)
                self.assertEqual(self.bearers, ["Bearer key"] * 7)
                # One early request a settle, since the page shows the same frame all through it.
                self.assertEqual(early, steps[1:])
                self.assertEqual(len(steps), 3)
                self.assertIn(
                    "NO EFFECT", steps[1]["messages"][1]["content"][1]["text"]
                )
                self.assertEqual(
                    [metric.prefilled for metric in metrics], [False, True]
                )
                system = steps[0]["messages"][0]
                self.assertEqual(system["content"].count(executor.WAIT_INSTRUCTION), 1)
                for request in steps[1:]:
                    self.assertEqual(request["messages"][0], system)

    async def test_prefill_uses_the_vision_key_and_reasoning_body(self) -> None:
        with patch.dict(
            os.environ, EXECUTOR_API_KEY="executor-key", VISION_API_KEY="vision-key"
        ):
            early, steps, metrics = await self.run_task(
                key_variable="VISION_API_KEY", reasoning="low"
            )
        # Note (Jiaxin Deng): a load check with the wrong key gets a 401, which counts as idle.
        self.assertEqual(self.bearers, ["Bearer vision-key"] * 7)
        self.assertEqual(early, steps[1:])
        for request in early:
            self.assertEqual(request["reasoning_effort"], "low")
            self.assertEqual(
                request["max_tokens"],
                executor_requests.LINE_MAX_TOKENS + executor_requests.REASONING_TOKENS,
            )
        self.assertEqual([metric.prefilled for metric in metrics], [False, True])

    async def test_moving_screen_cancels_without_replacement(self) -> None:
        # Each screen is seen by the step and again right before its click; the three early frames between two are of neither.
        shades = (0, 0, 25, 50, 75, 100, 100, 125, 150, 175, 200)
        shots = iter([jpeg(shade) for shade in shades])
        early, steps, metrics = await self.run_task(shots=shots)
        self.assertEqual((len(early), len(steps)), (2, 3))
        self.assertEqual([metric.prefilled for metric in metrics], [False, False])

    async def test_busy_server_gets_no_prefill(self) -> None:
        for count in executor_prefill.LOAD_COUNTS:
            with self.subTest(count):
                # The second rank is the busy one.
                loads = httpx.Response(200, json={"loads": [{count: 0}, {count: 1}]})
                early, _, metrics = await self.run_task(loads=loads)
                self.assertEqual(early, [])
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
                early, _, _ = await self.run_task(loads=loads)
                self.assertEqual(len(early), 2)

    async def test_failed_load_check_does_not_fail_the_step(self) -> None:
        def handle(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            prefill = FramePrefill("https://example.org/v1", client, AsyncMock())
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
            prefill = FramePrefill(f"http://127.0.0.1:{port}/v1", client, AsyncMock())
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
            prefill = FramePrefill("https://example.org/v1", client, AsyncMock())
            prefill.warm(body(10))
            task = next(iter(prefill.inflight.values()))
            await asyncio.sleep(0.01)
            prefill.close()
            await asyncio.sleep(0.01)
            self.assertTrue(task.cancelled())

    async def test_replaced_frame_cannot_hand_out_a_cancelled_draft(self) -> None:
        """Returning to an earlier frame could leave the step reading a draft whose writer never started."""
        client = AsyncMock(spec=httpx.AsyncClient)
        prefill = FramePrefill("https://example.org/v1", client, AsyncMock())
        first = body(10)
        prefill.warm(first)
        prefill.warm(body(20))
        self.assertFalse(await prefill.claim(first))
        self.assertIsNone(prefill.take(first))

    async def test_close_before_send_releases_a_waiting_step(self) -> None:
        """A step waiting for the first text could hang if the writer was cancelled before its first turn."""
        client = AsyncMock(spec=httpx.AsyncClient)
        prefill = FramePrefill("https://example.org/v1", client, AsyncMock())
        frame = body(10)
        step = asyncio.create_task(prefill.claim(frame))
        asyncio.get_running_loop().call_soon(prefill.close)
        prefill.warm(frame)
        writer = next(iter(prefill.inflight.values()))
        await asyncio.wait([writer])
        self.assertTrue(writer.cancelled())
        self.assertTrue(step.done())
        self.assertFalse(step.result())
        prefill.warm(frame)
        writer = next(iter(prefill.inflight.values()))
        self.assertFalse(await prefill.claim(frame, wait_for_text=False))
        await asyncio.wait([writer])
        self.assertTrue(writer.cancelled())

    async def test_a_step_cancels_a_prefill_of_another_frame(self) -> None:
        gate = asyncio.Event()

        async def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(404)
            await gate.wait()
            return reply("x")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            prefill = FramePrefill("https://example.org/v1", client, AsyncMock())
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

    async def test_a_new_frame_replaces_the_draft_without_asking_for_the_load(
        self,
    ) -> None:
        """The server counts the draft of the old frame as load, which would leave the new one unsent."""
        methods: list[str] = []
        count = executor_prefill.LOAD_COUNTS[0]

        async def handle(request: httpx.Request) -> httpx.Response:
            methods.append(request.method)
            if request.method == "GET":
                running = len(methods) - 1
                return httpx.Response(200, json={"loads": [{count: running}]})
            else:
                await asyncio.Event().wait()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            prefill = FramePrefill("https://example.org/v1", client, AsyncMock())
            prefill.warm(body(10))
            old = next(iter(prefill.inflight.values()))
            await asyncio.sleep(0.01)
            prefill.warm(body(20))
            await asyncio.sleep(0.01)
            self.assertTrue(old.cancelled())
            self.assertEqual(methods, ["GET", "POST", "POST"])
            prefill.close()

    async def test_a_draft_that_the_step_does_not_read_is_cancelled(self) -> None:
        """A tab title can change between the claim and the request; the old draft would then slow the new reply down."""

        class Writing(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                yield b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n'
                await asyncio.Event().wait()

        def handle(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=Writing())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            prefill = FramePrefill("https://example.org/v1", client, AsyncMock())
            prefill.busy = AsyncMock(return_value=False)
            prefill.warm(body(10))
            writing = next(iter(prefill.inflight.values()))
            self.assertTrue(await prefill.claim(body(10)))
            self.assertIsNone(prefill.take(body(20)))
            await asyncio.wait([writing], timeout=5)
            self.assertTrue(writing.cancelled())


class SettleTest(unittest.IsolatedAsyncioTestCase):
    async def settle(
        self, shades: list[int], requests: Sequence[tuple[MagicMock, int]] = ()
    ) -> bytes | None:
        """Settles after a click on a page of shade 0 that shows each shade in turn. A request is sent before the click and answered by the given screenshot."""
        shots = iter(shades)
        taken = 0

        async def screenshot(**kwargs: str | int) -> bytes:
            nonlocal taken
            taken += 1
            for request, answered_by in requests:
                if answered_by == taken:
                    tabs.finish_request(request)
                else:
                    pass
            return jpeg(next(shots))

        page = MagicMock(url="http://site/", title=AsyncMock(return_value=""))
        page.screenshot = screenshot
        page.wait_for_load_state = AsyncMock()
        page.evaluate = AsyncMock(return_value=None)
        tabs = Tabs([page])
        agent = Executor("", "test", tabs, AsyncMock(), AsyncMock())
        agent.prefill = MagicMock(
            frames_at_s=executor_prefill.PREFILL_AT_S,
            waits_for_still_page=False,
            drafts=True,
        )
        self.warm = agent.prefill.warm
        self.close = agent.prefill.close
        for request, _ in requests:
            tabs.expect(request)
        with patch.object(browser, "SETTLE_S", 0.4):
            return await agent.settle("task", [], ScreenSample(jpeg(0)), None)

    async def test_a_page_that_has_answered_gets_no_more_time(self) -> None:
        self.assertEqual(await self.settle([50, 100, 100]), jpeg(100))
        self.warm.assert_called_once()
        self.close.assert_called_once()

    async def test_a_page_that_has_not_answered_gets_the_whole_time(self) -> None:
        request = MagicMock()
        for name, shades, requests in (
            ("nothing changed", [0, 0, 0], []),
            ("still changing", [50, 50, 100], []),
            ("loading", [50, 50, 50], [(request, 0)]),
            ("answer not shown yet", [50, 50, 50], [(request, 3)]),
        ):
            with self.subTest(name):
                self.assertIsNone(await self.settle(shades, requests))

    async def test_a_request_that_waits_for_news_does_not_hold_the_page(self) -> None:
        with patch.object(tabs_module, "ANSWER_S", 0):
            shot = await self.settle([50, 50, 50], [(MagicMock(), 0)])
        self.assertEqual(shot, jpeg(50))
        self.assertEqual(self.warm.call_count, 2)
        self.close.assert_not_called()
        self.assertEqual(
            self.warm.call_args.args[0]["messages"][1]["content"][0]["image_url"][
                "url"
            ],
            executor_requests.data_url(jpeg(50)),
        )


def test_listen_capability_requires_cache_and_load_reporting() -> None:
    async def run(cache: bool | None, loads: list) -> tuple[bool, list[str]]:
        paths = []

        def respond(request: httpx.Request) -> httpx.Response:
            paths.append(request.url.path)
            if request.url.path.endswith("/server_info"):
                return httpx.Response(200, json={"disable_radix_cache": cache})
            return httpx.Response(200, json={"loads": loads})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            supported = await supports_listen_prefill(
                client, "https://example.org/proxy/v1", "EXECUTOR_API_KEY"
            )
        return supported, paths

    idle = [{"num_running_reqs": 0, "num_waiting_reqs": 0, "num_total_tokens": 0}]
    assert asyncio.run(run(False, idle)) == (
        True,
        ["/proxy/server_info", "/proxy/v1/loads"],
    )
    assert not asyncio.run(run(True, idle))[0]
    assert not asyncio.run(run(None, idle))[0]
    assert not asyncio.run(run(False, []))[0]
    assert not asyncio.run(run(False, [{"num_running_reqs": 1}]))[0]
    assert prefix_request({"max_completion_tokens": 50}) == {"max_completion_tokens": 1}
    assert prefix_request({"max_tokens": 50}) == {"max_tokens": 1}


@pytest.mark.parametrize(
    ("status", "stream"),
    [
        (500, ""),
        (200, 'data: {"error":{"message":"model failed"}}\n\ndata: [DONE]\n\n'),
        (200, "data: invalid-json\n\ndata: [DONE]\n\n"),
        (200, 'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'),
    ],
)
def test_native_listen_does_not_retry_failed_posts(status, stream) -> None:
    async def run() -> None:
        posts = []

        def respond(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "loads": [
                            {
                                "num_running_reqs": 0,
                                "num_waiting_reqs": 0,
                                "num_total_tokens": 0,
                            }
                        ]
                    },
                )
            posts.append(request)
            return httpx.Response(status, text=stream)

        async with ModelClient(transport=httpx.MockTransport(respond)) as client:
            owner = executor.ScreenPrefill(
                "http://localhost/v1", client, AsyncMock(), native_listen=True
            )
            await owner.warm_native(body(10), lambda: True)
            await owner.warm_native(body(20), lambda: True)
            assert owner.failed and owner.sent == len(posts) == 1

    asyncio.run(run())


def test_native_listen_pause_and_admission_deduplicate() -> None:
    async def run() -> None:
        loads, posts = [], []
        idle = {
            "loads": [
                {"num_running_reqs": 0, "num_waiting_reqs": 0, "num_total_tokens": 0}
            ]
        }

        def respond(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                loads.append(request)
                if len(loads) == 1:
                    return httpx.Response(
                        200,
                        json={
                            "loads": [
                                {
                                    "num_running_reqs": 1,
                                    "num_waiting_reqs": 0,
                                    "num_total_tokens": 1,
                                }
                            ]
                        },
                    )
                return httpx.Response(200, json=idle)
            posts.append(request)
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"x"},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n',
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            owner = executor.ScreenPrefill(
                "http://localhost/v1", client, AsyncMock(), native_listen=True
            )
            await owner.warm_native(body(1), lambda: True)
            await owner.warm_native(body(1), lambda: True)
            await owner.warm_native(body(1), lambda: True)
            await owner.warm_native(body(2), lambda: True)
            await owner.warm_native(body(3), lambda: True)
            assert len(loads) == 2 and len(posts) == 1 and not owner.failed

    asyncio.run(run())


def test_native_listen_rechecks_speech_after_load() -> None:
    async def run() -> None:
        probing, idle = asyncio.Event(), asyncio.Event()
        speaking = True
        loads, posts = [], []

        async def respond(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                loads.append(request)
                probing.set()
                await idle.wait()
                return httpx.Response(
                    200,
                    json={
                        "loads": [
                            {
                                "num_running_reqs": 0,
                                "num_waiting_reqs": 0,
                                "num_total_tokens": 0,
                            }
                        ]
                    },
                )
            posts.append(request)
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"x"},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n',
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            owner = executor.ScreenPrefill(
                "http://localhost/v1", client, AsyncMock(), native_listen=True
            )
            for _ in range(3):
                probing.clear()
                idle.clear()
                admission = asyncio.create_task(
                    owner.warm_native(body(1), lambda: speaking)
                )
                await probing.wait()
                speaking = False
                idle.set()
                await admission
                assert not posts and not owner.sent
                speaking = True
            assert owner.load_attempts == len(loads) == 3
            probing.clear()
            speaking = True
            await owner.warm_native(body(1), lambda: speaking)
            await owner.warm_native(body(2), lambda: speaking)
            assert len(loads) == owner.load_attempts == 4
            assert len(posts) == owner.sent == 1

    asyncio.run(run())


def test_native_listen_prefix_matches_production_request() -> None:
    from gateway.session.gateway import Gateway

    async def run() -> None:
        session = Gateway()
        try:
            camera = Executor(
                "http://localhost/v1",
                "vision",
                Tabs([MagicMock()]),
                AsyncMock(),
                AsyncMock(),
                reasoning="low",
            )
            camera.image_size = (128, 80)
            camera.offers = AsyncMock(return_value=("", "", ""))
            camera.page_controls = AsyncMock(return_value="")
            camera.tabs.describe_for_executor = AsyncMock(
                return_value="Active window: Settings"
            )
            owner = executor.ScreenPrefill(
                camera.base_url,
                session.http,
                camera.emit,
                camera=camera,
                native_listen=True,
                head=session.look_head([]),
            )
            prefix = await owner.native_body(jpeg(10))
            actual_camera = Executor(
                "http://localhost/v1",
                "vision",
                Tabs([MagicMock()]),
                AsyncMock(),
                AsyncMock(),
                reasoning="low",
            )
            actual_camera.image_size = (128, 80)
            actual_camera.offers = AsyncMock(return_value=("", "", ""))
            actual_camera.page_controls = AsyncMock(return_value="")
            actual_camera.tabs.describe_for_executor = AsyncMock(
                return_value="Active window: Settings"
            )
            task = session.look_task("open settings", alone=True, from_text=True)
            actual = await actual_camera.step_request(task, [], jpeg(10), controls=[])
            assert {k: v for k, v in prefix.items() if k != "messages"} == {
                k: v for k, v in actual.items() if k != "messages"
            }
            assert prefix["messages"][:-1] == actual["messages"][:-1]
            assert (
                prefix["messages"][-1]["content"][:-1]
                == actual["messages"][-1]["content"][:-1]
            )
            assert actual["messages"][-1]["content"][-1]["text"].startswith(
                prefix["messages"][-1]["content"][-1]["text"]
            )
        finally:
            await session.http.aclose()

    asyncio.run(run())
