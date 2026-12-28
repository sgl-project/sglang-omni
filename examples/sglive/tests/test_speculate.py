"""The first screenshot step runs while the router decides, and acts only once the request is routed to it."""

import asyncio
import io
import json
import os
import time
import unittest
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from gateway import router
from gateway.executor import browser, executor, prompts
from gateway.executor.executor import Executor
from gateway.executor.speculation import Speculation
from gateway.executor.tabs import Tabs
from gateway.session import routing
from gateway.session.gateway import Gateway
from patching import FakeObservation, patched, unfocused_page
from PIL import Image

LOOK = {"action": "look"}
DELTAS = Executor.deltas


def jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 40)).save(buffer, "JPEG")
    return buffer.getvalue()


@dataclass(frozen=True)
class Target:
    window: int
    image_size: tuple = (1280, 800)
    size: tuple = (2560, 1600)
    display_id: int = 1  # on a display; the multi-display code reads it

    def point(self, x: int, y: int) -> tuple[float, float]:
        return x / 1000 * self.size[0], y / 1000 * self.size[1]

    def image_point(self, point: tuple[float, float]) -> tuple[float, float]:
        return (
            point[0] * self.image_size[0] / self.size[0],
            point[1] * self.image_size[1] / self.size[1],
        )


class Desktop:
    """The front window of a fake desktop; records every input that reached it."""

    url = "desktop://fake"

    def __init__(self) -> None:
        self.window, self.injected = 1, []

    def foreground(self) -> Target:
        return Target(self.window)

    def focus(self, target: Target) -> None:
        return None

    def apps_on_other_screens(self) -> list[str]:
        return []

    def windows_on_screen(self, size: tuple[int, int]) -> str:
        return ""

    async def title(self) -> str:
        return "Editor"

    async def screenshot(self, **kwargs) -> bytes:
        return jpeg()

    async def page_ready(self, target) -> bool:
        return False

    async def elements(self, target: Target | None = None) -> list:
        return []

    def hit(self, target: Target, action: dict) -> None:
        return None

    def buttons_within(self, target, action: dict, hits: tuple, controls) -> list:
        return []

    def security_switch(self, target, action, hits, controls, entry) -> None:
        return None

    def same_hits(self, target, before: tuple, after: tuple) -> bool:
        return before == after

    async def action_hits(self, target: Target, action: dict) -> tuple:
        return (self.hit(target, action),)

    async def act(self, target: Target, action: dict, control=None, **kwargs) -> None:
        self.injected.append((target.window, action["action"]))


class SpeculateTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tasks_before = asyncio.all_tasks()
        for patcher in (
            patch.object(routing, "SPECULATE", True, create=True),
            patch.object(routing, "route_request", self.route_request),
            patch.object(Executor, "deltas", self.fake_deltas()),
            patch.object(browser, "SETTLE_S", 0),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        await self.make_gateway()

    async def make_gateway(self, route: dict = LOOK, reply: str = "type hello") -> None:
        self.gateway = Gateway()
        await self.gateway.http.aclose()
        self.page = unfocused_page()
        self.page.on = MagicMock()
        self.page.remove_listener = MagicMock()
        self.page.is_closed = MagicMock(return_value=False)
        self.page.screenshot.return_value = jpeg()
        self.gateway.tabs = Tabs([self.page])
        self.gateway.broadcast = AsyncMock()
        self.route, self.reply = route, reply
        self.routing, self.route_gate = asyncio.Event(), asyncio.Event()
        self.route_returned = False
        self.model_called = asyncio.Event()
        # (executor, client, whether the route had returned) for every screenshot model request.
        self.calls: list[tuple[Executor, object, bool]] = []

    async def route_request(self, *args: object, **options: object) -> dict:
        self.routing.set()
        await self.route_gate.wait()
        self.route_returned = True
        return self.route

    def fake_deltas(self):
        test = self

        async def deltas(agent: Executor, client: object, image: str, text: str):
            test.calls.append((agent, client, test.route_returned))
            test.model_called.set()
            asked_again = text.endswith(prompts.NO_ACTION_NOTE)
            yield test.reply if len(test.calls) == 1 or asked_again else "done ok"

        return deltas

    def utterance(self, text: str, final: bool = True) -> asyncio.Event:
        """Starts the request as the microphone path does; the returned event marks the utterance final."""
        done = asyncio.Event()
        if final:
            done.set()
        self.gateway.hold()
        self.gateway.pending = asyncio.create_task(
            self.gateway.handle_utterance(text, time.perf_counter(), done)
        )
        return done

    async def finish(self) -> None:
        if self.gateway.pending:
            await asyncio.wait_for(asyncio.shield(self.gateway.pending), timeout=5)
        if self.gateway.task and not self.gateway.task.done():
            await asyncio.wait_for(asyncio.shield(self.gateway.task), timeout=5)
        await asyncio.sleep(0)

    def assert_no_leak(self) -> None:
        for _, client, _ in self.calls:
            self.assertTrue(client.is_closed)
        current = asyncio.current_task()
        left = [
            task
            for task in asyncio.all_tasks() - self.tasks_before
            if task is not current and not task.done()
        ]
        self.assertEqual(left, [])

    def events(self, kind: str) -> list[dict]:
        return [
            call.args[0]
            for call in self.gateway.broadcast.await_args_list
            if call.args[0]["type"] == kind
        ]

    async def test_usage_coverage_is_independent_of_stream_closure(self) -> None:
        from gateway import server

        agent = Executor("", "test", self.gateway.tabs, AsyncMock(), AsyncMock())
        agent.speculation = Speculation(self.gateway.speculation)

        # A consumer can close a generator without cancelling its HTTP read.
        async def response():
            async with agent.visual_request():
                agent.read_chunk(
                    'data: {"choices":[{"delta":{"content":"A"}}],"usage":null}'
                )
                yield "A"

        stream = response()
        await anext(stream)
        await stream.aclose()
        async with agent.visual_request():
            agent.read_chunk('data: {"choices":[{"finish_reason":"stop","delta":{}}]}')
        async with agent.visual_request():
            agent.read_chunk(
                'data: {"choices":[{"finish_reason":"stop","delta":{}}],"usage":{"prompt_tokens":7,"completion_tokens":0}}'
            )
        agent.speculation.decide("discarded")
        with patch.object(server, "gateway", self.gateway):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app), base_url="http://test"
            ) as client:
                response = await client.get("/metrics/speculation")
                response.raise_for_status()
                counts = response.json()
                self.assertEqual(
                    (await client.get("/metrics")).json(), self.gateway.summary()
                )
        self.assertEqual(counts["discarded_requests"], 3)
        self.assertEqual(counts["discarded_consumer_closed"], 1)
        self.assertEqual(counts["discarded_missing_during_stream"], 1)
        self.assertEqual(counts["discarded_missing_after_finish"], 1)
        self.assertEqual(counts["discarded_complete"], 1)
        self.assertEqual(counts["discarded_completion_tokens"], 0)
        self.assertNotIn("discarded_cancelled", counts)

    async def test_retry_does_not_inherit_usage_and_later_steps_are_excluded(
        self,
    ) -> None:
        agent = Executor("", "test", self.gateway.tabs, AsyncMock(), AsyncMock())
        totals = self.gateway.speculation
        agent.speculation = Speculation(totals)
        with self.assertRaises(httpx.ReadError):
            async with agent.visual_request():
                agent.read_chunk('data: {"usage":{"prompt_tokens":12},"choices":[]}')
                raise httpx.ReadError("disconnected")
        async with agent.visual_request():
            agent.speculation.decide("adopted")
            agent.read_chunk('data: {"usage":{"completion_tokens":3},"choices":[]}')
        async with agent.visual_request():
            agent.read_chunk(
                'data: {"usage":{"prompt_tokens":9,"completion_tokens":7},"choices":[]}'
            )
        self.assertEqual(totals["requests_started"], 2)
        self.assertEqual(totals["adopted_requests"], 2)
        self.assertEqual(totals["adopted_failed"], 1)
        self.assertEqual(totals["adopted_partial"], 2)
        self.assertEqual(totals["adopted_complete"], 0)
        self.assertEqual(totals["adopted_partial_prompt_tokens"], 12)
        self.assertEqual(totals["adopted_partial_completion_tokens"], 3)

    async def test_unadopted_run_reports_usage_without_emitting_actions(self) -> None:
        """Cancellation before upload, during streaming and after a full reply are different."""
        for phase in ("before", "missing", "partial", "complete", "failed"):
            with self.subTest(phase=phase):
                await self.make_gateway({"action": "ignore"})
                ready = asyncio.Event()
                hold = asyncio.Event()

                async def capture(**kwargs):
                    ready.set()
                    await hold.wait()

                class Stream(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        if phase == "missing":
                            ready.set()
                            await hold.wait()
                        yield b'data: {"choices":[{"delta":{"content":"done ok"}}],"usage":{"prompt_tokens":100,"completion_tokens":1}}\n\n'
                        if phase == "partial":
                            ready.set()
                            await hold.wait()
                        yield b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":4}}\n\ndata: [DONE]\n\n'
                        ready.set()

                def respond(request):
                    if phase == "failed":
                        ready.set()
                        return httpx.Response(400)
                    return httpx.Response(200, stream=Stream())

                if phase == "before":
                    self.page.screenshot.side_effect = capture
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(respond)
                ) as self.gateway.http:
                    with patch.object(Executor, "deltas", DELTAS):
                        self.utterance("把名字填成 Ada")
                        await asyncio.wait_for(ready.wait(), 2)
                        self.route_gate.set()
                        await self.finish()
                totals = self.gateway.speculation
                self.assertEqual(totals["started"], 1)
                self.assertEqual(totals["discarded"], 1)
                self.assertEqual(totals["requests_started"], int(phase != "before"))
                self.assertEqual(
                    totals["discarded_requests"], totals["requests_started"]
                )
                self.assertEqual(totals["discarded_complete"], int(phase == "complete"))
                self.assertEqual(
                    totals["discarded_cancelled"], int(phase in ("missing", "partial"))
                )
                self.assertEqual(
                    totals["discarded_missing"], int(phase in ("missing", "failed"))
                )
                self.assertEqual(
                    totals["discarded_missing_before_chunk"],
                    int(phase in ("missing", "failed")),
                )
                self.assertEqual(totals["discarded_failed"], int(phase == "failed"))
                self.assertEqual(totals["discarded_partial"], int(phase == "partial"))
                self.assertEqual(
                    totals["discarded_prompt_tokens"], 100 if phase == "complete" else 0
                )
                self.assertEqual(
                    totals["discarded_completion_tokens"],
                    4 if phase == "complete" else 0,
                )
                self.assertEqual(
                    totals["discarded_partial_prompt_tokens"],
                    100 if phase == "partial" else 0,
                )
                self.assertEqual(self.events("action"), [])
                self.assertNotIn("done ok", str(self.gateway.memory.lines()))

    async def test_only_the_speculative_stream_counts_once(self) -> None:
        calls = []

        async def respond(request):
            calls.append(request)
            self.model_called.set()
            if len(calls) == 1:
                await self.route_gate.wait()
                text = "key Tab\nkey Tab\n"
            else:
                text = "done finished"
            chunk = {
                "choices": [{"delta": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 7},
            }
            return httpx.Response(
                200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        ) as self.gateway.http:
            with (
                patch.object(Executor, "deltas", DELTAS),
                patch.object(Executor, "moved_on", AsyncMock(return_value=False)),
            ):
                self.utterance("按两次制表键")
                await asyncio.wait_for(self.model_called.wait(), 2)
                self.route_gate.set()
                await self.finish()
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.events("action")), 2)
        totals = self.gateway.speculation
        self.assertEqual(totals["adopted"], 1)
        self.assertEqual(totals["requests_started"], 1)
        self.assertEqual(totals["adopted_requests"], 1)
        self.assertEqual(totals["adopted_prompt_tokens"], 20)
        self.assertEqual(totals["adopted_completion_tokens"], 7)

    async def test_first_model_request_starts_before_route_returns(self) -> None:
        self.utterance("把名字填成 Ada")
        await asyncio.wait_for(self.model_called.wait(), timeout=2)
        self.assertFalse(self.route_returned)
        self.route_gate.set()
        await self.finish()
        self.page.keyboard.type.assert_awaited_once_with("hello")

    async def test_a_window_switch_while_routing_plans_on_the_new_window(self) -> None:
        desktop = Desktop()
        desktop.screen_stream = MagicMock(generation=0)
        desktop.dispatch_timing = {}
        desktop.stop_capture = AsyncMock()
        desktop.observation = lambda target, permission, current: FakeObservation(
            desktop, target, permission
        )
        self.gateway.tabs = Tabs([desktop])
        planned: list[Executor] = []

        async def deltas(agent: Executor, client: object, image: str, text: str):
            first = agent not in planned
            planned.append(agent)
            self.model_called.set()
            yield "click 500 500 Save" if first else "done ok"

        with (
            patch.object(Executor, "deltas", deltas),
            patched("session", "DESKTOP", True),
            patched("executor", "DESKTOP", True),
            patched("executor", "MACOS", True),
            patched("executor", "STYLE", "line"),
        ):
            self.utterance("保存草稿")
            await asyncio.wait_for(self.model_called.wait(), timeout=2)
            desktop.window = 2  # the user switched windows while the router decided
            self.route_gate.set()
            await self.finish()
        self.assertEqual(desktop.injected, [(2, "click")])
        self.assertEqual(self.gateway.speculation["discarded"], 1)
        self.assertEqual(self.events("error"), [])
        self.assert_no_leak()

    async def test_a_front_window_that_cannot_be_read_leaves_no_run_behind(
        self,
    ) -> None:
        desktop = Desktop()
        self.gateway.tabs = Tabs([desktop])
        read, reads = desktop.foreground, []

        def foreground() -> Target:
            reads.append(len(self.calls))
            if len(reads) == 2:
                # The read for the speculative run, as while a display goes away.
                raise RuntimeError("No active display")
            return read()

        desktop.foreground = foreground
        with (
            patched("session", "DESKTOP", True),
            patched("executor", "DESKTOP", True),
            patched("executor", "MACOS", True),
            patched("executor", "STYLE", "line"),
        ):
            self.utterance("保存草稿")
            self.route_gate.set()
            await asyncio.gather(self.gateway.pending, return_exceptions=True)
            await asyncio.sleep(0.15)
        self.assertGreaterEqual(len(reads), 2)
        self.assert_no_leak()

    async def test_adopted_run_is_the_only_run(self) -> None:
        self.utterance("把名字填成 Ada")
        await asyncio.wait_for(self.model_called.wait(), timeout=2)
        self.route_gate.set()
        await self.finish()
        self.assertEqual(
            {id(agent) for agent, _, _ in self.calls}, {id(self.gateway.executor)}
        )
        self.assertFalse(self.calls[0][2])
        self.page.keyboard.type.assert_awaited_once_with("hello")
        self.assert_no_leak()

    async def test_speculative_run_uses_the_vision_endpoint(self) -> None:
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            effort = json.loads(request.content).get("reasoning_effort")
            bearer = request.headers.get("authorization")
            requests.append((str(request.url), bearer, effort, self.route_returned))
            self.model_called.set()
            chunk = {"choices": [{"index": 0, "delta": {"content": "done ok"}}]}
            return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\n")

        transport = httpx.MockTransport(respond)
        async with httpx.AsyncClient(transport=transport) as self.gateway.http:
            with (
                patch.dict(
                    os.environ,
                    EXECUTOR_API_KEY="executor-key",
                    VISION_API_KEY="vision-key",
                ),
                patched("session", "VISION_URL", "https://vision.example.org/v1"),
                patch.object(routing, "VISION_REASONING", "low"),
                patched("session", "VISION_MODEL", "test"),
                patch.object(Executor, "deltas", DELTAS),
            ):
                self.utterance("把名字填成 Ada")
                await asyncio.wait_for(self.model_called.wait(), timeout=2)
                self.route_gate.set()
                await self.finish()
        url = "https://vision.example.org/v1/chat/completions"
        self.assertEqual(requests, [(url, "Bearer vision-key", "low", False)])

    async def test_no_action_before_look_on_final_utterance(self) -> None:
        final = self.utterance("把名字填成 Ada", final=False)
        await asyncio.wait_for(self.model_called.wait(), timeout=2)
        await asyncio.sleep(0.05)
        self.page.keyboard.type.assert_not_awaited()
        self.route_gate.set()
        await asyncio.sleep(0.05)
        self.assertTrue(self.route_returned)
        self.page.keyboard.type.assert_not_awaited()
        final.set()
        await self.finish()
        self.page.keyboard.type.assert_awaited_once_with("hello")
        self.assertEqual(
            [event["partial"] for event in self.events("user_text")], [True, False]
        )
        started, completed = self.events("action_started"), self.events("action")
        self.assertEqual(len(started), 1)
        self.assertEqual(len(completed), 1)
        self.assertEqual(started[0]["action_id"], completed[0]["action_id"])
        self.assertEqual(completed[0]["status"], "succeeded")
        self.assertEqual(self.events("done")[-1]["status"], "completed")
        self.assert_no_leak()

    async def test_action_feedback_distinguishes_execution_failure(self) -> None:
        self.page.keyboard.type.side_effect = executor.PlaywrightError(
            "Can't type here"
        )
        self.utterance("把名字填成 Ada")
        await asyncio.wait_for(self.model_called.wait(), timeout=2)
        self.route_gate.set()
        await self.finish()
        events = self.events("action")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["status"], "failed")
        self.assertEqual(events[0]["message"], "Can't type here")
        self.assertEqual(
            self.events("action_started")[0]["action_id"], events[0]["action_id"]
        )
        self.assert_no_leak()

    async def test_unfinished_tasks_report_the_terminal_result(self) -> None:
        for reply, status in (
            ("I have no command.", "failed"),
            ("type hello", "completed"),
        ):
            with self.subTest(reply=reply):
                await self.make_gateway(reply=reply)
                with patch.object(executor, "MAX_STEPS", 1):
                    self.utterance("把名字填成 Ada")
                    await asyncio.wait_for(self.model_called.wait(), timeout=2)
                    self.route_gate.set()
                    await self.finish()
                done = self.events("done")
                self.assertEqual(len(done), 1)
                self.assertEqual(done[0]["status"], status)
                if status == "completed":
                    self.page.keyboard.type.assert_awaited_once_with("hello")
                    self.assertEqual(done[0]["answer"], "ok")
                    self.assertEqual(len(self.calls), 2)
                self.assert_no_leak()

    async def test_streamed_router_cancels_only_the_draft_before_arguments(
        self,
    ) -> None:
        """A key may cancel the screenshot early, but only a complete router reply can press it."""
        for fallback in (False, True):
            with self.subTest(fallback=fallback):
                await self.make_gateway()
                started = asyncio.Event()
                cancelled = asyncio.Event()
                release = asyncio.Event()

                class Visual(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        started.set()
                        try:
                            await release.wait()
                            yield b'data: {"choices":[{"delta":{"content":"type stale"}}]}\n\n'
                        finally:
                            cancelled.set()

                class Router(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        await started.wait()
                        yield b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"press_"}}]}}]}\n\n'
                        yield b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"key"}}]}}]}\n\n'
                        await release.wait()
                        if fallback:
                            yield b'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"look"}}]},"finish_reason":"tool_calls"}]}\n\n'
                        else:
                            yield b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"key\\":\\"Tab\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
                        yield b"data: [DONE]\n\n"

                def respond(request: httpx.Request) -> httpx.Response:
                    body = json.loads(request.content)
                    self.assertTrue(body.get("stream"))
                    if "tools" in body:
                        return httpx.Response(200, stream=Router())
                    elif not started.is_set():
                        return httpx.Response(200, stream=Visual())
                    else:
                        return httpx.Response(
                            200,
                            text='data: {"choices":[{"delta":{"content":"done ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
                        )

                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(respond)
                ) as self.gateway.http:
                    with (
                        patch.object(routing, "STREAM_ROUTER", True),
                        patch.object(routing, "route_request", router.route_request),
                        patch.object(Executor, "deltas", DELTAS),
                    ):
                        self.utterance("Please press the tab key now")
                        try:
                            await asyncio.wait_for(cancelled.wait(), 3)
                            self.page.keyboard.press.assert_not_awaited()
                            self.assertEqual(self.events("action"), [])
                        finally:
                            release.set()
                        await self.finish()
                self.assertEqual(self.gateway.speculation["discarded"], 1)
                self.assertEqual(self.gateway.speculation["discarded_cancelled"], 1)
                if fallback:
                    self.page.keyboard.press.assert_not_awaited()
                    self.assertEqual(self.events("task")[0]["route"], "look")
                    self.assertEqual(self.events("done")[0]["answer"], "ok")
                else:
                    self.page.keyboard.press.assert_awaited_once_with("Tab")
                self.page.keyboard.type.assert_not_awaited()
                self.assert_no_leak()

    async def test_other_routes_discard_the_speculative_run(self) -> None:
        for route in ({"action": "ignore"}, {"action": "press_key", "key": "Tab"}):
            for reply in ("type hello", "done finished"):
                with self.subTest(route=route["action"], reply=reply):
                    await self.make_gateway(route, reply)
                    self.utterance("嗯好的")
                    await asyncio.wait_for(self.model_called.wait(), timeout=2)
                    await asyncio.sleep(0.05)
                    self.route_gate.set()
                    await self.finish()
                    self.page.keyboard.type.assert_not_awaited()
                    self.assertNotIn("finished", "\n".join(self.gateway.memory.lines()))
                    if route["action"] == "press_key":
                        self.page.keyboard.press.assert_awaited_once_with("Tab")
                        self.assertEqual(
                            self.events("done"),
                            [
                                {
                                    "type": "done",
                                    "status": "completed",
                                    "answer": "",
                                    "dictation": False,
                                }
                            ],
                        )
                    else:
                        self.assertEqual(self.events("done"), [])
                    self.assertEqual(len(self.calls), 1)
                    self.assert_no_leak()

    async def test_stop_during_routing_leaves_no_action(self) -> None:
        self.utterance("把名字填成 Ada")
        await asyncio.wait_for(self.model_called.wait(), timeout=2)
        await self.gateway.stop("button")
        self.route_gate.set()
        await asyncio.sleep(0.05)
        self.page.keyboard.type.assert_not_awaited()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.gateway.speculation["tasks_cancelled"], 1)
        self.assertEqual(self.gateway.speculation["discarded"], 1)
        self.assert_no_leak()

    async def test_stop_words_and_confirmation_answers_start_nothing(self) -> None:
        for text in ("停下来", "确认", "取消"):
            with self.subTest(text=text):
                await self.make_gateway()
                confirm = asyncio.get_running_loop().create_future()
                if text != "停下来":
                    self.gateway.pending_confirm = confirm
                self.route_gate.set()
                self.utterance(text)
                await self.finish()
                self.assertEqual(self.calls, [])
                self.assertFalse(self.routing.is_set())
                self.page.keyboard.type.assert_not_awaited()
                if text == "确认":
                    self.assertTrue(confirm.result())
                self.assert_no_leak()

    async def test_no_speculation_while_a_task_runs(self) -> None:
        # A correction spoken mid-task was planned on the old task's screen, then clicked the name field four times.
        self.gateway.task = asyncio.create_task(asyncio.sleep(10))
        self.utterance("等等，名字改成 Grace Hopper")
        await asyncio.wait_for(self.routing.wait(), timeout=2)
        await asyncio.sleep(0.05)
        self.assertEqual(self.calls, [])
        self.route_gate.set()
        await self.finish()
        self.assertFalse(self.gateway.speculation)
        self.assertTrue(self.calls[0][2])
        self.page.keyboard.type.assert_awaited_once_with("hello")

    async def test_correction_cannot_release_the_original_speculative_action(
        self,
    ) -> None:
        """A late answer for the first request must not type the old name during a correction."""
        correction_started = asyncio.Event()
        original_answered = asyncio.Event()
        confirm_change = asyncio.Event()

        async def deltas(agent: Executor, client: object, image: str, text: str):
            self.calls.append((agent, client, self.route_returned))
            if len(self.calls) == 1:
                self.model_called.set()
                await correction_started.wait()
                original_answered.set()
                yield "type Ada"
            elif len(self.calls) == 2:
                correction_started.set()
                await confirm_change.wait()
                yield "type Grace"
            else:
                yield "done ok"

        with (
            patch.object(Executor, "deltas", deltas),
            patch.object(routing, "judge_for_task", AsyncMock(return_value="change")),
        ):
            self.utterance("Fill in Ada")
            await asyncio.wait_for(self.model_called.wait(), 2)
            original = self.calls[0][0]
            self.route_gate.set()
            await asyncio.wait_for(original.may_act.wait(), 2)
            self.utterance("Change the name to Grace")
            await asyncio.wait_for(correction_started.wait(), 2)
            self.assertIs(self.gateway.executor, original)
            await asyncio.wait_for(original_answered.wait(), 2)
            self.page.keyboard.type.assert_not_awaited()
            confirm_change.set()
            await self.finish()
        self.assertIsNot(self.gateway.executor, original)
        self.assertIs(self.gateway.executor, self.calls[1][0])
        self.page.keyboard.type.assert_awaited_once_with("Grace")
        self.assertEqual(self.gateway.speculation["started"], 1)
        self.assertEqual(self.gateway.speculation["adopted"], 1)
        self.assertEqual(self.gateway.speculation["discarded"], 0)
        self.assert_no_leak()

    async def test_flag_off_routes_first(self) -> None:
        with patch.object(routing, "SPECULATE", False, create=True):
            self.utterance("把名字填成 Ada")
            await asyncio.wait_for(self.routing.wait(), timeout=2)
            await asyncio.sleep(0.05)
            self.assertEqual(self.calls, [])
            self.route_gate.set()
            await self.finish()
        self.assertFalse(self.gateway.speculation)
        self.assertTrue(self.calls[0][2])
        self.page.keyboard.type.assert_awaited_once_with("hello")
        self.assert_no_leak()


if __name__ == "__main__":
    unittest.main()
