"""The first screenshot step runs while the router decides, and acts only once the request is routed to it."""

import asyncio
import io
import json
import os
import time
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from gateway import executor, server
from gateway.executor import Executor, Tabs
from PIL import Image

LOOK = {"action": "look"}
DELTAS = Executor.deltas


def jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 40)).save(buffer, "JPEG")
    return buffer.getvalue()


class SpeculateTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tasks_before = asyncio.all_tasks()
        for patcher in (
            patch.object(server, "SPECULATE", True, create=True),
            patch.object(server, "route_request", self.route_request),
            patch.object(Executor, "deltas", self.fake_deltas()),
            patch.object(executor, "SETTLE_S", 0),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        await self.make_gateway()

    async def make_gateway(self, route: dict = LOOK, reply: str = "type hello") -> None:
        self.gateway = server.Gateway()
        await self.gateway.http.aclose()
        self.page = AsyncMock()
        self.page.screenshot.return_value = jpeg()
        self.gateway.tabs = Tabs([self.page])
        self.gateway.broadcast = AsyncMock()
        self.route, self.reply = route, reply
        self.routing, self.route_gate = asyncio.Event(), asyncio.Event()
        self.route_returned = False
        self.model_called = asyncio.Event()
        # (executor, client, whether the route had returned) for every screenshot model request.
        self.calls: list[tuple[Executor, object, bool]] = []

    async def route_request(self, *args: object) -> dict:
        self.routing.set()
        await self.route_gate.wait()
        self.route_returned = True
        return self.route

    def fake_deltas(self):
        test = self

        async def deltas(agent: Executor, client: object, image: str, text: str):
            test.calls.append((agent, client, test.route_returned))
            test.model_called.set()
            yield test.reply if len(test.calls) == 1 else "done ok"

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

    async def test_first_model_request_starts_before_route_returns(self) -> None:
        self.utterance("把名字填成 Ada")
        await asyncio.wait_for(self.model_called.wait(), timeout=2)
        self.assertFalse(self.route_returned)
        self.route_gate.set()
        await self.finish()
        self.page.keyboard.type.assert_awaited_once_with("hello")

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

    async def test_refused_click_and_done_wait_for_the_route(self) -> None:
        """A guard that fires before the route returns neither clicks nor reports."""
        await self.make_gateway(reply="click 1 1")
        self.utterance("One ticket")
        async with asyncio.timeout(2):
            while len(self.calls) < 2:
                await asyncio.sleep(0.01)
        self.assertEqual(self.events("done"), [])
        self.route_gate.set()
        await self.finish()
        self.page.mouse.click.assert_not_awaited()
        self.assertEqual([event["answer"] for event in self.events("done")], ["ok"])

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
                patch.object(server, "VISION_URL", "https://vision.example.org/v1"),
                patch.object(server, "VISION_REASONING", "low"),
                patch.object(server, "VISION_MODEL", "test"),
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
                    self.assertEqual(self.events("done"), [])
                    self.assertNotIn("finished", "\n".join(self.gateway.memory.lines()))
                    if route["action"] == "press_key":
                        self.page.keyboard.press.assert_awaited_once_with("Tab")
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
        self.assertTrue(self.calls[0][2])
        self.page.keyboard.type.assert_awaited_once_with("hello")

    async def test_flag_off_routes_first(self) -> None:
        with patch.object(server, "SPECULATE", False, create=True):
            self.utterance("把名字填成 Ada")
            await asyncio.wait_for(self.routing.wait(), timeout=2)
            await asyncio.sleep(0.05)
            self.assertEqual(self.calls, [])
            self.route_gate.set()
            await self.finish()
        self.assertTrue(self.calls[0][2])
        self.page.keyboard.type.assert_awaited_once_with("hello")
        self.assert_no_leak()


if __name__ == "__main__":
    unittest.main()
