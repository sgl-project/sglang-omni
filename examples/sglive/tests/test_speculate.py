"""The first screenshot step runs while the router decides, and acts only once the request is routed to it."""

import asyncio
import io
import json
import os
import time
import unittest
from dataclasses import dataclass
from unittest.mock import AsyncMock, patch

import httpx
from gateway.config import from_command_line
from gateway.executor import browser, executor, prompts
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.router import route_request
from gateway.session import routing
from gateway.session.gateway import Gateway, ModelClient
from gateway.session.listen_ahead import ListenAhead
from patching import patched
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

    async def test_first_model_request_starts_before_route_returns(self) -> None:
        self.utterance("把名字填成 Ada")
        await asyncio.wait_for(self.model_called.wait(), timeout=2)
        self.assertFalse(self.route_returned)
        self.route_gate.set()
        await self.finish()
        self.page.keyboard.type.assert_awaited_once_with("hello")

    def enable_adaptive(self, url: str = "http://127.0.0.1:8100/v1") -> None:
        options = from_command_line(["--adaptive-speculation"])
        self.enterContext(
            patch.object(routing, "ADAPTIVE_SPECULATION", options.adaptive_speculation)
        )
        self.enterContext(patch.object(routing, "VISION_URL", url))

    async def adaptive_turn(
        self,
        action: str,
        *,
        early: bool,
        checked: asyncio.Event | None = None,
        text: str = "下一步",
    ) -> None:
        self.route = {"action": action, "key": "Tab"}
        self.calls.clear()
        self.routing.clear()
        self.route_gate.clear()
        self.route_returned = False
        self.model_called.clear()
        self.utterance(text)
        await asyncio.wait_for(self.routing.wait(), timeout=2)
        if checked:
            await asyncio.wait_for(checked.wait(), timeout=2)
            checked.clear()
        else:
            pass
        if early:
            await asyncio.wait_for(self.model_called.wait(), timeout=2)
        else:
            self.assertFalse(self.model_called.is_set())
        self.route_gate.set()
        await self.finish()
        self.assertEqual(self.events("error"), [])
        if early or action == "look":
            self.assertEqual(self.calls[0][2], not early)
        else:
            self.assertEqual(self.calls, [])

    async def test_adaptive_pauses_and_resumes_per_conversation(self) -> None:
        self.enable_adaptive("https://vision.example.org/v1")
        load = self.enterContext(patch.object(routing, "server_busy"))
        await self.adaptive_turn("press_key", early=True)
        await self.adaptive_turn("ignore", early=True)
        await self.adaptive_turn("ignore", early=False)
        await self.gateway.open_conversation("another")
        await self.adaptive_turn("ignore", early=True)
        await self.gateway.open_conversation(None)
        await self.adaptive_turn("look", early=False)
        await self.adaptive_turn("look", early=True)
        self.assertEqual(self.page.keyboard.type.await_count, 2)
        load.assert_not_awaited()
        self.assert_no_leak()

    async def test_late_typed_route_does_not_repopulate_forgotten_openings(
        self,
    ) -> None:
        self.enable_adaptive("https://vision.example.org/v1")
        self.route = {"action": "ignore"}
        for started in (True, False):
            with self.subTest(started=started):
                self.routing.clear()
                self.route_gate.clear()
                self.gateway.start_text("previous client", time.perf_counter())
                if started:
                    await asyncio.wait_for(self.routing.wait(), timeout=2)
                else:
                    pass
                self.gateway.forget_conversations()
                self.route_gate.set()
                await self.finish()
                self.assertEqual(self.events("error"), [])
                self.assertFalse(self.gateway.memory.nonvisual_openings)
                self.assert_no_leak()
        await self.adaptive_turn("ignore", text="new client", early=True)
        self.assertEqual(list(self.gateway.memory.nonvisual_openings), ["new"])

    async def test_only_repeated_openings_pause_after_two_nonvisual_routes(
        self,
    ) -> None:
        self.enable_adaptive("https://vision.example.org/v1")
        await self.adaptive_turn("press_key", text="Press the Tab key now.", early=True)
        await self.adaptive_turn("ignore", text="输入名字", early=True)
        await self.adaptive_turn("ignore", text="Please PRESS Escape.", early=False)
        await self.adaptive_turn("ignore", text="請幫我，輸入地址", early=False)
        await self.adaptive_turn("ignore", text="Choose a file.", early=True)
        self.page.keyboard.type.assert_not_awaited()
        await self.adaptive_turn("look", text="Press the blue circle.", early=True)
        await self.adaptive_turn("look", text="输入标题", early=True)
        self.assertEqual(self.page.keyboard.type.await_count, 2)
        self.assert_no_leak()

    async def test_short_visual_request_resumes_early_in_both_languages(self) -> None:
        self.enable_adaptive("https://vision.example.org/v1")
        for text in ("Select Amber.", "请点一下蓝色。"):
            await self.adaptive_turn("press_key", text="Press Tab.", early=True)
            await self.adaptive_turn("press_key", text="Press End.", early=True)
            await self.adaptive_turn("look", text=text, early=True)
        self.assertEqual(self.page.keyboard.type.await_count, 2)
        self.assert_no_leak()

    async def test_instant_look_resets_nonvisual_openings(self) -> None:
        self.enable_adaptive("https://vision.example.org/v1")
        await self.adaptive_turn("press_key", text="Press Tab.", early=True)
        await self.adaptive_turn("press_key", text="Press Escape.", early=True)
        self.assertEqual(
            list(self.gateway.memory.nonvisual_openings), ["press", "press"]
        )
        self.reply = "done ok"
        with patch.object(routing, "route_request", route_request):
            self.utterance("Type Alice then submit")
            await self.finish()
        self.assertEqual(self.events("error"), [])
        self.assertEqual(self.events("task")[-1]["route"], "look")
        self.assertFalse(self.gateway.memory.nonvisual_openings)
        await self.adaptive_turn("look", text="Press the amber button.", early=True)
        self.assert_no_leak()

    async def test_new_opening_cannot_bypass_a_busy_queue_or_a_partial_transcript(
        self,
    ) -> None:
        self.enable_adaptive()
        self.gateway.memory.nonvisual_openings.extend(("press", "type"))
        load = self.enterContext(
            patch.object(routing, "server_busy", return_value=True)
        )
        final = self.utterance("Click the Ocean button once.", final=False)
        await asyncio.wait_for(self.routing.wait(), timeout=2)
        self.route_gate.set()
        final.set()
        await self.finish()
        load.assert_not_awaited()
        self.assertTrue(self.calls[0][2])
        self.gateway.memory.nonvisual_openings.extend(("press", "type"))
        await self.adaptive_turn(
            "look", text="Click the Ocean button once.", early=False
        )
        load.assert_awaited_once()
        self.assert_no_leak()

    async def test_adaptive_defers_only_while_requests_are_queued(self) -> None:
        self.enable_adaptive()
        probes = []
        checked = asyncio.Event()

        def respond(request: httpx.Request) -> httpx.Response:
            probes.append((str(request.url), request.headers.get("authorization")))
            checked.set()
            if len(probes) == 3:
                raise httpx.ReadTimeout("load unavailable")
            else:
                waiting = int(len(probes) == 1)
                loads = [None, {"num_running_reqs": 1}, {"num_waiting_reqs": waiting}]
                return httpx.Response(200, json={"loads": loads})

        with patch.dict(os.environ, VISION_API_KEY="vision-key"):
            transport = httpx.MockTransport(respond)
            async with httpx.AsyncClient(transport=transport) as self.gateway.http:
                await self.adaptive_turn("look", early=False, checked=checked)
                await self.adaptive_turn("look", early=True, checked=checked)
                await self.adaptive_turn("look", early=True, checked=checked)
        self.assertEqual(
            probes, [("http://127.0.0.1:8100/v1/loads", "Bearer vision-key")] * 3
        )
        self.assertEqual(self.page.keyboard.type.await_count, 3)
        self.assert_no_leak()

    async def test_late_load_reply_cannot_start_a_second_or_cancelled_run(self) -> None:
        self.enable_adaptive()
        checking = asyncio.Event()

        async def slow(*args: object, **kwargs: object) -> bool:
            checking.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return False

        with patch.object(routing, "server_busy", slow):
            self.utterance("把名字填成 Ada")
            await asyncio.wait_for(checking.wait(), timeout=2)
            await self.gateway.stop("button")
            await self.finish()
            self.page.screenshot.assert_not_awaited()
            self.assert_no_leak()

            checking.clear()
            self.utterance("把名字填成 Ada")
            await asyncio.wait_for(checking.wait(), timeout=2)
            self.route_gate.set()
            await self.finish()
        self.assertTrue(self.calls[0][2])
        self.page.keyboard.type.assert_awaited_once_with("hello")
        self.assert_no_leak()

    async def test_stop_during_load_check_blocks_an_early_step(self) -> None:
        self.enable_adaptive()
        stopping = asyncio.Event()

        async def route(*args: object) -> dict:
            try:
                return await self.route_request(*args)
            except asyncio.CancelledError:
                stopping.set()
                await self.route_gate.wait()
                raise

        async def idle(*args: object, **kwargs: object) -> bool:
            await stopping.wait()
            self.route_gate.set()
            return False

        with (
            patch.object(routing, "route_request", route),
            patch.object(routing, "server_busy", idle),
            patch.object(Executor, "run") as run,
        ):
            self.utterance("保存草稿")
            await asyncio.wait_for(self.routing.wait(), timeout=2)
            await asyncio.wait_for(self.gateway.stop("button"), timeout=2)
        run.assert_not_called()
        self.assert_no_leak()

    async def test_window_switch_during_load_check_waits_for_look(self) -> None:
        self.enable_adaptive()
        desktop = Desktop()
        self.gateway.tabs = Tabs([desktop])

        async def idle(*args: object, **kwargs: object) -> bool:
            await self.routing.wait()
            desktop.window = 2
            self.route_gate.set()
            return False

        with (
            patch.object(routing, "server_busy", idle),
            patch.object(Executor, "run", return_value="done") as run,
            patched("session", "DESKTOP", True),
        ):
            self.utterance("保存草稿")
            await self.finish()
        run.assert_called_once()
        run.assert_awaited_once()
        self.assertEqual(self.events("error"), [])
        self.assert_no_leak()

    async def test_ready_events_take_precedence_over_an_idle_queue(self) -> None:
        self.enable_adaptive()
        self.route = {"action": "ignore"}
        desktop = Desktop()
        self.gateway.tabs = Tabs([desktop])
        loop = asyncio.get_running_loop()
        for event in ("stop", "switch", "disconnect", "routed"):
            with self.subTest(event=event):
                self.routing.clear()
                self.route_gate.clear()
                desktop.window = 1
                checked = asyncio.Event()
                stopped = None

                async def idle(*args: object, **kwargs: object) -> bool:
                    nonlocal stopped
                    await self.routing.wait()
                    if event == "stop":
                        stopped = asyncio.create_task(self.gateway.stop("button"))
                    elif event == "switch":
                        loop.call_soon(setattr, desktop, "window", 2)
                    elif event == "disconnect":
                        loop.call_soon(self.gateway.forget_conversations)
                    else:
                        self.route_gate.set()
                    loop.call_soon(self.route_gate.set)
                    checked.set()
                    return False

                with (
                    patch.object(routing, "server_busy", idle),
                    patch.object(Executor, "run", return_value="done") as run,
                    patched("session", "DESKTOP", True),
                ):
                    self.gateway.start_text("保存草稿", time.perf_counter())
                    await asyncio.wait_for(checked.wait(), timeout=2)
                    if stopped is not None:
                        await asyncio.wait_for(stopped, timeout=2)
                    else:
                        await self.finish()
                run.assert_not_called()
                self.assertEqual(self.events("error"), [])
                self.assert_no_leak()

    async def test_forgotten_request_does_not_start_hosted_vision(self) -> None:
        self.enable_adaptive("https://vision.example.org/v1")
        self.route = {"action": "ignore"}
        with (
            patch.object(routing, "server_busy") as probe,
            patch.object(Executor, "run", return_value="done") as run,
        ):
            self.gateway.start_text("previous client", time.perf_counter())
            self.gateway.forget_conversations()
            await asyncio.wait_for(self.routing.wait(), timeout=2)
            self.route_gate.set()
            await self.finish()
        probe.assert_not_awaited()
        run.assert_not_called()
        self.assertEqual(self.events("error"), [])
        self.assert_no_leak()

    async def test_router_answers_while_listen_ahead_checks_a_draft(self) -> None:
        self.enable_adaptive()
        listener = self.gateway.listen_ahead = ListenAhead(self.gateway)
        for action in ("ignore", "look"):
            with self.subTest(action=action):
                self.route = {"action": action}
                self.routing.clear()
                self.route_gate.clear()
                finished = asyncio.Event()

                async def idle(*args: object, **kwargs: object) -> bool:
                    await self.routing.wait()
                    asyncio.current_task().add_done_callback(lambda _: finished.set())
                    self.route_gate.set()
                    return False

                async def settle(text: str) -> None:
                    await asyncio.wait_for(finished.wait(), timeout=2)

                with (
                    patch.object(routing, "server_busy", idle),
                    patch.object(listener, "settle", settle),
                    patch.object(Executor, "run", return_value="done") as run,
                ):
                    self.utterance("打开文档")
                    await self.finish()
                self.assertTrue(finished.is_set())
                self.assertEqual(run.await_count, int(action == "look"))
                self.assertEqual(self.events("error"), [])
                self.assert_no_leak()

    async def test_invalid_route_blocks_a_late_load_reply(self) -> None:
        self.enable_adaptive()
        checking = asyncio.Event()
        answered = asyncio.Event()
        checked = asyncio.Event()

        async def invalid(*args: object) -> dict:
            await checking.wait()
            raise ValueError

        async def idle(*args: object, **kwargs: object) -> bool:
            checking.set()
            try:
                await answered.wait()
            finally:
                checked.set()
            return False

        async def announce(name: str) -> None:
            answered.set()
            await checked.wait()

        with (
            patch.object(routing, "route_request", invalid),
            patch.object(routing, "server_busy", idle),
            patch.object(self.gateway, "model_answered", announce),
            patch.object(Executor, "run") as run,
        ):
            self.utterance("保存草稿")
            await self.finish()
        run.assert_not_called()
        self.assert_no_leak()

    async def test_failed_queue_check_is_not_retried(self) -> None:
        self.enable_adaptive()
        probes = []

        def unavailable(request: httpx.Request) -> httpx.Response:
            probes.append(request.url.path)
            return httpx.Response(503)

        transport = httpx.MockTransport(unavailable)
        async with ModelClient(transport=transport) as self.gateway.http:
            await self.adaptive_turn("look", early=True)
        self.assertEqual(probes, ["/v1/loads"])
        self.assert_no_leak()

    async def test_discarded_partial_does_not_change_the_route_history(self) -> None:
        self.enable_adaptive("https://vision.example.org/v1")
        await self.adaptive_turn("ignore", early=True)
        self.route_gate.clear()
        self.model_called.clear()
        self.utterance("下一步", final=False)
        await asyncio.wait_for(self.model_called.wait(), timeout=2)
        self.route_gate.set()
        await asyncio.sleep(0)
        await self.gateway.stop("button")
        await self.finish()
        await self.adaptive_turn("look", early=True)
        self.assert_no_leak()

    async def test_no_speculate_disables_adaptive_load_checks(self) -> None:
        self.enable_adaptive()
        with (
            patch.object(routing, "SPECULATE", False),
            patch.object(routing, "server_busy") as load,
        ):
            await self.adaptive_turn("look", early=False)
        load.assert_not_awaited()
        self.assert_no_leak()

    async def test_a_window_switch_while_routing_plans_on_the_new_window(self) -> None:
        desktop = Desktop()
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

    async def test_unfinished_tasks_report_terminal_failure(self) -> None:
        for reply, status in (
            ("I have no command.", "failed"),
            ("type hello", "stuck"),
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
        with patch.object(routing, "SPECULATE", False, create=True):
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
