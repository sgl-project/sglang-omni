"""LISTEN_PREFILL sends the screen and the known head of the request while the user speaks; step 0 reuses them."""

import asyncio
import io
import itertools
import json
import os
import unittest
from array import array
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from gateway import config
from gateway.executor import browser, executor, prompts
from gateway.executor.requests import data_url
from gateway.executor.tabs import Tabs
from gateway.session import options, routing, speech
from gateway.session.gateway import Gateway
from gateway.session.listen_ahead import AsrPartials, ListenAhead
from gateway.session.memory import EventKind
from patching import judge_by, patched, unfocused_page
from PIL import Image
from playwright.async_api import Error as PlaywrightError

LOUD = array("h", [2000] * 2048).tobytes()
QUIET = bytes(4096)
EMPTY_HEAD = 'Request: Session so far:\n(nothing yet)\nThe user now says: "'


def jpeg(shade: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 40), (shade, shade, shade)).save(buffer, "JPEG")
    return buffer.getvalue()


def text_of(body: dict) -> str:
    return body["messages"][1]["content"][1]["text"]


def image_of(body: dict) -> str:
    return body["messages"][1]["content"][0]["image_url"]["url"]


class ListenPrefillTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tasks_before = asyncio.all_tasks()
        for name, value in {
            "LISTEN_PREFILL": True,
            "SPECULATE": False,
            "LISTEN_PREFILL_PERIOD_S": 0.005,
            "route_request": self.route_request,
            "judge_for_task": judge_by(self.route_request),
        }.items():
            self.patch("session", name, value)
        self.patch("executor", "SETTLE_S", 0)
        self.patch("executor", "DRAFT_STEPS", False)
        self.gateway = Gateway()
        await self.gateway.http.aclose()
        self.page = unfocused_page()
        self.page.screenshot.return_value = jpeg(100)
        # Nothing focused: no label, no form, not disabled.
        self.page.evaluate.return_value = ["", False, False]
        self.gateway.tabs = Tabs([self.page])
        self.gateway.broadcast = AsyncMock()
        self.gateway.clients = {MagicMock()}
        self.gateway.http = httpx.AsyncClient(
            transport=httpx.MockTransport(self.respond)
        )
        self.addAsyncCleanup(self.gateway.http.aclose)
        self.addAsyncCleanup(self.gateway.stop, "shutdown")
        self.heard = "fill the name"
        self.route = {"action": "look"}
        self.replies = iter(["type hello", "done ok"])
        self.status = 200
        self.load = 0
        self.sent_to: set[tuple[str, str | None]] = set()
        self.warm: list[dict] = []
        self.steps: list[dict] = []
        # "start N" and "end N" for warm request N, "step" for each step.
        self.log: list[str] = []
        self.running = self.most_running = 0
        # Warm request N waits for gates[N] when there is one.
        self.gates: dict[int, asyncio.Event] = {}
        self.route_gate = asyncio.Event()
        self.route_gate.set()
        self.step_gate = asyncio.Event()
        self.step_gate.set()

    def patch(self, package: str, name: str, value: object) -> None:
        self.enterContext(patched(package, name, value))

    async def route_request(self, *args: object, **options: object) -> dict:
        await self.route_gate.wait()
        return self.route

    async def respond(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/audio/transcriptions"):
            return httpx.Response(200, json={"text": self.heard})
        self.sent_to.add((request.url.host, request.headers.get("authorization")))
        if request.url.path.endswith("/loads"):
            return httpx.Response(
                200, json={"loads": [{"num_running_reqs": self.load}]}
            )
        body = json.loads(request.content)
        reply = "x"
        if body["max_tokens"] == 1:
            number = len(self.warm)
            self.warm.append(body)
            self.log.append(f"start {number}")
            self.running += 1
            self.most_running = max(self.most_running, self.running)
            try:
                # Longer than the period, so a loop that does not wait would overlap.
                await asyncio.sleep(0.02)
                if number in self.gates:
                    await self.gates[number].wait()
                self.log.append(f"end {number}")
            finally:
                self.running -= 1
            if self.status != 200:
                return httpx.Response(self.status)
        else:
            self.steps.append(body)
            self.log.append("step")
            await self.step_gate.wait()
            reply = next(self.replies)
        chunk = {"choices": [{"index": 0, "delta": {"content": reply}}]}
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n")

    async def until(self, condition) -> None:
        async with asyncio.timeout(5):
            while not condition():
                await asyncio.sleep(0.002)

    async def silence(self, chunks: int) -> None:
        for _ in range(chunks):
            await self.gateway.on_mic(QUIET)

    async def finish(self) -> None:
        """Ends the utterance and waits for its task."""
        await self.silence(5)
        await self.until(lambda: self.gateway.task)
        await asyncio.wait_for(asyncio.shield(self.gateway.task), 5)

    def prefilled(self) -> list[bool | None]:
        return [metric.prefilled for metric in self.gateway.executor.metrics]

    def uploads(self) -> list[str]:
        return [
            call.args[0]["state"]
            for call in self.gateway.broadcast.await_args_list
            if call.args[0]["type"] == "screen_upload"
        ]

    async def assert_no_leak(self) -> None:
        await asyncio.sleep(0.02)
        left = asyncio.all_tasks() - self.tasks_before - {asyncio.current_task()}
        self.assertEqual(left, set())

    def enable_listen_ahead(self) -> ListenAhead:
        self.patch("session", "LISTEN_AHEAD", True)
        planner = ListenAhead(self.gateway)
        self.gateway.listen_ahead = planner
        self.gateway.partials = AsrPartials(self.gateway, planner)
        return planner

    async def test_speech_start_warms_the_screen_and_step_0_shares_it(self) -> None:
        self.enable_listen_ahead()
        self.patch("executor", "EVENT_DRIVEN", True)
        self.gates[0] = asyncio.Event()
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: self.warm)
        await asyncio.sleep(0.03)
        self.assertEqual(self.log, ["start 0"])
        self.assertEqual(self.page.screenshot.await_count, 1)
        self.gates[0].set()
        await self.until(lambda: "end 1" in self.log)
        self.assertEqual(
            [text_of(body) for body in self.warm], [EMPTY_HEAD, EMPTY_HEAD + "-"]
        )
        await asyncio.sleep(0.03)
        self.assertEqual(self.log, ["start 0", "end 0", "start 1", "end 1"])
        self.assertEqual(self.uploads(), ["start", "end"] * 2)
        await self.finish()
        step = self.steps[0]
        self.assertTrue(self.gateway.executor.adaptive_wait_enabled())
        self.assertTrue(text_of(step).startswith(text_of(self.warm[0]) + self.heard))
        self.assertEqual(image_of(step), image_of(self.warm[0]))
        self.assertIn(executor.WAIT_INSTRUCTION, step["messages"][0]["content"])
        for warm in self.warm:
            self.assertEqual(step["messages"][0], warm["messages"][0])
        self.assertEqual(self.prefilled(), [True])
        self.page.keyboard.type.assert_awaited_once_with("hello")

    async def test_drafting_does_not_write_replies_while_the_user_speaks(self) -> None:
        self.patch("executor", "EVENT_DRIVEN", True)
        self.patch("executor", "DRAFT_STEPS", True)
        await self.gateway.on_mic(LOUD)
        self.assertFalse(self.gateway.screen.drafts)
        await self.until(lambda: "end 1" in self.log or self.steps)
        self.assertEqual(self.steps, [])
        self.assertEqual(
            [text_of(body) for body in self.warm], [EMPTY_HEAD, EMPTY_HEAD + "-"]
        )
        await self.finish()
        self.assertTrue(self.gateway.executor.adaptive_wait_enabled())
        self.assertEqual(self.prefilled(), [True])
        self.assertEqual(len(self.steps), 2)
        self.page.keyboard.type.assert_awaited_once_with("hello")
        self.assertEqual(
            [
                call.args[0]["answer"]
                for call in self.gateway.broadcast.await_args_list
                if call.args[0]["type"] == "done"
            ],
            ["ok"],
        )

    async def test_head_carries_a_stopped_request_and_follows_it(self) -> None:
        memory = self.gateway.memory
        memory.record(EventKind.INSTRUCTION, "open the form")
        memory.record(EventKind.INTERRUPTION, "voice")
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: "end 1" in self.log)
        self.assertIn("open the form", text_of(self.warm[1]))
        # A reply to a question that was still open lands during the speech.
        memory.record(EventKind.QUESTION, "Which form?")
        await self.until(lambda: "end 3" in self.log)
        self.assertIn("Which form?", text_of(self.warm[2]))
        await self.finish()
        self.assertTrue(text_of(self.steps[0]).startswith(text_of(self.warm[2])))
        self.assertEqual(self.prefilled(), [True])

    async def test_head_leaves_out_finished_requests(self) -> None:
        """Most words need no earlier request, and the prefill is only of use to a step that starts the same way."""
        self.gateway.memory.record(EventKind.INSTRUCTION, "open the form")
        self.gateway.memory.record(EventKind.RESULT, "The form is open.")
        self.route = {"action": "look", "alone": True}
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: "end 1" in self.log)
        self.assertNotIn("open the form", text_of(self.warm[0]))
        await self.finish()
        self.assertTrue(text_of(self.steps[0]).startswith(text_of(self.warm[0])))
        self.assertEqual(self.prefilled(), [True])

    async def test_step_text_is_unchanged(self) -> None:
        self.assertEqual(
            self.gateway.look_task('say "hi"'),
            'Session so far:\n(nothing yet)\nThe user now says: "say "hi""\n(Speech transcript; fix misheard names, '
            f"for example {options.VOCABULARY}. If the new words revise or continue an earlier request, carry on from "
            "the current state of the screen.)",
        )
        self.gateway.memory.record(EventKind.INSTRUCTION, "open the form")
        task = self.gateway.look_task("no, the mail")
        self.assertEqual(
            task,
            'Session so far:\nUser: "open the form"\nThe user now says: "no, the mail"\n(Speech transcript; fix '
            f"misheard names, for example {options.VOCABULARY}. If the new words revise an earlier request "
            '("open the form"), do the revised request: keep every part of it the new words do not change. If they '
            "continue one, carry on. Either way start from the current state of the screen.)",
        )
        self.assertEqual(self.gateway.samples["context_characters"], [0, 21])
        agent = executor.Executor("", "test", Tabs([self.page]), None, None)
        self.assertEqual(
            await agent.step_text(task, []),
            f"Request: {task}\n\nNotes:\nnone\nActions already done for what the user now says:\nnone",
        )

    async def test_step_0_waits_for_its_running_second_request(self) -> None:
        self.gates[1] = asyncio.Event()
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: len(self.warm) == 2)
        finish = asyncio.create_task(self.finish())
        await self.until(lambda: self.gateway.task)
        await asyncio.sleep(0.03)
        self.assertEqual(self.steps, [])
        self.gates[1].set()
        await finish
        self.assertLess(self.log.index("end 1"), self.log.index("step"))
        self.assertEqual(self.prefilled(), [True])

    async def test_step_0_cancels_a_running_first_request(self) -> None:
        self.gates[0] = asyncio.Event()
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: self.warm)
        await self.finish()
        self.assertEqual(self.log, ["start 0", "step", "step"])
        self.assertEqual(self.running, 0)
        self.assertEqual(self.prefilled(), [False])

    async def test_speculative_run_claims_the_screen(self) -> None:
        self.route_gate.clear()
        with patch.object(routing, "SPECULATE", True):
            await self.gateway.on_mic(LOUD)
            await self.until(lambda: "end 1" in self.log)
            finish = asyncio.create_task(self.finish())
            await self.until(lambda: self.steps)
            self.assertIsNone(self.gateway.task)
            # Two prefills and the step, announced before the router has answered.
            self.assertEqual(self.uploads().count("start"), 3)
            self.route_gate.set()
            await finish
        self.assertEqual(len(self.steps), 2)
        self.assertEqual(self.prefilled(), [True])

    async def test_returning_to_a_warmed_screen_keeps_the_remaining_budget(
        self,
    ) -> None:
        await self.gateway.on_mic(LOUD)
        for number, shade in enumerate((100, 150, 200)):
            self.page.screenshot.return_value = jpeg(shade)
            await self.until(lambda: f"end {2 * number + 1}" in self.log)
        self.page.screenshot.return_value = jpeg(100)
        captures = self.page.screenshot.await_count
        await self.until(lambda: self.page.screenshot.await_count >= captures + 3)
        self.assertEqual(len(self.warm), 6)
        await self.finish()
        self.assertEqual(self.prefilled(), [True])
        self.assertEqual(image_of(self.steps[0]), data_url(jpeg(100)))

    async def test_page_help_overlaps_capture_and_stops_with_speech(self) -> None:
        reading = asyncio.Event()
        stopped = asyncio.Event()

        async def read_help(*args: str) -> str:
            reading.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        self.route_gate.clear()
        self.page.evaluate.side_effect = read_help

        async def capture(**kwargs: object) -> bytes:
            await self.route_gate.wait()
            return jpeg(100)

        self.page.screenshot.side_effect = capture
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: self.page.screenshot.await_count and reading.is_set())
        await self.silence(2)
        await self.until(stopped.is_set)
        self.assertEqual(self.warm, [])

    async def test_a_new_screen_during_speech_is_warmed(self) -> None:
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: "end 1" in self.log)
        self.page.screenshot.return_value = jpeg(200)
        await self.until(lambda: "end 3" in self.log)
        self.assertEqual(image_of(self.warm[3]), data_url(jpeg(200)))
        await self.finish()
        self.assertEqual(self.prefilled(), [True])

    async def test_a_different_screen_at_step_0_is_not_reused(self) -> None:
        self.patch("executor", "EVENT_DRIVEN", True)
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: "end 1" in self.log)
        await self.silence(2)
        fresh = jpeg(100) + b"\0"
        self.page.screenshot.return_value = fresh
        await self.finish()
        self.assertEqual(self.prefilled(), [False])
        self.assertEqual(len(self.steps), 2)
        self.assertEqual(image_of(self.steps[0]), data_url(fresh))

    async def test_nothing_is_sent_while_a_request_is_pending(self) -> None:
        self.route_gate.clear()
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: "end 1" in self.log)
        await self.silence(2)
        self.assertIsNotNone(self.gateway.pending)
        self.page.screenshot.return_value = jpeg(200)
        await asyncio.sleep(0.02)
        captures = self.page.screenshot.await_count
        await asyncio.sleep(0.05)
        self.assertEqual(self.page.screenshot.await_count, captures)
        self.assertEqual(len(self.warm), 2)
        # The user goes on: the frame already sent is not sent again, a new one is.
        self.page.screenshot.return_value = jpeg(100)
        await self.gateway.on_mic(LOUD)
        await asyncio.sleep(0.05)
        self.assertEqual(len(self.warm), 2)
        self.page.screenshot.return_value = jpeg(200)
        await self.until(lambda: "end 3" in self.log)

    async def test_a_capture_that_ends_after_the_speech_is_not_sent(self) -> None:
        self.route_gate.clear()
        captured = asyncio.Event()

        async def screenshot(**_) -> bytes:
            await captured.wait()
            return jpeg(100)

        self.page.screenshot.side_effect = screenshot
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: self.page.screenshot.await_count)
        await self.silence(2)
        captured.set()
        await asyncio.sleep(0.05)
        self.assertIsNotNone(self.gateway.pending)
        self.assertEqual(self.warm, [])

    async def test_a_capture_that_ends_after_the_task_is_not_sent(self) -> None:
        captured = asyncio.Event()
        calls = itertools.count()

        async def screenshot(**_) -> bytes:
            if next(calls) == 0:
                await captured.wait()
            return jpeg(100)

        self.page.screenshot.side_effect = screenshot
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: self.page.screenshot.await_count)
        await self.finish()
        captured.set()
        await self.assert_no_leak()
        self.assertEqual(self.warm, [])

    async def test_a_running_capture_ends_with_the_utterance(self) -> None:
        self.route_gate.clear()
        running: list[int] = []

        async def screenshot(**_) -> bytes:
            running.append(1)
            try:
                return await asyncio.Future()
            finally:
                running.pop()

        self.page.screenshot.side_effect = screenshot
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: running)
        await self.silence(2)
        self.assertIsNotNone(self.gateway.pending)
        await asyncio.sleep(0.05)
        self.assertEqual(running, [])
        # The user goes on, so the screen is captured again.
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: running)

    async def test_a_page_in_navigation_is_not_stopped(self) -> None:
        self.page.is_closed = MagicMock(return_value=False)
        self.page.screenshot.side_effect = PlaywrightError("navigating")
        with patch.object(executor.Executor, "stop_loading", AsyncMock()) as stop:
            await self.gateway.on_mic(LOUD)
            # Step 0 itself retries ten times and then presses stop.
            await self.until(lambda: self.page.screenshot.await_count > 10)
            stop.assert_not_awaited()

    async def test_a_failed_capture_does_not_end_the_prefill(self) -> None:
        frames = [PlaywrightError("navigating"), *[jpeg(100)] * 100]
        with patch.object(executor.Executor, "capture", AsyncMock(side_effect=frames)):
            await self.gateway.on_mic(LOUD)
            await self.until(lambda: "end 1" in self.log)
            await self.finish()
        self.assertEqual(self.prefilled(), [True])

    async def test_only_step_0_claims_the_screen(self) -> None:
        for prefill, second in ((False, None), (True, False)):
            with (
                self.subTest(prefill=prefill),
                patch.object(browser, "DRAFT_STEPS", prefill),
            ):
                self.log.clear()
                self.warm.clear()
                self.replies = iter(["type hello", "type again", "done ok"])
                await self.gateway.on_mic(LOUD)
                await self.until(lambda: "end 1" in self.log)
                await self.finish()
                self.assertEqual(self.prefilled(), [True, second])
                await self.gateway.stop("button")

    async def test_loop_ends_with_the_utterance(self) -> None:
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: "end 1" in self.log)
        await self.finish()
        captures = self.page.screenshot.await_count
        await self.assert_no_leak()
        self.assertEqual(self.page.screenshot.await_count, captures)

    async def test_a_new_utterance_replaces_the_loop_and_its_request(self) -> None:
        self.route_gate.clear()
        self.gates[0] = asyncio.Event()
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: self.warm)
        old = self.gateway.screen_task
        await self.silence(5)
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: "end 2" in self.log)
        await asyncio.sleep(0.03)
        self.assertTrue(old.done())
        self.assertFalse(self.gateway.screen_task.done())
        self.assertEqual(self.running, 0)
        self.assertEqual(self.log, ["start 0", "start 1", "end 1", "start 2", "end 2"])

    async def test_moving_page_and_failing_server_stop_at_the_cap(self) -> None:
        for moving in (True, False):
            with self.subTest(moving=moving):
                self.warm.clear()
                self.status = 200 if moving else 500
                if moving:
                    frames = itertools.count()
                    self.page.screenshot.side_effect = lambda **_: jpeg(
                        next(frames) % 250
                    )
                else:
                    self.page.screenshot.side_effect = None
                await self.gateway.on_mic(LOUD)
                await self.until(self.gateway.screen_task.done)
                await asyncio.sleep(0.03)
                self.assertEqual(len(self.warm), speech.LISTEN_PREFILL_SENDS)
                self.assertEqual(self.most_running, 1)
                await self.gateway.stop("button")

    async def test_loop_ends_when_the_last_client_leaves(self) -> None:
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: "end 1" in self.log)
        self.gateway.clients.clear()
        await self.until(self.gateway.screen_task.done)
        await self.assert_no_leak()

    async def test_stop_leaves_no_request_running(self) -> None:
        for reason in ("voice", "button", "shutdown"):
            with self.subTest(reason=reason):
                self.warm.clear()
                self.gates[0] = asyncio.Event()
                await self.gateway.on_mic(LOUD)
                await self.until(lambda: self.warm)
                if reason == "voice":
                    self.heard = "停下来"
                    await self.silence(2)
                    await self.until(lambda: not self.gateway.pending)
                else:
                    await self.gateway.stop(reason)
                await self.assert_no_leak()
                self.assertEqual(self.running, 0)
                self.assertIsNone(self.gateway.screen)

    async def test_typed_text_ends_the_prefill(self) -> None:
        self.gates[0] = asyncio.Event()
        await self.gateway.on_mic(LOUD)
        await self.until(lambda: self.warm)
        self.gateway.start_text("fill the name", 0.0)
        await self.until(lambda: self.gateway.task)
        await asyncio.wait_for(asyncio.shield(self.gateway.task), 5)
        self.assertEqual(len(self.warm), 1)
        self.assertEqual(self.prefilled(), [None])
        await self.assert_no_leak()

    async def test_correction_of_a_held_task_claims_the_screen(self) -> None:
        # Only a correction routed separately replaces the executor and claims its screen.
        self.patch("session", "settings", config.Settings(speech_in_steps=False))
        self.step_gate.clear()
        await self.gateway.on_mic(LOUD)
        await self.silence(5)
        await self.until(lambda: self.steps)
        held = self.gateway.executor
        await self.gateway.on_mic(LOUD)
        held.may_act.clear()
        sent = len(self.warm)
        self.step_gate.set()
        await self.until(lambda: len(self.warm) == sent + 2 and not self.running)
        await asyncio.sleep(0.03)
        self.page.keyboard.type.assert_not_awaited()
        self.replies = iter(["type hello", "done ok"])
        await self.silence(5)
        await self.until(lambda: self.gateway.executor is not held)
        await asyncio.wait_for(asyncio.shield(self.gateway.task), 5)
        text = text_of(self.steps[1])
        self.assertIn('  (interrupted: superseded)\nThe user now says: "', text)
        self.assertEqual(
            self.gateway.memory.lines().count("  (interrupted: superseded)"), 1
        )
        shared = text_of(self.warm[-2]).removesuffix('The user now says: "')
        self.assertTrue(text.startswith(shared))
        self.assertEqual(self.prefilled(), [None])
        self.page.keyboard.type.assert_awaited_once_with("hello")

    async def test_off_while_dictating_confirming_or_asking(self) -> None:
        for name, value in (
            ("dictating", True),
            ("pending_confirm", asyncio.get_running_loop().create_future()),
            ("pending_question", asyncio.get_running_loop().create_future()),
        ):
            with self.subTest(name=name):
                setattr(self.gateway, name, value)
                await self.gateway.on_mic(LOUD)
                await asyncio.sleep(0.03)
                self.assertEqual(self.warm, [])
                self.page.screenshot.assert_not_awaited()
                await self.gateway.stop("button")
                setattr(self.gateway, name, None)

    async def test_off_for_desktop_tools_claude_and_a_hosted_server(self) -> None:
        self.page.foreground = self.page.focus = MagicMock()
        for name, value in (
            ("DESKTOP", True),
            ("STYLE", "tools"),
            ("VISION_MODEL", "claude-test"),
            ("VISION_URL", "https://vision.example.org/v1"),
        ):
            with self.subTest(name=name), patched("session", name, value):
                await self.gateway.on_mic(LOUD)
                await asyncio.sleep(0.03)
                self.assertEqual(self.warm, [])
                self.page.screenshot.assert_not_awaited()
                await self.gateway.stop("button")

    async def test_a_busy_server_gets_no_prefill(self) -> None:
        self.load = 1
        await self.gateway.on_mic(LOUD)
        await asyncio.sleep(0.05)
        self.assertEqual(self.warm, [])
        self.load = 0
        await self.until(lambda: "end 1" in self.log)
        await self.finish()
        self.assertEqual(self.prefilled(), [True])

    async def test_uses_the_vision_server_key_and_reasoning(self) -> None:
        for name, value in {
            "VISION_URL": "http://10.0.0.2:8000/v1",
            "VISION_REASONING": "low",
        }.items():
            self.patch("session", name, value)
        with patch.dict(
            os.environ, EXECUTOR_API_KEY="executor-key", VISION_API_KEY="vision-key"
        ):
            await self.gateway.on_mic(LOUD)
            await self.until(lambda: "end 1" in self.log)
            await self.finish()
        self.assertEqual(self.sent_to, {("10.0.0.2", "Bearer vision-key")})
        for body in (*self.warm, *self.steps):
            self.assertEqual(body["reasoning_effort"], "low")
            self.assertNotIn("chat_template_kwargs", body)
        self.assertEqual(self.prefilled(), [True])

    async def test_a_pixel_coordinate_model_gets_its_own_system_prompt(self) -> None:
        with patched("session", "VISION_MODEL", "deepseek-test"):
            await self.gateway.on_mic(LOUD)
            await self.until(lambda: "end 1" in self.log)
            await self.finish()
        system = self.steps[0]["messages"][0]
        self.assertEqual(system["content"].count(executor.WAIT_INSTRUCTION), 1)
        self.assertNotEqual(
            system["content"].replace(executor.WAIT_INSTRUCTION + "\n", ""),
            prompts.SYSTEM_PROMPT,
        )
        for warm in self.warm:
            self.assertEqual(warm["messages"][0], system)

    async def test_the_screen_is_sent_with_the_help_that_step_0_gets(self) -> None:
        for offered, heard, shared in (
            (["draw", False], "draw a circle", True),
            ([False, "hold"], "start it", True),
            ([False, False], "hold the button", False),
        ):
            with self.subTest(offered=offered):
                self.warm.clear()
                self.steps.clear()
                self.log.clear()
                self.replies = iter(["type hello", "done ok"])
                self.page.evaluate.return_value = offered
                self.heard = heard
                await self.gateway.on_mic(LOUD)
                await self.until(lambda: "end 1" in self.log)
                await self.finish()
                warm, step = (
                    bodies[0]["messages"][0] for bodies in (self.warm, self.steps)
                )
                self.assertEqual(warm == step, shared)
                self.assertNotEqual(
                    step["content"].replace(executor.WAIT_INSTRUCTION + "\n", ""),
                    prompts.SYSTEM_PROMPT,
                )
                self.assertEqual(self.prefilled()[0], shared)
                await self.gateway.stop("button")
                self.gateway.memory.reset()

    async def test_listen_ahead_takes_over_screen_prefill(self) -> None:
        self.patch("executor", "EVENT_DRIVEN", True)
        planner = self.enable_listen_ahead()
        self.gates[0] = asyncio.Event()
        self.step_gate.clear()
        self.replies = iter(["progress planning", "type hello", "done ok"])

        await self.gateway.on_mic(LOUD)
        await self.until(lambda: self.running == 1)
        screen, capture = self.gateway.screen, self.gateway.screen_task
        (prefill,) = screen.inflight.values()

        await planner.hear("fi", False)
        self.assertIsNone(planner.job)
        self.assertIs(self.gateway.screen, screen)
        self.assertIs(self.gateway.screen_task, capture)
        self.assertFalse(prefill.done())

        await planner.hear("fill the name", False)
        self.assertIsNone(self.gateway.screen)
        self.assertIsNone(self.gateway.screen_task)
        await self.until(lambda: self.steps)
        self.assertIn("fill the name", text_of(self.steps[0]))
        self.assertEqual(self.steps[0]["messages"][0], self.warm[0]["messages"][0])
        await asyncio.gather(capture, prefill, return_exceptions=True)
        self.assertTrue(capture.cancelled())
        self.assertTrue(prefill.cancelled())
        self.assertEqual(self.running, 0)

        self.step_gate.set()
        await asyncio.wait_for(planner.job, 5)
        await self.gateway.on_mic(LOUD)
        self.assertIsNone(self.gateway.screen_task)
        await self.finish()
        self.assertEqual(self.prefilled(), [None])
        self.assertEqual(len(self.warm), 1)

        await self.gateway.on_mic(LOUD)
        await self.until(lambda: "end 2" in self.log)
        self.assertIsNotNone(self.gateway.screen)
        self.assertIsNot(self.gateway.screen, screen)
        await self.gateway.stop("button")
        await self.assert_no_leak()

    async def test_flag_off_sends_only_the_steps(self) -> None:
        with patch.object(speech, "LISTEN_PREFILL", False):
            await self.gateway.on_mic(LOUD)
            await asyncio.sleep(0.03)
            self.page.screenshot.assert_not_awaited()
            await self.finish()
        self.assertEqual(self.log, ["step", "step"])
        self.assertEqual(self.page.screenshot.await_count, 2)
        self.assertEqual(self.prefilled(), [None])


if __name__ == "__main__":
    unittest.main()
