"""Sophon as SGLive's voice and brain (gateway/sophon.py): tool calls, results, stop and confirmation, without any model."""

import asyncio
import base64
import json
import unittest
from array import array
from collections.abc import Mapping
from contextlib import nullcontext
from unittest.mock import AsyncMock, patch

from gateway import front_hooks, server, sophon
from gateway.executor.executor import ActionPermission
from gateway.executor.tabs import Tabs
from gateway.session import front, routing


class FakeExecutor:
    """Stands in for the screenshot executor: emits one action, then finishes (or waits to be stopped).

    Like the real one it emits declined, not done, when a confirmation is refused, and returns without a done event at the
    step limit (no_done) or raises (fail).
    """

    block = False
    reading = nullcontext
    no_done = False
    fail: Exception | None = None
    after_confirm: asyncio.Event | None = (
        None  # set: the step after a confirmation waits for it
    )

    def __init__(self, url, model, tabs, emit, confirm, http=None, **options) -> None:
        self.emit, self.confirm = emit, confirm
        self.stopped, self.may_act = asyncio.Event(), ActionPermission()
        self.cut_off_action = None

    async def allowed(self, *args, **_) -> bool:
        return True

    async def stop_loading(self) -> None:
        pass

    async def run(self, task: str) -> None:
        await self.emit(
            {
                "type": "action",
                "t": 0,
                "px": None,
                "step": 1,
                "model_ms": 1.0,
                "exec_ms": 1.0,
                "prompt_tokens": None,
                "action": {"action": "type", "text": "Ada Lovelace"},
            }
        )
        if FakeExecutor.block:
            await asyncio.Event().wait()
        if "submit" in task and not await self.confirm(
            {"action": "click", "label": "Submit"}
        ):
            await self.emit(
                {"type": "declined", "action": {"action": "click", "label": "Submit"}}
            )
            return
        if FakeExecutor.after_confirm:
            await FakeExecutor.after_confirm.wait()
        if FakeExecutor.fail:
            raise FakeExecutor.fail
        if FakeExecutor.no_done:
            return
        await self.emit({"type": "done", "answer": "名字已经填好了。"})


class SophonBrainTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.patches = [
            patch.object(sophon, "MODE", "brain"),
            patch.object(
                sophon, "ANNOUNCE", "all"
            ),  # the outcome as it is; the smart mode has its own tests
            patch.object(routing, "Executor", FakeExecutor),
            patch.object(front_hooks, "HOOKS", "gateway.sophon:SophonFront"),
            patch.object(sophon, "STOP_FOLLOW_S", 0.2),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        FakeExecutor.block, FakeExecutor.after_confirm = False, None
        FakeExecutor.no_done, FakeExecutor.fail = False, None
        self.gateway = server.Gateway()
        self.hooks = self.gateway.hooks
        await self.gateway.http.aclose()
        self.gateway.tabs = Tabs([AsyncMock()])
        self.gateway.broadcast = AsyncMock()
        # A confirmation is asked only while a page is connected.
        self.gateway.clients.add(AsyncMock())
        self.sent: list[dict] = []
        front = AsyncMock()
        front.send.side_effect = lambda raw: self.sent.append(json.loads(raw))
        self.gateway.front = front

    def results(self) -> dict[str, dict]:
        """Each call's answer (function_call_output items): output, and the sglang.say sent right after it (after the response.cancel that ends the reply, if there is one)."""
        results = {}
        for index, event in enumerate(self.sent):
            if event["type"] == "conversation.item.create":
                item = event["item"]
                after = [
                    e for e in self.sent[index + 1 :] if e["type"] != "response.cancel"
                ][:1]
                results[item["call_id"]] = {
                    "output": item["output"],
                    "say": (
                        after[0]["text"]
                        if after and after[0]["type"] == "sglang.say"
                        else None
                    ),
                }
        return results

    def notes(self) -> list[str]:
        """What the executor did, as the last line of each instructions update."""
        return [
            e["session"]["instructions"].splitlines()[-1]
            for e in self.sent
            if e["type"] == "session.update"
        ]

    def says(self) -> list[str]:
        return [e["text"] for e in self.sent if e["type"] == "sglang.say"]

    async def call(
        self,
        call_id: str,
        name: str,
        arguments: Mapping[str, object] | str,
        response_id: str | None = None,
    ) -> asyncio.Task:
        event = {
            "type": "response.function_call_arguments.done",
            "call_id": call_id,
            "name": name,
            "arguments": (
                arguments
                if isinstance(arguments, str)
                else json.dumps(arguments, ensure_ascii=False)
            ),
        }
        if response_id is not None:
            event["response_id"] = response_id
        else:
            pass
        task = asyncio.create_task(self.hooks.on_call(event))
        await asyncio.sleep(0.05)
        return task

    async def reply(self, response_id: str, text: str = "") -> None:
        """The voice server opens a reply and, with text, says it."""
        await self.hooks.on_front_event(
            {"type": "response.created", "response": {"id": response_id}}
        )
        if text:
            await self.hooks.on_front_event(
                {
                    "type": "response.output_audio_transcript.delta",
                    "response_id": response_id,
                    "item_id": response_id + "-item",
                    "content_index": 0,
                    "delta": text,
                }
            )
        else:
            pass

    def lose_front(self) -> None:
        """What the gateway does when the front session closes."""
        self.gateway.front = None
        self.hooks.on_front_lost()

    async def front_ready(self, front) -> None:
        """What the gateway does when a new front session is ready."""
        self.gateway.front = front
        await self.hooks.on_front_ready()

    async def speak(self, chunks_of_silence: int = 6) -> None:
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        for _ in range(chunks_of_silence):
            await self.gateway.on_mic(bytes(4096))

    async def test_step_limit_is_not_announced_as_done(self) -> None:
        FakeExecutor.no_done = True
        task = await self.call("c1", "computer_task", {"instruction": "search SGLang"})
        await asyncio.wait_for(task, 2)
        self.assertEqual(self.says(), [sophon.SAY_UNFINISHED["en"]])

    async def test_cancel_in_the_page_is_not_announced_as_done(self) -> None:
        task = await self.call("c1", "computer_task", {"instruction": "填完 submit"})
        self.gateway.pending_confirm.set_result(
            False
        )  # the Cancel button, not the voice
        await asyncio.wait_for(task, 2)
        self.assertEqual(self.says()[-1], sophon.SAY_DECLINED["zh"])

    async def test_error_after_confirmation_is_not_done(self) -> None:
        FakeExecutor.fail = RuntimeError("page crashed")
        task = await self.call(
            "c1", "computer_task", {"instruction": "Fill it in and submit"}
        )
        reply = await self.call("c2", "answer_confirmation", {"approve": True})
        await asyncio.wait_for(asyncio.gather(task, reply), 2)
        result = self.results()["c2"]
        self.assertTrue(result["output"].startswith(sophon.APPROVED_NOT_DONE["en"]))
        self.assertEqual(result["say"], sophon.SAY_FAILED["en"])
        errors = [
            c.args[0]
            for c in self.gateway.broadcast.call_args_list
            if c.args[0]["type"] == "error"
        ]
        self.assertIn("page crashed", errors[-1]["message"])

    async def test_a_decision_before_the_silence_resumes_at_once(self) -> None:
        FakeExecutor.block = True
        with patch.object(sophon, "DECIDE_S", 30):
            running = await self.call("c1", "computer_task", {"instruction": "一直填"})
            executor = self.gateway.executor
            await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
            await self.gateway.on_mic(bytes(4096))
            # Sophon answers while the VAD still counts the silence.
            await asyncio.wait_for(
                await self.call("c2", "answer_confirmation", {"approve": True}), 2
            )
            self.assertFalse(executor.may_act.is_set())
            for _ in range(6):
                await self.gateway.on_mic(bytes(4096))
            self.assertTrue(executor.may_act.is_set())  # no second wait for a decision
            self.assertIsNone(self.hooks.decide_timer)
            running.cancel()

    async def test_a_task_started_while_the_user_talks_waits(self) -> None:
        # Sophon's call for an earlier request arrives while the user is saying "停": the new task must not act.
        FakeExecutor.block = True
        with patch.object(sophon, "DECIDE_S", 30):
            await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
            running = await self.call(
                "c1", "computer_task", {"instruction": "只用左和下"}
            )
            executor = self.gateway.executor
            self.assertFalse(executor.may_act.is_set())
            for _ in range(6):
                await self.gateway.on_mic(bytes(4096))
            # The call came during the words, so it is not the decision on them.
            self.assertFalse(executor.may_act.is_set())
            self.assertIsNotNone(self.hooks.decide_timer)
            stop = await self.call("c2", "stop_task", {})
            await asyncio.wait_for(
                asyncio.gather(running, stop, return_exceptions=True), 2
            )
            self.assertTrue(executor.stopped.is_set())

    async def test_no_voice_keeps_the_task_paused(self) -> None:
        FakeExecutor.block = True
        with patch.object(sophon, "DECIDE_S", 0.05):
            running = await self.call("c1", "computer_task", {"instruction": "一直填"})
            executor, front = self.gateway.executor, self.gateway.front
            self.lose_front()
            self.assertFalse(executor.may_act.is_set())
            await asyncio.sleep(0.1)
            self.assertFalse(executor.may_act.is_set())
            await self.front_ready(front)  # nothing was said meanwhile
            self.assertTrue(executor.may_act.is_set())
            self.lose_front()
            await self.speak()  # "停" while nobody listens
            await asyncio.sleep(0.1)
            self.assertFalse(executor.may_act.is_set())
            await self.front_ready(front)
            await asyncio.wait_for(asyncio.gather(running, return_exceptions=True), 2)
            self.assertTrue(executor.stopped.is_set())
            self.assertEqual(self.says(), [sophon.SAY_STOPPED_OFFLINE["zh"]])

    async def test_a_failed_action_is_not_reported_as_done(self) -> None:
        await self.gateway.on_executor_event(
            {
                "type": "action",
                "t": 0,
                "px": None,
                "step": 1,
                "model_ms": 1.0,
                "exec_ms": 1.0,
                "prompt_tokens": None,
                "failed": True,
                "action": {"action": "select", "option": "Large"},
            }
        )
        self.assertEqual(self.notes(), ["执行器想选择「Large」，但没有成功"])

    async def test_front_mode_prompt_in_the_request_language(self) -> None:
        with patch.object(sophon, "MODE", "front"):
            self.gateway.pending = asyncio.current_task()
            await self.gateway.begin_task(
                "Fill in the form and submit it", None, vision=False
            )
            confirm = asyncio.create_task(
                self.gateway.ask_confirm({"action": "click", "label": "Submit"})
            )
            await asyncio.sleep(0.05)
            self.gateway.pending_confirm.set_result(False)
            await confirm
        self.assertEqual(self.says(), ['Click "Submit" now? Please confirm or cancel.'])

    async def test_a_repeated_outcome_is_just_done(self) -> None:
        with patch.object(sophon, "ANNOUNCE", "smart"):
            task = await self.call(
                "c1", "computer_task", {"instruction": "名字已经填好"}
            )
            await asyncio.wait_for(task, 2)
        self.assertEqual(
            self.says()[-1], "做完了。"
        )  # the executor's answer only repeats the request

    async def test_task_result_is_the_executor_answer(self) -> None:
        task = await self.call(
            "c1", "computer_task", {"instruction": "名字填 Ada Lovelace"}
        )
        await asyncio.wait_for(task, 2)
        result = self.results()["c1"]
        self.assertIn("交给执行器", result["output"])  # handed off at once
        self.assertIsNone(result["say"])  # nothing is said for the hand-off itself
        self.assertEqual(self.says()[-1], "名字已经填好了。")
        self.assertTrue(any("Ada Lovelace" in n for n in self.notes()), self.notes())

    async def test_arguments_as_json_string(self) -> None:
        task = await self.call(
            "c1", "computer_task", json.dumps({"instruction": "填名字"})
        )
        await asyncio.wait_for(task, 2)
        self.assertEqual(self.says()[-1], "名字已经填好了。")

    async def test_stop_interrupts_the_running_task(self) -> None:
        FakeExecutor.block = True
        running = await self.call("c1", "computer_task", {"instruction": "一直填"})
        stop = await self.call("c2", "stop_task", {})
        await asyncio.wait_for(asyncio.gather(running, stop, return_exceptions=True), 2)
        results = self.results()
        self.assertIn("交给执行器", results["c1"]["output"])
        self.assertEqual(results["c2"]["output"], "已经停下了。")
        # Sophon said nothing itself, called nothing more and the user stayed quiet: the stop is confirmed for it.
        self.assertEqual(results["c2"]["say"], "好的，停下了。")
        self.assertEqual(
            self.says(), ["好的，停下了。"]
        )  # a stopped task announces nothing more
        # The reply that made the call is left to the server: a cancel could lose a later call of its round.
        self.assertNotIn("response.cancel", [e["type"] for e in self.sent])

    async def test_a_stop_and_a_new_task_in_one_round_both_count(self) -> None:
        # "Wait, do X instead": Sophon writes stop_task and then computer_task in one reply. The server sends the second call once the first is answered, at once or after the silence that ends the turn.
        FakeExecutor.block = True
        await self.reply("r0")
        running = await self.call(
            "c1", "computer_task", {"instruction": "一直填"}, "r0"
        )
        await self.reply("r1")
        stop = await self.call("c2", "stop_task", {}, "r1")
        self.assertEqual(self.results()["c2"]["output"], "已经停下了。")
        # Longer than the wait for another call: the task still counts when it comes.
        await asyncio.sleep(0.4)
        self.assertNotIn("r1", self.gateway.cancelled_response_ids)
        FakeExecutor.block = False
        new = await self.call("c3", "computer_task", {"instruction": "改填 Ada"}, "r1")
        await asyncio.wait_for(
            asyncio.gather(running, stop, new, return_exceptions=True), 2
        )
        # The reply was never cancelled, and the new task ran and reported.
        self.assertNotIn("response.cancel", [e["type"] for e in self.sent])
        self.assertIn("交给执行器", self.results()["c3"]["output"])
        self.assertEqual(self.says()[-1], "名字已经填好了。")

    async def test_a_new_task_right_after_a_stop_leaves_the_stop_unsaid(self) -> None:
        FakeExecutor.block = True
        await self.reply("r0")
        running = await self.call(
            "c1", "computer_task", {"instruction": "一直填"}, "r0"
        )
        await self.reply("r1")
        stop = await self.call("c2", "stop_task", {}, "r1")
        FakeExecutor.block = False
        new = await self.call("c3", "computer_task", {"instruction": "改填 Ada"}, "r1")
        await asyncio.wait_for(
            asyncio.gather(running, stop, new, return_exceptions=True), 2
        )
        self.assertEqual(self.says(), ["名字已经填好了。"])

    async def test_a_stop_that_sophon_says_itself_is_not_said_again(self) -> None:
        FakeExecutor.block = True
        await self.reply("r0")
        running = await self.call(
            "c1", "computer_task", {"instruction": "一直填"}, "r0"
        )
        # A call closes its response, so what Sophon says with it comes in the response after: both may arrive before the gateway has acted on the call.
        await self.reply("r1")
        stop = asyncio.create_task(
            self.hooks.on_call(
                {
                    "type": "response.function_call_arguments.done",
                    "call_id": "c2",
                    "name": "stop_task",
                    "arguments": "{}",
                    "response_id": "r1",
                }
            )
        )
        await self.reply("r2", "Understood, stopping now.")
        await asyncio.wait_for(asyncio.gather(running, stop, return_exceptions=True), 2)
        self.assertEqual(self.results()["c2"]["output"], "已经停下了。")
        # What Sophon says is heard: its reply is neither cancelled nor muted, and nothing is said over it.
        self.assertEqual(self.says(), [])
        self.assertNotIn("response.cancel", [e["type"] for e in self.sent])
        self.assertNotIn("r1", self.gateway.cancelled_response_ids)
        self.assertNotIn("r2", self.gateway.cancelled_response_ids)

    async def test_the_user_speaking_again_after_a_stop_gets_the_next_reply(
        self,
    ) -> None:
        FakeExecutor.block = True
        await self.reply("r0")
        running = await self.call(
            "c1", "computer_task", {"instruction": "一直填"}, "r0"
        )
        await self.reply("r1")
        stop = await self.call("c2", "stop_task", {}, "r1")
        # The user speaks again before the stop is confirmed: neither a cancel nor "stopped" may land on the reply to that.
        self.hooks.on_speech_start()
        await self.reply("r2")
        await asyncio.wait_for(asyncio.gather(running, stop, return_exceptions=True), 2)
        await asyncio.sleep(0.3)
        self.assertEqual(self.says(), [])
        self.assertNotIn("response.cancel", [e["type"] for e in self.sent])
        self.assertNotIn("r2", self.gateway.cancelled_response_ids)

    async def test_a_stop_while_another_reply_is_open_ends_that_reply(self) -> None:
        FakeExecutor.block = True
        await self.reply("r0")
        running = await self.call(
            "c1", "computer_task", {"instruction": "一直填"}, "r0"
        )
        # The reply open now is not the one that made the call: what it was saying is not played on.
        await self.reply("r9", "Still reading the page to you")
        stop = await self.call("c2", "stop_task", {}, "r1")
        await asyncio.wait_for(asyncio.gather(running, stop, return_exceptions=True), 2)
        self.assertIn("r9", self.gateway.cancelled_response_ids)

    async def test_a_new_task_replaces_the_old_one(self) -> None:
        FakeExecutor.block = True
        first = await self.call("c1", "computer_task", {"instruction": "搜 SGLang"})
        FakeExecutor.block = False
        second = await self.call("c2", "computer_task", {"instruction": "改搜 vLLM"})
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 2)
        self.assertEqual(self.says(), ["名字已经填好了。"])  # only the new task reports

    async def pending_replacement(self) -> tuple[asyncio.Task[None], asyncio.Event]:
        stopping, resume = asyncio.Event(), asyncio.Event()

        async def previous_task() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                stopping.set()
                await resume.wait()

        self.gateway.task = asyncio.create_task(previous_task())
        self.addCleanup(resume.set)
        replacement = asyncio.create_task(
            self.hooks.on_call(
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "r1",
                    "call_id": "older",
                    "name": "computer_task",
                    "arguments": {"instruction": "send email"},
                }
            )
        )
        await asyncio.wait_for(stopping.wait(), 2)
        return replacement, resume

    async def test_cancelled_replacement_does_not_start(self) -> None:
        """A cancelled reply could still send email after the previous task stopped."""
        replacement, resume = await self.pending_replacement()
        await self.hooks.on_front_event(
            {"type": "response.done", "response": {"id": "r1", "status": "cancelled"}}
        )
        resume.set()
        await asyncio.wait_for(replacement, 2)
        self.assertIsNone(self.gateway.task_text)
        self.assertNotIn("older", self.results())

    async def test_older_replacement_cannot_stop_a_newer_task(self) -> None:
        """A replacement that finished waiting last used to cancel the newer task."""
        older, resume = await self.pending_replacement()
        FakeExecutor.block = True
        newer = await self.call("newer", "computer_task", {"instruction": "open mail"})
        self.addCleanup(newer.cancel)
        self.assertIs(self.gateway.task, newer)
        self.gateway.pending = asyncio.current_task()
        FakeExecutor.block = False
        resume.set()
        await asyncio.wait_for(older, 2)
        self.assertFalse(newer.done())
        self.assertIs(self.gateway.task, newer)
        self.assertIs(self.gateway.pending, asyncio.current_task())
        self.assertNotIn("older", self.results())

    async def test_cancelled_empty_task_stays_silent(self) -> None:
        """A cancelled empty reply could speak again or leave the running task paused."""
        FakeExecutor.block = True
        running = await self.call("running", "computer_task", {"instruction": "search"})
        self.addCleanup(running.cancel)
        self.sent.clear()
        await self.speak()
        permission = self.gateway.executor.may_act
        self.assertFalse(permission.is_set())
        timer = self.hooks.decide_timer
        self.assertIsNotNone(timer)

        async def cancel_on_send(raw: str) -> None:
            self.sent.append(json.loads(raw))
            self.gateway.remember_cancelled_response("reply")

        self.gateway.front.send.side_effect = cancel_on_send
        for call_id in ("empty", "late"):
            await self.hooks.on_call(
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "reply",
                    "call_id": call_id,
                    "name": "computer_task",
                    "arguments": {},
                }
            )
        self.assertEqual(list(self.results()), ["empty"])
        self.assertEqual(self.says(), [])
        self.assertTrue(timer.cancelled())
        self.assertIsNone(self.hooks.decide_timer)
        self.assertTrue(permission.is_set())
        self.assertIs(self.gateway.task, running)

        permission.clear()
        await self.hooks.run_task("already-cancelled", "", self.gateway.front, "reply")
        self.assertEqual(list(self.results()), ["empty"])
        self.assertEqual(self.says(), [])
        self.assertTrue(permission.is_set())

    async def test_empty_reply_cannot_resume_a_newer_task(self) -> None:
        """A delayed empty result must not release a pause belonging to a later call."""
        empty, resume = await self.pause_before_execution("empty")
        FakeExecutor.block = True
        newer = await self.call("newer", "computer_task", {"instruction": "search"})
        self.addCleanup(newer.cancel)
        self.gateway.executor.may_act.clear()
        resume.set()
        await asyncio.wait_for(empty, 2)
        self.assertIs(self.gateway.task, newer)
        self.assertFalse(self.gateway.executor.may_act.is_set())
        self.assertEqual(self.says(), [])

    async def pause_before_execution(
        self, stage: str
    ) -> tuple[asyncio.Task[None], asyncio.Event]:
        paused, resume = asyncio.Event(), asyncio.Event()

        async def hold(event: str | Mapping[str, object]) -> None:
            if isinstance(event, str):
                self.sent.append(json.loads(event))
            elif event["type"] != stage:
                return
            else:
                pass
            paused.set()
            try:
                await resume.wait()
            except asyncio.CancelledError:
                # A write can finish after stop has detached the old task.
                await resume.wait()

        if stage in ("sophon_call", "task"):
            delay = patch.object(self.gateway, "broadcast", hold)
        else:
            delay = patch.object(self.gateway.front, "send", hold)
        with (
            delay,
            patch.object(self.gateway, "front_supports_inject", stage == "begin"),
        ):
            older = asyncio.create_task(
                self.hooks.on_call(
                    {
                        "response_id": stage,
                        "call_id": "older",
                        "name": "computer_task",
                        "arguments": (
                            {} if stage == "empty" else {"instruction": "send email"}
                        ),
                    }
                )
            )
            self.addCleanup(resume.set)
            await asyncio.wait_for(paused.wait(), 2)
        return older, resume

    async def test_cancelled_handoff_never_executes(self) -> None:
        """A cancelled or disconnected reply could still execute and record send email."""
        for stage in ("begin", "handoff", "task", "cancelled", "disconnect"):
            with self.subTest(stage=stage):
                self.sent.clear()
                connection = self.gateway.front
                history = self.gateway.memory.lines()
                with patch.object(FakeExecutor, "run") as run:
                    older, resume = await self.pause_before_execution(stage)
                    if stage == "disconnect":
                        self.lose_front()
                    elif stage == "cancelled":
                        await self.hooks.on_front_event(
                            {"type": "response.cancelled", "response_id": stage}
                        )
                    else:
                        await self.hooks.on_front_event(
                            {
                                "type": "response.done",
                                "response": {"id": stage, "status": "cancelled"},
                            }
                        )
                    resume.set()
                    await asyncio.wait_for(older, 2)
                    run.assert_not_awaited()
                self.assertIsNone(self.gateway.pending)
                self.assertIsNone(self.gateway.task)
                self.assertIsNone(self.gateway.task_text)
                self.assertTrue(self.gateway.executor.stopped.is_set())
                self.assertFalse(self.hooks.running())
                self.assertEqual(self.gateway.memory.lines(), history)
                self.assertEqual(self.says(), [])
                if stage == "begin":
                    self.assertEqual(len(self.sent), 1)
                    self.assertEqual(self.sent[0]["item"]["type"], "message")
                else:
                    pass
                await self.front_ready(connection)
                next_task = await self.call(
                    "next", "computer_task", {"instruction": "open mail"}
                )
                await asyncio.wait_for(next_task, 2)
                self.assertEqual(self.says(), ["名字已经填好了。"])

    async def test_superseded_handoff_leaves_the_newer_task_alone(self) -> None:
        """A late hand-off could run send email on the newer executor."""
        for stage in ("sophon_call", "begin", "handoff", "task"):
            with self.subTest(stage=stage):
                older, resume = await self.pause_before_execution(stage)
                stopping = asyncio.create_task(self.gateway.stop("superseded"))
                await asyncio.sleep(0)
                self.assertIsNone(self.gateway.task)
                FakeExecutor.block = True
                newer = await self.call(
                    "newer", "computer_task", {"instruction": "open mail"}
                )
                self.addCleanup(newer.cancel)
                executor = self.gateway.executor
                self.gateway.pending = asyncio.current_task()
                waiter = self.hooks.outcome_waiter = (
                    asyncio.get_running_loop().create_future()
                )
                with patch.object(FakeExecutor, "run") as run:
                    resume.set()
                    await asyncio.wait_for(asyncio.gather(older, stopping), 2)
                    run.assert_not_awaited()
                self.assertIs(self.gateway.task, newer)
                self.assertIs(self.gateway.executor, executor)
                self.assertIs(self.gateway.pending, asyncio.current_task())
                self.assertFalse(waiter.done())
                self.assertFalse(executor.stopped.is_set())
                self.assertFalse(newer.done())
                self.assertNotIn("send email", "\n".join(self.gateway.memory.lines()))
                self.gateway.pending = None
                await self.gateway.stop("superseded")

    async def test_confirmation_by_voice(self) -> None:
        for approve, answer in ((False, "表单没有提交。"), (True, "名字已经填好了。")):
            self.sent.clear()
            task = await self.call(
                "c1", "computer_task", {"instruction": "填完 submit"}
            )
            self.assertTrue(
                any(
                    e["type"] == "sglang.say" and "确认" in e["text"] for e in self.sent
                )
            )
            self.assertIn(
                "交给执行器", self.results()["c1"]["output"]
            )  # Sophon is free to hear the answer
            reply = await self.call("c2", "answer_confirmation", {"approve": approve})
            await asyncio.wait_for(asyncio.gather(task, reply), 2)
            output = self.results()["c2"]["output"]
            if (
                approve
            ):  # the result waits for the outcome, and it is said once, by Sophon
                self.assertIn("已经做完", output)
                self.assertTrue(output.endswith(answer))
                self.assertEqual(self.results()["c2"]["say"], answer)
                self.assertEqual(self.says().count(answer), 1)
            else:  # nothing ran: the refusal is the answer, and no "done" is announced
                self.assertIn("没有执行", output)
                self.assertIsNone(
                    self.results()["c2"]["say"]
                )  # Sophon answered "cancel" itself
                self.assertEqual([t for t in self.says() if "确认" not in t], [])

    async def test_a_yes_does_not_approve_when_the_task_listens_to_people(self) -> None:
        """The yes may be from the call; only the button approves."""
        task = await self.call("c1", "computer_task", {"instruction": "填完 submit"})
        for listens in (True, None):
            with patch.object(self.gateway, "listens", AsyncMock(return_value=listens)):
                await asyncio.wait_for(
                    await self.call("c2", "answer_confirmation", {"approve": True}), 2
                )
            self.assertIn("点确认按钮", self.results()["c2"]["output"])
            self.assertFalse(self.gateway.pending_confirm.done())
        self.gateway.pending_confirm.set_result(True)  # the button
        await asyncio.wait_for(task, 2)

    async def test_confirmed_step_still_running(self) -> None:
        FakeExecutor.after_confirm = asyncio.Event()
        with patch.object(sophon, "CONFIRM_WAIT_S", 0.1):
            task = await self.call(
                "c1", "computer_task", {"instruction": "填完 submit"}
            )
            reply = await self.call("c2", "answer_confirmation", {"approve": True})
            await asyncio.wait_for(reply, 2)
            self.assertIn(
                "还没有完成", self.results()["c2"]["output"]
            )  # no claim of "done" before it is
            self.assertEqual(self.results()["c2"]["say"], "好的。")
            FakeExecutor.after_confirm.set()
            await asyncio.wait_for(task, 2)
        self.assertEqual(self.says()[-1], "名字已经填好了。")  # announced when it comes

    async def test_confirmation_prompt_in_the_task_language(self) -> None:
        task = await self.call(
            "c1", "computer_task", {"instruction": "Fill in the form, then submit it"}
        )
        self.assertTrue(
            any(
                e["type"] == "sglang.say"
                and e["text"] == 'Click "Submit" now? Please confirm or cancel.'
                for e in self.sent
            ),
            self.says(),
        )
        await asyncio.wait_for(
            asyncio.gather(
                task, await self.call("c2", "answer_confirmation", {"approve": False})
            ),
            2,
        )
        self.assertIn("cancelled", self.results()["c2"]["output"])
        self.assertEqual(sophon.lang_of("在百科里搜 SGLang"), "zh")
        self.assertEqual(sophon.lang_of("search SGLang"), "en")

    async def test_confirmation_without_a_request(self) -> None:
        await asyncio.wait_for(
            await self.call("c9", "answer_confirmation", {"approve": True}), 2
        )
        self.assertEqual(self.results()["c9"]["output"], "现在没有需要确认的操作。")

    async def test_microphone_starts_no_transcription(self) -> None:
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        for _ in range(5):
            await self.gateway.on_mic(bytes(4096))
        self.assertIsNone(self.gateway.pending)
        self.assertIsNotNone(self.hooks.last_speech_end)
        self.assertEqual(self.gateway.samples["asr_ms"], [])

    async def test_speech_during_a_task_waits_for_the_decision(self) -> None:
        FakeExecutor.block = True
        running = await self.call("c1", "computer_task", {"instruction": "一直填"})
        executor = self.gateway.executor
        self.assertTrue(executor.may_act.is_set())
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        self.assertFalse(executor.may_act.is_set())  # paused the moment the user speaks
        for _ in range(6):
            await self.gateway.on_mic(bytes(4096))
        self.assertFalse(
            executor.may_act.is_set()
        )  # still paused after the words: Sophon has not decided
        stop = await self.call("c2", "stop_task", {})
        await asyncio.wait_for(asyncio.gather(running, stop, return_exceptions=True), 2)
        self.assertTrue(executor.stopped.is_set())

    async def test_no_decision_resumes_the_task(self) -> None:
        FakeExecutor.block = True
        with patch.object(sophon, "DECIDE_S", 0.1):
            running = await self.call("c1", "computer_task", {"instruction": "一直填"})
            executor = self.gateway.executor
            await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
            for _ in range(6):
                await self.gateway.on_mic(bytes(4096))
            await asyncio.sleep(0.3)
            self.assertTrue(
                executor.may_act.is_set()
            )  # a remark, not a command: the task goes on
            running.cancel()

    async def test_words_after_a_call_in_a_pause_undo_its_approval(self) -> None:
        task = await self.call("c1", "computer_task", {"instruction": "填完 submit"})
        loud = array("h", [2000] * 2048).tobytes()
        # "确认", then a pause too short to end the utterance, in which Sophon approves. The microphone runs at its
        # real pace: what was said after the call is told by the clock.
        for chunk in (loud, bytes(4096), bytes(4096)):
            await self.gateway.on_mic(chunk)
            await asyncio.sleep(0.128)
        reply = await self.call("c2", "answer_confirmation", {"approve": True})
        self.assertFalse(self.gateway.pending_confirm.done())
        # "不，等等": the approval was for the words before it.
        for chunk in (loud, *[bytes(4096)] * 6):
            await self.gateway.on_mic(chunk)
            await asyncio.sleep(0.128)
        await asyncio.wait_for(reply, 2)
        self.assertFalse(self.gateway.pending_confirm.done())
        self.assertIn("没有执行", self.results()["c2"]["output"])
        self.assertIsNone(self.results()["c2"]["say"])
        # The executor waits for the decision on the later words.
        self.assertFalse(self.gateway.executor.may_act.is_set())
        refusal = await self.call("c3", "answer_confirmation", {"approve": False})
        await asyncio.wait_for(asyncio.gather(task, refusal), 2)
        self.assertNotIn("名字已经填好了。", self.says())

    async def test_an_approval_in_the_pause_counts_when_nothing_follows(self) -> None:
        task = await self.call("c1", "computer_task", {"instruction": "填完 submit"})
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        for _ in range(2):
            await self.gateway.on_mic(bytes(4096))
        reply = await self.call("c2", "answer_confirmation", {"approve": True})
        self.assertFalse(self.gateway.pending_confirm.done())
        for _ in range(4):
            await self.gateway.on_mic(bytes(4096))
        await asyncio.wait_for(asyncio.gather(task, reply), 2)
        self.assertEqual(self.results()["c2"]["say"], "名字已经填好了。")

    async def test_cancelled_response_cannot_finish_a_held_approval(self) -> None:
        """A cancelled voice reply used to approve Send when the pause ended."""
        prompt = asyncio.create_task(
            self.gateway.ask_confirm({"action": "click", "label": "Send"})
        )
        self.addCleanup(prompt.cancel)
        await asyncio.sleep(0)
        await self.speak(chunks_of_silence=1)
        approval = asyncio.create_task(
            self.hooks.on_call(
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "old",
                    "call_id": "approve",
                    "name": "answer_confirmation",
                    "arguments": {"approve": True},
                }
            )
        )
        await asyncio.sleep(0)
        self.assertFalse(approval.done())
        await self.hooks.on_front_event(
            {"type": "response.done", "response": {"id": "old", "status": "cancelled"}}
        )
        for _ in range(5):
            await self.gateway.on_mic(bytes(4096))
        await approval
        self.assertFalse(prompt.done())
        self.assertNotIn("approve", self.results())
        self.gateway.pending_confirm.set_result(False)
        self.assertFalse(await prompt)

    async def test_cancelled_response_after_approval_still_announces_task_outcome(
        self,
    ) -> None:
        """Cancelling the approval reply after approval resolved must not drop the executed task's spoken outcome."""
        cases = [
            (
                "finished",
                None,
                "名字已经填好了。",
                "执行器已完成：名字已经填好了。",
            ),
            (
                "failed",
                RuntimeError("boom"),
                sophon.SAY_FAILED["zh"],
                f"执行器停下了，任务没有完成：{sophon.SAY_FAILED['zh']}",
            ),
        ]
        for label, failure, expected_say, expected_note in cases:
            with self.subTest(label):
                FakeExecutor.fail = failure
                FakeExecutor.after_confirm = asyncio.Event()
                response_id = f"resp-{label}"
                call_id = f"approve-{label}"
                task = await self.call(
                    f"c1-{label}", "computer_task", {"instruction": "填完 submit"}
                )
                self.addCleanup(task.cancel)
                while self.gateway.pending_confirm is None:
                    await asyncio.sleep(0)
                self.sent.clear()
                approval = asyncio.create_task(
                    self.hooks.on_call(
                        {
                            "type": "response.function_call_arguments.done",
                            "response_id": response_id,
                            "call_id": call_id,
                            "name": "answer_confirmation",
                            "arguments": {"approve": True},
                        }
                    )
                )
                while self.hooks.outcome_waiter is None:
                    await asyncio.sleep(0)
                await self.hooks.on_front_event(
                    {
                        "type": "response.done",
                        "response": {"id": response_id, "status": "cancelled"},
                    }
                )
                FakeExecutor.after_confirm.set()
                await asyncio.wait_for(asyncio.gather(task, approval), 2)
                self.assertNotIn(call_id, self.results())
                self.assertEqual(self.says(), [expected_say])
                self.assertIn(expected_note, self.notes())
        FakeExecutor.fail = None

    async def test_stop_after_approval_stays_silent_when_reply_cancelled(self) -> None:
        """Stopping after approval cancels the reply and must not announce a stale approval or result."""
        FakeExecutor.after_confirm = asyncio.Event()
        task = await self.call("c1", "computer_task", {"instruction": "填完 submit"})
        self.addCleanup(task.cancel)
        while self.gateway.pending_confirm is None:
            await asyncio.sleep(0)
        self.sent.clear()
        self.hooks.response_id = "resp1"
        approval = asyncio.create_task(
            self.hooks.on_call(
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "resp1",
                    "call_id": "approve",
                    "name": "answer_confirmation",
                    "arguments": {"approve": True},
                }
            )
        )
        while self.hooks.outcome_waiter is None:
            await asyncio.sleep(0)
        await self.hooks.on_front_event(
            {
                "type": "response.done",
                "response": {"id": "resp1", "status": "cancelled"},
            }
        )
        await self.gateway.stop("voice")
        await asyncio.wait_for(asyncio.gather(task, approval), 2)
        self.assertNotIn("approve", self.results())
        self.assertEqual(self.says(), [])

    async def test_an_approval_in_a_pause_cannot_confirm_the_next_action(self) -> None:
        """A delayed yes to Send used to approve Delete after the page declined Send."""
        first = asyncio.create_task(
            self.gateway.ask_confirm({"action": "click", "label": "Send"})
        )
        await asyncio.sleep(0)
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        await self.gateway.on_mic(bytes(4096))
        reply = await self.call("c1", "answer_confirmation", {"approve": True})
        self.gateway.pending_confirm.set_result(False)
        self.assertFalse(await asyncio.wait_for(first, 2))
        second = asyncio.create_task(
            self.gateway.ask_confirm({"action": "click", "label": "Delete"})
        )
        self.addCleanup(second.cancel)
        await asyncio.sleep(0)
        for _ in range(5):
            await self.gateway.on_mic(bytes(4096))
        await asyncio.wait_for(reply, 2)
        self.assertEqual(self.results()["c1"]["output"], sophon.NO_CONFIRMATION)
        self.assertFalse(second.done())
        self.gateway.pending_confirm.set_result(True)
        self.assertTrue(await asyncio.wait_for(second, 2))

    async def test_queued_approval_cannot_confirm_the_next_action(self) -> None:
        """A yes received as the page declined Send used to approve Delete instead."""

        async def ask_in_order() -> bool:
            self.assertFalse(
                await self.gateway.ask_confirm({"action": "click", "label": "Send"})
            )
            return await self.gateway.ask_confirm(
                {"action": "click", "label": "Delete"}
            )

        prompts = asyncio.create_task(ask_in_order())
        self.addCleanup(prompts.cancel)
        await asyncio.sleep(0)
        self.gateway.pending_confirm.set_result(False)
        await self.hooks.on_front_event(
            {
                "type": "response.function_call_arguments.done",
                "call_id": "old",
                "name": "answer_confirmation",
                "arguments": {"approve": True},
            }
        )
        await asyncio.sleep(0)
        self.assertFalse(self.gateway.pending_confirm.done())
        self.assertEqual(self.results()["old"]["output"], sophon.NO_CONFIRMATION)
        self.gateway.pending_confirm.set_result(False)
        self.assertFalse(await prompts)

    async def test_only_a_real_true_confirms(self) -> None:
        task = await self.call("c1", "computer_task", {"instruction": "填完 submit"})
        for value in ("false", "no", "true", 1, None):
            reply = await self.call("c2", "answer_confirmation", {"approve": value})
            await asyncio.wait_for(reply, 2)
            self.assertFalse(self.gateway.pending_confirm.done())
            self.assertEqual(self.results()["c2"]["output"], sophon.NOT_BOOLEAN)
        refusal = await self.call("c3", "answer_confirmation", {"approve": False})
        await asyncio.wait_for(asyncio.gather(task, refusal), 2)

    async def test_a_call_that_decides_nothing_does_not_leave_the_task_paused(
        self,
    ) -> None:
        FakeExecutor.block = True
        for name, arguments in (("no_such_tool", {}), ("computer_task", {})):
            running = await self.call(
                "c1", "computer_task", {"instruction": "名字填 Ada Lovelace"}
            )
            await self.speak()
            self.assertFalse(self.gateway.executor.may_act.is_set())
            call = await self.call("c2", name, arguments)
            await asyncio.wait_for(call, 2)
            self.assertTrue(self.gateway.executor.may_act.is_set())
            self.assertTrue(self.hooks.running())
            stop = await self.call("c3", "stop_task", {})
            await asyncio.wait_for(
                asyncio.gather(running, stop, return_exceptions=True), 2
            )

    async def test_invalid_tool_arguments_do_not_strand_or_replace_a_task(self) -> None:
        """A malformed call left the executor paused or replaced it with a non-text task."""
        FakeExecutor.block = True
        task = await self.call("c1", "computer_task", {"instruction": "open settings"})
        self.addCleanup(task.cancel)
        executor = self.gateway.executor
        for name, arguments in (
            ("answer_confirmation", "null"),
            ("computer_task", "[]"),
            ("computer_task", '{"instruction": null}'),
        ):
            with self.subTest(arguments=arguments):
                await self.speak()
                self.assertFalse(executor.may_act.is_set())
                reply = await self.call(arguments, name, arguments)
                await asyncio.wait_for(reply, 2)
                self.assertIn(arguments, self.results())
                self.assertTrue(executor.may_act.is_set())
                self.assertIs(self.gateway.task, task)

    async def test_a_task_that_replaces_another_survives_the_end_of_the_utterance(
        self,
    ) -> None:
        FakeExecutor.block = True
        first = await self.call("c1", "computer_task", {"instruction": "search SGLang"})
        # The user says the change; the silence that ends the utterance passes while the new task takes over.
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        for _ in range(3):
            await self.gateway.on_mic(bytes(4096))
        second = asyncio.create_task(
            self.hooks.on_call(
                {
                    "type": "response.function_call_arguments.done",
                    "call_id": "c2",
                    "name": "computer_task",
                    "arguments": json.dumps({"instruction": "search vLLM"}),
                }
            )
        )
        for _ in range(4):
            await self.gateway.on_mic(bytes(4096))
            await asyncio.sleep(0)
        await asyncio.sleep(0.05)
        self.assertEqual(self.gateway.task_text, "search vLLM")
        self.assertIn("交给执行器", self.results()["c2"]["output"])
        self.assertTrue(self.hooks.running())
        stop = await self.call("c3", "stop_task", {})
        await asyncio.wait_for(
            asyncio.gather(first, second, stop, return_exceptions=True), 2
        )

    async def test_a_stop_drops_what_the_voice_was_saying(self) -> None:
        FakeExecutor.block = True
        played: list[str] = []
        self.hooks.audio.put = played.append
        self.hooks.audio.clear = lambda: played.append("cleared")
        running = await self.call(
            "c1", "computer_task", {"instruction": "名字填 Ada Lovelace"}
        )
        await self.hooks.on_front_event(
            {"type": "response.created", "response": {"id": "r1"}}
        )
        await self.hooks.on_front_event(
            {"type": "response.output_audio.delta", "delta": "a"}
        )
        stop = await self.call("c2", "stop_task", {})
        await asyncio.wait_for(asyncio.gather(running, stop, return_exceptions=True), 2)
        # The rest of the reply that was being spoken is not played; the next response is.
        await self.hooks.on_front_event(
            {"type": "response.output_audio.delta", "delta": "b"}
        )
        await self.hooks.on_front_event(
            {"type": "response.output_audio.delta", "response_id": None, "delta": "b"}
        )
        await self.hooks.on_front_event(
            {"type": "response.created", "response": {"id": "r2"}}
        )
        await self.hooks.on_front_event(
            {"type": "response.output_audio.delta", "delta": "c"}
        )
        self.assertEqual(played, ["a", "cleared", "c"])

    async def test_a_stopped_response_cannot_start_a_task_or_speak_again(self) -> None:
        """A late call from a stopped response used to run during the next reply."""
        played: list[str] = []
        self.hooks.audio.put = played.append
        self.hooks.audio.clear = played.clear
        await self.hooks.on_front_event(
            {"type": "response.created", "response": {"id": "old"}}
        )
        await self.gateway.stop("button")
        await self.hooks.on_front_event(
            {"type": "response.created", "response": {"id": "new"}}
        )
        for response in ("old", "new"):
            await self.hooks.on_front_event(
                {
                    "type": "response.output_audio.delta",
                    "response_id": response,
                    "delta": response,
                }
            )
            await self.hooks.on_front_event(
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": response,
                    "call_id": response,
                    "name": "computer_task",
                    "arguments": {"instruction": f"open {response}"},
                }
            )
            await asyncio.sleep(0)
        await self.hooks.on_front_event(
            {"type": "response.done", "response": {"id": "old", "status": "cancelled"}}
        )
        self.assertEqual(list(self.results()), ["new"])
        self.assertEqual(played, ["new"])
        await self.hooks.on_front_event({"type": "response.created", "response": {}})
        await self.hooks.on_front_event(
            {"type": "response.output_audio.delta", "response_id": None, "delta": "ok"}
        )
        self.assertEqual(played, ["new", "ok"])

    async def test_stop_blocks_late_tool_calls_while_the_browser_stops(self) -> None:
        """A voice reply could start a task after Stop while the page was still loading."""
        stopping = asyncio.Event()
        release = asyncio.Event()

        async def stop_loading() -> None:
            stopping.set()
            await release.wait()

        self.gateway.executor = FakeExecutor(None, None, None, None, None)
        self.gateway.executor.stop_loading = stop_loading
        self.gateway.front_response_id = "old"
        await self.hooks.on_front_event(
            {"type": "response.created", "response": {"id": "old"}}
        )
        async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
            tasks.create_task(self.gateway.stop("button"))
            await stopping.wait()
            try:
                await self.hooks.on_call(
                    {
                        "type": "response.function_call_arguments.done",
                        "response_id": "old",
                        "call_id": "send",
                        "name": "computer_task",
                        "arguments": {"instruction": "send email"},
                    }
                )
            finally:
                release.set()
        self.assertIsNone(self.gateway.task_text)
        self.assertNotIn("send", self.results())

    async def test_a_typed_task_is_announced(self) -> None:
        # The gateway started this task itself (typed in the page): no run_task speaks for it.
        self.gateway.task = asyncio.create_task(asyncio.Event().wait())
        self.addCleanup(self.gateway.task.cancel)
        self.hooks.on_task("Fill in the form and submit it", None)
        self.gateway.pending_confirm = asyncio.get_running_loop().create_future()
        reply = await self.call("c1", "answer_confirmation", {"approve": True})
        self.assertTrue(self.gateway.pending_confirm.result())
        await self.hooks.on_executor_event(
            {"type": "done", "answer": "The form was submitted."}
        )
        await asyncio.wait_for(reply, 2)
        # The confirmation's result carries the outcome, and it is said once.
        self.assertTrue(
            self.results()["c1"]["output"].endswith("The form was submitted.")
        )
        self.assertEqual(self.says(), ["The form was submitted."])
        self.hooks.on_task("Open the settings", None)
        await self.hooks.on_executor_event(
            {"type": "done", "answer": "The settings are open."}
        )
        self.assertEqual(self.says()[-1], "The settings are open.")

    async def test_front_mode_says_a_failed_and_a_declined_task(self) -> None:
        with patch.object(sophon, "MODE", "front"):
            self.hooks.on_task("Submit the form", None)
            await self.hooks.on_executor_event(
                {"type": "declined", "action": {"action": "click"}}
            )
            self.assertEqual(self.says()[-1], sophon.SAY_DECLINED["en"])
            self.hooks.on_task("Submit the form", None)
            await self.hooks.on_executor_event(
                {"type": "done", "status": "failed", "answer": "The page crashed."}
            )
            self.assertEqual(self.says()[-1], "The page crashed.")
            self.assertIn("没有完成", self.notes()[-1])

    async def test_a_stop_while_a_task_is_replaced_keeps_the_new_one_from_starting(
        self,
    ) -> None:
        FakeExecutor.block = True
        first = await self.call("c1", "computer_task", {"instruction": "search SGLang"})
        stop = self.gateway.stop

        async def stop_twice(reason: str, since: float | None = None) -> None:
            await stop(reason, since)
            if reason == "superseded":
                # The Stop button, pressed while the old task unwinds.
                await stop("button")
            else:
                pass

        with patch.object(self.gateway, "stop", stop_twice):
            second = await self.call(
                "c2", "computer_task", {"instruction": "search vLLM"}
            )
            await asyncio.wait_for(
                asyncio.gather(first, second, return_exceptions=True), 2
            )
        self.assertFalse(self.hooks.running())
        self.assertNotEqual(self.gateway.task_text, "search vLLM")
        self.assertEqual(self.results()["c2"]["output"], sophon.STOPPED_BEFORE_START)

    async def test_a_stop_after_an_approval_is_not_reported_as_still_running(
        self,
    ) -> None:
        FakeExecutor.after_confirm = asyncio.Event()
        task = await self.call("c1", "computer_task", {"instruction": "填完 submit"})
        reply = await self.call("c2", "answer_confirmation", {"approve": True})
        stop = await self.call("c3", "stop_task", {})
        await asyncio.wait_for(
            asyncio.gather(task, reply, stop, return_exceptions=True), 2
        )
        self.assertEqual(
            self.results()["c2"]["output"], sophon.STOPPED_AFTER_APPROVAL["zh"]
        )
        self.assertIsNone(self.results()["c2"]["say"])
        self.assertEqual(self.says()[-1], sophon.SAY_STOPPED["zh"])

    async def test_an_approval_does_not_wait_on_a_microphone_turned_off(self) -> None:
        task = await self.call("c1", "computer_task", {"instruction": "填完 submit"})
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        for _ in range(2):
            await self.gateway.on_mic(bytes(4096))
        reply = await self.call("c2", "answer_confirmation", {"approve": True})
        self.assertFalse(self.gateway.pending_confirm.done())
        # The microphone is turned off before the silence has ended the utterance.
        await self.gateway.receive_mic_state(
            {"active": False, "pending": False, "message": ""}
        )
        await asyncio.wait_for(asyncio.gather(task, reply), 2)
        self.assertEqual(self.results()["c2"]["say"], "名字已经填好了。")

    async def test_words_after_an_approval_undo_it_when_the_microphone_is_turned_off(
        self,
    ) -> None:
        task = await self.call("c1", "computer_task", {"instruction": "填完 submit"})
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        for _ in range(2):
            await self.gateway.on_mic(bytes(4096))
        reply = await self.call("c2", "answer_confirmation", {"approve": True})
        # "confirm", a short pause, then "no, wait", and the microphone is turned off before any silence.
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        await asyncio.sleep(3 * sophon.UTTERANCE_POLL_S)
        await self.gateway.receive_mic_state(
            {"active": False, "pending": False, "message": ""}
        )
        await asyncio.wait_for(reply, 2)
        self.assertFalse(self.gateway.pending_confirm.done())
        self.assertEqual(self.results()["c2"]["output"], sophon.SPOKE_ON["zh"])
        self.gateway.pending_confirm.set_result(False)
        await asyncio.wait_for(task, 2)

    async def test_stop_blocks_replacement_while_browser_is_busy(self) -> None:
        """A replacement search started after Stop while the browser was still stopping its load."""
        first_running = asyncio.Event()
        first_cleaning_up = asyncio.Event()
        browser_stopping = asyncio.Event()
        browser_ready = asyncio.Event()
        gateway = self.gateway
        started: list[str | None] = []

        class BusyBrowser(FakeExecutor):
            async def run(self, task: str) -> None:
                started.append(gateway.task_text)
                if len(started) == 1:
                    first_running.set()
                    try:
                        await self.stopped.wait()
                    finally:
                        first_cleaning_up.set()
                        await browser_stopping.wait()
                else:
                    await super().run(task)

            async def stop_loading(self) -> None:
                browser_stopping.set()
                await browser_ready.wait()

        async def search(call_id: str, instruction: str) -> None:
            await self.hooks.on_call(
                {
                    "type": "response.function_call_arguments.done",
                    "call_id": call_id,
                    "name": "computer_task",
                    "arguments": {"instruction": instruction},
                }
            )

        with patch.object(routing, "Executor", BusyBrowser):
            async with asyncio.timeout(2), asyncio.TaskGroup() as calls:
                try:
                    calls.create_task(search("c1", "search SGLang"))
                    await first_running.wait()
                    replacement = calls.create_task(search("c2", "search vLLM"))
                    await first_cleaning_up.wait()
                    button = calls.create_task(gateway.stop("button"))
                    await browser_stopping.wait()
                    await replacement
                    self.assertFalse(button.done())
                finally:
                    browser_stopping.set()
                    browser_ready.set()

        self.assertEqual(started, ["search SGLang"])
        self.assertEqual(self.results()["c2"]["output"], sophon.STOPPED_BEFORE_START)

    async def test_a_fast_action_and_an_error_reach_the_waiting_confirmation(
        self,
    ) -> None:
        # A typed "press Enter" runs without the screenshot executor (Routing.fast): its done goes through the hooks.
        self.gateway.executor = FakeExecutor(None, None, None, None, None)
        self.gateway.executor.may_act.set()
        self.gateway.task_target = (None, None)
        seen: list[dict] = []
        on_event = self.hooks.on_executor_event

        async def record(event: dict) -> None:
            seen.append(event)
            await on_event(event)

        with patch.object(self.hooks, "on_executor_event", record):
            await self.gateway.fast({"action": "press_key", "key": "Enter"}, 0.0)
        self.assertEqual(seen[-1]["type"], "done")
        # The outcome of such a task goes to the confirmation that waits for it, whether it is done or an error.
        for end, expected in (
            (
                lambda: self.hooks.on_executor_event(
                    {"type": "done", "status": "completed", "answer": ""}
                ),
                sophon.SAY_DONE["en"],
            ),
            (
                lambda: self.hooks.on_task_error("RuntimeError: page crashed"),
                sophon.SAY_FAILED["en"],
            ),
        ):
            self.sent.clear()
            self.gateway.task = asyncio.create_task(asyncio.Event().wait())
            self.addCleanup(self.gateway.task.cancel)
            self.hooks.on_task("Press Enter", None)
            self.gateway.pending_confirm = asyncio.get_running_loop().create_future()
            reply = await self.call("c1", "answer_confirmation", {"approve": True})
            await end()
            await asyncio.wait_for(reply, 2)
            self.assertTrue(self.results()["c1"]["output"].endswith(expected))
            self.assertEqual(self.says(), [expected])

    async def test_a_delayed_call_cannot_start_work_in_a_new_voice_session(
        self,
    ) -> None:
        """A tool call waiting on a browser used to run after its voice disconnected."""
        entered = asyncio.Event()
        release = asyncio.Event()

        async def wait_for_browser(event: Mapping[str, object]) -> None:
            if event["type"] == "sophon_call":
                entered.set()
                await release.wait()
            else:
                pass

        self.gateway.broadcast.side_effect = wait_for_browser
        call = await self.call("old", "computer_task", {"instruction": "send email"})
        await asyncio.wait_for(entered.wait(), 2)
        self.lose_front()
        new_front = AsyncMock()
        await self.front_ready(new_front)
        release.set()
        await asyncio.wait_for(call, 2)
        self.assertIsNone(self.gateway.task)
        new_front.send.assert_not_awaited()
        fresh = await self.call("new", "computer_task", {"instruction": "open mail"})
        await asyncio.wait_for(fresh, 2)
        self.assertEqual(self.gateway.task_text, "open mail")

    async def test_a_lost_session_cannot_finish_a_held_approval(self) -> None:
        """The previous voice could approve during silence on the new connection."""
        prompt = asyncio.create_task(
            self.gateway.ask_confirm({"action": "click", "label": "Send"})
        )
        self.addCleanup(prompt.cancel)
        await asyncio.sleep(0)
        await self.speak(chunks_of_silence=1)
        call = await self.call("old", "answer_confirmation", {"approve": True})
        self.assertFalse(call.done())
        self.lose_front()
        new_front = AsyncMock()
        await self.front_ready(new_front)
        for _ in range(5):
            await self.gateway.on_mic(bytes(4096))
        await asyncio.wait_for(call, 2)
        self.assertFalse(prompt.done())
        self.assertEqual(
            {
                json.loads(sent.args[0])["type"]
                for sent in new_front.send.await_args_list
            },
            {"input_audio_buffer.append"},
        )
        self.gateway.pending_confirm.set_result(False)
        self.assertFalse(await asyncio.wait_for(prompt, 2))

    async def test_a_lost_voice_session_drops_its_queued_speech(self) -> None:
        cleared: list[bool] = []
        self.hooks.audio.clear = lambda: cleared.append(True)
        self.lose_front()
        self.assertEqual(cleared, [True])


class FrontSessionTest(unittest.IsolatedAsyncioTestCase):
    """The gateway's front loop with the Sophon hooks, against a scripted front session."""

    async def test_the_front_loop_goes_through_the_hooks(self) -> None:
        """A reply sent as both audio transcript and text used to appear twice."""
        transcript = "response.output_audio_transcript.delta"
        text = "response.output_text.delta"
        reply = {"response_id": "r1", "item_id": "message"}
        events = [
            {"type": "session.updated"},
            {"type": "session.updated"},  # a note's update: not a new session
            {"type": "response.created", "response": {"id": "r1"}},
            {**reply, "type": transcript, "content_index": 0, "delta": "On it."},
            {**reply, "type": text, "delta": "On it."},
            {**reply, "type": text, "content_index": 1, "delta": "Ha"},
            {**reply, "type": text, "content_index": 1, "delta": "Ha"},
            {**reply, "type": transcript, "content_index": 1, "delta": "HaHa"},
            {
                "type": "response.output_audio.delta",
                "delta": base64.b64encode(bytes(480)).decode(),
            },
            {
                "type": "response.function_call_arguments.done",
                "call_id": "c1",
                "name": "stop_task",
                "arguments": "{}",
            },
        ]
        sent: list[dict] = []

        class Session:
            async def send(self, raw: str) -> None:
                sent.append(json.loads(raw))

            def __aiter__(self):
                return self.replies()

            async def replies(self):
                for event in events:
                    yield json.dumps(event)
                await asyncio.Event().wait()

        session = Session()
        connected: list[dict] = []

        class Connect:
            def __init__(self, url, **options) -> None:
                connected.append(options)

            async def __aenter__(self):
                return session

            async def __aexit__(self, *exc) -> None:
                return None

        with (
            patch.object(front_hooks, "HOOKS", "gateway.sophon:SophonFront"),
            patch.object(sophon, "MODE", "brain"),
            patch.object(sophon, "API_KEY", "k"),
            patch.object(front.websockets, "connect", Connect),
        ):
            gateway = server.Gateway()
            await gateway.http.aclose()
            gateway.clients.add(AsyncMock())
            gateway.broadcast = AsyncMock()
            gateway.hooks.on_front_ready = AsyncMock()
            loop = asyncio.create_task(gateway.front_loop())
            await asyncio.sleep(0.1)
            loop.cancel()
            gateway.hooks.audio.task.cancel()
            await asyncio.gather(loop, return_exceptions=True)
        self.assertEqual(
            connected[0]["additional_headers"], {"Authorization": "Bearer k"}
        )
        self.assertEqual(sent[0]["session"]["tools"], sophon.TOOLS)
        gateway.hooks.on_front_ready.assert_awaited_once()
        broadcast = [c.args[0] for c in gateway.broadcast.call_args_list]
        self.assertEqual(
            [event for event in broadcast if event["type"] == "front_text"],
            [
                {"type": "front_text", "text": "On it."},
                {"type": "front_text", "text": "Ha"},
                {"type": "front_text", "text": "Ha"},
            ],
        )
        self.assertEqual(gateway.hooks.said_since(0), "On it.HaHa")
        self.assertIn("front_audio", [e["type"] for e in broadcast])
        self.assertIn(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": "已经停下了。",
                },
            },
            [{k: v for k, v in e.items() if k != "event_id"} for e in sent],
        )

    async def test_a_stop_cancels_the_reply_once_in_either_mode(self) -> None:
        for mode in ("front", "brain"):
            with (
                patch.object(front_hooks, "HOOKS", "gateway.sophon:SophonFront"),
                patch.object(sophon, "MODE", mode),
            ):
                gateway = server.Gateway()
                await gateway.http.aclose()
                gateway.broadcast = AsyncMock()
                gateway.front = AsyncMock()
                await gateway.stop("button")
                sent = [
                    json.loads(c.args[0])["type"]
                    for c in gateway.front.send.call_args_list
                ]
                self.assertEqual(sent.count("response.cancel"), 1, mode)


class AudioPacerTest(unittest.IsolatedAsyncioTestCase):
    async def test_audio_reaches_the_page_just_ahead_and_a_cancel_drops_the_rest(
        self,
    ) -> None:
        passed: list[float] = []

        async def send(event: dict) -> None:
            passed.append(asyncio.get_running_loop().time())

        chunk = base64.b64encode(bytes(2 * 2400)).decode()  # 0.1 s at 24 kHz
        with patch.object(sophon, "AUDIO_LEAD_S", 0.15):
            pacer = sophon.AudioPacer(send)
            start = asyncio.get_running_loop().time()
            for _ in range(10):  # one second, sent at once by the engine
                pacer.put(chunk)
            await asyncio.sleep(0.3)
            pacer.clear()  # the user spoke over it
            await asyncio.sleep(0.3)
            pacer.task.cancel()
        # About lead + elapsed time was passed on, not the whole second.
        self.assertLessEqual(len(passed), 6)
        self.assertGreaterEqual(len(passed), 3)
        self.assertLess(passed[-1] - start, 0.35)


class AnnouncementTest(unittest.TestCase):
    def test_a_repeat_becomes_done(self) -> None:
        request = "Fill in the form: the name is Ada Lovelace, then submit it."
        said = "On it."
        answer = "The form has been successfully submitted with Ada Lovelace's details."
        self.assertLess(sophon.novelty(answer, request, said), 0.5)
        self.assertEqual(
            sophon.announcement(answer, True, "en", request, said, mode="smart"),
            "Done.",
        )
        self.assertIsNone(
            sophon.announcement(answer, True, "en", request, said, mode="quiet")
        )
        self.assertEqual(
            sophon.announcement(answer, True, "en", request, said, mode="all"), answer
        )
        self.assertEqual(
            sophon.announcement(
                "表单已经提交了，名字是 Ada。",
                True,
                "zh",
                "帮我把表单填好提交，名字写 Ada",
                "好的。",
                mode="smart",
            ),
            "做完了。",
        )

    def test_new_content_and_failures_are_said(self) -> None:
        paragraph = (
            "SGLang is an open-source serving framework for large language models."
        )
        request = "Search SGLang and read me the first paragraph."
        self.assertEqual(
            sophon.announcement(paragraph, True, "en", request, mode="quiet"), paragraph
        )
        unfinished = sophon.SAY_UNFINISHED["en"]
        self.assertEqual(
            sophon.announcement(unfinished, False, "en", unfinished, mode="quiet"),
            unfinished,
        )


class SophonEventsTest(unittest.TestCase):
    def test_session_update(self) -> None:
        with patch.object(sophon, "MODE", "brain"):
            event = sophon.session_update()
        self.assertEqual(
            [t["name"] for t in event["session"]["tools"]],
            ["computer_task", "stop_task", "answer_confirmation"],
        )
        with patch.object(sophon, "MODE", "front"):
            self.assertNotIn("tools", sophon.session_update()["session"])

    def test_events_are_those_of_sglang_omni(self) -> None:
        self.assertNotIn("voice", sophon.session_update("")["session"]["sglang"])
        self.assertEqual(sophon.say("Done.")["type"], "sglang.say")
        notes = sophon.Notes()
        for index in range(5):
            update = notes.add(f"step {index}")
        self.assertEqual(update["type"], "session.update")
        self.assertTrue(
            update["session"]["instructions"].endswith("step 2\nstep 3\nstep 4")
        )
        update = sophon.session_update("v_a")["session"]
        self.assertEqual(update["type"], "realtime")
        self.assertEqual(update["sglang"]["voice"], "v_a")
        plain = sophon.tool_result("c1", "ok")
        self.assertEqual(
            plain,
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": "ok",
                },
            },
        )
        engine = sophon.session_update("")["session"]["sglang"].get("engine")
        if sophon.MODE == "brain":
            self.assertEqual(engine["silent_tools"], sophon.SILENT_TOOLS)
        else:
            self.assertIsNone(engine)


if __name__ == "__main__":
    unittest.main()
