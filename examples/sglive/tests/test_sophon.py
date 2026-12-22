"""Sophon as SGLive's voice and brain (gateway/sophon.py): tool calls, results, stop and confirmation, without any model."""

import asyncio
import base64
import json
import os
import unittest
from array import array
from unittest.mock import AsyncMock, patch

from gateway import server, sophon
from gateway.executor import Tabs


class FakeExecutor:
    """Stands in for the screenshot executor: emits one action, then finishes (or waits to be stopped).

    Like the real one it emits declined, not done, when a confirmation is refused, and returns without a done event at the
    step limit (no_done) or raises (fail).
    """

    block = False
    no_done = False
    fail: Exception | None = None
    after_confirm: asyncio.Event | None = (
        None  # set: the step after a confirmation waits for it
    )

    def __init__(self, url, model, tabs, emit, confirm, http=None) -> None:
        self.emit, self.confirm = emit, confirm
        self.stopped, self.may_act = asyncio.Event(), asyncio.Event()

    async def allowed(self, *args) -> bool:
        return True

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
            patch.object(server, "Executor", FakeExecutor),
            patch.dict(os.environ, {"FRONT_HOOKS": "gateway.sophon:SophonFront"}),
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
        self.sent: list[dict] = []
        front = AsyncMock()
        front.send.side_effect = lambda raw: self.sent.append(json.loads(raw))
        self.gateway.front = front

    def results(self) -> dict[str, dict]:
        """Each call's answer (function_call_output items): output, and the sglang.say sent right after it."""
        results = {}
        for index, event in enumerate(self.sent):
            if event["type"] == "conversation.item.create":
                item = event["item"]
                after = self.sent[index + 1 : index + 2]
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

    async def call(self, call_id: str, name: str, arguments: dict) -> asyncio.Task:
        task = asyncio.create_task(
            self.hooks.on_call(
                {
                    "type": "response.function_call_arguments.done",
                    "call_id": call_id,
                    "name": name,
                    "arguments": (
                        arguments
                        if isinstance(arguments, str)
                        else json.dumps(arguments, ensure_ascii=False)
                    ),
                }
            )
        )
        await asyncio.sleep(0.05)
        return task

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
        self.assertEqual(results["c2"]["say"], "好的，停下了。")  # said at once
        self.assertEqual(
            self.says(), ["好的，停下了。"]
        )  # a stopped task announces nothing more
        self.assertNotIn("response.cancel", [e["type"] for e in self.sent])

    async def test_a_new_task_replaces_the_old_one(self) -> None:
        FakeExecutor.block = True
        first = await self.call("c1", "computer_task", {"instruction": "搜 SGLang"})
        FakeExecutor.block = False
        second = await self.call("c2", "computer_task", {"instruction": "改搜 vLLM"})
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 2)
        self.assertEqual(self.says(), ["名字已经填好了。"])  # only the new task reports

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


class FrontSessionTest(unittest.IsolatedAsyncioTestCase):
    """The gateway's front loop with the Sophon hooks, against a scripted front session."""

    async def test_the_front_loop_goes_through_the_hooks(self) -> None:
        events = [
            {"type": "session.updated"},
            {"type": "session.updated"},  # a note's update: not a new session
            {"type": "response.output_text.delta", "delta": "On it."},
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
            patch.dict(os.environ, {"FRONT_HOOKS": "gateway.sophon:SophonFront"}),
            patch.object(sophon, "MODE", "brain"),
            patch.object(sophon, "API_KEY", "k"),
            patch.object(server.websockets, "connect", Connect),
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
        self.assertIn({"type": "front_text", "text": "On it."}, broadcast)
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

    async def test_a_stop_cancels_the_reply_only_in_front_mode(self) -> None:
        for mode, cancels in (("front", True), ("brain", False)):
            with (
                patch.dict(os.environ, {"FRONT_HOOKS": "gateway.sophon:SophonFront"}),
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
                self.assertEqual("response.cancel" in sent, cancels, mode)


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
