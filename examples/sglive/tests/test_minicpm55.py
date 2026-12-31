"""MiniCPM-o 5.5 as SGLive's voice and brain (gateway/minicpm55.py), without any model."""

import asyncio
import json
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

import pytest
from gateway import front_hooks, minicpm55, server
from gateway.executor.tabs import Tabs
from gateway.session import routing
from test_sophon import FakeExecutor


class MiniCPMFrontTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        for p in (
            patch.object(routing, "Executor", FakeExecutor),
            patch.object(front_hooks, "HOOKS", "gateway.minicpm55:MiniCPMFront"),
            patch("gateway.minicpm55.SECOND_CALL_S", 0.02),
        ):
            p.start()
            self.addCleanup(p.stop)
        FakeExecutor.block, FakeExecutor.after_confirm = False, None
        FakeExecutor.no_done, FakeExecutor.fail = False, None
        self.gateway = server.Gateway()
        await self.gateway.http.aclose()
        self.gateway.tabs = Tabs([AsyncMock()])
        self.gateway.broadcast = AsyncMock()
        self.gateway.clients.add(AsyncMock())
        self.sent: list[dict] = []
        self.gateway.front = AsyncMock()
        self.gateway.front.send.side_effect = lambda raw: self.sent.append(
            json.loads(raw)
        )

    async def ask_aloud(self) -> None:
        await self.gateway.hooks.on_front_event(
            {"type": "response.output_text.delta", "delta": "Shall I submit it?"}
        )

    async def say_and_call(self, call_id: str, name: str, spoke=True, **arguments):
        """The user says something, and the model makes a call."""
        hooks = self.gateway.hooks
        if spoke:
            hooks.on_speech_start()
            hooks.on_utterance_end(time.perf_counter())
            hooks.on_speech_end()
        await hooks.on_front_event(
            {
                "type": "response.function_call_arguments.done",
                "call_id": call_id,
                "name": name,
                "arguments": json.dumps(arguments),
            }
        )
        await asyncio.sleep(0.05)

    def results(self) -> list[tuple[str, str]]:
        # Nothing but results may reach the model: it knows no other way to be told.
        kinds = {e["type"] for e in self.sent} - {"response.cancel"}
        assert kinds <= {"conversation.item.create"}, kinds
        items = [e["item"] for e in self.sent if "item" in e]
        return [(item["call_id"], item["output"]) for item in items]

    async def test_a_task_answers_its_call_once_it_ends(self) -> None:
        await self.say_and_call("a", "computer", request="fill in my name")
        [(call, output)] = self.results()
        assert call == "a" and "名字已经填好了" in output

    async def test_the_same_request_is_not_done_twice(self) -> None:
        await self.say_and_call("a", "computer", request="fill in my name")
        await self.say_and_call("b", "computer", spoke=False, request="fill in my name")
        assert "nothing new" in self.results()[1][1]

    async def test_a_request_in_two_calls_is_one(self) -> None:
        FakeExecutor.block = True
        first = self.say_and_call("a", "computer", request="Open the invoice")
        await asyncio.gather(
            first,
            self.say_and_call("b", "computer", spoke=False, request="Change its date"),
        )
        assert "Change its date" in self.gateway.hooks.task_instruction
        await self.say_and_call(
            "c", "computer", spoke=False, request="Open the invoice"
        )
        assert "nothing new" in self.results()[-1][1]

    async def test_only_a_clear_yes_after_the_question_confirms(self) -> None:
        for words, done in (("Yes, go ahead.", True), ("No, not now.", False)):
            self.sent.clear()
            await self.say_and_call("a", "computer", request="submit the form")
            [(call, question)] = self.results()
            assert call == "a" and "needs an answer from the user" in question
            await self.say_and_call("b", "answer", spoke=False, words="yes")
            assert "not answered yet" in self.results()[1][1]
            await self.ask_aloud()
            await self.say_and_call("d", "answer", words="What does it cost?")
            assert "neither yes nor no" in self.results()[2][1]
            await self.say_and_call("e", "answer", spoke=False, words="yes")
            assert "not answered yet" in self.results()[3][1]
            assert not self.gateway.pending_confirm.done()
            await self.ask_aloud()
            await self.say_and_call("c", "answer", words=words)
            call, output = self.results()[4]
            assert call == "c" and ("名字已经填好了" in output) is done
            assert len(self.results()) == 5

    async def test_only_a_yes_for_sglive_confirms(self) -> None:
        hooks, gateway = self.gateway.hooks, self.gateway

        def whom(answer: str) -> None:
            hooks.whom = asyncio.get_running_loop().create_future()
            hooks.whom.set_result(answer)

        for answer, refusal in (
            (minicpm55.OTHERS, minicpm55.YES_FOR_OTHERS),
            (minicpm55.UNKNOWN, minicpm55.YES_UNKNOWN),
        ):
            for call, words in (
                ("answer", {"words": "Yes, okay."}),
                ("computer", {"request": "Yes, okay."}),
            ):
                self.sent.clear()
                hooks.forget_talk()
                await self.say_and_call("a", "computer", request="submit the form")
                await self.ask_aloud()
                with patch.object(minicpm55, "VISION_MODEL", "minicpm-o-5.5"):
                    whom(answer)
                    await self.say_and_call("b", call, **words)
                    assert self.results()[-1] == ("b", refusal)
                    assert not gateway.pending_confirm.done()
                    # Other words to somebody else do not replace the task either.
                    if answer == minicpm55.OTHERS:
                        await self.say_and_call("c", "computer", request="Get the door")
                        assert self.results()[-1] == ("c", minicpm55.NOT_FOR_YOU)
                    else:
                        pass
                    # A no needs no check.
                    await self.ask_aloud()
                    await self.say_and_call("d", "answer", words="No, not now.")
                    assert "名字" not in self.results()[-1][1] and not hooks.running()
        hooks.forget_talk()
        await self.say_and_call("a", "computer", request="submit the form")
        await self.ask_aloud()
        with patch.object(minicpm55, "VISION_MODEL", "minicpm-o-5.5"):
            whom(minicpm55.SGLIVE)
            await self.say_and_call("e", "answer", words="Yes, okay.")
        assert "名字已经填好了" in self.results()[-1][1]

    async def test_a_talk_goes_on_longer_while_a_question_is_open(self) -> None:
        hooks, gateway = self.gateway.hooks, self.gateway
        for asked, kept in ((False, []), (True, [b"hello"])):
            gateway.pending_confirm = (
                asyncio.get_running_loop().create_future() if asked else None
            )
            hooks.talk = [b"hello"]
            hooks.last_speech_end = gateway.last_speech_end = time.perf_counter() - 9
            hooks.on_speech_start()
            assert hooks.talk == kept

    async def test_an_old_request_beside_a_yes_leaves_the_confirmed_step_alone(
        self,
    ) -> None:
        """The model can send its earlier calls again with the answer, which replaced the step the user had just approved."""
        hooks, gateway = self.gateway.hooks, self.gateway
        FakeExecutor.after_confirm = asyncio.Event()
        request = "Send the invoice to my office and submit the form"
        await self.say_and_call("a", "computer", request=request)
        await self.ask_aloud()
        task, again = gateway.task, "Send the invoice to my office"
        await asyncio.gather(
            self.say_and_call("b", "answer", words="Yes, go ahead"),
            self.say_and_call("c", "computer", spoke=False, request=again),
            self.say_and_call("d", "computer", spoke=False, request="Submit the form"),
        )
        assert gateway.task is task and hooks.running()
        refused = self.results()[1:]
        assert [call for call, _ in refused] == ["c", "d"]
        assert all("nothing new" in output for _, output in refused)
        # What the user added to the yes is new, and so is the old request once it is said again.
        for call, spoke, words in (
            ("e", False, "Print two copies as well"),
            ("f", True, again),
        ):
            task = gateway.task
            await self.say_and_call(call, "computer", spoke=spoke, request=words)
            assert gateway.task is not task
            if call == "e":
                assert "Print two copies" in hooks.task_instruction
                await self.ask_aloud()
                await self.say_and_call("g", "answer", words="Yes")
        # After a no, the same words can be what the user wants instead.
        task = gateway.task
        await self.ask_aloud()
        await self.say_and_call("h", "answer", words="No")
        await self.say_and_call("i", "computer", spoke=False, request=again)
        assert gateway.task is not task and hooks.running()

    async def test_a_change_beside_a_yes_is_no_old_request(self) -> None:
        """Most of its words are in the request, so it was dropped and the step went on without it."""
        hooks, gateway = self.gateway.hooks, self.gateway
        FakeExecutor.after_confirm = asyncio.Event()
        chinese = "把发票发给我的办公室，然后 submit 表单"
        english = "Send the invoice to my office and submit the form"
        for request, change in (
            (english, "Submit the form tomorrow"),
            (english, "Send the invoice to Alice"),
            (english, "Don't submit the form"),
            (chinese, "把发票发给财务"),
            (chinese, "不要 submit 表单"),
        ):
            with self.subTest(change):
                await self.say_and_call("a", "computer", request=request)
                await self.ask_aloud()
                task = gateway.task
                await asyncio.gather(
                    self.say_and_call("b", "answer", words="Yes, go ahead"),
                    self.say_and_call("c", "computer", spoke=False, request=change),
                )
                assert gateway.task is not task
                assert change in hooks.task_instruction

    async def test_a_yes_before_a_question_does_not_answer_it(self) -> None:
        hooks, gateway = self.gateway.hooks, self.gateway

        async def asked_meanwhile() -> str:
            gateway.pending_confirm = asyncio.get_running_loop().create_future()
            hooks.asked_at = time.perf_counter()
            await self.ask_aloud()
            hooks.voice_log.append((time.perf_counter(), "Shall I submit it?"))
            hooks.last_speech_end = time.perf_counter()
            return minicpm55.SGLIVE

        with patch.object(hooks, "words_for", asked_meanwhile):
            await self.say_and_call("a", "computer", request="yes")
            gateway.pending_confirm = None
            await self.say_and_call("b", "computer", request="no, don't")
        late = minicpm55.ASKED_LATER
        assert self.results() == [("a", late), ("b", late)]
        assert not gateway.pending_confirm.done()

    async def test_a_lost_call_gets_no_late_answer_and_its_task_stays_held(
        self,
    ) -> None:
        hooks, gateway = self.gateway.hooks, self.gateway
        FakeExecutor.block = True
        await self.say_and_call("a", "computer", request="sort the list")
        front, may_act = gateway.front, gateway.executor.may_act
        count = len(self.results())

        async def lose_front(*_) -> bool:
            gateway.front = AsyncMock()
            may_act.clear()
            return True

        with patch.object(hooks, "is_change", lose_front):
            await self.say_and_call("b", "stop", words="Stop, make it two")
        assert not may_act.is_set()

        gateway.front, hooks.last_words = front, b"\0" * 2560
        with (
            patch.object(hooks, "ask_chat", AsyncMock(return_value="Stop.")),
            patch.object(gateway, "stop", AsyncMock(side_effect=lose_front)) as stop,
        ):
            await hooks.stop_or_remind()
        stop.assert_awaited_once()
        assert len(self.results()) == count

        async def start_another(*_) -> bool:
            gateway.executor = Mock()
            return True

        gateway.front = front
        with patch.object(hooks, "is_change", start_another):
            await self.say_and_call("c", "stop", words="Stop, make it two")
        assert self.results()[-1] == ("c", minicpm55.REPLACED)

    async def test_a_very_short_sound_does_not_stand_for_the_words_before(self) -> None:
        hooks = self.gateway.hooks
        hooks.last_words = b"stop"
        hooks.on_speech_start()
        assert not hooks.last_words

    async def test_a_slow_confirmed_step_is_reported_when_it_ends(self) -> None:
        FakeExecutor.after_confirm = asyncio.Event()
        with patch("gateway.sophon.CONFIRM_WAIT_S", 0.01):
            await self.say_and_call("a", "computer", request="submit the form")
            await self.ask_aloud()
            await self.say_and_call("b", "answer", words="yes")
            assert len(self.results()) == 1
            FakeExecutor.after_confirm.set()
            await asyncio.sleep(0.05)
        assert self.results()[1][0] == "b" and "名字" in self.results()[1][1]

    async def test_a_call_before_the_end_of_the_words_waits_for_them(self) -> None:
        """The model calls stop at "No, ..." and makes up the rest."""
        for said, stopped in (
            ("No, the blue one.", False),
            ("No, wait, the blue one.", False),
            ("No, forget it.", True),
        ):
            FakeExecutor.block = True
            await self.say_and_call("a", "computer", request="pick the green one")
            hooks = self.gateway.hooks
            hooks.on_speech_start()
            kind = "stop" if stopped else "change"
            answer = AsyncMock(side_effect=lambda p, *_: kind if p else said)
            with patch.object(hooks, "ask_chat", answer):
                early = asyncio.create_task(
                    self.say_and_call("b", "stop", spoke=False, words="No, the red one")
                )
                await asyncio.sleep(0.02)
                assert hooks.running() and hooks.task_instruction.endswith("green one")
                hooks.on_utterance_end(time.perf_counter())
                hooks.last_words = b"\0\0"
                hooks.on_speech_end()
                await early
                await asyncio.sleep(0.05)
            assert hooks.running() is not stopped
            assert hooks.task_instruction.endswith(said) is not stopped

    async def test_a_stop_that_goes_on_with_a_wish_changes_the_task(self) -> None:
        for answer in ("change", "stop"):
            FakeExecutor.block = True
            await self.say_and_call("a", "computer", request="make a folder Quotes")
            hooks = self.gateway.hooks
            with patch.object(hooks, "ask_chat", AsyncMock(return_value=answer)):
                await self.say_and_call("b", "stop", words="No, wait. Call it Kitchen.")
            await asyncio.sleep(0.05)
            assert hooks.running() is (answer == "change")

    async def test_a_second_call_after_the_words_replaces_an_early_one(self) -> None:
        FakeExecutor.block = True
        await self.say_and_call("a", "computer", request="pick the green one")
        hooks = self.gateway.hooks
        hooks.on_speech_start()
        early = asyncio.create_task(
            self.say_and_call("b", "stop", spoke=False, words="No, the red one")
        )
        await asyncio.sleep(0.02)
        hooks.on_utterance_end(time.perf_counter())
        hooks.on_speech_end()
        await self.say_and_call("c", "computer", request="pick the blue one")
        await early
        await asyncio.sleep(0.05)
        assert hooks.running() and hooks.task_instruction.endswith("the blue one")

    async def test_a_stop_that_the_model_missed_stops_the_task(self) -> None:
        for said, stopped in (("停下来。", True), ("把标题也加粗。", False)):
            FakeExecutor.block = True
            self.sent.clear()
            await self.say_and_call("a", "computer", request="fill in my name")
            hooks = self.gateway.hooks
            hooks.last_words = b"\0\0"
            hooks.last_speech_end, hooks.decided = time.perf_counter(), False
            with patch.object(hooks, "ask_chat", AsyncMock(return_value=said)):
                hooks.decide_timeout()
                await asyncio.sleep(0.05)
            if stopped:
                [(call, output)] = self.results()
                assert call == "a" and output.startswith("Stopped")
            else:
                assert not self.results() and hooks.wants_frame
            assert hooks.running() is not stopped

    async def test_stop_and_replace_close_the_open_call(self) -> None:
        FakeExecutor.block = True
        await self.say_and_call("a", "computer", request="fill in my name")
        assert self.results() == []
        await self.say_and_call("b", "computer", request="no, the address")
        assert self.results() == [("a", "Replaced by a newer request.")]
        await self.say_and_call("b2", "stop", words="but don't send it")
        assert "don't send it" in self.gateway.hooks.task_instruction
        await self.say_and_call("c", "stop", words="Stop.")
        assert [call for call, _ in self.results()] == ["a", "b", "b2", "c"]
        assert not self.gateway.hooks.running()
        await self.say_and_call("d", "stop")
        assert "Nothing is running" in self.results()[4][1]

    async def test_a_reminder_leaves_the_call_for_the_result(self) -> None:
        FakeExecutor.block = True
        await self.say_and_call("a", "computer", request="fill in my name")
        hooks = self.gateway.hooks
        hooks.on_speech_start()
        hooks.on_utterance_end(time.perf_counter())
        hooks.on_speech_end()
        hooks.show_again()
        hooks.wants_frame = False
        hooks.decide_timer.cancel()
        hooks.decide_timeout()
        await asyncio.sleep(0)
        assert hooks.unanswered is not None and not self.results()
        hooks.decide_timer.cancel()
        hooks.decide_timeout()
        assert not hooks.deciding
        await hooks.end_task("Filled in the name", True, "fill in my name")
        [(call, output)] = self.results()
        assert call == "a" and "Filled in the name" in output

    async def test_a_question_uses_up_the_call_before_a_screen_stop(self) -> None:
        await self.say_and_call("a", "computer", request="submit the form")
        await self.gateway.hooks.on_stop("screen")
        [(call, output)] = self.results()
        assert call == "a" and "needs an answer" in output

    async def test_a_missed_stop_while_waiting_for_confirmation(self) -> None:
        await self.say_and_call("a", "computer", request="submit the form")
        hooks = self.gateway.hooks
        hooks.on_speech_start()
        hooks.on_utterance_end(time.perf_counter())
        hooks.last_words = b"words"
        hooks.on_speech_end()
        with patch.object(hooks, "ask_chat", AsyncMock(return_value="停下来。")):
            hooks.decide_timer.cancel()
            hooks.decide_timeout()
            await asyncio.wait({self.gateway.task}, timeout=0.5)
        assert not hooks.running()
        [(call, output)] = self.results()
        assert call == "a" and "needs an answer" in output

    async def test_side_talk_cannot_resume_a_step_while_checking_a_stop(self) -> None:
        FakeExecutor.block = True
        await self.say_and_call("a", "computer", request="sort the list")
        gateway, hooks = self.gateway, self.gateway.hooks
        hooks.on_speech_start()
        hooks.on_utterance_end(time.perf_counter())
        hooks.last_words = b"words"
        hooks.whom = asyncio.get_running_loop().create_future()
        hooks.on_speech_end()

        checking = asyncio.Event()
        finish = asyncio.Event()

        async def check_stop(*_) -> str:
            checking.set()
            await finish.wait()
            return "stop"

        with patch.object(hooks, "ask_chat", check_stop):
            await hooks.on_front_event(
                {
                    "type": "response.function_call_arguments.done",
                    "name": "stop",
                    "call_id": "b",
                    "arguments": json.dumps({"words": "No, wait. Call it Kitchen."}),
                }
            )
            await asyncio.wait_for(checking.wait(), 1)
            assert hooks.decide_timer is None
            hooks.whom.set_result(minicpm55.OTHERS)
            await asyncio.sleep(0)
            assert not gateway.executor.may_act.is_set()
            finish.set()
            await asyncio.wait({gateway.task}, timeout=0.5)
        assert not hooks.running()

    async def test_unrecognized_task_verdict_is_not_side_talk(self) -> None:
        FakeExecutor.block = True
        await self.say_and_call("a", "computer", request="sort the list")
        hooks = self.gateway.hooks
        for transcript, answer in (
            ("More words.", ""),
            ("More words.", "unclear"),
            ("More words.", "not task"),
            ("", "person"),
            ("停下来。", "person"),
        ):
            with patch.object(
                hooks, "ask_chat", AsyncMock(side_effect=[transcript, answer])
            ):
                assert await hooks.whom_for(b"words") == minicpm55.UNKNOWN

    async def test_new_speech_invalidates_the_previous_stop_transcript(self) -> None:
        FakeExecutor.block = True
        await self.say_and_call("a", "computer", request="sort the list")
        hooks = self.gateway.hooks
        hooks.on_speech_start()
        hooks.on_utterance_end(time.perf_counter())
        hooks.last_words = b"words"
        hooks.on_speech_end()

        async def transcribe(*_) -> str:
            hooks.on_speech_start()
            return "Stop."

        with patch.object(hooks, "ask_chat", transcribe):
            await hooks.stop_or_remind()
        assert hooks.running() and not self.results()

    async def test_only_a_transcript_of_the_same_utterance_can_be_reused(self) -> None:
        FakeExecutor.block = True
        await self.say_and_call("a", "computer", request="sort the list")
        gateway, hooks = self.gateway, self.gateway.hooks
        chat = AsyncMock(
            side_effect=["Sort by date.", "task", "Sort by date. Stop.", "Stop."]
        )
        with (
            patch.object(minicpm55, "VISION_MODEL", "minicpm-o-5.5"),
            patch.object(hooks, "ask_chat", chat),
        ):
            for words, calls in ((b"first", 2), (b"second", 4)):
                hooks.on_speech_start()
                gateway.speech = [words]
                gateway.speech_generation += 1
                hooks.on_utterance_end(time.perf_counter())
                gateway.speech = []
                hooks.on_speech_end()
                await hooks.whom
                await hooks.stop_or_remind()
                assert chat.await_count == calls
        assert not hooks.running()
        [(call, output)] = self.results()
        assert call == "a" and output.startswith("Stopped")

    async def test_only_the_latest_side_talk_releases_the_task(self) -> None:
        FakeExecutor.block = True
        await self.say_and_call("a", "computer", request="sort the list")
        gateway, hooks = self.gateway, self.gateway.hooks
        loop = asyncio.get_running_loop()
        first, second = loop.create_future(), loop.create_future()
        gateway.executor.may_act.clear()
        for verdict in (first, second):
            hooks.on_speech_start()
            hooks.on_utterance_end(time.perf_counter())
            hooks.last_words = b"words"
            hooks.whom = verdict
            hooks.on_speech_end()
        first.set_result(minicpm55.OTHERS)
        await asyncio.sleep(0)
        assert hooks.deciding and not gateway.executor.may_act.is_set()
        second.set_result(minicpm55.OTHERS)
        await asyncio.sleep(0)
        assert not hooks.deciding and gateway.executor.may_act.is_set()
        assert not self.results()

    async def test_a_question_of_the_executor_is_asked_and_answered_aloud(self) -> None:
        FakeExecutor.block = True
        await self.say_and_call("a", "computer", request="fill in my name")
        gateway = self.gateway
        asking = asyncio.create_task(gateway.ask_user("Which one?", gateway.executor))
        await asyncio.sleep(0.05)
        assert "Which one?" in self.results()[0][1]
        await self.ask_aloud()
        await self.say_and_call("b", "answer", words="The second one")
        assert await asking == "The second one"
        assert gateway.hooks.open_call == "b"

    async def test_words_for_somebody_else_start_nothing(self) -> None:
        gateway, hooks = self.gateway, self.gateway.hooks
        gateway.http = AsyncMock()
        speech = {"type": "response.output_text.delta", "delta": "I will bring it."}

        async def hear(
            by_sound: str, by_text: str, second: str = "no", during: str = "person"
        ) -> None:
            """The user says something, and the chat server is asked whom it was for."""

            def answer(_, json, **options):
                system, content = json["messages"][0], json["messages"][-1]["content"]
                said = by_sound if content[0]["type"] == "audio_url" else by_text
                if system["content"] == minicpm55.IS_FOR_TASK_PROMPT:
                    said = during
                elif system["content"] == minicpm55.IS_FOR_SGLIVE_PROMPT:
                    said = second
                elif system["role"] != "system":
                    said = "the words"
                reply = Mock()
                reply.raise_for_status.return_value.json.return_value = {
                    "choices": [{"message": {"content": said}}]
                }
                return reply

            gateway.http.post.side_effect = answer
            hooks.last_speech_end = gateway.last_speech_end = None
            hooks.on_speech_start()
            gateway.speech, gateway.speech_generation = (
                [b"\0" * 2560],
                gateway.speech_generation + 1,
            )
            hooks.on_utterance_end(time.perf_counter())
            gateway.speech = []
            hooks.on_speech_end()
            await asyncio.sleep(0.05)

        with patch.object(minicpm55, "VISION_MODEL", "minicpm-o-5.5"):
            await hear("Person", "phone")
            gateway.broadcast.reset_mock()
            assert await hooks.on_front_event(speech)
            gateway.broadcast.assert_not_awaited()
            await self.say_and_call("a", "computer", spoke=False, request="bring it")
            assert self.results() == [("a", minicpm55.NOT_FOR_YOU)]
            await hear("nobody", "person")
            await self.say_and_call("c", "computer", spoke=False, request="bring it")
            assert self.results()[-1] == ("c", minicpm55.NOT_FOR_YOU)
            await hear("person", "nobody")
            await self.say_and_call("b", "computer", spoke=False, request="find it")
            assert self.results()[-1] == ("b", minicpm55.NOT_FOR_YOU)
            # A greeting or a short request looks like words for nobody at first.
            await hear("nobody", "nobody", "Yes")
            assert hooks.talk_for() == minicpm55.SGLIVE
            # A talk is judged as a whole, until a pause or a request ends it.
            hooks.forget_talk()
            await hear("person", "person")
            sizes = [len(hooks.talk)]
            ended = time.perf_counter()
            hooks.last_speech_end = gateway.last_speech_end = ended
            hooks.on_speech_start()
            gateway.speech = [b"\0" * 2560]
            gateway.speech_generation += 1
            hooks.ask_whom()
            sizes.append(len(hooks.talk))
            gateway.speech_generation += 1
            hooks.ask_whom()
            sizes.append(len(hooks.talk))
            gateway.speech = []
            hooks.last_speech_end = gateway.last_speech_end = ended - 9
            hooks.on_speech_start()
            assert sizes == [1, 2, 2] and not hooks.talk
            # The words go on while the call waits for the answer about the first ones.
            hooks.whom = asyncio.create_task(asyncio.sleep(9, minicpm55.SGLIVE))
            waiting = asyncio.create_task(hooks.words_for())
            await asyncio.sleep(0.01)
            hooks.whom.cancel()
            hooks.whom = asyncio.create_task(asyncio.sleep(0, minicpm55.OTHERS))
            assert await waiting == minicpm55.OTHERS
            await hear("person", "Assistant")
            await self.say_and_call("d", "computer", spoke=False, request="open it")
            assert "open it" in hooks.request
            FakeExecutor.block = True
            await hear("assistant", "")
            await self.say_and_call("e", "computer", spoke=False, request="sort it")
            count = len(self.results())
            with patch.object(minicpm55, "REMIND_AFTER_S", 0.01):
                await hear("person", "person")
                await self.say_and_call("f", "stop", spoke=False, words="not now, Ben")
            assert [c for c, _ in self.results()[count:]] == ["f"] and hooks.running()
            # During a task, only what belongs to it counts, also when it looks like words for nobody.
            await hear("nobody", "nobody", during="Task")
            assert hooks.talk_for() == minicpm55.SGLIVE
            await hear("assistant", "assistant", during="nobody")
            assert hooks.talk_for() == minicpm55.OTHERS
            # With an open question, the words are judged as an answer to it.
            gateway.pending_question, hooks.question = object(), "Which one?"
            await hear("nobody", "nobody", during="task")
            assert hooks.talk_for() == minicpm55.SGLIVE
            [part] = next(
                messages[-1]["content"]
                for call in reversed(gateway.http.post.call_args_list)
                if (messages := call.kwargs["json"]["messages"])[0]["content"]
                == minicpm55.IS_FOR_TASK_PROMPT
            )
            assert part["text"].endswith("SGLive asks: Which one? | the words")
            gateway.pending_question = None
            await self.say_and_call("g", "stop", spoke=False, words="Stop.")
            assert not hooks.running()

    async def test_words_left_unanswered_show_the_screen_again(self) -> None:
        hooks = self.gateway.hooks
        with patch.object(minicpm55, "SHOW_AGAIN_AFTER_S", 0.02):
            for answered in (False, True):
                hooks.wants_frame = False
                hooks.on_speech_start()
                hooks.on_speech_end()
                assert not hooks.wants_frame  # not into the request
                if answered:
                    await self.ask_aloud()
                await asyncio.sleep(0.04)
                assert hooks.wants_frame is not answered
        # While a task runs the words are often a stop.
        hooks.wants_frame = False
        with patch.object(hooks, "running", lambda: True):
            hooks.on_speech_end()
        await asyncio.sleep(0.01)
        assert hooks.wants_frame

    async def test_words_to_a_running_task_join_its_request(self) -> None:
        FakeExecutor.block = True
        await self.say_and_call("a", "computer", request="Book a table on Friday")
        await self.say_and_call("b", "computer", request="Make it five people")
        both = "Book a table on Friday\nThe user then said: Make it five people"
        assert self.gateway.hooks.task_instruction == both
        await self.say_and_call("c", "computer", request=both + " please")
        assert self.gateway.hooks.task_instruction == both + " please"


@pytest.mark.parametrize(
    "words,yes",
    [("Yes, delete it.", True), ("好的，确认提交", True), ("Go ahead.", True)]
    + [
        (w, False)
        for w in (
            "",
            "No",
            "yes but not now",
            "可以吗",
            "Yes, delete everything",
            "delete it",
        )
    ],
)
def test_clear_yes(words: str, yes: bool) -> None:
    assert minicpm55.clear_yes(words) is yes


@pytest.mark.parametrize(
    "words,limit",
    [("But don't submit it.", True), ("先不要提交", True), ("don't send it yet", True)]
    + [(w, False) for w in ("", "Stop.", "Hold on, don't do that.", "Don't do it")]
    + [
        (w, False)
        for w in ("等一下，别弄了。", "算了，不用了", "Cancel, don't send it")
    ],
)
def test_what_not_to_do_is_no_stop(words: str, limit: bool) -> None:
    assert minicpm55.is_limit(words) is limit


@pytest.mark.parametrize(
    "words, spoken, greeting",
    [
        ("Hello there", "Hi, I'm here. What", True),
        ("Hi, I'm here. What can I help you with today?", "Hi, I'm here. What", True),
        ("你好！", "", True),
        ("Hi, open the settings", "OK, opening the settings", False),
        ("Hey, find the blue mug", "", False),
        ("你好，帮我打开设置", "好的", False),
        # It may repeat a request aloud.
        ("Find the blue mug", "Find the blue mug", False),
        ("Highlight the first line", "", False),
    ],
)
def test_a_greeting_is_no_request(words: str, spoken: str, greeting: bool) -> None:
    assert minicpm55.is_greeting(words, spoken) == greeting


def test_the_instructions_end_with_the_voice_sample_that_follows() -> None:
    assert minicpm55.INSTRUCTIONS.endswith(
        "Speak using the voice in the following audio."
    )


def test_a_greeting_has_an_example_in_each_language() -> None:
    for answer in ("you say: Yes, what can I do for you?", "you say: 可以"):
        assert answer in minicpm55.INSTRUCTIONS


def test_the_tools_are_in_the_prompt() -> None:
    assert all(
        f'"name": "{t["name"]}"' in minicpm55.TOOL_PROMPT for t in minicpm55.TOOLS
    )
