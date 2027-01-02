"""Inside Voxt only its shortcut, the button of the bar and quitting stop a task. No word and no Esc does.

Chenyang Zhao approved each of these behaviours. Do not change or remove a test here without their permission.
"""

import asyncio
import contextlib
import time
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.bar.state import Bar
from gateway.config import Settings
from gateway.executor.task_speech import NO_STOP_RULE, TaskSpeech
from gateway.session import first_words, phrases, routing
from gateway.session.gateway import Gateway
from gateway.session.speech import Heard
from patching import patch_all


@pytest.fixture
def in_voxt(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_all(monkeypatch, "session", "VOICE_STOPS", False)
    patch_all(monkeypatch, "executor", "VOICE_STOPS", False)
    patch_all(monkeypatch, "session", "DESKTOP", True)


@contextlib.asynccontextmanager
async def working_gateway(verdict: str, monkeypatch: pytest.MonkeyPatch):
    """A gateway with a task, whose router gives this verdict on words during it."""
    gateway = Gateway()
    await gateway.http.aclose()
    gateway.broadcast = AsyncMock()
    gateway.stop = AsyncMock()
    gateway.tabs = Mock(describe=AsyncMock(return_value="Mail"))
    gateway.executor = Mock()
    gateway.executor.may_act.is_set.return_value = True
    gateway.executor.may_act.speech = None
    gateway.task = asyncio.create_task(asyncio.Event().wait())
    judge = AsyncMock(return_value=verdict)
    monkeypatch.setattr(routing, "judge_for_task", judge)
    monkeypatch.setattr(first_words, "judge_for_task", judge)
    try:
        yield gateway
    finally:
        gateway.task.cancel()
        await asyncio.gather(gateway.task, return_exceptions=True)


async def hear(gateway: Gateway, text: str, *, from_text: bool) -> None:
    final = asyncio.Event()
    final.set()
    gateway.pending = asyncio.create_task(
        gateway.route_utterance(text, time.perf_counter(), final, from_text=from_text)
    )
    await asyncio.wait_for(gateway.pending, 5)


def events(gateway: Gateway) -> list[str]:
    return [call.args[0]["type"] for call in gateway.broadcast.await_args_list]


@pytest.mark.parametrize("from_text", [False, True])
@pytest.mark.parametrize(
    "text", ["停。", "停停停！", "停下来", "听。", "Stop.", "等等"]
)
def test_a_stop_word_does_not_stop_a_task(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None, text: str, from_text: bool
) -> None:
    """Recognition takes other words for "停", and the task ended."""

    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            await hear(gateway, text, from_text=from_text)
            gateway.stop.assert_not_called()
            gateway.executor.may_act.pause.assert_not_called()
            gateway.executor.may_act.clear.assert_not_called()
            assert not gateway.task.done()
            assert events(gateway) == ["ignored"]

    asyncio.run(run())


def test_outside_voxt_a_stop_word_still_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            await hear(gateway, "停。", from_text=False)
            assert gateway.stop.call_args.args[0] == "voice"

    asyncio.run(run())


def test_the_first_words_of_a_stop_do_not_hold_the_task(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None
) -> None:
    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            gateway.hearing = Mock(readings=set())
            gateway.may_go_on = Mock(return_value=True)
            gateway.first_words.hold = Mock()
            await gateway.first_words.hear("停", is_final=False)
            await gateway.first_words.judge("算了，不用了")
            gateway.first_words.hold.assert_not_called()

    asyncio.run(run())


def test_calling_it_off_keeps_back_what_cannot_be_undone(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None
) -> None:
    """ "别发了" does not end the task, but no mail goes out on its own after it."""

    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            gateway.doubt = Mock()
            gateway.routed = Mock(before=None, early=None, job=asyncio.current_task())
            final = asyncio.Event()
            final.set()
            route = await gateway.route_during_task("别发了", gateway.task, final)
            assert route == {"action": "ignore", "reason": "stop_word"}
            gateway.doubt.assert_called_once_with(gateway.routed)

    asyncio.run(run())


def test_a_stop_word_says_no_to_a_confirmation(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None
) -> None:
    async def run() -> None:
        async with working_gateway("ignore", monkeypatch) as gateway:
            asked = gateway.pending_confirm = asyncio.get_running_loop().create_future()
            gateway.held_confirmation_id = gateway.confirmation_id
            await hear(gateway, "停。", from_text=False)
            assert asked.done() and asked.result() is False
            gateway.stop.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("way", ["spoken", "typed", "answer box"])
@pytest.mark.parametrize("text", ["停。", "算了", "算了吧", "Never mind."])
def test_a_stop_word_leaves_a_question_open(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None, text: str, way: str
) -> None:
    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            question = asyncio.get_running_loop().create_future()
            gateway.pending_question = question
            gateway.owns_question = Mock(return_value=True)
            if way == "answer box":
                assert not await gateway.answer_question(1, text)
            else:
                await hear(gateway, text, from_text=way == "typed")
            gateway.stop.assert_not_called()
            assert not question.done()
            assert events(gateway)[-1] == "ignored"

    asyncio.run(run())


def test_the_model_is_told_that_speech_does_not_end_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    speech = TaskSpeech(pending=["算了不用了"])
    assert NO_STOP_RULE not in speech.observe()
    patch_all(monkeypatch, "executor", "VOICE_STOPS", False)
    speech.pending.append("算了不用了")
    # After the words, or Qwen3.8 ends the task all the same.
    assert speech.observe().endswith(NO_STOP_RULE)


def enable_task_speech(gateway: Gateway, monkeypatch: pytest.MonkeyPatch) -> TaskSpeech:
    settings = Settings(speech_in_steps=True)
    monkeypatch.setattr(first_words, "settings", settings)
    monkeypatch.setattr(routing, "settings", settings)
    gateway.task_words = ["发送邮件"]
    gateway.clients.add(AsyncMock())
    gateway.executor = gateway.make_executor(True, gateway.on_executor_event)
    speech = gateway.first_words.task_speech()
    assert speech is not None
    return speech


@pytest.mark.parametrize(
    "text, from_text",
    [
        ("别发了", False),
        ("别发了，等等", False),
        ("别点了，别发了", False),
        ("好，别发了", False),
        ("好，S.G.Live 别发了", False),
        ("把内容保存一下，SGLive 别发了", False),
        ("把收件人改成 Alice。别发了。", False),
        ("别发了", True),
    ],
)
def test_action_ban_keeps_a_running_task_from_sending(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None, text: str, from_text: bool
) -> None:
    """Voxt dropped a refusal to send along with ordinary stop words."""

    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            speech = enable_task_speech(gateway, monkeypatch)
            monkeypatch.setattr(routing, "POLISH", True)
            gateway.bar = Mock()
            await hear(gateway, text, from_text=from_text)
            gateway.stop.assert_not_called()
            assert not gateway.task.done()
            assert speech.refused is True
            assert speech.pending == [text]
            if from_text:
                assert speech.pending_typed_requests == {0}
                assert gateway.memory.instructions == [text]
                speech.observe()
                speech.remember("retain none")
                await gateway.executor.tell_verdict(speech)
                assert gateway.task_words == ["发送邮件", text]
                gateway.broadcast.assert_awaited_with(
                    {"type": "speech_verdict", "accepted": [text], "dismissed": [text]}
                )
                gateway.bar.send.assert_called_once_with(
                    {"type": "request", "text": text}
                )
            else:
                gateway.bar.send.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize(
    "from_text, verdict", [(False, "stop"), (True, "stop"), (True, "ignore")]
)
def test_action_ban_holds_back_a_send_without_speech_in_steps(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None, from_text: bool, verdict: str
) -> None:
    """A spoken or typed refusal never reached the router that holds back a risky step."""

    async def run() -> None:
        async with working_gateway(verdict, monkeypatch) as gateway:
            monkeypatch.setattr(
                first_words, "settings", Settings(speech_in_steps=False)
            )
            gateway.task_words = ["发送邮件"]
            gateway.pending = asyncio.current_task()
            if not from_text:
                gateway.routed = Mock(
                    text="别发了",
                    before=None,
                    early=None,
                    caption=None,
                    job=gateway.pending,
                    is_other_voice=False,
                    is_lost=False,
                )
            else:
                pass
            final = asyncio.Event()
            final.set()
            await gateway.route_utterance(
                "别发了", time.perf_counter(), final, from_text=from_text
            )
            assert [part.text for part in gateway.in_doubt(time.monotonic())] == [
                "别发了"
            ]
            gateway.stop.assert_not_called()
            assert not gateway.task.done()

    asyncio.run(run())


def test_partial_action_ban_waits_for_the_final_words(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None
) -> None:
    """The task missed a refusal while recognition was still in progress."""

    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            speech = enable_task_speech(gateway, monkeypatch)
            gateway.hearing = Mock(readings=set())
            await gateway.first_words.hear("别发了", is_final=False)
            assert speech.preview == "别发了"
            assert speech.waiting_for_words is True

    asyncio.run(run())


def test_action_ban_is_judged_before_an_irreversible_step(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None
) -> None:
    """A check just before sending skipped the refusal in the latest audio."""

    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            gateway.task_words = ["发送邮件"]
            heard = Heard(
                progress=None,
                confirmation_id=0,
                question_id=0,
                conversation_generation=0,
                lead=0,
                caption=None,
                before=None,
                text="",
            )
            gateway.hearing = heard
            gateway.transcribe = AsyncMock(return_value="别发了")
            gateway.doubt = Mock(wraps=gateway.doubt)
            gateway.first_words.hold = Mock()
            await gateway.first_words.hear_now(b"audio")
            first_words.judge_for_task.assert_awaited_once()
            assert first_words.judge_for_task.await_args.args[3] == "别发了"
            assert heard.readings == {"别发了"}
            assert heard.has_early_stop is True
            gateway.doubt.assert_called_once_with(heard)
            gateway.first_words.hold.assert_not_called()

            other = Heard(
                progress=None,
                confirmation_id=0,
                question_id=0,
                conversation_generation=0,
                lead=0,
                caption=None,
                before=None,
                text="",
            )
            gateway.hearing = other
            gateway.doubt.reset_mock()
            await gateway.first_words.judge("算了，不用了")
            assert other.has_early_stop is False
            gateway.doubt.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize(
    "text, is_stop_expected, is_action_ban_expected, is_only_ban_expected",
    [
        ("别发了", True, True, True),
        ("不要点了", True, True, True),
        ("别按了", True, True, True),
        ("別點了", True, True, True),
        ("请别发了", True, True, True),
        ("等等，别发了", True, True, True),
        (" 等等，别发了", True, True, True),
        ("别发了，等等", True, True, True),
        ("别发了，等等 等等", True, True, True),
        ("别发了。等等。", True, True, True),
        ("别发了。等等！！", True, True, True),
        ("好，别发了。等等！！", True, True, True),
        ("别发了！！", True, True, True),
        ("别发了...", True, True, True),
        ("别发了！！等等。", True, True, True),
        ("别发了！等一下！", True, True, True),
        ("SGLive，别发了。等等。", True, True, True),
        ("SGLive，别发了。等等！！", True, True, True),
        ("S.G.Live，别发了", True, True, True),
        ("S.G.Live，别发了。等等。", True, True, True),
        ("SGLive！别发了。", True, True, True),
        ("SGLive！！别发了。", True, True, True),
        ("小助手。别发了。", True, True, True),
        ("好，SGLive，别发了", True, True, True),
        ("等等，小助手，别发了", True, True, True),
        ("小助手，别发了", True, True, True),
        ("别点了，别发了", True, True, True),
        ("把收件人改成 Alice。别发了。", True, True, False),
        ("把收件人改成 Alice。好，别发了！！", True, True, False),
        ("把收件人改成 Alice。别发了。等等。", True, True, False),
        ("把内容保存一下，SGLive 别发了。等等。", True, True, False),
        ("把内容保存一下，S.G.Live 别发了。等等。", True, True, False),
        ("停。", True, False, False),
        ("Stop.", True, False, False),
        ("把收件人改成 Alice。Stop!!", True, False, False),
        ("别发了。停！！", True, False, False),
        ("把内容保存一下，SGLive 停。别发了。", True, False, False),
        ("等等", True, False, False),
        ("听。", True, False, False),
        ("别点了，停下。", True, False, False),
        ("先停一下，别点了。", True, False, False),
        ("停。别发了。", True, False, False),
        ("先停一下。别发了。", True, False, False),
        ("Stop. 别发了。", True, False, False),
        ("S.G.Live，停。别发了。", True, False, False),
        ("停，SGLive，别发了", True, False, False),
        ("把收件人改成 Alice。停，SGLive，别发了", True, False, False),
        ("SGLive，停，小助手，别发了", True, False, False),
        ("别发了。停。", True, False, False),
        ("停下。等等。", True, False, False),
        ("把收件人改成 Alice。等等。", True, False, False),
        ("Nora, I left your lunch in the fridge. SGLive, stop.", True, False, False),
        ("别点了保存以后再点", False, False, False),
    ],
)
def test_action_ban_stop_classification(
    text: str,
    is_stop_expected: bool,
    is_action_ban_expected: bool,
    is_only_ban_expected: bool,
) -> None:
    assert phrases.is_stop(text) is is_stop_expected
    assert phrases.is_action_ban_stop(text) is is_action_ban_expected
    assert phrases.is_only_action_ban(text) is is_only_ban_expected


@pytest.mark.parametrize(
    "text, expected_send_ban",
    [
        ("好，别发了", True),
        ("好，S.G.Live 别发了", True),
        ("把收件人改成 Alice。好，别发了！！", True),
        ("把内容保存一下，SGLive 别发了", True),
        ("把内容保存一下，SGLive 别发了。别点了。", True),
        ("别发了！！等等。", True),
        ("小王，别发了。别点了。", False),
        ("他说，别发了。别点了。", False),
        ("小王，别发了，SGLive，别点了", False),
    ],
)
def test_send_ban_stop_ignores_bystander_sentences(
    text: str, expected_send_ban: bool
) -> None:
    """A click ban after bystander speech must not turn the bystander sentence into a send veto."""
    assert phrases.is_send_ban_stop(text) is expected_send_ban


@pytest.mark.parametrize(
    "text, from_text, verdict, should_resume, should_refuse",
    [
        ("别发了", False, "stop", False, True),
        ("别发了", False, "change", False, True),
        ("SGLive！别发了。", False, "stop", False, True),
        ("好，SGLive，别发了", False, "stop", False, True),
        ("别发了", True, "stop", False, True),
        ("把收件人改成 Alice。别发了。", False, "stop", True, True),
        ("把收件人改成 Alice。别发了。", True, "stop", True, True),
        ("别发了", False, "ignore", False, False),
    ],
)
def test_action_ban_during_a_user_pause(
    monkeypatch: pytest.MonkeyPatch,
    in_voxt: None,
    text: str,
    from_text: bool,
    verdict: str,
    should_resume: bool,
    should_refuse: bool,
) -> None:
    """A pure refusal while paused keeps the task paused without losing the refusal."""

    async def run() -> None:
        async with working_gateway(verdict, monkeypatch) as gateway:
            speech = enable_task_speech(gateway, monkeypatch)
            bar = Bar(chinese=True)
            bar.apply({"type": "session_state", "connected": True})
            bar.apply({"type": "task", "text": "发送邮件", "route": "look"})
            bar.apply({"type": "can_pause"})
            gateway.bar = Mock(send=bar.apply)
            await gateway.pause_task()
            for call in gateway.broadcast.await_args_list:
                bar.apply(call.args[0])
            sent_before = len(gateway.broadcast.await_args_list)
            await hear(gateway, text, from_text=from_text)
            gateway.pending = None
            gateway.release()
            for call in gateway.broadcast.await_args_list[sent_before:]:
                bar.apply(call.args[0])
            assert speech.refused is should_refuse
            assert gateway.user_paused is (not should_resume)
            assert gateway.executor.may_act.is_set() is should_resume
            if should_refuse and not should_resume:
                assert bar.view().brief == "任务已暂停，等待恢复"
                assert bar.request == text
            else:
                pass

    asyncio.run(run())


def test_typed_multi_sentence_action_ban_keeps_sentence_order_in_verdict(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None
) -> None:
    """Partial model dismissal must not reverse a multi-sentence typed refusal in the bar."""

    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            speech = enable_task_speech(gateway, monkeypatch)
            monkeypatch.setattr(routing, "POLISH", True)
            gateway.bar = Mock()
            text = "把收件人改成 Alice。别发了。"
            await hear(gateway, text, from_text=True)
            speech.observe()
            speech.remember('retain ["别发了。"]')
            await gateway.executor.tell_verdict(speech)
            gateway.broadcast.assert_awaited_with(
                {
                    "type": "speech_verdict",
                    "accepted": ["把收件人改成 Alice。", "别发了。"],
                    "dismissed": ["把收件人改成 Alice。"],
                }
            )
            gateway.bar.send.assert_called_once_with({"type": "request", "text": text})

    asyncio.run(run())


def test_action_ban_answers_a_delegated_clarification_question(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None
) -> None:
    """A delegated task with no task_words still lets a refusal answer its open question."""

    async def run() -> None:
        async with working_gateway("change", monkeypatch) as gateway:
            assert gateway.locked_task() is None
            gateway.clients.add(AsyncMock())
            gateway.question_id = 1
            question = asyncio.get_running_loop().create_future()
            gateway.pending_question = question
            gateway.question_owner = gateway.executor, gateway.task
            gateway.executor.stopped = asyncio.Event()
            final = asyncio.Event()
            final.set()
            gateway.pending = asyncio.create_task(
                gateway.route_utterance(
                    "别发了",
                    time.perf_counter(),
                    final,
                    question_id=gateway.current_question_id(),
                    from_text=True,
                )
            )
            await asyncio.wait_for(gateway.pending, 5)
            assert question.result() == "别发了"
            gateway.stop.assert_not_called()

    asyncio.run(run())


def test_doubted_action_ban_during_pause_survives_a_long_pause(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None
) -> None:
    """A manual pause longer than DOUBT_S must not expire a refusal doubted during that pause."""

    async def run() -> None:
        async with working_gateway("unsure", monkeypatch) as gateway:
            enable_task_speech(gateway, monkeypatch)
            heard = Heard(
                progress=None,
                confirmation_id=0,
                question_id=0,
                conversation_generation=0,
                lead=0,
                caption=None,
                before=None,
                text="别发了",
            )
            gateway.routed = heard
            await gateway.pause_task()
            await hear(gateway, "别发了", from_text=False)
            assert [part.text for part in gateway.in_doubt(time.monotonic())] == [
                "别发了"
            ]
            # Simulate a pause lasting longer than DOUBT_S before resuming.
            gateway.paused_at = time.monotonic() - 60.0
            gateway.doubted = [(heard, time.monotonic() - 45.0)]
            await gateway.resume_task()
            assert [part.text for part in gateway.in_doubt(time.monotonic())] == [
                "别发了"
            ]

    asyncio.run(run())


def test_action_ban_answers_a_clarification_question(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None
) -> None:
    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            question = asyncio.get_running_loop().create_future()
            gateway.pending_question = question
            gateway.question_owner = gateway.executor, gateway.task
            gateway.executor.stopped = asyncio.Event()
            assert await gateway.answer_question(gateway.question_id, "别发了")
            assert question.result() == "别发了"
            gateway.stop.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("from_text", [False, True])
def test_action_ban_without_a_locked_task_is_ignored(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None, from_text: bool
) -> None:
    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            assert gateway.locked_task() is None
            await hear(gateway, "别发了", from_text=from_text)
            assert events(gateway) == ["ignored"]
            gateway.stop.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("from_text", [False, True])
def test_action_ban_still_stops_outside_voxt(
    monkeypatch: pytest.MonkeyPatch, from_text: bool
) -> None:
    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            speech = enable_task_speech(gateway, monkeypatch)
            await hear(gateway, "别发了", from_text=from_text)
            gateway.stop.assert_awaited_once()
            assert gateway.stop.call_args.args[0] == "voice"
            assert not speech.pending

    asyncio.run(run())
