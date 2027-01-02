"""Inside Voxt only its shortcut, the button of the bar and quitting stop a task. No word and no Esc does.

Chenyang Zhao approved each of these behaviours. Do not change or remove a test here without their permission.
"""

import asyncio
import contextlib
import time
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.config import Settings
from gateway.executor.task_speech import NO_STOP_RULE, TaskSpeech
from gateway.session import first_words, phrases, routing
from gateway.session.gateway import Gateway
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
    "text",
    [
        "别发了",
        "別發了",
        "别发了，等等",
        "别点了，别发了",
        "好，别发了",
        "好，S.G.Live 别发了",
        "把收件人改成 Alice。别发了。",
    ],
)
def test_action_ban_keeps_a_running_task_from_sending(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None, text: str
) -> None:
    """Voxt dropped a refusal to send along with ordinary stop words."""

    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            speech = enable_task_speech(gateway, monkeypatch)
            await hear(gateway, text, from_text=False)
            gateway.stop.assert_not_called()
            assert not gateway.task.done()
            assert speech.refused is True
            assert speech.pending == [text]

    asyncio.run(run())


def test_action_ban_holds_back_a_send_without_speech_in_steps(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None
) -> None:
    """A spoken refusal never reached the router that holds back a risky step."""

    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            monkeypatch.setattr(
                first_words, "settings", Settings(speech_in_steps=False)
            )
            gateway.task_words = ["发送邮件"]
            gateway.pending = asyncio.current_task()
            gateway.routed = Mock(
                text="别发了",
                before=None,
                early=None,
                caption=None,
                job=gateway.pending,
                is_other_voice=False,
                is_lost=False,
            )
            final = asyncio.Event()
            final.set()
            await gateway.route_utterance(
                "别发了", time.perf_counter(), final, from_text=False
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


@pytest.mark.parametrize(
    ("text", "expected_stop"),
    [
        ("别发了", False),
        ("不要点了", False),
        ("别按了", False),
        ("別點了", False),
        ("好，别发了", False),
        ("别发了，等等", False),
        ("等等，别发了", False),
        ("别点了，别发了", False),
        ("把收件人改成 Alice。别发了。", False),
        ("别点了，停下。", True),
        ("先停一下，别点了", True),
        ("别发了。停。", True),
        ("停。", True),
        ("等等", True),
    ],
)
def test_action_ban_stop_boundary_inside_voxt(
    in_voxt: None, text: str, expected_stop: bool
) -> None:
    assert phrases.is_stop(text) is expected_stop


@pytest.mark.parametrize("text", ["小王，别发了", "他说，别发了", "Nora, don't send"])
def test_bystander_refusal_does_not_veto_sending(text: str) -> None:
    speech = TaskSpeech()
    first_words.record_transcript(speech, text)
    assert speech.refused is False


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
