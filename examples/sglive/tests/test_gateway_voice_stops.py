"""Inside Voxt only its shortcut, the button of the bar and quitting stop a task. No word and no Esc does.

Chenyang Zhao approved each of these behaviours. Do not change or remove a test here without their permission.
"""

import asyncio
import contextlib
import time
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.executor.task_speech import NO_STOP_RULE, TaskSpeech
from gateway.session import first_words, routing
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
