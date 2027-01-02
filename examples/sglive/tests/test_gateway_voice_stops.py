"""Inside Voxt no word ends a task. One that asks to stop or pause, said alone, pauses it. Esc does nothing.

Chenyang Zhao decided this. Do not change or remove a test here without their permission.
"""

import asyncio
import contextlib
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.executor.task_speech import NO_STOP_RULE, TaskSpeech
from gateway.session import first_words, routing
from gateway.session.gateway import Gateway
from gateway.session.phrases import is_only_pause
from patching import patch_all
from test_gateway_pause import hear as hear_to_the_end
from test_gateway_pause import working_gateway as pausable_gateway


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
    gateway.pause_task = AsyncMock()
    gateway.tabs = Mock(describe=AsyncMock(return_value="Mail"))
    gateway.executor = Mock()
    gateway.executor.may_act.is_set.return_value = True
    gateway.executor.may_act.speech = None
    gateway.task = asyncio.create_task(asyncio.Event().wait())
    gateway.task_words = ["整理邮件"]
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


ALONE = [
    *(
        "停。",
        "停停停！",
        "停下",
        "停下来。",
        "停一下",
        "快停下！",
        "Stop.",
        "Stop it now!",
    ),
    *(
        "算了",
        "算了吧。",
        "不用了。",
        "算了，不用了",
        "算了不用了。",
        "停，算了。",
        "停。停下来。",
    ),
    *(
        "好了，停下。",
        "SGLive，停下。",
        "小助手，算了",
        "暂停",
        "暂停一下。",
        "先暂停",
        "Pause.",
        "听。",
        "听一下",
        "停下來",
        "等等，停下",
        "停，别发了",
        "暂停吧",
        "停止任务",
        "取消任务。",
        "停下这个任务",
        "Cancel the task.",
    ),
]
NOT_A_PAUSE = [
    *(
        "让音乐停下来",
        "不要停下来",
        "不要停下来，继续",
        "停。改搜 vLLM。",
        "算了，改发给小林",
    ),
    *(
        "午饭在冰箱里。停下。",
        "妈，不用弄了，我自己来",
        "不用了，谢谢",
        "停车费填 20",
        "暂停音乐",
        "把视频暂停",
        "取消任务栏的固定",
        "不要取消任务",
        "Cancel the order.",
        "听一下这首歌",
        "好听",
        "Don't stop now.",
    ),
    *("Stop the music.", "算了一下，一共 20", "", "好了。", "SGLive"),
]
# Each can begin a correction or forbid one step, so said alone they stay without effect.
IGNORED = ["等等", "等一下", "别发了", "别点了。"]


@pytest.mark.parametrize("text", ALONE)
def test_a_stop_that_the_user_says_alone_pauses_the_task(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None, text: str
) -> None:
    """Chenyang: only the shortcut and quitting end a task, anything else pauses it. No model is asked, as it can take
    the words for side talk.
    """

    async def run() -> None:
        async with working_gateway("ignore", monkeypatch) as gateway:
            await hear(gateway, text, from_text=False)
            gateway.pause_task.assert_awaited_once_with(text)
            gateway.stop.assert_not_called()
            assert not gateway.task.done()
            routing.judge_for_task.assert_not_awaited()

    asyncio.run(run())


# A task of a single action, such as opening an app, has no words that new ones are judged against.
@pytest.mark.parametrize("task_words", [["整理邮件"], []])
@pytest.mark.parametrize("text", ["停下", "暂停", "取消任务", "算了，不用了"])
def test_the_paused_task_goes_on_or_ends_by_the_shortcut(
    monkeypatch: pytest.MonkeyPatch, text: str, task_words: list[str]
) -> None:
    async def run() -> None:
        async with pausable_gateway(monkeypatch) as gateway:
            gateway.task_words = task_words
            await hear_to_the_end(gateway, text)
            assert gateway.user_paused and not gateway.task.done()
            assert not gateway.executor.may_act.is_set()
            # The words show as the user's, which puts them into the input box.
            assert gateway.broadcast.await_args_list[0].args[0]["text"] == text
            assert events(gateway) == ["user_text", "paused"]
            await hear_to_the_end(gateway, "继续")
            assert not gateway.user_paused and gateway.executor.may_act.is_set()
            gateway.stop.assert_not_called()
            await hear_to_the_end(gateway, text)
            assert gateway.is_working()
            gateway.on_input(True)
            await asyncio.sleep(0.01)
            assert gateway.stop.await_args.args[0] == "key"

    asyncio.run(run())


def test_voxt_gets_this_without_any_setting() -> None:
    """The options are read on import, so this starts another process with those that Voxt passes."""
    code = """
import asyncio, sys
import pytest
from gateway import config
sys.path.insert(0, "tests")
config.settings = config.from_command_line(["--supervised", "--desktop", "--executor-notes"])
from test_gateway_voice_stops import hear, working_gateway

async def is_paused(words, patches):
    async with working_gateway("ignore", patches) as gateway:
        await hear(gateway, words, from_text=False)
        return gateway.pause_task.called and not gateway.stop.called

with pytest.MonkeyPatch.context() as patches:
    for words in ("停下", "暂停", "算了，不用了", "让音乐停下来"):
        print(asyncio.run(is_paused(words, patches)))
"""
    run = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code],
        cwd=Path(__file__).parents[1],
        stdout=subprocess.PIPE,
        check=True,
    )
    assert run.stdout.split() == [b"True", b"True", b"True", b"False"]


@pytest.mark.parametrize("text", NOT_A_PAUSE + IGNORED)
def test_other_words_are_no_pause(text: str) -> None:
    assert not is_only_pause(text)


@pytest.mark.parametrize("text", NOT_A_PAUSE[:17])
def test_stop_words_in_a_longer_sentence_do_not_pause_the_task(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None, text: str
) -> None:
    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            await hear(gateway, text, from_text=False)
            gateway.pause_task.assert_not_called()
            gateway.stop.assert_not_called()
            assert not gateway.task.done()

    asyncio.run(run())


def test_a_stop_waits_for_the_end_of_what_the_user_says(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None
) -> None:
    """Words that go on after "停下" ask for something else."""

    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            final = asyncio.Event()
            gateway.pending = asyncio.create_task(
                gateway.route_utterance("停下", time.perf_counter(), final)
            )
            await asyncio.sleep(0.01)
            gateway.pause_task.assert_not_called()
            final.set()
            await asyncio.wait_for(gateway.pending, 5)
            gateway.pause_task.assert_awaited_once_with("停下")
            gateway.stop.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("text", ["停下", "暂停", "算了", "听。"])
def test_a_stop_is_not_lost_to_the_words_before_it_or_to_another_voice(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None, text: str
) -> None:
    async def run() -> None:
        async with working_gateway("ignore", monkeypatch) as gateway:
            # The sound of the last sentence and the stop together, and the stop alone.
            heard = {b"beforestop": f"打开下一关，{text}", b"stop": text}
            gateway.transcribe = AsyncMock(side_effect=heard.get)
            assert await gateway.transcribe_carried(b"beforestop", 6) == text
            gateway.speakers.is_someone_else = Mock(return_value=True)
            assert gateway.is_other_voice([], "打开邮箱")
            assert not gateway.is_other_voice([], text)

    asyncio.run(run())


@pytest.mark.parametrize("text", ["停下", "算了，不用了"])
def test_a_short_stop_over_a_reply_pauses_the_task(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None, text: str
) -> None:
    async def run() -> None:
        async with working_gateway("ignore", monkeypatch) as gateway:
            gateway.transcribe = AsyncMock(return_value=text)
            await gateway.hear_held_audio([b"sound"], 0.0)
            gateway.pause_task.assert_awaited_once_with(text)
            gateway.stop.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("text", "from_text"),
    [
        *((text, False) for text in IGNORED if "发" not in text),
        *(
            (text, True)
            for text in ("停。", "停停停！", "停下来", "听。", "Stop.", "等等")
        ),
    ],
)
def test_typed_and_unclear_stop_words_leave_the_task_alone(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None, text: str, from_text: bool
) -> None:
    async def run() -> None:
        async with working_gateway("stop", monkeypatch) as gateway:
            await hear(gateway, text, from_text=from_text)
            gateway.pause_task.assert_not_called()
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
            gateway.pause_task.assert_not_called()
            gateway.stop.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("text", ["停。", "停下来", "暂停", "Stop."])
def test_a_stop_said_to_a_question_pauses_the_task(
    monkeypatch: pytest.MonkeyPatch, in_voxt: None, text: str
) -> None:
    async def run() -> None:
        async with working_gateway("ignore", monkeypatch) as gateway:
            gateway.pending_question = asyncio.get_running_loop().create_future()
            gateway.owns_question = Mock(return_value=True)
            await hear(gateway, text, from_text=False)
            gateway.pause_task.assert_awaited_once_with(text)
            gateway.stop.assert_not_called()
            assert not gateway.pending_question.done()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("text", "way"),
    [
        *((text, "spoken") for text in ("算了", "算了吧", "听。", "Never mind.")),
        *(
            (text, way)
            for text in ("停。", "算了", "算了吧", "Never mind.")
            for way in ("typed", "answer box")
        ),
    ],
)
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
            gateway.pause_task.assert_not_called()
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
