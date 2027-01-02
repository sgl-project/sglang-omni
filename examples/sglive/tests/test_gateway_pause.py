"""Inside Voxt the button of the bar pauses a task, which keeps all of its context until the user goes on with it."""

import asyncio
import contextlib
import time
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.bar.state import Bar, Phase, button_command
from gateway.executor.executor import ActionPermission
from gateway.executor.task_speech import TaskSpeech
from gateway.session import first_words, routing
from gateway.session.gateway import Gateway
from gateway.session.phrases import CONTINUES
from patching import patch_all
from test_executor_dialogue import line_executor


@contextlib.asynccontextmanager
async def working_gateway(monkeypatch: pytest.MonkeyPatch, verdict: str = "ignore"):
    """A gateway inside Voxt with a task, whose router gives this verdict on words during it."""
    patch_all(monkeypatch, "session", "VOICE_STOPS", False)
    patch_all(monkeypatch, "session", "DESKTOP", True)
    gateway = Gateway()
    await gateway.http.aclose()
    gateway.broadcast = AsyncMock()
    gateway.stop = AsyncMock()
    gateway.clients = {Mock()}
    gateway.desktop_connected = True
    gateway.tabs = Mock(describe=AsyncMock(return_value="Mail"))
    gateway.executor = Mock(may_act=ActionPermission(), stopped=asyncio.Event())
    gateway.executor.may_act.set()
    gateway.task = asyncio.create_task(asyncio.Event().wait())
    gateway.task_words = ["Like the posts"]
    judge = AsyncMock(return_value=verdict)
    monkeypatch.setattr(routing, "judge_for_task", judge)
    monkeypatch.setattr(first_words, "judge_for_task", judge)
    try:
        yield gateway
    finally:
        gateway.task.cancel()
        await asyncio.gather(gateway.task, return_exceptions=True)


async def hear(gateway: Gateway, text: str, *, from_text: bool = False) -> None:
    final = asyncio.Event()
    final.set()
    gateway.pending = asyncio.create_task(
        gateway.route_utterance(text, time.perf_counter(), final, from_text=from_text)
    )
    job = gateway.pending
    await asyncio.wait_for(job, 5)
    gateway.pending = None
    gateway.release()


def events(gateway: Gateway) -> list[str]:
    return [call.args[0]["type"] for call in gateway.broadcast.await_args_list]


def test_the_button_pauses_and_goes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            permission = gateway.executor.may_act
            generation = permission.generation
            await gateway.handle_bar_command("pause")
            assert not permission.is_set()
            # The step that was already decided is dropped.
            assert permission.generation > generation
            gateway.stop.assert_not_called()
            assert not gateway.task.done()
            await gateway.handle_bar_command("resume")
            assert permission.is_set()
            assert events(gateway) == ["paused", "resumed"]

    asyncio.run(run())


def test_the_button_without_a_task_still_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            gateway.task.cancel()
            await asyncio.gather(gateway.task, return_exceptions=True)
            await gateway.handle_bar_command("pause")
            gateway.stop.assert_awaited_once_with("bar")

    asyncio.run(run())


@pytest.mark.parametrize("paused", [False, True])
def test_the_cross_ends_sglive_also_during_a_pause(
    monkeypatch: pytest.MonkeyPatch, paused: bool
) -> None:
    """Chenyang decided it: the cross quits, the pause button pauses."""

    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            client = Mock(close=AsyncMock())
            gateway.clients = {client}
            if paused:
                await gateway.handle_bar_command("pause")
            await gateway.handle_bar_command("end")
            gateway.stop.assert_awaited_once_with("bar")
            client.close.assert_awaited_once_with(code=1000)
            assert gateway.closed_by_user

    asyncio.run(run())


@pytest.mark.parametrize("from_text", [False, True])
@pytest.mark.parametrize("text", ["继续", "好，继续吧。", "接着做", "Continue."])
def test_continue_goes_on(
    monkeypatch: pytest.MonkeyPatch, text: str, from_text: bool
) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            await gateway.pause_task()
            await hear(gateway, text, from_text=from_text)
            assert gateway.executor.may_act.is_set()
            assert events(gateway)[-1] == "resumed"
            bar = shown(*(call.args[0] for call in gateway.broadcast.await_args_list))
            assert bar.view().brief == "正在思考"
            assert bar.apply({"type": "paused"}).brief == "任务已暂停，等待恢复"
            routing.judge_for_task.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("from_text", [False, True])
def test_a_new_request_goes_on_with_the_same_task(
    monkeypatch: pytest.MonkeyPatch, from_text: bool
) -> None:
    """A task of its own would begin without what this one has done and seen."""

    async def run() -> None:
        async with working_gateway(monkeypatch, "change") as gateway:
            task, executor = gateway.task, gateway.executor
            speech = executor.may_act.speech = TaskSpeech()
            await gateway.pause_task()
            await hear(gateway, "继续，但是跳过第三条", from_text=from_text)
            assert speech.pending == ["继续，但是跳过第三条"]
            assert executor.may_act.is_set()
            bar = shown(*(call.args[0] for call in gateway.broadcast.await_args_list))
            assert bar.view().brief == "正在理解指令…"
            assert (gateway.task, gateway.executor) == (task, executor)

    asyncio.run(run())


def test_the_next_typed_change_keeps_the_request_that_resumed_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second edit before the next step lost the instruction to skip the third post."""

    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            gateway.executor.may_act.speech = TaskSpeech()
            await gateway.pause_task()
            correction = "继续，但是跳过第三条"
            followup = "最后再看第四条"
            for text in (correction, followup):
                gateway.submit_bar_text(text)
                await asyncio.wait_for(gateway.pending, 2)
            routing.judge_for_task.assert_awaited_once()
            words, earlier = routing.judge_for_task.await_args.args[3:5]
            assert words == followup
            assert earlier == ["Like the posts", correction]
            assert events(gateway).count("resumed") == 1

    asyncio.run(run())


@pytest.mark.parametrize("paused, typed", [(False, False), (True, False), (True, True)])
def test_next_edit_keeps_only_retained_corrections_once(
    monkeypatch: pytest.MonkeyPatch, paused: bool, typed: bool
) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch, "change") as gateway:
            executor = gateway.executor = gateway.make_executor(
                True, gateway.on_executor_event
            )
            speech = executor.may_act.speech
            assert speech is not None
            if paused:
                await gateway.pause_task()
            else:
                pass
            correction = "Skip the third post."
            words = correction if typed else correction + " Sam, get lunch."
            await hear(gateway, words, from_text=typed)
            speech.observe()
            speech.remember('retain ["Skip the third"]')
            await executor.tell_verdict(speech)

            routing.judge_for_task.return_value = "ignore"
            gateway.submit_bar_text("Finish with the blue post.")
            await asyncio.wait_for(gateway.pending, 2)
            assert routing.judge_for_task.await_args.args[4] == [
                "Like the posts",
                correction,
            ]

    asyncio.run(run())


@pytest.mark.parametrize(
    "reply", ["retain none", 'retain ["blue post"]', 'retain ["blue post", "draft"]']
)
def test_a_verdict_leaves_a_newer_typed_request_in_order(
    monkeypatch: pytest.MonkeyPatch,
    reply: str,
) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch, "change") as gateway:
            executor = gateway.executor = gateway.make_executor(
                True, gateway.on_executor_event
            )
            speech = executor.may_act.speech
            assert speech is not None
            await hear(gateway, "Skip the third post.")
            speech.observe()
            await gateway.pause_task()
            typed = "Finish with the blue post. Leave the draft open."
            await hear(gateway, typed, from_text=True)
            speech.remember('retain ["Skip the third"]')
            await executor.tell_verdict(speech)
            expected = ["Like the posts", "Skip the third post.", typed]
            assert gateway.task_words == expected
            await hear(gateway, "Sam, get lunch.")
            speech.observe()
            speech.remember(reply)
            await executor.tell_verdict(speech)
            assert gateway.task_words == expected

    asyncio.run(run())


def test_talk_does_not_end_a_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            speech = gateway.executor.may_act.speech = TaskSpeech()
            await gateway.pause_task()
            await hear(gateway, "我们中午吃什么")
            assert not speech.pending
            gateway.set_composing(True)
            gateway.set_composing(False)
            assert gateway.user_paused
            assert not gateway.executor.may_act.is_set()
            assert "resumed" not in events(gateway)

    asyncio.run(run())


def test_a_question_stays_open_and_its_answer_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            asked = asyncio.create_task(gateway.ask_confirm({"action": "click"}))
            await asyncio.sleep(0.01)
            await gateway.pause_task()
            assert not gateway.pending_confirm.done()
            gateway.pending_confirm.set_result(True)
            assert await asyncio.wait_for(asked, 1)
            assert gateway.executor.may_act.is_set()
            # What the user has just allowed is done and not asked again.
            assert gateway.executor.may_act.resumed == 0
            assert events(gateway)[-1] == "resumed"

    asyncio.run(run())


@pytest.mark.parametrize("from_text", [False, True])
@pytest.mark.parametrize("verdict", ["change", "ignore"])
def test_continue_is_no_answer_to_an_open_confirmation(
    monkeypatch: pytest.MonkeyPatch, verdict: str, from_text: bool
) -> None:
    """It declined the action, which ended the task with all of its context."""

    async def run() -> None:
        async with working_gateway(monkeypatch, verdict) as gateway:
            asked = asyncio.create_task(gateway.ask_confirm({"action": "click"}))
            await asyncio.sleep(0.01)
            await gateway.pause_task()
            gateway.held_confirmation_id = gateway.confirmation_id
            await hear(gateway, "继续", from_text=from_text)
            assert not gateway.user_paused
            assert not gateway.pending_confirm.done()
            gateway.pending_confirm.set_result(True)
            assert await asyncio.wait_for(asked, 1)

    asyncio.run(run())


def test_a_yes_after_the_pause_is_done(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pause ended while the question was open, so the yes is the newer word."""

    async def run() -> None:
        agent, _, _ = line_executor(monkeypatch, ["click 100 100", "done ok"])

        async def confirm(prompt: dict) -> bool:
            agent.may_act.stand_still()
            agent.may_act.go_on(look_again=True)
            agent.may_act.set()
            return True

        agent.confirm = AsyncMock(side_effect=confirm)
        monkeypatch.setattr(agent, "is_risky", AsyncMock(return_value=True))
        agent.may_act.set()
        assert await asyncio.wait_for(agent.run("Send it"), 5) == "ok"
        agent.confirm.assert_awaited_once()
        agent.execute.assert_awaited_once()

    asyncio.run(run())


def test_a_task_of_a_single_action_pauses_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opening an app or typing a text has no screen task that new words are judged against."""

    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            gateway.task_words = []
            await gateway.handle_bar_command("pause")
            gateway.stop.assert_not_called()
            assert gateway.user_paused
            assert not gateway.executor.may_act.is_set()
            await hear(gateway, "继续")
            assert not gateway.user_paused
            assert gateway.executor.may_act.is_set()

    asyncio.run(run())


def test_a_paused_task_does_not_end(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            await gateway.pause_task()
            ending = asyncio.create_task(gateway.may_end(gateway.executor))
            await asyncio.sleep(0.05)
            assert not ending.done()
            await gateway.resume_task()
            await asyncio.wait_for(ending, 1)

    asyncio.run(run())


@pytest.mark.parametrize("paused_at", ["reply", "before the step"])
def test_the_next_step_looks_again_with_all_of_its_context(
    monkeypatch: pytest.MonkeyPatch, paused_at: str
) -> None:
    """The screen can change during a pause, so a click that was decided before is not made."""

    async def run() -> None:
        replies = ["click 100 100", "click 200 200", "click 300 300", "done ok"]
        if paused_at != "reply":
            replies.remove("click 200 200")
        else:
            pass
        agent, prompts, _ = line_executor(monkeypatch, replies)
        permission, deltas, execute = agent.may_act, agent.deltas, agent.execute
        paused = asyncio.Event()

        def pause() -> None:
            permission.stand_still()
            paused.set()

        async def deltas_with_pause(*args, **kwargs):
            if len(prompts) == 1 and paused_at == "reply" and not paused.is_set():
                pause()
            else:
                pass
            async for delta in deltas(*args, **kwargs):
                yield delta

        async def execute_with_pause(action: dict) -> None:
            await execute(action)
            if paused_at != "reply" and not paused.is_set():
                pause()
            else:
                pass

        monkeypatch.setattr(agent, "deltas", deltas_with_pause)
        monkeypatch.setattr(agent, "execute", execute_with_pause)
        permission.set()
        task = asyncio.create_task(agent.run("Like the posts"))
        await asyncio.wait_for(paused.wait(), 5)
        await asyncio.sleep(0.2)
        looked, asked = agent.screenshot.await_count, len(prompts)
        await asyncio.sleep(0.2)
        # It costs nothing while it stands still.
        assert (agent.screenshot.await_count, len(prompts)) == (looked, asked)
        assert execute.await_count == 1
        permission.go_on(look_again=True)
        permission.set()
        await asyncio.wait_for(task, 10)
        assert agent.screenshot.await_count > looked
        points = [
            (call.args[0]["x"], call.args[0]["y"]) for call in execute.await_args_list
        ]
        assert points == [(100, 100), (300, 300)]
        assert "100 100" in prompts[-1]

    asyncio.run(run())


def shown(*events: dict) -> Bar:
    bar = Bar(chinese=True)
    for event in (
        {"type": "session_state", "connected": True},
        {"type": "can_pause"},
        {"type": "task", "text": "点赞", "route": "look"},
        *events,
    ):
        bar.apply(event)
    return bar


def test_the_bar_says_how_to_go_on() -> None:
    assert button_command(shown().view()) == "pause"
    view = shown({"type": "paused", "text": ""}).view()
    assert view.brief == "任务已暂停，等待恢复"
    assert button_command(view) == "resume"
    assert (
        button_command(shown({"type": "paused"}, {"type": "resumed"}).view()) == "pause"
    )


def test_a_task_that_ends_leaves_no_pause() -> None:
    view = shown({"type": "paused"}, {"type": "stopped", "reason": "key"}).view()
    assert view.brief == "已停止"
    assert button_command(view) == "toggle_mic"


def test_routing_after_disconnect_during_a_pause() -> None:
    """The Windows bar said PAUSED while interpreting the next session's first request."""
    bar = shown(
        {"type": "paused"},
        {"type": "stopped", "reason": "disconnect"},
        {"type": "session_state", "connected": False},
        {"type": "session_state", "connected": True},
    )
    assert bar.apply({"type": "phase", "phase": "routing"}).phase is Phase.WORKING


def test_the_bar_outside_voxt_still_stops() -> None:
    bar = Bar(chinese=True)
    for event in (
        {"type": "session_state", "connected": True},
        {"type": "task", "text": "点赞", "route": "look"},
    ):
        bar.apply(event)
    assert button_command(bar.view()) == "stop"


@pytest.mark.parametrize(
    "text",
    ["继续吗？", "别继续", "继续播放音乐", "继续往下滚", "好了", "resume the music"],
)
def test_other_words_do_not_go_on(text: str) -> None:
    assert not CONTINUES.fullmatch(text)


@pytest.mark.parametrize("kind", ["paused", "resumed"])
def test_words_that_pause_or_go_on_are_not_left_waiting(kind: str) -> None:
    """Otherwise the bar says that it still reads them, until the task ends."""
    bar = shown(
        {"type": "session_state", "connected": True},
        {"type": "task", "text": "整理报告", "route": "look"},
        {"type": "speech_preview", "text": "停下"},
        {"type": kind, "text": "停下"},
    )
    assert not bar.pending_command


def test_the_next_step_after_a_spoken_pause_is_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bar must not still say that it reads the words once the button goes on with the task."""

    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            await hear(gateway, "暂停")
            await gateway.handle_bar_command("resume")
            bar = shown(
                {"type": "speech_preview", "text": "暂停"},
                *(call.args[0] for call in gateway.broadcast.await_args_list),
            )
            assert not bar.pending_command

    asyncio.run(run())


def test_a_short_stop_over_a_reply_shows_the_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            gateway.transcribe = AsyncMock(return_value="停下")
            await gateway.hear_held_audio([b"sound"], 0.0)
            assert events(gateway) == ["user_text", "paused"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "text",
    ["别停下", "不要，停下来", "别，暂停", "不能停", "Wait, don't cancel the task."],
)
def test_words_against_stopping_do_not_pause(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            await hear(gateway, text)
            assert not gateway.user_paused

    asyncio.run(run())
