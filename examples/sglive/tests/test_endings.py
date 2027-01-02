"""A task that ends early says where it stopped, why, and what the user can do; what is safe to try again is tried first."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from gateway.bar.state import Bar
from gateway.executor.checks import Unanswered
from gateway.executor.executor import ActionPermission, Executor
from gateway.executor.requests import LOG_PREFIX
from gateway.executor.task_speech import TaskSpeech
from gateway.remote import TakenOver
from gateway.session import routing
from gateway.session.failures import ENDINGS
from gateway.session.gateway import Gateway
from gateway.session.memory import EventKind
from patching import patch_all
from playwright.async_api import Error as PlaywrightError
from test_executor_dialogue import fake_browser_executor, line_executor
from test_lost_reply import reply, run_task, sse

CLICK = {"action": "click", "x": 5, "y": 5, "element": "Save"}
SEND = {"action": "click", "x": 5, "y": 5, "element": "Send"}


def ended_with(text: str, reason: str) -> httpx.Response:
    choice = {"index": 0, "delta": {}, "finish_reason": reason}
    end = f"data: {json.dumps({'choices': [choice]})}\n\n".encode()
    return httpx.Response(200, content=sse(text) + end)


def with_error(text: str) -> httpx.Response:
    error = b'data: {"error": {"message": "overloaded"}}\n\n'
    return httpx.Response(200, content=sse(text) + error)


@pytest.mark.parametrize(
    "broken",
    [ended_with, lambda text, _: with_error(text)],
    ids=["abort", "stream error"],
)
def test_a_reply_that_breaks_is_asked_for_again_and_no_action_is_repeated(
    monkeypatch: pytest.MonkeyPatch, broken
) -> None:
    first = broken("key ArrowRight\nkey F7", "abort")
    ended, sent, keys = run_task(monkeypatch, [first, reply("done Finished\n")])
    # The last line may be cut off, so only the first one ran.
    assert (ended, len(sent), keys) == ("Finished", 2, 1)
    assert "key ArrowRight" in sent[1] and "key F7" not in sent[1]


def test_a_reply_that_keeps_breaking_ends_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken = [with_error("") for _ in range(5)]
    with pytest.raises(ValueError, match="stream"):
        run_task(monkeypatch, broken)


def test_a_filtered_reply_is_not_asked_for_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = [ended_with("key ArrowRight", "content_filter")]
    with pytest.raises(ValueError, match="content_filter"):
        run_task(monkeypatch, replies)


def test_a_stop_while_waiting_asks_for_nothing_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, prompts, _ = line_executor(monkeypatch, [])
    agent.may_act.set()
    asked = []

    async def deltas(client, image, text):
        asked.append(text)
        yield "key ArrowRight\n"
        asyncio.get_running_loop().call_later(0.05, agent.stopped.set)
        raise httpx.ReadError("cut")

    monkeypatch.setattr(agent, "deltas", deltas)
    patch_all(monkeypatch, "executor", "LOST_REPLY_WAITS_S", (0.2, 0, 0))
    asyncio.run(agent.run("Open the report"))
    assert (len(asked), agent.execute.await_count) == (1, 1)
    assert agent.screenshot.await_count == 1


@pytest.mark.parametrize("kind", ["progress", "question"])
def test_words_for_the_user_that_are_missing_do_not_end_the_task(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    agent, _, _ = line_executor(monkeypatch, [])
    agent.may_act.set()
    replies = [{"action": kind, "text": " "}, {"action": "done", "answer": "Finished"}]

    async def ask_model(*args, **kwargs):
        action = replies.pop(0)
        yield action, action["action"]

    monkeypatch.setattr(agent, "ask_model", ask_model)
    assert asyncio.run(agent.run("Open the report")) == "Finished"


def make_gateway(task: str, irreversible: list[dict]) -> Gateway:
    gateway = Gateway()
    gateway.broadcast = AsyncMock()
    gateway.executor = Mock(irreversible=irreversible, may_act=ActionPermission())
    gateway.task_text = task
    return gateway


async def end(gateway: Gateway, actions: list[dict], reason: str) -> dict:
    for step, action in enumerate(actions):
        event = {
            "type": "action",
            "action": action,
            "model_ms": 1,
            "prompt_tokens": 0,
            "step": step,
        }
        await gateway.on_executor_event({**event, "status": "succeeded"})
    await gateway.on_executor_event(
        {"type": "done", "status": "stuck", "reason": reason, "answer": "Stuck: 'x'"}
    )
    await gateway.http.aclose()
    return gateway.broadcast.await_args.args[0]


@pytest.mark.parametrize("reason", ENDINGS)
@pytest.mark.parametrize("task", ["保存这份文件", "Save this file"])
def test_the_end_says_where_why_and_what_to_do_in_the_language_of_the_request(
    reason: str, task: str, caplog: pytest.LogCaptureFixture
) -> None:
    async def run() -> dict:
        return await end(make_gateway(task, []), [CLICK, CLICK], reason)

    with caplog.at_level(logging.WARNING):
        answer = asyncio.run(run())["answer"]
    chinese = task == "保存这份文件"
    why_chinese, why, advice_chinese, advice = ENDINGS[reason]
    if chinese:
        assert answer.startswith("执行 2 步后停止，最后一步：点击 Save。")
        assert why_chinese in answer and answer.endswith(advice_chinese)
    else:
        assert answer.startswith("Stopped after 2 steps, the last one: click Save. ")
        assert why in answer and answer.endswith(advice) and answer.isascii()
    line = f"{LOG_PREFIX}the task ended after 2 steps ({reason})"
    assert line in caplog.messages
    assert not any("Save" in message for message in caplog.messages)
    bar = Bar(chinese=chinese)
    bar.apply({"type": "task", "text": task, "route": "look"})
    view = bar.apply({"type": "done", "status": "stuck", "answer": answer})
    assert view.notice.endswith(advice_chinese if chinese else advice)


def test_a_step_that_is_refused_three_times_ends_with_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The user read that the screen did not change, although the click had never been made."""
    agent, prompts, _ = line_executor(monkeypatch, ["click 5 5 Save"] * 5)
    agent.may_act.set()
    agent.execute.side_effect = PlaywrightError("Control is covered by a menu")
    assert asyncio.run(agent.run("Save this file")) is None
    done = agent.emit.await_args.args[0]
    assert (done["status"], done["reason"]) == ("stuck", "step_failed")
    assert done["answer"].endswith("failed three times: Control is covered by a menu")
    assert len(prompts) == 3 and "Control is covered by a menu" in prompts[-1]


def test_a_no_effect_feedback_before_the_end_is_ignored() -> None:
    async def run() -> dict:
        gateway = make_gateway("保存这份文件", [])
        await gateway.on_executor_event(
            {
                "type": "action",
                "action": CLICK,
                "status": "succeeded",
                "step": 0,
                "model_ms": 1,
                "prompt_tokens": 0,
            }
        )
        await gateway.on_executor_event(
            {"type": "action_feedback", "status": "no_effect", "action_id": 1}
        )
        return await end(gateway, [], "no_command")

    answer = asyncio.run(run())["answer"]
    assert "执行 1 步" in answer and "（失败）" not in answer


def test_the_end_warns_about_a_send_that_asked_for_no_confirmation() -> None:
    async def run(task: str, actions: list[dict]) -> str:
        return (await end(make_gateway(task, actions), actions, "no_command"))["answer"]

    chinese = asyncio.run(run("发给 Anna", [SEND]))
    assert (
        "部分操作可能已生效，请先检查，再决定是否重做。" in chinese
        and "确认" not in chinese
    )
    english = asyncio.run(run("Send it", [SEND]))
    assert "Some actions may have taken effect, so check before" in english
    assert "confirm" not in english
    assert asyncio.run(run("Send it", [])).startswith("Stopped before any step")


@pytest.mark.parametrize("bar_is_chinese", [False, True])
def test_an_error_of_a_task_also_says_where_it_stopped(
    monkeypatch: pytest.MonkeyPatch, bar_is_chinese: bool
) -> None:
    monkeypatch.setattr(
        routing, "settings", SimpleNamespace(supervised=True, native_client=True)
    )

    async def run() -> dict:
        gateway = make_gateway("保存这份文件", [])
        gateway.chinese = bar_is_chinese
        gateway.task_steps = [{"action": CLICK, "status": "succeeded", "step": 0}]

        async def fail(*args, **kwargs) -> None:
            gateway.task, gateway.pending = asyncio.current_task(), None
            raise httpx.ReadTimeout("slow")

        gateway.route_utterance = fail
        final = asyncio.Event()
        final.set()
        gateway.pending = asyncio.create_task(
            gateway.handle_utterance("保存这份文件", None, final)
        )
        await gateway.pending
        await gateway.http.aclose()
        return gateway.broadcast.await_args.args[0]

    message = asyncio.run(run())["message"]
    assert message.startswith("执行 1 步后停止，最后一步：点击 Save。模型响应超时")


@pytest.mark.parametrize(
    ("client", "unanswered"), [(False, False), (False, True), (True, True)]
)
def test_fast_action_error_reports_the_attempt_without_repeating_typed_text(
    monkeypatch: pytest.MonkeyPatch, client: bool, unanswered: bool
) -> None:
    """A fast action was shown in the bar but missing from the final error."""
    monkeypatch.setattr(
        routing, "settings", SimpleNamespace(supervised=True, native_client=True)
    )
    monkeypatch.setattr(routing, "DESKTOP", True)
    monkeypatch.setattr(routing, "MACOS", not client)
    monkeypatch.setattr(routing, "CLIENT", client)
    monkeypatch.setattr(routing, "SPECULATE", False)
    monkeypatch.setattr(Executor, "allowed", AsyncMock(return_value=True))

    async def run() -> None:
        gateway = Gateway()
        gateway.broadcast = AsyncMock()
        gateway.tabs = Mock(describe=AsyncMock(return_value="Desktop"))
        page = gateway.tabs.page
        if client:
            words = "按回车"
            action = {"action": "press_key", "key": "Enter"}
            page.act = AsyncMock(return_value={"result": "unsure"})
        else:
            words = "Type private text"
            action = {"action": "type_text", "text": "private text"}
            page.page_ready = AsyncMock(return_value=False)
            failure = Unanswered if unanswered else RuntimeError
            page.act = AsyncMock(side_effect=failure("private text"))
        monkeypatch.setattr(routing, "route_request", AsyncMock(return_value=action))
        try:
            gateway.start_text(words, 0)
            await gateway.pending
        finally:
            await gateway.http.aclose()
        page.act.assert_awaited_once()
        events = [call.args[0] for call in gateway.broadcast.await_args_list]
        (attempt,) = [event for event in events if event["type"] == "action"]
        (error,) = [event for event in events if event["type"] == "error"]
        assert attempt["action"] == action and error["terminal"]
        assert attempt["status"] == ("uncertain" if unanswered else "failed")
        assert gateway.summary()["model_ms"] is None
        assert gateway.summary()["speech_end_to_first_action_ms"] is None
        if client:
            assert error["message"].startswith(
                "执行 1 步后停止，最后一步：按下 Enter。"
            )
            assert "操作可能已完成" in error["message"]
        else:
            assert "private text" not in error["message"]
            if unanswered:
                assert error["message"].startswith(
                    "Stopped after 1 step, the last one: type. The app did not answer"
                )
            else:
                assert error["message"].startswith(
                    "Stopped after 1 step, the last one: type (failed)."
                )

    asyncio.run(run())


def test_a_cannot_ending_keeps_the_model_reason() -> None:
    async def run() -> dict:
        gateway = make_gateway("保存这份文件", [])
        await gateway.on_executor_event(
            {
                "type": "done",
                "status": "failed",
                "reason": "cannot",
                "answer": "找不到按钮",
            }
        )
        await gateway.http.aclose()
        return gateway.broadcast.await_args.args[0]

    answer = asyncio.run(run())["answer"]
    assert "找不到按钮" in answer


@pytest.mark.parametrize(
    ("last", "partial"),
    [
        ("Lamp, $90, is the highest on pages 1 and 2.", "Lamp, $90, is the"),
        ("key F7", ""),
        ("Lamp is the highest.\nclick 100 200 Next", ""),
        ("", ""),
        (httpx.ReadTimeout("slow"), ""),
        ("stop", None),
    ],
)
def test_a_task_out_of_steps_tells_what_it_found(
    monkeypatch: pytest.MonkeyPatch, last: str | Exception, partial: str | None
) -> None:
    """Every fact read before the limit was lost, and only the limit was reported."""
    agent, _, _ = line_executor(monkeypatch, [])
    patch_all(monkeypatch, "executor", "MAX_STEPS", 1)
    agent.may_act.set()
    prompts = []

    async def deltas(client, image, text, system=""):
        prompts.append(system + text)
        if len(prompts) == 1:
            yield "note Lamp $90\nkey ArrowRight\n"
        elif isinstance(last, Exception):
            raise last
        elif last == "stop":
            agent.stopped.set()
            yield "Lamp"
        else:
            yield last

    monkeypatch.setattr(agent, "deltas", deltas)
    assert asyncio.run(agent.run("Find the highest price")) is None
    assert agent.execute.await_count == 1 and len(prompts) == 2
    assert "Lamp $90" in prompts[1] and "out of steps" in prompts[1]
    events = [call.args[0] for call in agent.emit.await_args_list]
    done = [event for event in events if event["type"] == "done"]
    if partial is None:
        assert not done
    else:
        assert [event["status"] for event in done] == ["stuck"]
        assert done[0]["partial_result"].startswith(partial)
        assert bool(done[0]["partial_result"]) == bool(partial)


def test_a_user_who_takes_over_at_the_limit_gets_no_partial_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, _, _ = line_executor(monkeypatch, [])
    patch_all(monkeypatch, "executor", "CLIENT", True)
    agent.may_act.set()
    page = Mock(look=AsyncMock(side_effect=TakenOver("the user moved")))
    monkeypatch.setattr(Executor, "page", page)
    assert asyncio.run(agent.partial_result(None, "Find the price", [])) is None


def test_a_user_who_speaks_at_the_limit_still_gets_the_partial_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, _, _ = line_executor(monkeypatch, [])
    patch_all(monkeypatch, "executor", "CLIENT", True)
    patch_all(monkeypatch, "executor", "PARTIAL_RESULT_TIMEOUT_S", 0.5)
    page = Mock(look=AsyncMock(return_value=SimpleNamespace(image=b"screen")))
    monkeypatch.setattr(Executor, "page", page)

    async def deltas(client, image, text, system=""):
        yield "Lamp $90"

    monkeypatch.setattr(agent, "deltas", deltas)

    async def run() -> str | None:
        agent.may_act.clear()
        asyncio.get_running_loop().call_later(1, agent.may_act.set)
        return await agent.partial_result(None, "Find the price", [])

    assert asyncio.run(run()) == "Lamp $90"


@pytest.mark.parametrize("task", ["找最贵的商品", "Find the highest price"])
def test_a_partial_result_reads_as_unfinished_now_and_later(task: str) -> None:
    async def run() -> tuple[str, str]:
        gateway = make_gateway(task, [])
        gateway.memory.record(EventKind.INSTRUCTION, task)
        await gateway.on_executor_event(
            {
                "type": "done",
                "status": "stuck",
                "reason": "action_limit",
                "answer": "The action limit was reached.",
                "partial_result": "Lamp $90",
            }
        )
        await gateway.http.aclose()
        return gateway.broadcast.await_args.args[0]["answer"], gateway.look_task("Next")

    answer, later = asyncio.run(run())
    unfinished = "任务未完成" if task == "找最贵的商品" else "It is not finished"
    assert unfinished in answer and answer.endswith("Lamp $90")
    assert "(interrupted: The action limit was reached. Partial result, not" in later
    assert "Lamp $90)" in later


CAPTURE_FAILED = PlaywrightError("Screen capture failed: stream error")


def run_screen_task(
    monkeypatch: pytest.MonkeyPatch,
    looks: list[Exception | None],
    replies: list[str],
    prepare: Callable[[Executor], None] = lambda agent: None,
) -> tuple[list[dict], list[str], Executor]:
    """Asks for a task whose looks at the screen fail as given: its events, the prompts of the model and its executor."""
    agent, prompts, _ = line_executor(monkeypatch, replies)
    shot = agent.screenshot.return_value
    agent.screenshot.side_effect = [look or shot for look in looks]
    prepare(agent)
    for name, value in {
        "DESKTOP": True,
        "MACOS": False,
        "CLIENT": False,
        "STYLE": "line",
        "SPECULATE": False,
        "TASK_RETRY_PAUSES_S": (0, 0),
        "route_request": AsyncMock(return_value={"action": "look"}),
    }.items():
        monkeypatch.setattr(routing, name, value)

    async def run() -> list[dict]:
        gateway = Gateway()
        gateway.broadcast = AsyncMock()
        gateway.tabs = agent.tabs
        gateway.tabs.describe = AsyncMock(return_value="Desktop")
        agent.emit = gateway.on_executor_event
        monkeypatch.setattr(gateway, "make_executor", lambda *args: agent)
        gateway.start_text("Open the pay email", 0)
        await gateway.pending
        await gateway.http.aclose()
        return [call.args[0] for call in gateway.broadcast.await_args_list]

    return asyncio.run(run()), prompts, agent


def of_type(events: list[dict], kind: str) -> list[dict]:
    return [event for event in events if event["type"] == kind]


def test_a_task_goes_on_after_the_screen_could_not_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One failed screenshot after a click ended the task and asked the user to try again."""
    events, prompts, agent = run_screen_task(
        monkeypatch,
        [None, CAPTURE_FAILED, CAPTURE_FAILED, None, None],
        ["key F6\n", "key F7\n", "done Finished\n"],
    )
    assert not of_type(events, "error")
    assert of_type(events, "done")[0]["answer"] == "Finished"
    assert agent.execute.await_count == 2
    assert "key F6" in prompts[1] and "internal error" in prompts[1]
    actions = of_type(events, "action")
    assert [event["step"] for event in actions] == [0, 1]
    assert actions[0]["action_id"] < actions[1]["action_id"]


def reply_breaks_off(agent: Executor) -> None:
    """The first reply fails after its line has run."""
    replies = agent.deltas

    async def deltas(*arguments: object, **options: object) -> AsyncIterator[str]:
        is_first = not agent.action_id
        async for text in replies(*arguments, **options):
            yield text
        if is_first:
            raise RuntimeError("malformed stream")
        else:
            pass

    agent.deltas = deltas


def corrected_reply_breaks_off(agent: Executor) -> None:
    agent.may_act.speech = TaskSpeech(corrections=["Only the first 5"])
    reply_breaks_off(agent)


def test_a_task_goes_on_with_its_count_and_action_ids_after_half_a_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model was told of one input less and clicked too often, and feedback changed an earlier action."""
    events, prompts, _ = run_screen_task(
        monkeypatch,
        [None] * 4,
        ["key F6\n", "key F7\n", "done Finished\n"],
        corrected_reply_breaks_off,
    )
    assert of_type(events, "done")[0]["answer"] == "Finished"
    assert [event["action_id"] for event in of_type(events, "action")] == [1, 2]
    assert [event["step"] for event in of_type(events, "action")] == [0, 1]
    for count, prompt in enumerate(prompts[1:], 1):
        assert f"Successful inputs so far: {count}." in prompt


@pytest.mark.parametrize("last", ["key F7\n", "done Finished\n"])
@pytest.mark.parametrize("capture_fails", [False, True])
def test_a_partial_reply_cannot_spend_the_last_step_twice(
    monkeypatch: pytest.MonkeyPatch, last: str, capture_fails: bool
) -> None:
    """A broken reply spent the step twice, and a failed screenshot then lost the read-only look."""
    agent, prompts, _ = fake_browser_executor(
        monkeypatch,
        [
            "note Geology 9 credits\nkey F6\n",
            last,
            "Geology 9 credits.",
            "Geology 9 credits.",
        ],
    )
    patch_all(monkeypatch, "executor", "MAX_STEPS", 1)
    monkeypatch.setattr(routing, "TASK_RETRY_PAUSES_S", (0, 0))
    if capture_fails:
        shot = agent.screenshot.return_value
        agent.screenshot.side_effect = [shot, CAPTURE_FAILED, shot, shot]
    else:
        pass
    reply_breaks_off(agent)
    agent.may_act.set()

    async def run() -> None:
        gateway = Gateway()
        gateway.task = asyncio.current_task()
        try:
            await gateway.run_task(agent, agent.run("Check the course catalog"))
        finally:
            await gateway.http.aclose()

    asyncio.run(run())
    assert agent.execute.await_count == 1
    assert all("Geology 9 credits" in text and "key F6" in text for text in prompts[1:])
    event = agent.emit.await_args.args[0]
    if last.startswith("done"):
        assert len(prompts) == 2
        assert event["status"] == "completed"
    else:
        assert len(prompts) == 3
        assert event["partial_result"] == "Geology 9 credits."


def test_a_task_that_has_acted_cannot_be_ignored_after_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its request was taken out of the memory as if nothing had happened."""
    events, _, _ = run_screen_task(
        monkeypatch, [None] * 4, ["key F6\n", "ignore\n"], reply_breaks_off
    )
    assert not of_type(events, "ignored")
    assert of_type(events, "done")[0]["status"] == "failed"


def test_a_task_whose_screen_stays_unreadable_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events, _, agent = run_screen_task(
        monkeypatch, [None, *[CAPTURE_FAILED] * 3], ["key F6\n"]
    )
    (error,) = of_type(events, "error")
    assert error["terminal"] and "Screen capture failed" in error["message"]
    assert agent.execute.await_count == 1 and agent.broken_off is None


def after_a_send(agent: Executor) -> None:
    agent.execute.side_effect = lambda *args, **kwargs: agent.irreversible.append(SEND)


def in_the_middle_of_an_action(agent: Executor) -> None:
    agent.execute.side_effect = RuntimeError("the connection broke")


@pytest.mark.parametrize(
    ("failure", "prepare"),
    [
        (CAPTURE_FAILED, after_a_send),
        (CAPTURE_FAILED, in_the_middle_of_an_action),
        (PlaywrightError("Lost desktop control permission"), lambda agent: None),
        (TakenOver("The user clicked"), lambda agent: None),
    ],
    ids=["send", "action", "permission", "user"],
)
def test_a_task_that_could_do_something_twice_or_needs_the_user_ends(
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
    prepare: Callable[[Executor], None],
) -> None:
    events, prompts, agent = run_screen_task(
        monkeypatch,
        [None, failure, None],
        ["key F6\n", "done Finished\n"],
        prepare,
    )
    assert of_type(events, "error")[0]["terminal"]
    assert len(prompts) == agent.execute.await_count == 1
