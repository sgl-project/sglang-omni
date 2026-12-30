"""Tasks that work with what is heard while they run, by the real gateway with scripted models on a local page."""

import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway.executor.executor import Executor
from gateway.executor.requests import RequestOptions
from gateway.executor.tabs import Tabs
from gateway.session import first_words, routing, speech
from gateway.session.gateway import Gateway
from test_session_tasks import (
    BOTH,
    ORDER_PAGE,
    STEPS_PAGE,
    begin_talking,
    finish_talking,
    hear,
    offline,
    script_models,
    session,
)

__all__ = ["offline"]
TASK = "press First, and press Second when the announcer says so"


def script_judge(
    monkeypatch: pytest.MonkeyPatch,
    verdict: str | Exception,
    is_listening: bool | None = True,
) -> AsyncMock:
    async def judge(*request: object, **options: bool) -> str:
        assert (
            is_listening is None or options.get("is_listening", False) is is_listening
        )
        if isinstance(verdict, Exception):
            raise verdict
        else:
            return verdict

    judge = AsyncMock(side_effect=judge)
    monkeypatch.setattr(routing, "judge_for_task", judge)
    monkeypatch.setattr(first_words, "judge_for_task", judge)
    monkeypatch.setattr(
        routing, "is_listening_task", AsyncMock(return_value=is_listening)
    )
    return judge


async def finish(gateway: Gateway, task: str) -> None:
    gateway.start_text(task, 0)
    await asyncio.wait([gateway.pending], timeout=10)
    if gateway.task:
        await asyncio.wait([gateway.task], timeout=10)
    else:
        pass


@BOTH
def test_heard_words_reach_the_running_task(
    monkeypatch: pytest.MonkeyPatch, is_wrong: bool
) -> None:
    """The announcer's words were taken for a correction, and a new run began without what the first had done."""
    words = "now stop the first and press the second one, please"

    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, client, page):
            prompts: list[str] = []

            async def reply(prompt: str, step: int) -> str:
                prompts.append(prompt)
                if step == 1:
                    return "click 300 300 First"
                elif step == 2:
                    asyncio.get_running_loop().create_task(hear(gateway))
                    return "wait"
                elif words in prompt and len(clicks) < 2:
                    clicks.append("Second")
                    return "click 300 600 Second"
                else:
                    return "wait" if len(clicks) < 2 and step < 8 else "done"

            clicks = ["First"]
            gateway.transcribe = AsyncMock(return_value=words)
            script_models(monkeypatch, reply)
            script_judge(monkeypatch, "ignore" if is_wrong else "heard")
            await finish(gateway, TASK)
            pressed = await page.evaluate("clicks")
            assert (pressed == ["First", "Second"]) is not is_wrong, pressed
            assert not client.of("stopped")
            assert len(client.of("task")) == 1
            seen = [prompt for prompt in prompts if "HEARD" in prompt]
            if not is_wrong:
                shown = seen[-1][seen[-1].index("click 300 300") :]
                assert shown.index("click 300 300") < shown.index(words)
                assert shown.index(words) < shown.index("click 300 600")
            else:
                pass

    asyncio.run(run())


def test_heard_words_end_a_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, _, _page):
            script_judge(monkeypatch, "heard")
            executor = gateway.make_executor(True, gateway.on_executor_event)
            loop = asyncio.get_running_loop()
            loop.call_later(0.1, executor.hear, "next, please", 0.0)
            started = loop.time()
            await executor.wait_still()
            assert loop.time() - started < 0.5

    asyncio.run(run())


@pytest.mark.parametrize("is_still_speaking", [False, True])
def test_a_done_decided_before_the_newest_words_does_not_end_the_task(
    monkeypatch: pytest.MonkeyPatch, is_still_speaking: bool
) -> None:
    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, client, page):

            async def reply(prompt: str, step: int) -> str:
                if step == 1:
                    return "click 300 300 First"
                elif "press the second" in prompt:
                    return (
                        "done"
                        if "click 300 600 Second" in prompt
                        else "click 300 600 Second"
                    )
                else:
                    if is_still_speaking:
                        await begin_talking(gateway)
                        asyncio.get_running_loop().create_task(finish_talking(gateway))
                    else:
                        gateway.executor.hear("press the second", 0.0)
                    return "done"

            script_models(monkeypatch, reply)
            script_judge(monkeypatch, "heard")
            gateway.transcribe = AsyncMock(return_value="press the second")
            await finish(gateway, "press what the announcer says")
            assert await page.evaluate("clicks") == ["First", "Second"]
            assert len(client.of("done")) == 1

    asyncio.run(run())


@pytest.mark.parametrize("words", ["stop", "停", "SGLive, stop.", "Please stop now."])
@pytest.mark.parametrize(
    "verdict", ["heard", "stop", httpx.ReadTimeout("lost"), "ignore"]
)
def test_a_plain_stop_ends_a_listening_task_unless_it_is_talk(
    monkeypatch: pytest.MonkeyPatch, words: str, verdict: str | Exception
) -> None:
    """Talk is what such a task works with, so a stop that was no order to the agent is not lost to it."""

    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, client, page):

            async def reply(prompt: str, step: int) -> str:
                if step == 1:
                    return "click 300 300 First"
                elif step == 2:
                    asyncio.get_running_loop().create_task(hear(gateway))
                    return "wait"
                else:
                    return "done" if f'"{words}"' in prompt else "wait"

            gateway.transcribe = AsyncMock(return_value=words)
            script_models(monkeypatch, reply)
            script_judge(monkeypatch, verdict, None)
            monkeypatch.setattr(
                routing, "is_listening_task", AsyncMock(return_value=True)
            )
            gateway.start_text(TASK, 0)
            is_talk = verdict == "ignore"
            async with asyncio.timeout(10):
                while not client.of("done" if is_talk else "stopped"):
                    await asyncio.sleep(0.02)
            assert bool(client.of("stopped")) is not is_talk
            assert await page.evaluate("clicks") == ["First"]

    asyncio.run(run())


@pytest.mark.parametrize("is_right", [True, False])
def test_a_press_that_waited_for_words_is_done_only_if_they_leave_it_right(
    monkeypatch: pytest.MonkeyPatch, is_right: bool
) -> None:
    """The press waited for the words, and was then done without a look at them."""
    words = "no, press the second one now"

    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, _, page):

            async def reply(prompt: str, step: int) -> str:
                if step == 1:
                    return "click 300 300 First"
                elif step == 2:
                    await begin_talking(gateway)
                    asyncio.get_running_loop().create_task(finish_talking(gateway))
                    return "key Enter"
                elif "click 300 600" in prompt:
                    return "done"
                else:
                    assert words in prompt
                    return "click 300 600 Second"

            gateway.transcribe = AsyncMock(return_value=words)
            still_right = AsyncMock(return_value=is_right)
            monkeypatch.setattr(routing, "is_still_right", still_right)
            script_models(monkeypatch, reply)
            script_judge(monkeypatch, "heard")
            await finish(gateway, "do what the caller says")
            pressed = ["First", "First", "Second"] if is_right else ["First", "Second"]
            assert await page.evaluate("clicks") == pressed
            still_right.assert_awaited_once()
            assert still_right.await_args.args[4:6] == ("enter", [words])

    asyncio.run(run())


def test_a_listening_task_does_nothing_more_when_told_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, client, page):

            async def reply(prompt: str, step: int) -> str:
                if step == 2:
                    await hear(gateway)
                    await asyncio.sleep(0.5)
                else:
                    pass
                return "click 300 300 First" if step == 1 else "click 300 600 Second"

            gateway.transcribe = AsyncMock(return_value="right, leave it at that")
            script_models(monkeypatch, reply)
            script_judge(monkeypatch, "stop")
            gateway.start_text(TASK, 0)
            await asyncio.sleep(2.5)
            assert await page.evaluate("clicks") == ["First"]
            assert client.of("stopped")

    asyncio.run(run())


@pytest.mark.parametrize(
    ("listens", "is_answered"),
    [(True, False), ("late", False), (httpx.ReadTimeout("lost"), False), (False, True)],
)
def test_a_yes_in_the_material_does_not_approve(
    monkeypatch: pytest.MonkeyPatch, listens: object, is_answered: bool
) -> None:
    """In a call that the task listens to, somebody's yes would have placed the order."""

    async def run() -> None:
        async with session(ORDER_PAGE) as (gateway, client, _):
            known = asyncio.Event()

            async def judge_listening(*request: object) -> bool:
                if listens == "late":
                    await known.wait()
                    return True
                elif isinstance(listens, Exception):
                    raise listens
                else:
                    return listens

            async def reply(prompt: str, step: int) -> str:
                return "click 300 300 Submit order"

            client.send_text = AsyncMock()
            gateway.transcribe = AsyncMock(return_value="Yes.")
            script_models(monkeypatch, reply)
            script_judge(monkeypatch, "ignore", None)
            monkeypatch.setattr(routing, "is_listening_task", judge_listening)
            gateway.start_text("order when the caller is ready", 0)
            async with asyncio.timeout(10):
                while gateway.pending_confirm is None:
                    await asyncio.sleep(0.02)
            confirm = gateway.pending_confirm
            await hear(gateway)
            await asyncio.sleep(routing.LISTENING_VERDICT_S + 0.2)
            assert confirm.done() is is_answered
            known.set()
            await asyncio.sleep(0.1)
            assert confirm.done() is is_answered

    asyncio.run(run())


def test_words_heard_while_the_user_is_asked_can_change_the_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller corrected the amount while the question was open, and the yes placed the old order."""

    async def run() -> None:
        async with session(ORDER_PAGE) as (gateway, client, page):

            async def reply(prompt: str, step: int) -> str:
                is_told = "make it fifty" in prompt
                return "done" if is_told else "click 300 300 Submit order"

            orders: list[object] = []
            page.on("request", orders.append)
            # The user answers below, not at once.
            client.send_text = AsyncMock()
            still_right = AsyncMock(return_value=False)
            monkeypatch.setattr(routing, "is_still_right", still_right)
            script_models(monkeypatch, reply)
            script_judge(monkeypatch, "heard")
            gateway.transcribe = AsyncMock(return_value="no, make it fifty")
            gateway.start_text("order when the caller is ready", 0)
            async with asyncio.timeout(10):
                while gateway.pending_confirm is None:
                    await asyncio.sleep(0.02)
                await hear(gateway)
                while not gateway.executor.heard:
                    await asyncio.sleep(0.02)
                gateway.pending_confirm.set_result(True)
                while gateway.locked_task() is not None:
                    await asyncio.sleep(0.02)
            still_right.assert_awaited_once()
            assert not orders

    asyncio.run(run())


@pytest.mark.parametrize(
    ("joined", "new", "verdict"),
    [
        ("heard", "ignore", "heard"),
        ("ignore", "heard", "heard"),
        ("heard", "stop", "stop"),
        ("stop", "heard", "unsure"),
        ("change", "heard", "heard"),
    ],
)
def test_both_readings_of_heard_words_decide_together(
    joined: str, new: str, verdict: str
) -> None:
    assert routing.agreed([joined, new]) == verdict


@pytest.mark.parametrize("is_listening", [True, False])
def test_a_yes_in_the_material_does_not_resume_a_paused_task(
    monkeypatch: pytest.MonkeyPatch, is_listening: bool
) -> None:
    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, client, page):

            async def reply(prompt: str, step: int) -> str:
                if step == 2:
                    gateway.paused_change = True
                    gateway.executor.may_act.pause()
                    await gateway.ask_resume_previous_task()
                else:
                    pass
                return "click 300 300 First" if step == 1 else "click 300 600 Second"

            gateway.transcribe = AsyncMock(return_value="Yes.")
            script_models(monkeypatch, reply)
            script_judge(monkeypatch, "heard", is_listening)
            gateway.start_text(TASK, 0)
            async with asyncio.timeout(10):
                while not gateway.resume_question:
                    await asyncio.sleep(0.02)
            question = client.of("assistant_message")[-1]["text"]
            assert ("Type yes" in question) is is_listening
            await hear(gateway)
            await asyncio.sleep(1)
            clicks = await page.evaluate("clicks")
            assert clicks[:1] == ["First"]
            assert ("Second" in clicks) is not is_listening

    asyncio.run(run())


@pytest.mark.parametrize(
    "failure", [httpx.ReadTimeout("no answer"), ValueError("unreadable")]
)
def test_words_without_a_verdict_reach_a_listening_task_and_hold_only_a_send(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """The task was paused until a yes, and the yes was then taken for material, so it never went on."""

    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, client, page):

            async def reply(prompt: str, step: int) -> str:
                if step == 1:
                    return "click 300 300 First"
                elif step == 2:
                    asyncio.get_running_loop().create_task(hear(gateway))
                    return "wait"
                elif "press the second" in prompt:
                    lost.append(any(part.is_lost for part, _ in gateway.doubted))
                    pressed = await page.evaluate("clicks.includes('Second')")
                    return "done" if pressed else "click 300 600 Second"
                else:
                    return "wait"

            lost: list[bool] = []
            gateway.transcribe = AsyncMock(return_value="press the second")
            script_models(monkeypatch, reply)
            script_judge(monkeypatch, failure)
            await finish(gateway, TASK)
            assert not client.of("error") and not gateway.resume_question
            assert await page.evaluate("clicks") == ["First", "Second"]
            assert lost and all(lost)

    asyncio.run(run())


def test_words_read_again_with_the_ones_before_reach_the_task_once() -> None:
    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, _, _):
            gateway.executor = gateway.make_executor(True, AsyncMock())
            first, second = (
                speech.Heard(
                    progress=None,
                    confirmation_id=0,
                    question_id=None,
                    conversation_generation=0,
                    lead=0,
                    caption=None,
                    before=before,
                )
                for before in (None, None)
            )
            first.text, second.text, second.before = "number nine", "please", first
            for part, words in (
                (first, "number nine"),
                (second, "number nine please"),
                (second, "number nine please"),
                # It went on after a pause.
                (second, "number nine please hurry"),
            ):
                part.text = words.removeprefix("number nine ")
                gateway.routed, part.job = part, asyncio.current_task()
                gateway.hand_over(words, 0.0)
            heard = [words.text for words in gateway.executor.heard]
            assert heard == ["number nine", "please", "please hurry"]
            gateway.executor = None

    asyncio.run(run())


def test_words_that_were_delivered_are_not_carried_into_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next speech began while a slow client was told of the first, whose audio then led it."""

    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, client, _):
            send = client.send_text

            async def send_slowly(text: str) -> None:
                if '"for_task"' in text:
                    await asyncio.sleep(0.5)
                else:
                    pass
                await send(text)

            async def reply(prompt: str, step: int) -> str:
                if step == 1:
                    return "click 300 300 First"
                elif step == 2:
                    await hear(gateway)
                    async with asyncio.timeout(5):
                        while not gateway.executor.heard:
                            await asyncio.sleep(0.01)
                    await hear(gateway)
                    return "wait"
                else:
                    return "wait" if len(gateway.executor.heard) < 2 else "done"

            heard: list[int] = []

            async def transcribe(audio: bytes, **options: str) -> str:
                heard.append(len(audio))
                return "next"

            client.send_text = send_slowly
            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            script_judge(monkeypatch, "heard")
            await finish(gateway, TASK)
            assert len(heard) == 2 and heard[1] <= heard[0] * 1.2

    asyncio.run(run())


def test_words_not_told_yet_go_over_to_a_correction() -> None:
    old = Executor("", "local", Tabs([]), AsyncMock(), AsyncMock())
    old.hear("told", 0.0)
    old.heard[0].after = 0
    old.hear("not told", 0.0)
    new = Executor("", "local", Tabs([]), AsyncMock(), AsyncMock())
    new.take_words(old.untold_words())
    assert [words.text for words in new.heard] == ["not told"]
    assert new.has_unseen_words.is_set()


def test_words_heard_while_a_prompt_is_written_are_not_taken_as_known(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A press decided without them was done, as they counted as known."""

    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, _, _page):
            known: list[tuple[int, bool]] = []
            describe = gateway.tabs.describe_for_executor

            async def describe_slowly(*request: object) -> str:
                gateway.executor.hear("wait, not yet", 0.0)
                gateway.tabs.describe_for_executor = describe
                return await describe(*request)

            async def reply(prompt: str, step: int) -> str:
                executor = gateway.executor
                known.append((executor.heeded, executor.has_unseen_words.is_set()))
                return "done"

            gateway.tabs.describe_for_executor = describe_slowly
            script_models(monkeypatch, reply)
            script_judge(monkeypatch, "heard")
            await finish(gateway, TASK)
            assert known[0] == (0, True)

    asyncio.run(run())


def test_words_heard_while_a_correction_is_planned_reach_both_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, client, page):
            prompts: list[str] = []
            verdicts = iter(["change", "heard"])

            async def reply(prompt: str, step: int) -> str:
                prompts.append(prompt)
                if "press the second" in prompt:
                    return "done" if "click 300 600" in prompt else "click 300 600 B"
                elif 'now says: "slower"' in prompt:
                    if len(client.of("speech_started")) == 1:
                        gateway.transcribe = AsyncMock(return_value="press the second")
                        asyncio.get_running_loop().create_task(hear(gateway))
                        await asyncio.sleep(1)
                    else:
                        pass
                    return "wait"
                else:
                    if step == 2:
                        asyncio.get_running_loop().create_task(hear(gateway))
                    else:
                        pass
                    return "click 300 300 First" if step == 1 else "wait"

            gateway.transcribe = AsyncMock(return_value="slower")
            script_models(monkeypatch, reply)
            judge = script_judge(monkeypatch, "heard")
            judge.side_effect = lambda *request, **options: next(verdicts)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text(TASK, 0)
            async with asyncio.timeout(15):
                while not client.of("done"):
                    await asyncio.sleep(0.05)
            assert await page.evaluate("clicks") == ["First", "Second"]
            corrected = [text for text in prompts if 'now says: "slower"' in text]
            assert '"press the second"' in corrected[-1]

    asyncio.run(run())


def test_the_judgements_of_a_listening_task_go_to_the_decision_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = RequestOptions("DECISION_API_KEY", None)
    monkeypatch.setattr(routing, "DECISION_URL", "http://decision/v1")
    monkeypatch.setattr(routing, "DECISION_MODEL", "decision-model")
    monkeypatch.setattr(routing, "DECISION_REQUEST_OPTIONS", options)
    judges = [AsyncMock(return_value=True), AsyncMock(return_value=True)]
    monkeypatch.setattr(routing, "is_listening_task", judges[0])
    monkeypatch.setattr(routing, "is_still_right", judges[1])

    async def run() -> None:
        async with session(STEPS_PAGE) as (gateway, _, _page):
            executor = gateway.make_executor(True, AsyncMock())
            assert await gateway.judge_listening(executor)
            assert await executor.still_right("click Pay", ["make it fifty"])

    asyncio.run(run())
    for judge in judges:
        assert judge.await_args.args[1:3] == ("http://decision/v1", "decision-model")
        assert judge.await_args.kwargs == {"request_options": options}
