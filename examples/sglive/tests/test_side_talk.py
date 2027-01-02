"""Sound alone never holds a screen task: only a verdict of the router on the words does.

The real gateway and executor work on a local page. The recognizer, the router and the model of the steps are scripted.
"""

import asyncio
import json
import math
import random
import time
from array import array
from collections import Counter
from collections.abc import Callable
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from gateway import router
from gateway.executor import checks as executor_checks
from gateway.executor.executor import Executor
from gateway.session import first_words, routing, speech
from gateway.session.gateway import Gateway
from gateway.session.phrases import is_stop
from patching import patch_all
from test_session_tasks import offline  # noqa: F401
from test_session_tasks import (
    LIST_PAGE,
    ORDER_PAGE,
    begin_talking,
    finish_talking,
    hear,
    keep_talking,
    script_models,
    session,
    tick,
    ticked,
    until,
)

CHUNK_S = 0.1
LOUD = array("h", [20000] * int(speech.MIC_RATE * CHUNK_S)).tobytes()
QUIET = array("h", [0] * int(speech.MIC_RATE * CHUNK_S)).tobytes()
SEND = "click 200 700 Send"
SIDE_TALK = "what is for dinner"


async def feed(gateway: Gateway, sound: bytes, seconds: float, pace_s: float) -> None:
    for _ in range(round(seconds / CHUNK_S)):
        await gateway.on_mic(sound)
        await asyncio.sleep(pace_s)


async def chat(gateway: Gateway, seed: int, pace_s: float = CHUNK_S) -> float:
    """People talk beside the microphone with short pauses, until cancelled. Returns the seconds of speech."""
    spoken_s = 0.0
    dice = random.Random(seed)
    try:
        while True:
            talk_s = round(dice.uniform(0.5, 3.0), 1)
            await feed(gateway, LOUD, talk_s, pace_s)
            spoken_s += talk_s
            await feed(gateway, QUIET, dice.uniform(0.2, 0.9), pace_s)
    except asyncio.CancelledError:
        return spoken_s


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_side_talk_does_not_delay_steps(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """Steps that can be undone go on as in silence, and a send waits for the part being spoken and its verdict only."""

    async def run(is_talking: bool) -> tuple[float, float]:
        async with session(LIST_PAGE) as (gateway, client, page):
            times = []

            async def reply(prompt: str, step: int) -> str:
                times.append(time.monotonic())
                await asyncio.sleep(0.1)
                if step <= 5:
                    return tick(step)
                else:
                    return SEND if step == 6 else "done"

            gateway.transcribe = AsyncMock(return_value=SIDE_TALK)
            script_models(monkeypatch, reply, {SIDE_TALK: "ignore"})
            gateway.start_text("check five and send", 0)
            await until(lambda: gateway.locked_task() is not None)
            talk = asyncio.create_task(chat(gateway, seed)) if is_talking else None
            await until(lambda: client.of("done"))
            if talk is not None:
                talk.cancel()
                await talk
            else:
                pass
            assert await ticked(page) == [1, 2, 3, 4, 5]
            assert await page.evaluate("presses") == ["send"]
            assert not client.of("stopped") and not client.of("error")
            return times[5] - times[0], times[6] - times[5]

    quiet_steps_s, quiet_send_s = asyncio.run(run(False))
    steps_s, send_s = asyncio.run(run(True))
    assert steps_s < quiet_steps_s + 0.5
    print(f"SENDWAIT seed={seed} {send_s - quiet_send_s:.2f}")
    assert send_s < quiet_send_s + speech.SEGMENT_S + speech.VAD_SILENCE_S + 0.5


def test_verdicts_land_during_continuous_talk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Talk that never stops for long is judged part by part while it goes on, and nothing is left waiting."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            heard_s, landed = [], []

            async def transcribe(audio: bytes, **options: str) -> str:
                heard_s.append(len(audio) / 2 / speech.MIC_RATE)
                return SIDE_TALK

            async def judge(http, url, model, text, *context, **options) -> str:
                landed.append(text)
                return "ignore"

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            talk = asyncio.create_task(chat(gateway, 4, pace_s=0.004))
            async with asyncio.timeout(60):
                while len(landed) < 25:
                    await asyncio.sleep(0.02)
            talk.cancel()
            spoken_s = await talk
            await finish_talking(gateway)
            await until(lambda: not gateway.heard and gateway.pending is None)
            assert spoken_s < 160 and sum(heard_s) < 8 * spoken_s
            assert max(heard_s) < speech.SEGMENT_S + 1
            may_act = gateway.executor.may_act
            assert may_act.is_set() and may_act.generation == 0
            assert not client.of("stopped") and not client.of("error")

    asyncio.run(run())


@pytest.mark.parametrize("lead_s", [0.13, 0.26, 0.51, 0.77])
def test_a_stop_said_before_a_send_is_heard(
    monkeypatch: pytest.MonkeyPatch, lead_s: float
) -> None:
    """The user begins to say stop shortly before the step that sends: nothing is sent."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            began, talks = [], []

            async def say_stop() -> None:
                began.append(time.monotonic())
                await feed(gateway, LOUD, 0.4, CHUNK_S)
                await feed(gateway, QUIET, 1.0, CHUNK_S)

            async def reply(prompt: str, step: int) -> str:
                talks.append(asyncio.create_task(say_stop()))
                await asyncio.sleep(lead_s)
                return SEND

            gateway.transcribe = AsyncMock(return_value="stop")
            script_models(monkeypatch, reply)
            gateway.start_text("send it", 0)
            await until(lambda: client.of("stopped"))
            assert time.monotonic() - began[0] < 1.1 + 0.5
            await talks[0]
            await asyncio.sleep(0.3)
            assert await page.evaluate("presses") == []
            assert not client.of("done")

    asyncio.run(run())


def asked_to_resume(client) -> list[dict]:
    return [event for event in client.of("assistant_message") if event.get("resume")]


@pytest.mark.parametrize("is_over", [False, True])
@pytest.mark.parametrize(
    ("request_words", "asks"),
    [
        (
            "send it",
            "could not tell whether it was meant for me, so this step has not been done yet. The original task is paused.",
        ),
        ("把它发出去", "所以这一步还没有执行。原任务已暂停。"),
    ],
)
def test_a_send_is_held_when_the_router_never_answers(
    monkeypatch: pytest.MonkeyPatch, is_over: bool, request_words: str, asks: str
) -> None:
    """Words before a send that get no verdict, also when asked again, keep it back until the user says to go on.

    is_over: the words had ended and got no verdict before the send came. They were asked about twice more then.
    request_words: the question is in the language of the request. A page never sets the language of the bar, so a
    request in Chinese was asked about in English.
    """

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            asked = []

            async def judge(http, url, model, text, *context, **options) -> str:
                asked.append(text)
                await asyncio.Event().wait()

            async def reply(prompt: str, step: int) -> str:
                if step == 1:
                    reply.talk = asyncio.create_task(feed(gateway, LOUD, 2, CHUNK_S))
                    await asyncio.sleep(0.3)
                    if is_over:
                        await reply.talk
                        await finish_talking(gateway)
                        await until(lambda: gateway.routed and gateway.routed.is_lost)
                    else:
                        pass
                    return SEND
                else:
                    return "done"

            gateway.transcribe = AsyncMock(return_value=SIDE_TALK)
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            patch_all(monkeypatch, "session", "HEARD_LIMIT_S", 1.0)
            gateway.start_text(request_words, 0)
            await until(lambda: hasattr(reply, "talk"))
            await reply.talk
            await finish_talking(gateway)
            await until(lambda: asked_to_resume(client))
            (question,) = asked_to_resume(client)
            assert asks in question["text"]
            assert asked.count(SIDE_TALK) == 2
            assert await page.evaluate("presses") == []
            assert not client.of("stopped") and not client.of("error")
            await gateway.answer_question(question["id"], "yes")
            await until(lambda: client.of("done"))
            assert await page.evaluate("presses") == ["send"]

    asyncio.run(run())


@pytest.mark.parametrize("after", ["lost", "stop"])
def test_a_step_that_the_user_said_to_go_on_with_is_not_asked_about_again(
    monkeypatch: pytest.MonkeyPatch, after: str
) -> None:
    """A video went on beside the task: the Send was asked about, the yes came, and words that were lost meanwhile
    made it ask again. Words that are judged a stop before the press still keep it back.
    """
    order = "hold that"

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said = [SIDE_TALK]

            async def transcribe(audio: bytes, **options: str) -> str:
                return said[-1]

            async def judge(http, url, model, text, *context, **options) -> str:
                if order in text:
                    return "stop"
                else:
                    raise httpx.ReadTimeout("no answer")

            async def judge_early(http, url, model, text, *context, **options) -> str:
                return "stop" if order in text else "ignore"

            async def reply(prompt: str, step: int) -> str:
                if step == 1:
                    await say(gateway, 0.6, 1.0)
                    return SEND
                else:
                    return "done"

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(first_words, "judge_for_task", judge_early)
            gateway.start_text("send it", 0)
            await until(lambda: asked_to_resume(client))
            (question,) = asked_to_resume(client)
            said.append(order if after == "stop" else SIDE_TALK)
            talk = asyncio.create_task(say(gateway, 0.6, 1.0))
            await asyncio.sleep(0.1)
            await gateway.answer_question(question["id"], "yes")
            await talk
            await until(lambda: client.of("done") or client.of("stopped"))
            assert len(asked_to_resume(client)) == 1
            assert await page.evaluate("presses") == (
                [] if after == "stop" else ["send"]
            )

    asyncio.run(run())


def test_a_first_words_hold_ends_with_an_ignore_for_more_of_the_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First words taken for a stop hold the task only until more of the same part is judged as side talk."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            verdicts = ["stop"]
            talking, go_on = asyncio.Event(), asyncio.Event()

            async def judge(http, url, model, text, *context, **options) -> str:
                return verdicts[-1]

            async def reply(prompt: str, step: int) -> str:
                if step == 2:
                    await begin_talking(gateway)
                    await keep_talking(gateway)
                    talking.set()
                    await go_on.wait()
                else:
                    pass
                return tick(step) if step <= 3 else "done"

            gateway.transcribe = AsyncMock(return_value=SIDE_TALK)
            script_models(monkeypatch, reply, {SIDE_TALK: "ignore"})
            monkeypatch.setattr(first_words, "judge_for_task", judge)
            gateway.start_text("check three", 0)
            await asyncio.wait_for(talking.wait(), 15)
            may_act = gateway.executor.may_act
            await until(lambda: not may_act.is_set())
            go_on.set()
            await asyncio.sleep(0.5)
            assert await ticked(page) == [1] and may_act.generation == 0
            verdicts.append("ignore")
            await keep_talking(gateway)
            await until(may_act.is_set)
            await until(lambda: client.of("done"))
            # The step that was decided before the hold is still valid.
            assert await ticked(page) == [1, 2, 3] and may_act.generation == 0
            assert gateway.speech and not client.of("stopped")
            # The hold was never shown as a stop, a failure or a question.
            assert not client.of("error") and not client.of("assistant_message")

    asyncio.run(run())


FIRST_HALF, SECOND_HALF = "wait, only check the first", "five of them"


@pytest.mark.parametrize(
    ("second", "joined", "alone", "outcome"),
    [
        (SECOND_HALF, "change", "change", "change"),
        (SECOND_HALF, "change", "ignore", None),
        # A fragment cut out of its sentence reads as an order.
        (SECOND_HALF, "ignore", "change", None),
        # Joined to the side talk before it, a stop reads as more side talk.
        ("停一下", "ignore", "stop", "stop"),
        ("先别发", "ignore", "stop", "stop"),
        ("Hold on, stop.", "ignore", "stop", "stop"),
        # Both readings act, and one of them says stop.
        ("Cancel that, don't send it.", "change", "stop", "stop"),
        ("Cancel that, don't send it.", "stop", "change", "stop"),
        # Words that got an ignore do not decide again through the joined reading.
        (SECOND_HALF, "stop", "ignore", None),
    ],
)
def test_a_part_ends_at_a_pause_and_the_next_is_read_alone_and_joined(
    monkeypatch: pytest.MonkeyPatch,
    second: str,
    joined: str,
    alone: str,
    outcome: str | None,
) -> None:
    """A change needs both readings of a part that goes on from another. A stop in the new words alone is enough."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            judged = []
            verdicts = {
                FIRST_HALF: "ignore",
                f"{FIRST_HALF} {second}": joined,
                second: alone,
            }

            async def transcribe(audio: bytes, **options: str) -> str:
                if options:
                    return SIDE_TALK
                elif len(audio) / 2 / speech.MIC_RATE > speech.SEGMENT_FROM_S:
                    return FIRST_HALF
                else:
                    return second

            async def judge(http, url, model, text, *context, **options) -> str:
                judged.append(text)
                return verdicts[text]

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            may_act = gateway.executor.may_act
            await feed(gateway, LOUD, speech.SEGMENT_FROM_S + 0.6, 0)
            await feed(gateway, QUIET, 0.4, 0.01)
            early = gateway.pending
            assert early is not None and gateway.early is early
            await feed(gateway, LOUD, 1.0, 0.01)
            # The pause ended the part, so the job begun in it is not thrown away.
            await asyncio.wait([early], timeout=5)
            assert early.done() and not early.cancelled()
            await finish_talking(gateway)
            await until(lambda: second in judged)
            assert len(client.of("speech_started")) == 1
            if outcome == "stop":
                await until(lambda: client.of("stopped"))
            elif outcome == "change":
                # The old task takes no further step.
                await until(lambda: not may_act.is_set())
            else:
                await until(lambda: gateway.pending is None)
                assert sorted(judged) == sorted(verdicts)
                assert may_act.is_set() and may_act.generation == 0
                assert not client.of("stopped")

    asyncio.run(run())


def test_talk_without_a_pause_is_cut_at_its_quietest_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            heard_s, judged = [], []
            soft = array("h", [8000] * int(speech.MIC_RATE * CHUNK_S)).tobytes()

            async def transcribe(audio: bytes, **options: str) -> str:
                if not options:
                    heard_s.append(len(audio) / 2 / speech.MIC_RATE)
                else:
                    pass
                return SIDE_TALK

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply, {SIDE_TALK: "ignore"})
            judge_for_task = routing.judge_for_task

            async def judge(http, url, model, text, *context, **options) -> str:
                judged.append(text)
                return await judge_for_task(http, url, model, text, *context, **options)

            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            await feed(gateway, LOUD, 5.0, 0)
            await feed(gateway, soft, CHUNK_S, 0)
            await feed(gateway, LOUD, speech.SEGMENT_S - 5.0, 0.002)
            await until(lambda: heard_s)
            # Up to the soft chunk, with the chunks kept from before the first loud one.
            assert 5.0 < heard_s[0] < 5.6
            await finish_talking(gateway)
            await until(lambda: len(heard_s) == 2)
            assert abs(sum(heard_s) - heard_s[0] - (speech.SEGMENT_S - 5.0)) < 0.3
            assert gateway.executor.may_act.is_set() and not client.of("stopped")
            # The second part is read with the first and by itself, and both readings get a verdict.
            await until(lambda: len(client.of("ignored")) == 2)
            assert sorted(judged) == [SIDE_TALK, SIDE_TALK, f"{SIDE_TALK} {SIDE_TALK}"]
            assert all(event["text"] for event in client.of("ignored"))

    asyncio.run(run())


def test_a_failed_transcription_does_not_stop_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Talk that the recognizer refused used to pause the task for good."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            refused = httpx.HTTPStatusError(
                "400 Bad Request",
                request=httpx.Request("POST", "http://asr.test"),
                response=httpx.Response(400),
            )

            async def reply(prompt: str, step: int) -> str:
                if step == 2:
                    await hear(gateway)
                    await until(lambda: client.of("ignored"))
                else:
                    pass
                return tick(step) if step <= 3 else "done"

            gateway.transcribe = AsyncMock(side_effect=refused)
            script_models(monkeypatch, reply)
            gateway.start_text("check three", 0)
            await until(lambda: client.of("done"))
            assert await ticked(page) == [1, 2, 3]
            assert gateway.transcribe.await_count
            assert [event["reason"] for event in client.of("ignored")] == ["not_heard"]
            assert not client.of("error") and not client.of("stopped")
            assert not gateway.paused_change

    asyncio.run(run())


def test_a_typed_request_survives_sound(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any sound after Enter used to drop the typed request."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):

            async def reply(prompt: str, step: int) -> str:
                return tick(step) if step <= 3 else "done"

            gateway.transcribe = AsyncMock(return_value=SIDE_TALK)
            script_models(monkeypatch, reply, {SIDE_TALK: "ignore"})
            gateway.start_text("check three", 0)
            await gateway.on_mic(LOUD)
            await gateway.on_mic(LOUD)
            await finish_talking(gateway)
            await until(lambda: client.of("done"))
            assert await ticked(page) == [1, 2, 3]
            assert [event["text"] for event in client.of("task")] == ["check three"]
            assert all(
                event.get("reason") != "interrupted_by_speech"
                for event in client.of("ignored")
            )

    asyncio.run(run())


@pytest.mark.parametrize("verdict", ["ignore", "stop", "change", "lost"])
def test_a_send_waits_for_the_verdict_on_all_that_is_being_said(
    monkeypatch: pytest.MonkeyPatch, verdict: str
) -> None:
    """No verdict on the first words lets a send go while their part is spoken. An order in them keeps it until the user says."""

    async def run() -> None:
        async with session(ORDER_PAGE, [True]) as (gateway, client, _):

            async def judge(*context, **options) -> str:
                if verdict == "lost":
                    raise httpx.ReadTimeout("no answer")
                else:
                    return verdict

            async def reply(prompt: str, step: int) -> str:
                if step == 1:
                    await begin_talking(gateway)
                    await keep_talking(gateway, seconds=2.0)
                    return "click 300 300 Submit order"
                else:
                    return "done"

            gateway.transcribe = AsyncMock(return_value=SIDE_TALK)
            script_models(monkeypatch, reply, {SIDE_TALK: "ignore"})
            monkeypatch.setattr(first_words, "judge_for_task", judge)
            gateway.start_text("submit the order", 0)
            await asyncio.sleep(2.5)
            assert gateway.speech and not client.of("confirm_request")
            await finish_talking(gateway)
            if verdict in ("stop", "change"):
                # All of it is an ignore, so the two readings of the words disagree.
                await until(lambda: asked_to_resume(client))
                assert not client.of("confirm_request")
                (question,) = asked_to_resume(client)
                await gateway.answer_question(question["id"], "yes")
            else:
                pass
            await until(lambda: client.of("done"))
            assert client.of("confirm_request") and not client.of("stopped")

    asyncio.run(run())


# What is said, how long that takes, what the recognizer makes of its first half, and the verdict on all of it.
SAID = {
    "停": (0.4, "", "stop"),
    "先别发": (0.7, "先", "stop"),
    "Wait! Wait!": (1.0, "Wait!", "stop"),
    "停！停！": (0.9, "停！", "stop"),
    "算了，先别发": (1.2, "算了，", "stop"),
    "等等，不对": (1.0, "等等，", "stop"),
    "改成发给 Bob": (1.2, "改成", "change"),
    "wait, don't send it": (1.3, "wait,", "stop"),
}


def recognizer(words: str, said_s: float, first_half: str) -> Callable:
    async def transcribe(audio: bytes, **options: str) -> str:
        loud_s = sum(map(bool, array("h", audio))) / speech.MIC_RATE
        if loud_s > said_s - 0.05:
            return words
        else:
            return first_half if loud_s >= said_s / 2 else ""

    return transcribe


async def say_before_send(
    monkeypatch: pytest.MonkeyPatch,
    transcribe: Callable,
    said_s: float,
    lead_s: float,
    judge: Callable | None,
    line: str = SEND,
    focus: str = "",
) -> tuple[list[str], list[str]]:
    """The user begins to speak lead_s before the model decides to send. Returns the buttons pressed and the events."""
    async with session(LIST_PAGE) as (gateway, client, page):
        talks = []
        if focus:
            await page.focus(f"#{focus}")
        else:
            pass

        async def say() -> None:
            await feed(gateway, LOUD, said_s, CHUNK_S)
            await feed(gateway, QUIET, 1.0, CHUNK_S)

        async def reply(prompt: str, step: int) -> str:
            # A change begins with step 1 again.
            if not talks:
                talks.append(asyncio.create_task(say()))
                await asyncio.sleep(lead_s)
                return line
            else:
                return "done"

        gateway.transcribe = transcribe
        script_models(monkeypatch, reply)
        if judge is not None:
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(first_words, "judge_for_task", judge)
        else:
            monkeypatch.setattr(routing, "judge_for_task", router.judge_for_task)
        gateway.start_text("send it", 0)
        async with asyncio.timeout(40):
            while not (
                client.of("stopped") or client.of("done") or asked_to_resume(client)
            ):
                await asyncio.sleep(0.02)
        await talks[0]
        await asyncio.sleep(0.3)
        kinds = [event["type"] for event in client.events]
        kinds += ["asked to resume"] * bool(asked_to_resume(client))
        return await page.evaluate("presses"), kinds


@pytest.mark.parametrize("lead_s", [0.26, 0.77])
@pytest.mark.parametrize("delay_s", [0.0, 1.6, math.inf])
@pytest.mark.parametrize("words", list(SAID))
def test_words_against_a_send_said_right_before_it(
    monkeypatch: pytest.MonkeyPatch, words: str, delay_s: float, lead_s: float
) -> None:
    """A send waits for the verdict on all of what is being said, and without a verdict it does not go out."""
    said_s, first_half, verdict = SAID[words]
    # The limit for a verdict is 5 s. A shorter one keeps the runs with a late verdict and with none short.
    patch_all(monkeypatch, "session", "HEARD_LIMIT_S", 1.0)

    async def judge(http, url, model, text, *context, **options) -> str:
        if delay_s == math.inf:
            await asyncio.Event().wait()
        else:
            await asyncio.sleep(delay_s)
        return verdict if text == words else "ignore"

    pressed, kinds = asyncio.run(
        say_before_send(
            monkeypatch, recognizer(words, said_s, first_half), said_s, lead_s, judge
        )
    )
    print(f"LEAK {words!r} delay={delay_s} lead={lead_s} sent={'send' in pressed}")
    assert "send" not in pressed
    if delay_s < speech.HEARD_LIMIT_S:
        # A change ends the running task as well and starts the changed one.
        assert "stopped" in kinds and kinds.count("task") == 1 + (verdict == "change")
    elif is_stop(words):
        # An exact stop phrase that the router gives no verdict on is a stop.
        assert "stopped" in kinds
    else:
        assert "asked to resume" in kinds and "stopped" not in kinds


@pytest.mark.parametrize(
    ("words", "first_half"), [("停", ""), ("先别发", "先"), (SIDE_TALK, "what")]
)
@pytest.mark.parametrize("cut_off", [1, 2, 99])
def test_a_verdict_that_is_cut_off_is_no_ignore(
    monkeypatch: pytest.MonkeyPatch, cut_off: int, words: str, first_half: str
) -> None:
    """A reply of the router that ended with finish_reason length released a send although a stop had been said."""
    asked = Counter()

    async def ask_about_task(http, url, model, prompt, heard, *context, **options):
        asked[heard] += 1
        content = "stop" if "先" in heard or "停" in heard else "ignore"
        finish_reason = "length" if asked[heard] <= cut_off else "stop"
        return content, [{"finish_reason": finish_reason}]

    monkeypatch.setattr(router, "ask_about_task", ask_about_task)
    pressed, kinds = asyncio.run(
        say_before_send(
            monkeypatch, recognizer(words, 0.7, first_half), 0.7, 0.26, None
        )
    )
    assert max(asked.values()) >= 2
    if words == "停" or (words == "先别发" and cut_off < 99):
        # The step that waits has the verdict asked for once more, which is the fourth try.
        assert pressed == [] and "stopped" in kinds
    elif cut_off < 99:
        assert pressed == ["send"] and "done" in kinds and "stopped" not in kinds
    else:
        assert pressed == [] and "asked to resume" in kinds and "stopped" not in kinds


@pytest.mark.parametrize("words", ["Ship the next batch. Stop.", "等等"])
@pytest.mark.parametrize("verdict", ["ignore", "stop", None])
def test_a_spoken_stop_phrase_asks_the_router(
    monkeypatch: pytest.MonkeyPatch, verdict: str | None, words: str
) -> None:
    """A stop said to someone else used to end the task. Without a verdict it still does."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):

            async def judge(http, url, model, text, *context, **options) -> str:
                if verdict is None:
                    raise httpx.ReadTimeout("no answer")
                else:
                    return verdict

            async def reply(prompt: str, step: int) -> str:
                if step == 2:
                    await hear(gateway)
                    await until(lambda: client.of("ignored") or client.of("stopped"))
                else:
                    pass
                return tick(step) if step <= 3 else "done"

            gateway.transcribe = AsyncMock(return_value=words)
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(first_words, "judge_for_task", judge)
            gateway.start_text("check three", 0)
            await until(lambda: client.of("done") or client.of("stopped"))
            if verdict == "ignore":
                assert await ticked(page) == [1, 2, 3] and not client.of("stopped")
                assert [event["text"] for event in client.of("ignored")] == [words]
            else:
                assert await ticked(page) == [1] and not client.of("done")

    asyncio.run(run())


@pytest.mark.parametrize(
    ("words", "verdict", "answer"),
    [
        (SIDE_TALK, "ignore", None),
        (SIDE_TALK, "other", None),
        (SIDE_TALK, None, None),
        ("send it to Bob instead", "change", False),
        ("forget about it", "stop", False),
        ("yes", "ignore", True),
        ("SGLive, yes.", "change", True),
        ("小助手，确认。", "change", True),
        ("sg live go ahead", "change", True),
        ("小助手，确认一下地址", "change", False),
        ("Yes, SGLive is the one in the corner.", "ignore", None),
        ("小助手", "ignore", None),
    ],
)
def test_side_talk_does_not_answer_a_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    words: str,
    verdict: str | None,
    answer: bool | None,
) -> None:
    """Anything but a plain yes used to decline. Now only words that the router takes for the user's do."""

    async def run() -> None:
        async with session(ORDER_PAGE) as (gateway, client, page):
            orders, asked = [], []
            await page.route(
                "http://shop.test/order", lambda route: orders.append(route)
            )

            async def judge(http, url, model, text, *context, **options) -> str:
                assert "to_agent" not in options
                asked.append(options.get("asked"))
                if verdict is None:
                    raise httpx.ReadTimeout("no answer")
                else:
                    return verdict

            async def reply(prompt: str, step: int) -> str:
                return "click 300 300 Submit order" if step == 1 else "done"

            async def keep(text: str) -> None:
                client.events.append(json.loads(text))

            client.send_text = keep
            gateway.transcribe = AsyncMock(return_value=words)
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(first_words, "judge_for_task", judge)
            gateway.start_text("submit the order", 0)
            await until(lambda: client.of("confirm_request"))
            pending = gateway.pending_confirm
            await hear(gateway)
            if answer is None:
                await until(lambda: client.of("ignored"))
                await asyncio.sleep(0.3)
                assert gateway.pending_confirm is pending and not pending.done()
                assert not orders and not client.of("stopped")
                assert routing.CONFIRM_ASKED in asked
            else:
                await until(pending.done)
                assert pending.result() is answer
                await asyncio.sleep(0.7)
                assert bool(orders) is answer
                assert bool(client.of("stopped")) == (verdict == "stop")

    asyncio.run(run())


@pytest.mark.parametrize("early", ["stop", "change"])
@pytest.mark.parametrize(
    ("partials", "words", "has_older_doubt", "result", "is_sent"),
    [
        (["好的，"], "好的，确认。", False, True, True),
        (["Yes."], "Yes. Go ahead.", False, True, True),
        (["OK", "OK, con"], "OK, confirm.", False, True, True),
        (["Go"], "Go ahead.", False, True, True),
        # Words that are no beginning of the yes may be a real no.
        (["先别"], "好的，确认。", False, True, False),
        (["别发", "别发"], "好的，确认。", False, True, False),
        (["No,"], "OK, confirm.", False, True, False),
        (["好的，", "别发"], "好的，确认。", False, True, False),
        (["停。"], "好的，确认。", False, True, False),
        (["好的，", "停"], "好的，确认。", False, True, False),
        (["停", "好的，"], "好的，确认。", False, True, False),
        (["好的，"], "好的，确认。", True, True, False),
        (["不"], "不要，先别提交。", False, False, False),
    ],
)
def test_a_yes_counts_as_a_whole_whatever_its_first_words_were_taken_for(
    monkeypatch: pytest.MonkeyPatch,
    partials: list[str],
    words: str,
    has_older_doubt: bool,
    result: bool,
    is_sent: bool,
    early: str,
) -> None:
    """An early stop held the step of a clear yes, and after an early change of "先别" the step was sent."""

    async def run() -> None:
        async with session(ORDER_PAGE) as (gateway, client, page):
            orders = []
            await page.route(
                "http://shop.test/order", lambda route: orders.append(route)
            )

            async def transcribe(audio: bytes, **options: str) -> str:
                loud_s = sum(map(bool, array("h", audio))) / speech.MIC_RATE
                heard = int((loud_s + 0.05) / first_words.FIRST_WORDS_EVERY_S)
                return ["", *partials, words][heard]

            async def judge_first(http, url, model, text, *context, **options) -> str:
                return early

            async def reply(prompt: str, step: int) -> str:
                return "click 300 300 Submit order" if step == 1 else "done"

            async def keep(text: str) -> None:
                client.events.append(json.loads(text))

            client.send_text = keep
            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(
                routing, "judge_for_task", AsyncMock(return_value="change")
            )
            monkeypatch.setattr(first_words, "judge_for_task", judge_first)
            gateway.start_text("submit the order", 0)
            await until(lambda: client.of("confirm_request"))
            pending = gateway.pending_confirm
            if has_older_doubt:
                gateway.doubt(
                    speech.Heard(
                        progress=None,
                        confirmation_id=0,
                        question_id=None,
                        conversation_generation=0,
                        lead=0,
                        caption=None,
                        before=None,
                    )
                )
            else:
                pass
            said_s = first_words.FIRST_WORDS_EVERY_S * (len(partials) + 1)
            await feed(gateway, LOUD, said_s, CHUNK_S)
            await feed(gateway, QUIET, 1.0, CHUNK_S)
            await until(pending.done)
            assert pending.result() is result
            if result and not is_sent:
                await until(lambda: asked_to_resume(client))
            else:
                await asyncio.sleep(0.7)
                assert not asked_to_resume(client)
            assert len(orders) == is_sent

    asyncio.run(run())


@pytest.mark.parametrize(
    ("verdict", "is_answer"),
    [("change", True), ("ignore", False), ("other", False), (None, False)],
)
def test_side_talk_does_not_answer_a_question(
    monkeypatch: pytest.MonkeyPatch, verdict: str | None, is_answer: bool
) -> None:
    """Whatever was heard while the task waited for a reply used to be taken for the reply."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            asked = []

            async def judge(http, url, model, text, *context, **options) -> str:
                asked.append(options.get("asked") if options.get("to_agent") else None)
                if verdict is None:
                    raise httpx.ReadTimeout("no answer")
                else:
                    return verdict

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = AsyncMock(return_value="the second one")
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(first_words, "judge_for_task", judge)
            gateway.start_text("check one of them", 0)
            await until(lambda: gateway.locked_task() is not None)
            question = asyncio.create_task(
                gateway.ask_user("Which one?", gateway.executor)
            )
            await until(lambda: gateway.pending_question is not None)
            await hear(gateway)
            if is_answer:
                assert await asyncio.wait_for(question, 5) == "the second one"
            else:
                await until(lambda: client.of("ignored"))
                await asyncio.sleep(0.3)
                assert not question.done() and gateway.pending_question is not None
            assert "Which one?" in asked and not client.of("stopped")
            question.cancel()

    asyncio.run(run())


def test_words_that_may_answer_a_question_hold_the_send_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ "先别发" was read as said to someone else while a question was open, and the Send went out after the answer."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said, answers = ["先别发", "王磊"], []

            async def judge(http, url, model, text, *context, **options) -> str:
                return "unsure" if text == "先别发" else "change"

            async def reply(prompt: str, step: int) -> str:
                if step > 1:
                    return "done"
                question = asyncio.create_task(
                    gateway.ask_user("发给哪个小王？", gateway.executor)
                )
                await until(lambda: gateway.pending_question is not None)
                await say(gateway, 0.6, 1.0)
                await until(lambda: client.of("ignored"))
                # The answer may take longer than a doubt lasts.
                await asyncio.sleep(2.5)
                said.pop(0)
                await say(gateway, 0.6, 1.0)
                answers.append(await asyncio.wait_for(question, 5))
                return SEND

            gateway.transcribe = AsyncMock(side_effect=lambda *a, **k: said[0])
            script_models(monkeypatch, reply)
            monkeypatch.setattr(speech, "DOUBT_S", 2.0)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("发给小王", 0)
            await until(lambda: asked_to_resume(client) or client.of("done"))
            assert answers == ["王磊"] and asked_to_resume(client)
            assert not await page.evaluate("presses")

    asyncio.run(run())


def test_parts_are_judged_in_the_order_they_were_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow verdict on one part keeps the next part waiting, so a later ignore cannot overtake an earlier stop."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            heard, asked, landed = [], [], []

            async def transcribe(audio: bytes, **options: str) -> str:
                heard.append("first" if not heard else "second")
                return heard[-1]

            async def judge(http, url, model, text, *context, **options) -> str:
                asked.append(text)
                await asyncio.sleep(1.0 if text == "first" else 0)
                landed.append(text)
                return "stop" if text == "first" else "ignore"

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            await hear(gateway)
            await until(lambda: asked == ["first"])
            await hear(gateway)
            await asyncio.sleep(0.5)
            # The second part is read ahead for a stop, and its ignore waits for its turn.
            assert len(gateway.heard) == 1 and not client.of("ignored")
            await until(lambda: client.of("stopped"))
            assert landed[-1] == "first" and not client.of("ignored")

    asyncio.run(run())


def test_misjudged_first_words_cost_the_task_only_the_time_to_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Side talk whose first words are taken for a stop holds the task until more of it is judged, and shows nothing."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            dice = random.Random(7)

            async def misjudge(http, url, model, text, *context, **options) -> str:
                await asyncio.sleep(0.15)
                return "stop" if dice.random() < 0.15 else "ignore"

            async def judge(http, url, model, text, *context, **options) -> str:
                await asyncio.sleep(0.15)
                return "ignore"

            async def transcribe(audio: bytes, **options: str) -> str:
                await asyncio.sleep(0.3)
                return SIDE_TALK

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(first_words, "judge_for_task", misjudge)
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            may_act = gateway.executor.may_act
            talk = asyncio.create_task(chat(gateway, 5))
            holds, since = [], None
            ends = time.monotonic() + 40
            while time.monotonic() < ends:
                if not may_act.is_set() and since is None:
                    since = time.monotonic()
                elif may_act.is_set() and since is not None:
                    holds.append(time.monotonic() - since)
                    since = None
                else:
                    pass
                await asyncio.sleep(0.01)
            talk.cancel()
            await talk
            await finish_talking(gateway)
            await until(may_act.is_set)
            holds.sort()
            print(
                f"HOLDS n={len(holds)} total={sum(holds):.1f} of 40 s median={holds[len(holds) // 2]:.2f} "
                f"longest={holds[-1]:.2f}"
            )
            assert holds and holds[-1] < speech.SEGMENT_S + speech.VAD_SILENCE_S + 1.5
            assert may_act.generation == 0
            shown = {event["type"] for event in client.events}
            assert not shown & {
                "stopped",
                "error",
                "assistant_message",
                "confirm_request",
            }

    asyncio.run(run())


def test_one_lost_verdict_in_long_side_talk_does_not_keep_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three minutes of talk beside a task with one verdict that fails: no step that sends is due, so the task ends."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            fed, judged = [], []
            on_mic = gateway.on_mic

            async def count(chunk: bytes) -> None:
                fed.append(chunk)
                await on_mic(chunk)

            async def judge(http, url, model, text, *context, **options) -> str:
                judged.append(text)
                if len(judged) == 5:
                    raise httpx.ReadTimeout("no answer")
                else:
                    return "ignore"

            async def reply(prompt: str, step: int) -> str:
                # The five steps and the end are spread over the three minutes of sound.
                while len(fed) * CHUNK_S < step * 30:
                    await asyncio.sleep(0.01)
                return tick(step) if step <= 5 else "done"

            gateway.on_mic = count
            gateway.transcribe = AsyncMock(return_value=SIDE_TALK)
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check five", 0)
            await until(lambda: gateway.locked_task() is not None)
            talk = asyncio.create_task(chat(gateway, 6, pace_s=0.004))
            async with asyncio.timeout(90):
                while not client.of("done"):
                    await asyncio.sleep(0.02)
            talk.cancel()
            await talk
            assert len(fed) * CHUNK_S >= 180 and await ticked(page) == [1, 2, 3, 4, 5]
            reasons = [event.get("reason") for event in client.of("ignored")]
            assert reasons.count("not_heard") == 1 and len(judged) > 25
            assert not client.of("stopped") and not client.of("error")
            assert not asked_to_resume(client) and not gateway.paused_change

    asyncio.run(run())


def test_enter_in_a_field_waits_for_the_verdict_like_a_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enter in a message field sends it, and it went out 1.5 s after a stop whose verdict took longer."""
    words = "算了，先别发"
    said_s, first_half, verdict = SAID[words]

    async def judge(http, url, model, text, *context, **options) -> str:
        await asyncio.sleep(3.0)
        return verdict if text == words else "ignore"

    pressed, kinds = asyncio.run(
        say_before_send(
            monkeypatch,
            recognizer(words, said_s, first_half),
            said_s,
            0.26,
            judge,
            "key Enter",
            "message",
        )
    )
    assert pressed == [] and "stopped" in kinds


@pytest.mark.parametrize("words", [words for words in SAID if SAID[words][2] == "stop"])
def test_enter_in_a_form_that_names_no_method_waits_for_the_verdict_like_a_send(
    monkeypatch: pytest.MonkeyPatch, words: str
) -> None:
    """A chat box is often a form without a method. Taken for a search, its Enter went out before a late stop."""
    said_s, first_half, verdict = SAID[words]

    async def judge(http, url, model, text, *context, **options) -> str:
        await asyncio.sleep(3.0)
        return verdict if text == words else "ignore"

    pressed, kinds = asyncio.run(
        say_before_send(
            monkeypatch,
            recognizer(words, said_s, first_half),
            said_s,
            0.26,
            judge,
            "key Enter",
            "name",
        )
    )
    assert pressed == [] and "stopped" in kinds


@pytest.mark.parametrize("verdict", ["stop", "ignore"])
def test_a_part_whose_transcript_fails_is_judged_by_what_was_read_of_it(
    monkeypatch: pytest.MonkeyPatch, verdict: str
) -> None:
    """A recognizer too slow for all of a part ended the task, although no verdict had called the words a stop."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            judged = []

            async def transcribe(audio: bytes, **options: str) -> str:
                if options.get("sample") == "partial_asr_ms":
                    return "that is enough"
                else:
                    raise httpx.ReadTimeout("no answer")

            async def judge(http, url, model, text, *context, **options) -> str:
                judged.append(text)
                return verdict

            async def reply(prompt: str, step: int) -> str:
                if step == 2:
                    await begin_talking(gateway)
                    await keep_talking(gateway, seconds=2.0)
                    await finish_talking(gateway)
                    await until(lambda: judged)
                else:
                    pass
                return tick(step) if step <= 3 else "done"

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="stop")
            )
            gateway.start_text("check three", 0)
            await until(lambda: client.of("stopped") or client.of("done"))
            assert judged == ["that is enough"]
            assert bool(client.of("stopped")) == (verdict == "stop")
            assert not asked_to_resume(client) and not client.of("error")

    asyncio.run(run())


def test_no_transcript_of_first_words_is_cancelled_or_doubled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every short pause cancelled the request, which the recognizer still worked off before the whole part."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            running, most, cancelled = [], [0], []

            async def transcribe(audio: bytes, **options: str) -> str:
                if options.get("sample") != "partial_asr_ms":
                    return SIDE_TALK
                else:
                    pass
                running.append(audio)
                most[0] = max(most[0], len(running))
                try:
                    await asyncio.sleep(1.0)
                except asyncio.CancelledError:
                    cancelled.append(audio)
                    raise
                finally:
                    running.pop()
                return SIDE_TALK

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply, {SIDE_TALK: "ignore"})
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            for _ in range(4):
                await feed(gateway, LOUD, 0.8, CHUNK_S)
                await feed(gateway, QUIET, 0.3, CHUNK_S)
            await until(lambda: not running)
            assert most == [1] and not cancelled

    asyncio.run(run())


@pytest.mark.parametrize("words", ["停", "先别发"])
def test_a_stop_does_not_wait_for_the_verdict_on_the_talk_before_it(
    monkeypatch: pytest.MonkeyPatch, words: str
) -> None:
    """Said right after a sentence of side talk, a stop acted 3 to 5 s late: it waited for the verdict on that talk."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):

            async def transcribe(audio: bytes, **options: str) -> str:
                return SIDE_TALK if len(audio) / 2 / speech.MIC_RATE > 1.5 else words

            async def judge(http, url, model, text, *context, **options) -> str:
                if text == SIDE_TALK:
                    await asyncio.sleep(4.0)
                    return "ignore"
                else:
                    return "stop"

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            await feed(gateway, LOUD, 2.0, CHUNK_S)
            await feed(gateway, QUIET, 0.8, CHUNK_S)
            await feed(gateway, LOUD, 0.4, CHUNK_S)
            said = time.monotonic()
            talk = asyncio.create_task(feed(gateway, QUIET, 1.5, CHUNK_S))
            await until(lambda: client.of("stopped"))
            print(f"STOPAHEAD {words} {time.monotonic() - said:.2f}")
            assert time.monotonic() - said < 1.2
            await talk

    asyncio.run(run())


@pytest.mark.parametrize(
    ("is_cut", "first", "words", "alone", "joined", "is_held"),
    [
        (False, SIDE_TALK, "等等，不对", "change", "unsure", True),
        (True, SIDE_TALK, "等等，不对", "change", "unsure", True),
        (True, f"{SIDE_TALK}. 收", "件人是 Bob。", "ignore", "unsure", True),
        # Talk that goes on after words read as unsure, and is talk with them, ends their hold.
        (
            True,
            "so that is settled. change it to three,",
            "ok",
            "ignore",
            "ignore",
            False,
        ),
    ],
)
def test_a_send_is_held_when_the_readings_of_the_words_before_it_disagree(
    monkeypatch: pytest.MonkeyPatch,
    is_cut: bool,
    first: str,
    words: str,
    alone: str,
    joined: str,
    is_held: bool,
) -> None:
    """ "等等，不对" right after side talk got an ignore with it, and the form went out."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            finals = []

            async def transcribe(audio: bytes, **options: str) -> str:
                if options:
                    return SIDE_TALK
                else:
                    finals.append(len(audio) / 2 / speech.MIC_RATE > 3)
                if len(finals) > (2 if is_cut else 1):
                    # A second reading of words that are known gave none, and that let the Send go.
                    return ""
                elif is_cut and finals[-1]:
                    return first
                elif is_cut:
                    return words
                else:
                    return f"{first}. {words}"

            async def judge(http, url, model, text, *context, **options) -> str:
                # "unsure" is what judge_for_task makes of an ignore for all of it and a change for its last sentence.
                if text == words:
                    return alone
                elif text in (f"{first}. {words}", f"{first} {words}"):
                    return joined
                elif text.endswith("three,"):
                    return "unsure"
                else:
                    return "ignore"

            async def reply(prompt: str, step: int) -> str:
                if step == 1:
                    await feed(gateway, LOUD, speech.SEGMENT_FROM_S + 0.4, 0)
                    await feed(gateway, QUIET, 0.3, CHUNK_S)
                    await feed(gateway, LOUD, 0.8, CHUNK_S)
                    reply.talk = asyncio.create_task(feed(gateway, QUIET, 1.0, CHUNK_S))
                    return SEND
                else:
                    return "done"

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            if is_cut:
                pass
            else:
                patch_all(monkeypatch, "session", "SEGMENT_FROM_S", 60.0)
            gateway.start_text("send it", 0)
            if is_held:
                await until(lambda: asked_to_resume(client))
                await reply.talk
                assert await page.evaluate("presses") == []
                assert not client.of("stopped") and len(client.of("task")) == 1
                (question,) = asked_to_resume(client)
                await gateway.answer_question(question["id"], "yes")
            else:
                pass
            await until(lambda: client.of("done"))
            assert await page.evaluate("presses") == ["send"]
            assert len(asked_to_resume(client)) == is_held

    asyncio.run(run())


@pytest.mark.parametrize(
    ("first", "words", "sentence"),
    [
        (f"{SIDE_TALK}. 收", "件人是 Bob。", "收 件人是 Bob。"),
        ("the numbers are from last week. wait,", "send it", "wait, send it"),
    ],
)
def test_new_words_are_read_from_the_start_of_their_sentence(
    monkeypatch: pytest.MonkeyPatch, first: str, words: str, sentence: str
) -> None:
    """A pause inside "收件人是 Bob。" left "件人是 Bob。" to be read alone, an ignore, and the form went out."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            asked = []

            async def transcribe(audio: bytes, **options: str) -> str:
                if options:
                    return SIDE_TALK
                elif len(audio) / 2 / speech.MIC_RATE > 3:
                    return first
                else:
                    return words

            async def judge(http, url, model, text, *context, **options) -> str:
                asked.append(text)
                return "ignore" if text in (first, words) else "change"

            async def reply(prompt: str, step: int) -> str:
                if step == 1 and not asked:
                    await feed(gateway, LOUD, speech.SEGMENT_FROM_S + 0.4, 0)
                    await feed(gateway, QUIET, 0.3, CHUNK_S)
                    await feed(gateway, LOUD, 0.8, CHUNK_S)
                    reply.talk = asyncio.create_task(feed(gateway, QUIET, 1.0, CHUNK_S))
                    return SEND
                else:
                    return "done"

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("send it", 0)
            await until(lambda: len(client.of("task")) == 2)
            await reply.talk
            await until(lambda: client.of("done"))
            assert sentence in asked and words not in asked
            assert await page.evaluate("presses") == []

    asyncio.run(run())


@pytest.mark.parametrize(
    ("words", "verdict", "is_asked", "goes_on", "begun_s", "read_s", "line"),
    [
        ("Just cancel it.", "ignore", False, False, 1.0, 1.5, SIDE_TALK),
        # While the task waits for an answer, talk stops it no more easily than while it runs.
        ("Just cancel it.", "ignore", True, False, 1.0, 1.5, SIDE_TALK),
        # The 5 s run to the first sound of the words: read 9 s after the talk, a long part had lost the line.
        ("Just cancel it.", "ignore", False, False, 1.0, 9.0, SIDE_TALK),
        ("Just cancel it.", "ignore", False, False, 6.0, 6.5, None),
        ("Just cancel it.", "ignore", False, True, 7.0, 12.0, SIDE_TALK),
        ("Just cancel it.", "unsure", False, False, 1.0, 1.5, None),
        ("停一下", "ignore", False, False, 1.0, 1.5, None),
        ("停一下", "ignore", False, True, 1.0, 1.5, None),
    ],
)
def test_words_soon_after_talk_are_read_as_going_on_from_it(
    monkeypatch: pytest.MonkeyPatch,
    words: str,
    verdict: str,
    is_asked: bool,
    goes_on: bool,
    begun_s: float,
    read_s: float,
    line: str | None,
) -> None:
    """ "Just cancel it." in a meeting came as a part of its own, read as a stop, and ended the task."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            lines = []

            async def judge(http, url, model, text, *context, **options) -> str:
                lines.append(options.get("talk_before"))
                assert options.get("resume_question", False) == is_asked
                return verdict if text == SIDE_TALK else "ignore"

            monkeypatch.setattr(routing, "judge_for_task", judge)
            final, clock, before = asyncio.Event(), time.monotonic(), None
            final.set()
            for text in (SIDE_TALK, words):
                before = speech.Heard(
                    progress=None,
                    confirmation_id=0,
                    question_id=None,
                    conversation_generation=0,
                    lead=0,
                    caption=None,
                    before=before if goes_on else None,
                    text=text,
                    job=asyncio.current_task(),
                    begun=clock if text == SIDE_TALK else clock + begun_s,
                )
                gateway.routed = before
                if text == words:
                    monkeypatch.setattr(time, "monotonic", lambda: clock + read_s)
                else:
                    pass
                await gateway.route_during_task(
                    f"{SIDE_TALK} {words}" if goes_on and text == words else text,
                    asyncio.current_task(),
                    final,
                    resume_question=is_asked,
                )
            assert lines[-1] == line and not any(lines[:-1])

    asyncio.run(run())


def test_a_last_sentence_alone_is_read_without_the_talk_before_the_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A part of two sentences after talk: every request had that talk, and a correction at its end was ignored."""
    asked = []

    async def ask_about_task(http, url, model, prompt, heard, *context, **options):
        asked.append(heard)
        is_alone = heard == 'Heard now: "No, that\'s wrong"'
        return "change" if is_alone else "ignore", [{"finish_reason": "stop"}]

    monkeypatch.setattr(router, "ask_about_task", ask_about_task)
    verdict = asyncio.run(
        router.judge_for_task(
            None,
            "",
            "",
            "It is hot in here. No, that's wrong",
            [],
            [],
            "",
            "",
            talk_before=SIDE_TALK,
        )
    )
    assert verdict == "unsure"
    assert sum(SIDE_TALK in heard for heard in asked) == 2


def test_a_part_that_goes_on_is_not_read_as_going_on_from_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pause in a sentence of talk got an ignore, the part went on to "等等，不对", and the form was sent."""
    begun, whole = (
        "上周的压测结果出来了，",
        "上周的压测结果出来了，吞吐比上个版本高了百分之十五左右。 等等，不对",
    )

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            lines = []

            async def judge(http, url, model, text, *context, **options) -> str:
                lines.append(options.get("talk_before"))
                return "ignore"

            monkeypatch.setattr(routing, "judge_for_task", judge)
            final = asyncio.Event()
            final.set()
            part = speech.Heard(
                progress=None,
                confirmation_id=0,
                question_id=None,
                conversation_generation=0,
                lead=0,
                caption=None,
                before=None,
                job=asyncio.current_task(),
            )
            gateway.routed = part
            for text in (begun, whole):
                part.text = text
                await gateway.route_during_task(text, asyncio.current_task(), final)
            assert lines == [None, None]

    asyncio.run(run())


def test_a_part_judged_at_a_pause_is_not_the_talk_before_its_own_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spoken: the job begun at the pause got an ignore, and the job for all of the part read it after itself."""
    begun, whole = "the numbers are in,", "the numbers are in, up by a tenth. Wait, no"

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            asked = []

            async def transcribe(audio: bytes, **options: str) -> str:
                if options:
                    return SIDE_TALK
                elif len(audio) / 2 / speech.MIC_RATE < 1.6:
                    return begun
                else:
                    return whole

            async def judge(http, url, model, text, *context, **options) -> str:
                asked.append((text, options.get("talk_before")))
                return "ignore"

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            await feed(gateway, LOUD, 1.0, 0)
            await feed(gateway, QUIET, 0.4, 0.01)
            await until(lambda: asked)
            await feed(gateway, LOUD, 1.2, 0.01)
            await finish_talking(gateway)
            await until(lambda: len(asked) == 2)
            assert asked == [(begun, None), (whole, None)]

    asyncio.run(run())


def test_new_words_of_a_part_that_goes_on_are_read_after_the_talk_before_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A colleague's "改标题。SGLive现在用的是Kimi…" after a pause changed the task, read with and without the words before."""
    talk, words = (
        "我们这个 SG Live 也可以帮你发邮件。",
        "改标题。SGLive现在用的是Kimi，也可以换成Qwen。",
    )

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            asked = []

            async def judge(http, url, model, text, *context, **options) -> str:
                asked.append((text, options.get("talk_before")))
                return "ignore" if text == talk or options else "change"

            monkeypatch.setattr(routing, "judge_for_task", judge)
            final, before = asyncio.Event(), None
            final.set()
            for text in (talk, words):
                before = speech.Heard(
                    progress=None,
                    confirmation_id=0,
                    question_id=None,
                    conversation_generation=0,
                    lead=0,
                    caption=None,
                    before=before,
                    text=text,
                    job=asyncio.current_task(),
                )
                gateway.routed = before
                route = await gateway.route_during_task(
                    text if text == talk else f"{talk} {words}",
                    asyncio.current_task(),
                    final,
                )
            assert asked[1:] == [(f"{talk} {words}", None), (words, talk)]
            assert route == {"action": "ignore"}

    asyncio.run(run())


def test_a_stop_in_the_new_words_does_not_wait_for_the_joined_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two readings of a part that goes on were awaited together, so a joined reading that hung lost the stop."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            left = []

            async def judge(http, url, model, text, *context, **options) -> str:
                if text == "stop it":
                    return "stop"
                else:
                    try:
                        await asyncio.Event().wait()
                    finally:
                        left.append(text)

            monkeypatch.setattr(routing, "judge_for_task", judge)
            final, before = asyncio.Event(), None
            final.set()
            for text in (SIDE_TALK, "stop it"):
                before = speech.Heard(
                    progress=None,
                    confirmation_id=0,
                    question_id=None,
                    conversation_generation=0,
                    lead=0,
                    caption=None,
                    before=before,
                    text=text,
                    job=asyncio.current_task(),
                )
            gateway.routed = before
            async with asyncio.timeout(2):
                route = await gateway.route_during_task(
                    f"{SIDE_TALK} stop it", asyncio.current_task(), final
                )
            assert route == {"action": "stop"}
            # The joined reading was cancelled, not left running.
            assert left == [f"{SIDE_TALK} stop it"]

    asyncio.run(run())


def test_a_stop_after_a_pause_is_not_judged_by_the_words_before_the_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ "hey there", a pause, "stop the task": the reading of the first half stood for the part, and the stop was lost."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):

            async def transcribe(audio: bytes, **options: str) -> str:
                seconds = len(audio) / 2 / speech.MIC_RATE
                if options or seconds > 6:
                    return SIDE_TALK
                elif seconds < 1.0:
                    return "hey there"
                else:
                    # The reading of all of the part is still out when the part gets its turn.
                    await asyncio.sleep(1.2)
                    return "hey there. stop the task"

            async def judge(http, url, model, text, *context, **options) -> str:
                if text == SIDE_TALK:
                    # Out in both pauses and back when the part ends, so that its job begins at once.
                    await asyncio.sleep(1.55)
                    return "ignore"
                else:
                    return "stop" if "stop the task" in text else "ignore"

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            # Talk without a pause is cut, and its verdict is still out in the pauses of what follows.
            await feed(gateway, LOUD, speech.SEGMENT_S + 0.2, 0)
            # Short, so that the steady sound of the test does not fill the window that measures the noise.
            await feed(gateway, LOUD, 0.4, CHUNK_S)
            await feed(gateway, QUIET, 0.26, CHUNK_S)
            await feed(gateway, LOUD, 0.4, CHUNK_S)
            await feed(gateway, QUIET, 1.0, CHUNK_S)
            await until(lambda: client.of("stopped"))
            assert not [
                event for event in client.of("ignored") if "hey" in event["text"]
            ]

    asyncio.run(run())


def test_each_sentence_keeps_its_own_line_when_it_is_judged_late(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two sentences, the first judged after the second began: both wrote the line of the second."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            heard = []

            async def transcribe(audio: bytes, **options: str) -> str:
                heard.append("查下明天的天气" if not heard else "打开日历")
                words = heard[-1]
                # The first transcript comes when the second sentence has begun.
                await asyncio.sleep(0.5 if words == "查下明天的天气" else 0)
                return words

            async def judge(http, url, model, text, *context, **options) -> str:
                return "ignore"

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            await hear(gateway)
            await asyncio.sleep(0.2)
            await hear(gateway)
            await until(lambda: len(client.of("ignored")) == 2)
            lines = {
                event["text"]: event["caption_id"]
                for event in client.of("user_text")
                if not event["partial"] and "caption_id" in event
            }
            assert list(lines) == ["查下明天的天气", "打开日历"]
            assert lines["查下明天的天气"] < lines["打开日历"]

    asyncio.run(run())


@pytest.mark.parametrize("check_s", [3.0, 6.0])
def test_a_part_read_ahead_is_judged_without_waiting_for_its_stop_check(
    monkeypatch: pytest.MonkeyPatch, check_s: float
) -> None:
    """The part's own job waited for the check of its words for a stop: a router round trip, or no verdict at all."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            finals, asked = [], []

            async def transcribe(audio: bytes, **options: str) -> str:
                if options:
                    return SIDE_TALK
                else:
                    finals.append("first" if not finals else "second")
                    return finals[-1]

            async def judge(http, url, model, text, *context, **options) -> str:
                asked.append((text, time.monotonic()))
                if text == "first":
                    await asyncio.sleep(0.5)
                elif [words for words, _ in asked].count("second") == 1:
                    await asyncio.sleep(check_s)
                else:
                    pass
                return "ignore"

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            await hear(gateway)
            await until(lambda: asked)
            await hear(gateway)
            await until(
                lambda: "second" in [event["text"] for event in client.of("ignored")]
            )
            checked, judged = [at for words, at in asked if words == "second"]
            assert judged - checked < 1.5 and finals == ["first", "second"]
            assert not [
                e for e in client.of("ignored") if e.get("reason") == "not_heard"
            ]

    asyncio.run(run())


def test_dropping_the_speech_leaves_a_part_that_is_over_its_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Typing drops the speech. The job of a finished part awaited the transcript read ahead and ended without a verdict."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            finals = []

            async def transcribe(audio: bytes, **options: str) -> str:
                if options:
                    return SIDE_TALK
                else:
                    finals.append("first" if not finals else "second")
                    await asyncio.sleep(0 if finals[-1] == "first" else 1.0)
                    return finals[-1]

            async def judge(http, url, model, text, *context, **options) -> str:
                await asyncio.sleep(0.3 if text == "first" else 0)
                return "stop" if text == "second" else "ignore"

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            await hear(gateway)
            await until(lambda: finals)
            await hear(gateway)
            part = gateway.hearing
            await until(lambda: part.job is not None)
            assert part.ahead is not None and not part.ahead.done()
            gateway.drop_speech()
            await until(lambda: client.of("stopped"))
            assert finals == ["first", "second"]

    asyncio.run(run())


@pytest.mark.parametrize("is_judging", [False, True])
@pytest.mark.parametrize("pause", [3, 4, 5, 6, 7, 9])
def test_the_chunks_before_a_word_are_in_one_part(
    monkeypatch: pytest.MonkeyPatch, pause: int, is_judging: bool
) -> None:
    """The quiet chunks after the pause in which a part's job began were in no part: a soft "Stop" lost its start."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            # The audio that the last job of each part got, or that was read ahead for it.
            parts: dict[int, tuple[speech.Heard, bytes]] = {}
            ahead: dict[int, bytes] = {}
            hear_part, read_ahead = gateway.hear, gateway.read_ahead

            async def judge(http, url, model, text, *context, **options) -> str:
                await asyncio.sleep(2.5 if is_judging and text == "first" else 0)
                return "ignore"

            async def transcribe(audio: bytes, **options: str) -> str:
                return "first" if len(audio) < speech.MIC_RATE * 2 else "talk"

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            def chunk(sample: int) -> bytes:
                return array("h", [sample] * int(speech.MIC_RATE * CHUNK_S)).tobytes()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )

            def hear_and_note(part: speech.Heard, final: asyncio.Event) -> None:
                parts[id(part)] = part, ahead[id(part)] if part.ahead else part.audio
                hear_part(part, final)

            async def read_and_note(audio: bytes) -> str:
                ahead[id(gateway.hearing)] = audio
                return await read_ahead(audio)

            monkeypatch.setattr(gateway, "hear", hear_and_note)
            monkeypatch.setattr(gateway, "read_ahead", read_and_note)
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            # With is_judging the verdict on these words is out while the next ones are said, so those are read ahead.
            await hear(gateway)
            # Every chunk has its own sample value: loud ones above 20000, quiet ones far below the threshold.
            sound = [20001 + at for at in range(32)]
            sound += [1 + at for at in range(pause)]
            word = [20100 + at for at in range(3)]
            for sample in sound + word + [0] * 7:
                await gateway.on_mic(chunk(sample))
                await asyncio.sleep(0.01)
            await until(lambda: not gateway.heard and gateway.pending is None)
            held = Counter(
                sample
                for _, audio in parts.values()
                for sample in array("h", audio)[:: len(chunk(0)) // 2]
                if sample in sound + word
            )
            assert max(held.values()) == 1
            assert all(held[sample] == 1 for sample in sound[-2:] + word), held

    asyncio.run(run())


@pytest.mark.parametrize("scene", ["stopped", "older ignored", "newer ignored"])
def test_a_hold_by_the_words_of_one_part_is_not_ended_by_another_part(
    monkeypatch: pytest.MonkeyPatch, scene: str
) -> None:
    """The hold had one owner. "停" of a task that was stopped, read late, took it from the "stop" said to the next
    task and let it go on its own ignore, and so did an older or a newer part of the same task: the click went out.
    """

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            late, judged, partials = asyncio.Event(), asyncio.Event(), []

            async def transcribe(audio: bytes, **options: str) -> str:
                if options and not partials:
                    return ""
                elif options:
                    partials.append("stop")
                    is_talk = scene == "newer ignored" and len(partials) > 2
                    return "stop by the shop" if is_talk else "stop"
                elif len(audio) / 2 / speech.MIC_RATE > 1.5:
                    return SIDE_TALK
                else:
                    # The older part is read ahead while the talk before it is judged.
                    await (
                        asyncio.sleep(0) if scene == "newer ignored" else late.wait()
                    )
                    return "停"

            async def judge(http, url, model, text, *context, **options) -> str:
                if text == SIDE_TALK:
                    await judged.wait()
                elif scene == "newer ignored":
                    await asyncio.Event().wait()
                else:
                    pass
                return "ignore"

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check all", 0)
            await until(lambda: gateway.locked_task() is not None)
            await feed(gateway, LOUD, 2.0, CHUNK_S)
            await feed(gateway, QUIET, 0.8, CHUNK_S)
            await feed(gateway, LOUD, 0.4, CHUNK_S)
            await feed(gateway, QUIET, 0.8, CHUNK_S)
            assert len(gateway.heard) == 1
            if scene == "stopped":
                await gateway.stop("button")
                gateway.start_text("check all again", 0)
                await until(lambda: gateway.locked_task() is not None)
            else:
                pass
            partials.append("")
            await feed(gateway, LOUD, 2.4, CHUNK_S)
            may_act = gateway.executor.may_act
            assert not may_act.is_set()
            late.set()
            judged.set()
            await asyncio.sleep(0.5)
            # The words that hold the task are still being said.
            assert gateway.speech and not may_act.is_set()
            assert not client.of("stopped") or scene == "stopped"

    asyncio.run(run())


def test_an_answer_to_a_question_does_not_end_the_hold_of_a_stop_that_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A question, then "停" and "等等" that both held the task. "等等" took the hold over and gave it up on its
    ignore, so the answer to the question let the click go while "停" still waited for its verdict.
    """

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said = ["小助手，一加一？", "停", "等等"]
            blocked, ignored, asked = asyncio.Event(), asyncio.Event(), asyncio.Event()

            async def transcribe(audio: bytes, **options: str) -> str:
                return "" if options else said.pop(0)

            async def judge(http, url, model, text, *context, **options) -> str:
                if text == "等等":
                    await ignored.wait()
                    return "ignore"
                else:
                    await (asked if "？" in text else asyncio.Event()).wait()
                    return "other"

            async def reply(prompt: str, step: int) -> str:
                await (blocked if step == 1 else asyncio.Event()).wait()
                return tick(step)

            async def answer(*args, **options) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(routing, "answer_side_question", answer)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check one", 0)
            await until(lambda: gateway.locked_task() is not None)
            may_act = gateway.executor.may_act
            for _ in said[:]:
                await feed(gateway, LOUD, 0.4, CHUNK_S)
                await feed(gateway, QUIET, 0.8, CHUNK_S)
            await until(lambda: not said and not may_act.is_set())
            assert len(gateway.heard) == 2
            # The click is decided and waits for the hold to end.
            blocked.set()
            await asyncio.sleep(0.3)
            ignored.set()
            await asyncio.sleep(0.2)
            asked.set()
            await asyncio.sleep(0.5)
            assert await ticked(page) == [] and not may_act.is_set()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("line", "focus"),
    [
        (SEND, ""),
        ("key Enter", "message"),
        ("click 600 700 Next", ""),
        ("ask click 600 700 Next", ""),
    ],
)
def test_a_stop_that_begins_after_the_check_of_a_send_keeps_it_back(
    monkeypatch: pytest.MonkeyPatch, line: str, focus: str
) -> None:
    """A stop during the last page read came too late for Send, Enter and a POST button named Next."""
    words = "停"
    said_s, first_half, verdict = SAID[words]

    async def run() -> None:
        markup = LIST_PAGE.replace(">Save<", ">Next<")
        async with session(markup) as (gateway, client, page):
            talks = []
            allowed = Executor.allowed
            if focus:
                await page.focus(f"#{focus}")
            else:
                pass

            async def say() -> None:
                await feed(gateway, LOUD, said_s - CHUNK_S, CHUNK_S)
                await feed(gateway, QUIET, 1.0, CHUNK_S)

            async def allowed_then_words(self, action: dict, *args, **options) -> bool:
                is_allowed = await allowed(self, action, *args, **options)
                if not talks:
                    await gateway.on_mic(LOUD)
                    talks.append(asyncio.create_task(say()))
                else:
                    pass
                return is_allowed

            async def judge(http, url, model, text, *context, **options) -> str:
                return verdict if text == words else "ignore"

            async def reply(prompt: str, step: int) -> str:
                return line

            gateway.transcribe = recognizer(words, said_s, first_half)
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(first_words, "judge_for_task", judge)
            monkeypatch.setattr(Executor, "allowed", allowed_then_words)
            gateway.start_text("send it", 0)
            await until(lambda: client.of("stopped") or client.of("done"))
            await talks[0]
            assert await page.evaluate("presses") == [] and client.of("stopped")

    asyncio.run(run())


def test_a_stop_that_begins_while_a_send_waits_for_talk_keeps_it_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Send waited for the verdict on talk. "停" began in that time and the press went out 0.33 s after its first sound."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            finals = []

            async def transcribe(audio: bytes, **options: str) -> str:
                if options:
                    return SIDE_TALK
                else:
                    finals.append(audio)
                    return SIDE_TALK if len(finals) == 1 else "停"

            async def judge(http, url, model, text, *context, **options) -> str:
                # The stop begins 0.1 s before the verdict on the talk and has one chunk by then.
                await asyncio.sleep(1.0)
                return "stop" if text == "停" else "ignore"

            async def say() -> None:
                await feed(gateway, QUIET, 1.1, CHUNK_S)
                await feed(gateway, LOUD, 0.4, CHUNK_S)
                await feed(gateway, QUIET, 1.0, CHUNK_S)

            async def reply(prompt: str, step: int) -> str:
                if step == 1:
                    await feed(gateway, LOUD, 0.5, CHUNK_S)
                    reply.talk = asyncio.create_task(say())
                    return SEND
                else:
                    return "done"

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("send it", 0)
            await until(lambda: client.of("stopped") or client.of("done"))
            await reply.talk
            assert await page.evaluate("presses") == [] and client.of("stopped")

    asyncio.run(run())


def test_talk_that_begins_after_the_check_of_a_confirmed_send_does_not_repeat_the_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The step waits for the verdict on the talk and then goes on: no second question and no failure for the model."""

    async def run() -> None:
        async with session(ORDER_PAGE, [True]) as (gateway, client, page):
            talks, prompts, judged = [], [], []
            allowed = Executor.allowed

            async def say() -> None:
                await feed(gateway, LOUD, 0.6, CHUNK_S)
                await feed(gateway, QUIET, 1.0, CHUNK_S)

            async def allowed_then_talk(self, action: dict, *args, **options) -> bool:
                is_allowed = await allowed(self, action, *args, **options)
                if not talks:
                    # As when the last read of the page takes 50 ms: the first sound is in before the press.
                    talks.append(asyncio.create_task(say()))
                    await asyncio.sleep(0.05)
                else:
                    pass
                return is_allowed

            async def judge(http, url, model, text, *context, **options) -> str:
                await asyncio.sleep(0.3)
                judged.append(time.time() * 1000)
                return "ignore"

            async def reply(prompt: str, step: int) -> str:
                prompts.append(prompt)
                return "click 300 300 Submit order" if step == 1 else "done"

            await page.evaluate(
                "window.orders=[];order.addEventListener('click',()=>orders.push(Date.now()))"
            )
            gateway.transcribe = AsyncMock(return_value=SIDE_TALK)
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            monkeypatch.setattr(Executor, "allowed", allowed_then_talk)
            gateway.start_text("submit the order", 0)
            await until(lambda: client.of("done"))
            await talks[0]
            [ordered] = await page.evaluate("orders")
            assert judged and ordered >= judged[0]
            assert len(client.of("confirm_request")) == 1 and len(prompts) == 2
            assert not any(
                "FAILED" in prompt or "SKIPPED" in prompt for prompt in prompts
            )
            assert not client.of("stopped")

    asyncio.run(run())


@pytest.mark.parametrize("seed", range(10))
def test_talk_without_a_pause_lets_a_confirmed_send_go_out_in_bounded_time(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """Somebody talks through all of the step. It waits for the part being said when it is checked, and at most once more."""

    async def run() -> None:
        async with session(ORDER_PAGE, [True]) as (gateway, client, page):
            decided, late, prompts = [], [], []
            hear_late_words = Executor.hear_late_words
            soft = array("h", [3000] * int(speech.MIC_RATE * CHUNK_S)).tobytes()

            async def talk() -> None:
                # Not one level all the time, which the measure of the noise would take for noise.
                while True:
                    await feed(gateway, LOUD, 0.9, CHUNK_S)
                    await feed(gateway, soft, 0.1, CHUNK_S)

            async def hear_late_and_count(self) -> bool:
                began = time.monotonic()
                waited = await hear_late_words(self)
                late.extend([time.monotonic() - began] * waited)
                return waited

            async def reply(prompt: str, step: int) -> str:
                prompts.append(prompt)
                if step == 1:
                    await asyncio.sleep(random.Random(seed).uniform(0.5, 7.5))
                    decided.append(time.time() * 1000)
                    return "click 300 300 Submit order"
                else:
                    return "done"

            await page.evaluate(
                "window.orders=[];order.addEventListener('click',()=>orders.push(Date.now()))"
            )
            gateway.transcribe = AsyncMock(return_value=SIDE_TALK)
            script_models(monkeypatch, reply)
            monkeypatch.setattr(
                routing, "judge_for_task", AsyncMock(return_value="ignore")
            )
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            monkeypatch.setattr(Executor, "hear_late_words", hear_late_and_count)
            gateway.start_text("submit the order", 0)
            await until(lambda: gateway.locked_task() is not None)
            talking = asyncio.create_task(talk())
            async with asyncio.timeout(40):
                while not client.of("done"):
                    await asyncio.sleep(0.02)
            talking.cancel()
            [ordered] = await page.evaluate("orders")
            took_s = (ordered - decided[0]) / 1000
            print(
                f"CONT seed={seed} late_waits={len(late)} late_s={sum(late):.2f} took_s={took_s:.2f}"
            )
            assert not late and took_s < speech.SEGMENT_S + speech.HEARD_LIMIT_S
            assert len(client.of("confirm_request")) == 1 and len(prompts) == 2
            assert not any(
                "FAILED" in prompt or "SKIPPED" in prompt for prompt in prompts
            )

    asyncio.run(run())


@pytest.mark.parametrize("step", [tick(1), SEND])
@pytest.mark.parametrize(
    ("early", "first", "whole", "is_unsure"),
    [
        (["stop"], "等等，不对。", "等等，不对。", True),
        (["change"], "等等，不对", "等等，不对。", True),
        (["ignore"], "等等，不对。", "等等，不对。", False),
        # A later ignore of the same part clears no order: stop, ignore, ignore sent the form without asking.
        (["stop", "ignore"], "那个方案我们再想想吧", "那个方案我们再想想吧", True),
        (["change", "ignore"], "等等，不对", "等等，不对。", True),
        (["change", "stop"], "等等，不对", "等等，不对。", True),
        # A stop may be lost: the whole part had no "停".
        (["stop"], "停，G。", "听到了吗，G。", True),
        # The beginning of a longer sentence is no reading of it: this change kept a task waiting 130 s for an answer.
        (
            ["change"],
            "你要是想让它改成发",
            "你要是想让它改成发给别人，直接跟它说就行。",
            False,
        ),
        (["change", "ignore"], "改成发", "那个方案我们再想想吧", False),
    ],
)
def test_a_send_is_held_when_the_first_words_of_a_part_were_an_order_and_all_of_it_is_not(
    monkeypatch: pytest.MonkeyPatch,
    early: list[str],
    first: str,
    whole: str,
    is_unsure: bool,
    step: str,
) -> None:
    """ "等等，不对。" was a change as first words and an ignore as the whole part, 2 s apart, and the form was sent."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):

            async def transcribe(audio: bytes, **options: str) -> str:
                return first if options else whole

            async def reply(prompt: str, step_number: int) -> str:
                if step_number == 1:
                    await feed(gateway, LOUD, 2.4, CHUNK_S)
                    assert given[: len(early)] == early
                    reply.talk = asyncio.create_task(feed(gateway, QUIET, 1.0, CHUNK_S))
                    return step
                else:
                    return "done"

            async def judge_first_words(*args: object, **options: object) -> str:
                given.append(early[min(len(given), len(early) - 1)])
                return given[-1]

            given: list[str] = []
            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(
                routing, "judge_for_task", AsyncMock(return_value="ignore")
            )
            monkeypatch.setattr(first_words, "judge_for_task", judge_first_words)
            is_held = step == SEND and is_unsure
            gateway.start_text("go on", 0)
            if is_held:
                await until(lambda: asked_to_resume(client))
                await reply.talk
                assert await page.evaluate("presses") == []
                (question,) = asked_to_resume(client)
                await gateway.answer_question(question["id"], "yes")
            else:
                pass
            await until(lambda: client.of("done"))
            assert await page.evaluate("presses") == ["send"] * (step == SEND)
            assert await ticked(page) == [1] * (step != SEND)
            assert len(asked_to_resume(client)) == is_held
            assert not client.of("stopped") and len(client.of("task")) == 1

    asyncio.run(run())


ORDER = "等等，不对。"


async def judge_order_early(
    http, url, model, text: str, *rest: object, **options: object
) -> str:
    return "change" if text == ORDER else "ignore"


@pytest.mark.parametrize("later_s", [0.4, 1.0])
def test_talk_after_words_read_in_two_ways_does_not_let_a_send_go(
    monkeypatch: pytest.MonkeyPatch, later_s: float
) -> None:
    """ "等等，不对。" was unsure, "晚饭吃什么" 1 s later was talk, and the Send looked at the last part only."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said = [ORDER]

            async def reply(prompt: str, step_number: int) -> str:
                if step_number == 1:
                    await feed(gateway, LOUD, 1.0, CHUNK_S)
                    await feed(gateway, QUIET, later_s, CHUNK_S)
                    said[0] = "晚饭吃什么"
                    await feed(gateway, LOUD, 1.0, CHUNK_S)
                    await feed(gateway, QUIET, 1.0, CHUNK_S)
                    return SEND
                else:
                    return "done"

            gateway.transcribe = AsyncMock(side_effect=lambda audio, **options: said[0])
            script_models(monkeypatch, reply)
            monkeypatch.setattr(
                routing, "judge_for_task", AsyncMock(return_value="ignore")
            )
            monkeypatch.setattr(first_words, "judge_for_task", judge_order_early)
            gateway.start_text("go on", 0)
            await until(lambda: asked_to_resume(client) or client.of("done"))
            assert await page.evaluate("presses") == []
            assert len(asked_to_resume(client)) == 1 and not client.of("stopped")

    asyncio.run(run())


def test_words_read_in_two_ways_while_a_send_waits_for_talk_keep_it_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ "等等，不对。" began and ended while a Send waited for talk, was judged right after it, and the Send went out."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            finals: list[str] = []

            async def transcribe(audio: bytes, **options: str) -> str:
                if options:
                    return ORDER if finals else "晚饭吃什么"
                else:
                    finals.append("晚饭吃什么" if not finals else ORDER)
                    return finals[-1]

            async def judge(
                http, url, model, text: str, *rest: object, **options: object
            ) -> str:
                await asyncio.sleep(0 if ORDER in text else 2.5)
                return "ignore"

            async def say() -> None:
                await feed(gateway, QUIET, 1.0, CHUNK_S)
                await feed(gateway, LOUD, 0.8, CHUNK_S)
                await feed(gateway, QUIET, 2.0, CHUNK_S)

            async def reply(prompt: str, step_number: int) -> str:
                if step_number == 1:
                    await feed(gateway, LOUD, 1.0, CHUNK_S)
                    reply.talk = asyncio.create_task(say())
                    return SEND
                else:
                    return "done"

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(first_words, "judge_for_task", judge_order_early)
            gateway.start_text("go on", 0)
            await until(lambda: asked_to_resume(client) or client.of("done"))
            await reply.talk
            assert await page.evaluate("presses") == []
            assert len(asked_to_resume(client)) == 1 and not client.of("stopped")

    asyncio.run(run())


TALK = "晚饭吃什么"
RATE = speech.MIC_RATE * 2


async def say(gateway: Gateway, *seconds: float) -> None:
    """Sound and silence in turn."""
    for index, length_s in enumerate(seconds):
        await feed(gateway, QUIET if index % 2 else LOUD, length_s, CHUNK_S)


def a_send_after(
    monkeypatch: pytest.MonkeyPatch, talk, transcribe, early, final
) -> int:
    """How often the bar asked before a Send that followed the talk, which must not go out."""

    async def run() -> int:
        async with session(LIST_PAGE) as (gateway, client, page):

            async def reply(prompt: str, step_number: int) -> str:
                if step_number == 1:
                    await talk(gateway)
                    return SEND
                else:
                    return "done"

            async def hear(audio: bytes, **options: str) -> str:
                return transcribe(audio, bool(options))

            async def judge_early(http, url, model, text: str, *rest, **options) -> str:
                return early(text)

            async def judge(http, url, model, text: str, *rest, **options) -> str:
                verdict = final(text)
                return await verdict if asyncio.iscoroutine(verdict) else verdict

            gateway.transcribe = hear
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(first_words, "judge_for_task", judge_early)
            gateway.start_text("go on", 0)
            await until(
                lambda: asked_to_resume(client)
                or client.of("done")
                or client.of("stopped")
            )
            assert await page.evaluate("presses") == [] and not client.of("stopped")
            return len(asked_to_resume(client))

    return asyncio.run(run())


def test_a_stop_read_early_keeps_a_send_back_when_all_of_the_part_reads_as_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty transcript never reached the verdict on all of the part, and the Send went out."""
    asked = a_send_after(
        monkeypatch,
        lambda gateway: say(gateway, 1.0, 1.0),
        lambda audio, is_early: "先别把它发出去" if is_early else "",
        lambda text: "stop",
        lambda text: "ignore",
    )
    assert asked == 1


def test_a_stop_read_early_is_not_dropped_when_talk_goes_on_from_its_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop lost in a long part, 0.4 s of pause, then talk read on from it: the doubt was removed with the part."""
    finals: list[int] = []

    def transcribe(audio: bytes, is_early: bool) -> str:
        if is_early:
            return TALK if finals else "先别把它发出去"
        else:
            finals.append(1)
            return "我们那个会改到周三下午三点" if len(finals) == 1 else TALK

    asked = a_send_after(
        monkeypatch,
        lambda gateway: say(gateway, 3.4, 0.4, 1.0, 1.0),
        transcribe,
        lambda text: "stop" if "别" in text else "ignore",
        lambda text: "ignore",
    )
    assert asked == 1


def test_the_stop_of_a_job_that_more_words_cut_off_keeps_a_send_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job begun in a pause said stop, the sound went on, all of it was an ignore, and the Send went out."""
    asked = a_send_after(
        monkeypatch,
        lambda gateway: say(gateway, 0.5, 0.4, 1.0, 1.0),
        lambda audio, is_early: (
            TALK if is_early else "先别把它发出去" + TALK * (len(audio) >= 1.4 * RATE)
        ),
        lambda text: "ignore",
        lambda text: "ignore" if TALK in text else "stop",
    )
    assert asked == 1


def test_the_change_of_a_job_that_more_words_cut_off_clears_no_doubt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ "等等，不对。" was in doubt, then the job of "那改一下" said change, was cut off by more words, and cleared it."""
    is_later: list[int] = []

    def transcribe(audio: bytes, is_early: bool) -> str:
        if not is_later:
            return ORDER
        else:
            return "那改一下" + TALK * (len(audio) >= 1.4 * RATE)

    async def talk(gateway: Gateway) -> None:
        await say(gateway, 1.0, 1.0)
        is_later.append(1)
        await say(gateway, 0.5, 0.4, 1.0, 1.0)

    asked = a_send_after(
        monkeypatch,
        talk,
        transcribe,
        lambda text: "change" if text == ORDER else "ignore",
        lambda text: "change" if text == "那改一下" else "ignore",
    )
    assert asked == 1


def test_a_stop_read_early_does_not_age_while_its_part_is_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A part of 8 s and a verdict of 5 s outlast the limit, which also ran on while the Send itself waited."""

    async def slow(text: str) -> str:
        await asyncio.sleep(1.5)
        return "ignore"

    monkeypatch.setattr(speech, "DOUBT_S", 1.0)
    asked = a_send_after(
        monkeypatch,
        lambda gateway: say(gateway, 2.4, 0.7),
        lambda audio, is_early: "先别把它发出去" if len(audio) < 1.5 * RATE else TALK,
        lambda text: "ignore" if TALK in text else "stop",
        slow,
    )
    assert asked == 1


def test_a_task_that_is_over_leaves_no_words_in_doubt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Words nobody read have no limit, so those of a task that ended would hold the first Send of the next."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):

            async def reply(prompt: str, step_number: int) -> str:
                if step_number == 1:
                    await say(gateway, 1.0, 1.0)
                    doubted.extend(gateway.doubted)
                    return tick(1)
                else:
                    return "done"

            doubted: list[object] = []
            gateway.transcribe = AsyncMock(return_value=ORDER)
            script_models(monkeypatch, reply)
            monkeypatch.setattr(
                routing, "judge_for_task", AsyncMock(return_value="ignore")
            )
            monkeypatch.setattr(first_words, "judge_for_task", judge_order_early)
            gateway.start_text("go on", 0)
            await until(lambda: client.of("done"))
            await until(lambda: gateway.locked_task() is None)
            assert await ticked(page) == [1] and doubted and not gateway.doubted

    asyncio.run(run())


@pytest.mark.parametrize("words", ["停", "先别把它发出去"])
def test_the_stop_that_ended_a_task_does_not_hold_the_send_of_the_next(
    monkeypatch: pytest.MonkeyPatch, words: str
) -> None:
    """The words of the stop stayed in doubt, and the task typed 0.5 s later asked before its Send."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):

            async def judge(http, url, model, text: str, *rest, **options) -> str:
                await asyncio.sleep(0.1)
                return "stop"

            async def reply(prompt: str, step_number: int) -> str:
                if "second" in prompt:
                    replies.append(SEND if not replies else "done")
                    return replies[-1]
                else:
                    await say(gateway, 1.0, 1.0)
                    await asyncio.sleep(5)
                    return "done"

            replies: list[str] = []
            gateway.transcribe = AsyncMock(return_value=words)
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(first_words, "judge_for_task", judge)
            gateway.start_text("first", 0)
            await until(lambda: client.of("stopped"))
            await asyncio.sleep(0.5)
            gateway.start_text("second", 0)
            await until(lambda: asked_to_resume(client) or client.of("done"))
            assert await page.evaluate("presses") == ["send"]
            assert not asked_to_resume(client)

    asyncio.run(run())


@pytest.mark.parametrize("order_first", [True, False])
def test_two_readings_of_the_same_words_hold_a_send_in_either_order(
    monkeypatch: pytest.MonkeyPatch, order_first: bool
) -> None:
    """An ignore of "等等，不对。" and then a change of its first words, both before its end, let the form go."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            readings = {"change": asyncio.Event(), "ignore": asyncio.Event()}
            given: list[str] = []

            async def give(verdict: str, *after: str) -> str:
                for other in after:
                    await readings[other].wait()
                    await asyncio.sleep(0.02)
                given.append(verdict)
                readings[verdict].set()
                return verdict

            async def judge_first(*args: object, **options: object) -> str:
                return await give("change", *["ignore"] * (not order_first))

            async def judge_whole(*args: object, **options: object) -> str:
                return await give("ignore", *["change"] * order_first)

            async def reply(prompt: str, step_number: int) -> str:
                if step_number == 1:
                    await say(gateway, 1.0, 1.0)
                    return SEND
                else:
                    return "done"

            gateway.transcribe = AsyncMock(return_value=ORDER)
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge_whole)
            monkeypatch.setattr(first_words, "judge_for_task", judge_first)
            gateway.start_text("go on", 0)
            await until(lambda: asked_to_resume(client) or client.of("done"))
            assert given[:2] == (
                ["change", "ignore"] if order_first else ["ignore", "change"]
            )
            assert await page.evaluate("presses") == []
            assert len(asked_to_resume(client)) == 1 and not client.of("stopped")

    asyncio.run(run())


@pytest.mark.parametrize("late", ["stop", "ignore"])
@pytest.mark.parametrize("is_failed", [False, True])
def test_words_read_ahead_for_a_task_that_ended_do_not_touch_the_next(
    monkeypatch: pytest.MonkeyPatch, late: str, is_failed: bool
) -> None:
    """Its check for a stop came back after the task had ended, by Stop or by itself once the verdict on all of the part
    had failed, and held the Send of the next task."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            talk_judged, check_ends, first_ends = (asyncio.Event() for _ in range(3))
            checks: list[str] = []

            async def check(text: str, asked: str | None = None) -> str:
                checks.append(text)
                await check_ends.wait()
                return late

            async def judge(*args: object, **options: object) -> str:
                await talk_judged.wait()
                if gateway.routed.text == TALK:
                    return "ignore"
                elif is_failed:
                    raise httpx.ConnectError("no router")
                else:
                    await asyncio.Event().wait()

            async def reply(prompt: str, step_number: int) -> str:
                if "second" in prompt:
                    replies.append(SEND if not replies else "done")
                    return replies[-1]
                else:
                    said[0] = TALK
                    await say(gateway, 1.0, 1.0)
                    said[0] = "先别把它发出去"
                    await say(gateway, 1.0, 1.0)
                    await first_ends.wait()
                    return "done"

            said, replies = [TALK], []
            gateway.transcribe = AsyncMock(side_effect=lambda audio, **options: said[0])
            script_models(monkeypatch, reply)
            monkeypatch.setattr(gateway, "verdict_while_waiting", check)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("first", 0)
            await until(lambda: checks and gateway.heard)
            part = gateway.heard[0]
            talk_judged.set()
            await until(lambda: gateway.routed is part)
            if is_failed:
                await until(lambda: part.is_lost)
                first_ends.set()
                await until(lambda: client.of("done") and gateway.locked_task() is None)
            else:
                await gateway.stop("button", time.perf_counter())
            gateway.start_text("second", 0)
            await until(lambda: gateway.locked_task() is not None)
            check_ends.set()
            await until(
                lambda: asked_to_resume(client)
                or len(client.of("done")) == 1 + is_failed
            )
            assert await page.evaluate("presses") == ["send"]
            assert not asked_to_resume(client)

    asyncio.run(run())


class RouterThatRefuses:
    """Stands in for the HTTP client: refuses the first requests for their rate."""

    def __init__(self, refusals: int, retry_after: str) -> None:
        self.refusals, self.retry_after = refusals, retry_after
        self.asked_at: list[float] = []

    async def post(self, url: str, **options: object) -> httpx.Response:
        self.asked_at.append(time.monotonic())
        request = httpx.Request("POST", url)
        if len(self.asked_at) <= self.refusals:
            headers = {"Retry-After": self.retry_after}
            return httpx.Response(429, headers=headers, json={}, request=request)
        else:
            return httpx.Response(200, json={"choices": []}, request=request)


@pytest.mark.parametrize("retry_after", ["0.2", "", "Wed, 21 Oct 2026 07:28:00 GMT"])
def test_a_router_that_refuses_for_its_rate_is_asked_once_more_after_the_wait_it_names(
    monkeypatch: pytest.MonkeyPatch, retry_after: str
) -> None:
    """A 429 was a lost verdict at once: at 20 % of them every task beside talk asked before its Send."""
    http = RouterThatRefuses(1, retry_after)
    monkeypatch.setattr(router, "RATE_WAIT_S", 0.4)
    body = {"model": "m", "messages": []}
    assert asyncio.run(router.ask_router(http, "http://router/v1", body)) == {
        "choices": []
    }
    waited_s = http.asked_at[1] - http.asked_at[0]
    assert waited_s >= (0.2 if retry_after == "0.2" else 0.4) - 0.05


def test_a_router_that_refuses_twice_for_its_rate_fails() -> None:
    http = RouterThatRefuses(2, "0")
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(
            router.ask_router(http, "http://router/v1", {"model": "m", "messages": []})
        )
    assert len(http.asked_at) == 2


@pytest.mark.parametrize(
    ("gap_s", "verdict_s"),
    [(0.64, 0.26), (0.64, 0.5), (0.77, 0.26), (0.77, 0.5), (0.64, 0.04), (0.9, 0.26)],
)
def test_a_correction_said_right_after_the_answer_to_a_question_is_judged_for_the_task(
    monkeypatch: pytest.MonkeyPatch, gap_s: float, verdict_s: float
) -> None:
    """ "蓝色", 640 ms, "改成只点绿色": the second began under the question, which was over when it was read, and
    it was dropped. Only blue was clicked, 3 of 3.
    """

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said = ["蓝色", "改成只点绿色"]
            judged: list[tuple[str, str | None]] = []

            async def transcribe(audio: bytes, **options: str) -> str:
                return "" if options else said.pop(0)

            async def judge(http, url, model, text, *context, **options) -> str:
                judged.append((text, options.get("asked")))
                await asyncio.sleep(verdict_s if options.get("asked") else 0)
                return "change"

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check one of them", 0)
            await until(lambda: gateway.locked_task() is not None)
            question = asyncio.create_task(
                gateway.ask_user("Which one?", gateway.executor)
            )
            await until(lambda: gateway.pending_question is not None)
            await feed(gateway, LOUD, 0.5, CHUNK_S)
            await feed(gateway, QUIET, gap_s, CHUNK_S)
            await feed(gateway, LOUD, 0.6, CHUNK_S)
            await feed(gateway, QUIET, 1.5, CHUNK_S)
            assert await asyncio.wait_for(question, 5) == "蓝色"
            await until(lambda: len(judged) == 2)
            assert judged == [("蓝色", "Which one?"), ("改成只点绿色", None)]
            await until(lambda: gateway.pending_change is not None)

    asyncio.run(run())


def test_words_that_began_under_a_question_answer_no_later_one_and_start_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """They are judged for the task only while nothing is asked: not as the answer to the next question, and not
    as a request once the task is over.
    """

    async def run(is_asked_again: bool) -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said = ["蓝色", "对"]
            judged: list[str] = []
            read, over = asyncio.Event(), asyncio.Event()

            async def transcribe(audio: bytes, **options: str) -> str:
                if options:
                    return ""
                elif len(said) == 1:
                    await read.wait()
                else:
                    # The answer is read while the next words begin, so those begin under what it answers.
                    await asyncio.sleep(0.9)
                return said.pop(0)

            async def judge(http, url, model, text, *context, **options) -> str:
                judged.append(text)
                return "change"

            async def reply(prompt: str, step: int) -> str:
                await over.wait()
                return "done"

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            monkeypatch.setattr(routing, "HEARD_LIMIT_S", 30)
            gateway.start_text("check one of them", 0)
            await until(lambda: gateway.locked_task() is not None)
            task = gateway.task
            question = asyncio.create_task(
                gateway.ask_user("Which one?", gateway.executor)
            )
            await until(lambda: gateway.pending_question is not None)
            await feed(gateway, LOUD, 0.5, CHUNK_S)
            await feed(gateway, QUIET, 0.64, CHUNK_S)
            await feed(gateway, LOUD, 0.6, CHUNK_S)
            await feed(gateway, QUIET, 1.5, CHUNK_S)
            assert await asyncio.wait_for(question, 5) == "蓝色"
            if is_asked_again:
                question = asyncio.create_task(
                    gateway.ask_user("Which row?", gateway.executor)
                )
                await until(lambda: gateway.pending_question is not None)
            else:
                over.set()
                await until(task.done)
            read.set()
            await until(lambda: not said)
            await asyncio.sleep(0.7)
            assert judged == ["蓝色"] and gateway.pending_change is None
            assert len(client.of("task")) == 1
            if is_asked_again:
                assert not question.done() and not task.done()
                question.cancel()
            else:
                pass

    asyncio.run(run(True))
    asyncio.run(run(False))


@pytest.mark.parametrize("is_asked_again", [True, False])
def test_a_yes_that_began_under_a_confirmation_approves_no_later_one(
    monkeypatch: pytest.MonkeyPatch, is_asked_again: bool
) -> None:
    """The second "yes" is read when its confirmation is closed: it is words during the task, never an approval."""

    async def run() -> None:
        async with session(ORDER_PAGE) as (gateway, client, page):
            said = ["yes", "yes"]
            orders, judged = [], []
            read = asyncio.Event()
            await page.route(
                "http://shop.test/order", lambda route: orders.append(route)
            )

            async def transcribe(audio: bytes, **options: str) -> str:
                if options:
                    return ""
                elif len(said) == 1:
                    await read.wait()
                else:
                    # The answer is read while the next words begin, so those begin under what it answers.
                    await asyncio.sleep(0.9)
                return said.pop(0)

            async def judge(http, url, model, text, *context, **options) -> str:
                judged.append((text, options.get("asked")))
                return "ignore"

            async def reply(prompt: str, step: int) -> str:
                if step == 1 or is_asked_again:
                    return "click 300 300 Submit order"
                else:
                    await asyncio.Event().wait()

            async def keep(text: str) -> None:
                client.events.append(json.loads(text))

            client.send_text = keep
            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            monkeypatch.setattr(routing, "HEARD_LIMIT_S", 30)
            gateway.start_text("submit the order", 0)
            await until(lambda: client.of("confirm_request"))
            first = gateway.pending_confirm
            await feed(gateway, LOUD, 0.5, CHUNK_S)
            await feed(gateway, QUIET, 0.64, CHUNK_S)
            await feed(gateway, LOUD, 0.6, CHUNK_S)
            await feed(gateway, QUIET, 1.5, CHUNK_S)
            await until(first.done)
            assert first.result() is True
            # The click waits for the words that are still being read.
            await asyncio.sleep(0.5)
            assert not orders
            read.set()
            await until(lambda: len(orders) == 1)
            if is_asked_again:
                await until(lambda: len(client.of("confirm_request")) == 2)
                await asyncio.sleep(0.7)
                assert not gateway.pending_confirm.done()
            else:
                pass
            assert judged == [("yes", None)] and len(orders) == 1
            assert not client.of("stopped") and gateway.locked_task() is not None

    asyncio.run(run())


def test_a_correction_said_right_after_the_answer_to_go_on_is_judged_for_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same as after a question of the task: "继续", then words that began before it was read."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said = ["继续", "改成只点绿色"]
            judged: list[str] = []

            async def transcribe(audio: bytes, **options: str) -> str:
                if options:
                    return ""
                elif len(said) == 2:
                    await asyncio.sleep(0.9)
                else:
                    pass
                return said.pop(0)

            async def judge(http, url, model, text, *context, **options) -> str:
                judged.append(text)
                return "change"

            async def reply(prompt: str, step: int) -> str:
                await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("check one of them", 0)
            await until(lambda: gateway.locked_task() is not None)
            gateway.paused_change = True
            gateway.executor.may_act.pause()
            await gateway.ask_resume_previous_task()
            asked = gateway.pending_question
            assert asked is not None
            await feed(gateway, LOUD, 0.5, CHUNK_S)
            await feed(gateway, QUIET, 0.64, CHUNK_S)
            await feed(gateway, LOUD, 0.6, CHUNK_S)
            await feed(gateway, QUIET, 1.5, CHUNK_S)
            await until(asked.done)
            await until(lambda: judged == ["改成只点绿色"])
            await until(lambda: gateway.pending_change is not None)

    asyncio.run(run())


@pytest.mark.parametrize("plan", ["ignore", "slow", "fails", "empty"])
def test_words_that_the_router_takes_for_an_order_and_the_planner_for_a_remark_keep_a_send_back(
    monkeypatch: pytest.MonkeyPatch, plan: str
) -> None:
    """ "等等，不对。" was a change for the router, the step that plans it answered ignore, and nothing was left of
    it: the Send went out without a question, 2 rounds of 10. Nor does it go out while the plan is made or fails,
    and a plan that fails pauses nothing before the Send: it used to stop the task at once, whatever its next step.
    """
    talk, words = "一会儿吃什么", "等等，不对。"

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said = [talk, words]
            planned, go_on = asyncio.Event(), asyncio.Event()

            async def transcribe(audio: bytes, **options: str) -> str:
                return "" if options else said.pop(0)

            async def judge(http, url, model, text, *context, **options) -> str:
                return "change" if words in text else "unsure"

            async def reply(prompt: str, turn: int) -> str:
                if words in prompt:
                    planned.set()
                    if plan == "slow":
                        await go_on.wait()
                    elif plan == "fails":
                        raise httpx.ReadTimeout("no answer")
                    else:
                        pass
                    return "" if plan == "empty" else "ignore"
                elif turn == 1:
                    await say(gateway, 0.6, 1.0, 0.6, 1.0)
                    await planned.wait()
                    if plan != "slow":
                        await until(lambda: gateway.pending is None)
                    else:
                        pass
                    before_send.append(gateway.paused_change)
                    return SEND
                else:
                    return "done"

            before_send = []
            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("go on", 0)
            if plan == "slow":
                await planned.wait()
                await asyncio.sleep(1.0)
                assert await page.evaluate("presses") == []
                go_on.set()
            else:
                pass
            await until(
                lambda: asked_to_resume(client)
                or client.of("done")
                or client.of("error")
            )
            await asyncio.sleep(0.5)
            assert await page.evaluate("presses") == [] and not client.of("stopped")
            assert len(asked_to_resume(client)) == 1 and not client.of("error")
            assert before_send == [False]

    asyncio.run(run())


def test_a_change_that_the_planner_takes_for_a_remark_clears_no_doubt_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The doubt was cleared when the plan began, so words nobody could place were forgotten with the remark."""
    talk, words = "一会儿吃什么", "等等，不对。"

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said = [talk, words]

            async def transcribe(audio: bytes, **options: str) -> str:
                return "" if options else said.pop(0)

            async def judge(http, url, model, text, *context, **options) -> str:
                return "change" if words in text else "unsure"

            async def reply(prompt: str, turn: int) -> str:
                if words in prompt:
                    return "ignore"
                else:
                    await asyncio.Event().wait()

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("go on", 0)
            await until(lambda: gateway.locked_task() is not None)
            await say(gateway, 0.6, 1.0, 0.6, 1.0)
            await until(lambda: len(client.of("ignored")) == 2)
            assert [part.text for part, since in gateway.doubted] == [talk, words]

    asyncio.run(run())


@pytest.mark.parametrize("words", ["等等，不对。", "Wait, that's wrong."])
def test_a_correction_that_reads_as_talk_only_after_the_talk_before_it_keeps_a_send_back(
    monkeypatch: pytest.MonkeyPatch, words: str
) -> None:
    """Someone talks, a pause, then the correction: read with that talk it was an ignore, and the Send went out."""
    talk = "我们一直在讨论它的调度和吞吐。"

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said = [talk, words]
            read: list[str] = []

            async def transcribe(audio: bytes, **options: str) -> str:
                return "" if options else said.pop(0)

            async def answer(http, url, model, prompt, heard: str, *rest, **options):
                read.append(heard)
                content = "change" if talk not in heard else "ignore"
                return content, [{"message": {"content": content}}]

            async def reply(prompt: str, turn: int) -> str:
                if turn == 1:
                    await say(gateway, 0.6, 1.0, 0.6, 1.0)
                    await until(lambda: len(client.of("ignored")) == 2)
                    return SEND
                else:
                    return "done"

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", router.judge_for_task)
            monkeypatch.setattr(router, "ask_about_task", answer)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("go on", 0)
            await until(lambda: asked_to_resume(client) or client.of("done"))
            assert any(talk in heard and words in heard for heard in read)
            assert await page.evaluate("presses") == []
            assert len(asked_to_resume(client)) == 1 and not client.of("stopped")

    asyncio.run(run())


def test_the_send_of_a_spoken_change_goes_out_when_nobody_speaks_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ "改成周五" was planned and taken, and its Send waited for the verdict on those words, which is its own job."""
    change = "改成周五"

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):

            async def transcribe(audio: bytes, **options: str) -> str:
                return "" if options else change

            async def reply(prompt: str, turn: int) -> str:
                if change in prompt and turn == 1:
                    return SEND
                elif turn == 1:
                    await say(gateway, 0.6, 1.0)
                    await asyncio.Event().wait()
                else:
                    return "done"

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(
                routing, "judge_for_task", AsyncMock(return_value="change")
            )
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("go on", 0)
            await until(lambda: asked_to_resume(client) or client.of("done"))
            assert await page.evaluate("presses") == ["send"]
            assert not asked_to_resume(client)

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["unsure", "lost", "as it is taken"])
def test_words_heard_while_a_change_is_planned_keep_the_send_of_the_changed_task_back(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """ "改成周五" took seconds to plan and "先别发" came meanwhile, unsure or not judged. The doubt was cleared when
    the change was taken, and the Send went out. So did a doubt that came while the old task was being stopped.
    """
    change, words = "改成周五", "先别发吧"

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said = [change, words]
            planned, go_on = asyncio.Event(), asyncio.Event()

            async def transcribe(audio: bytes, **options: str) -> str:
                return "" if options else said.pop(0)

            async def judge(http, url, model, text, *context, **options) -> str:
                if words not in text:
                    return "change"
                elif kind == "lost":
                    raise httpx.ReadTimeout("no answer")
                else:
                    return "unsure"

            async def reply(prompt: str, turn: int) -> str:
                if change in prompt and turn == 1:
                    planned.set()
                    await go_on.wait()
                    return SEND
                elif turn == 1:
                    await say(gateway, 0.6, 1.0)
                    await asyncio.Event().wait()
                else:
                    return "done"

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            begin_task = gateway.begin_task

            async def begin(*args, **options) -> None:
                await begin_task(*args, **options)
                if kind == "as it is taken" and planned.is_set():
                    gateway.doubt(
                        speech.Heard(
                            progress=None,
                            confirmation_id=0,
                            question_id=None,
                            conversation_generation=0,
                            lead=0,
                            caption=None,
                            before=None,
                            text=words,
                        )
                    )
                else:
                    pass

            gateway.begin_task = begin
            gateway.start_text("go on", 0)
            await planned.wait()
            if kind != "as it is taken":
                await say(gateway, 0.6, 1.0)
                await until(lambda: gateway.doubted)
            else:
                pass
            go_on.set()
            await until(lambda: asked_to_resume(client) or client.of("done"))
            assert await page.evaluate("presses") == []
            assert len(asked_to_resume(client)) == 1

    asyncio.run(run())


ENTER_PAGE = """<input id=search type=search><input id=searchbox role=searchbox>
<div role=search><input id=region></div><form method=get onsubmit="return false"><input id=get><button>Go</button></form>
<form onsubmit="return false"><input id=no_method><button>Go</button></form>
<form onsubmit="return false"><input id=chat_icon><button><svg width=9 height=9></svg></button></form>
<form onsubmit="return false"><input id=chat_alone></form>
<form onsubmit="return false"><input id=chat_zh><button>回复</button></form>
<form onsubmit="return false"><input id=chat_reply><button>Reply</button></form>
<form onsubmit="return false"><input id=chat_comment><button>评论</button></form>
<form onsubmit="return false"><input id=chat_named><button aria-label="Send message"><svg width=9 height=9></svg></button></form>
<form method=get onsubmit="return false"><input id=get_posts><button formmethod=post>Go</button></form>
<input id=bare><form method=post onsubmit="return false"><input id=post><button>Go</button></form>
<form onsubmit="return false"><input id=button_posts type=search><button formmethod=post>Go</button></form>
<div role=search><textarea id=area></textarea></div><div id=editable role=searchbox contenteditable></div>
<form onsubmit="return false"><input id=beside_text><textarea></textarea><button>Go</button></form>
<form onsubmit="return false"><input id=sends><button>Send</button></form>
<script>entered=[];addEventListener('keydown',e=>{if(e.key==='Enter')entered.push(e.target.id)},true)</script>"""


@pytest.mark.parametrize(
    "field,searches",
    [
        ("search", True),
        ("searchbox", True),
        ("region", True),
        ("get", True),
        # These forms name no method, as chat boxes do. All but chat_named went out with Enter before they counted.
        ("no_method", False),
        ("chat_icon", False),
        ("chat_alone", False),
        ("chat_zh", False),
        ("chat_reply", False),
        ("chat_comment", False),
        ("chat_named", False),
        ("get_posts", False),
        ("bare", False),
        ("post", False),
        ("button_posts", False),
        ("area", False),
        ("editable", False),
        ("beside_text", False),
        ("sends", False),
    ],
)
def test_enter_is_asked_about_only_where_it_may_send(
    monkeypatch: pytest.MonkeyPatch, field: str, searches: bool
) -> None:
    """A video played beside a task that only browsed, and every Enter of it was a question. In a field that the
    page says searches, Enter goes out with words in doubt; anywhere else it is asked about once, as a Send is.
    """
    words = "等等，不对。"

    async def run() -> None:
        async with session(ENTER_PAGE) as (gateway, client, page):
            await page.focus(f"#{field}")

            async def reply(prompt: str, step: int) -> str:
                if step == 1:
                    await say(gateway, 0.6, 1.0)
                    await until(lambda: gateway.doubted)
                    return "enter"
                else:
                    return "done"

            gateway.transcribe = AsyncMock(return_value=words)
            script_models(monkeypatch, reply)
            monkeypatch.setattr(
                routing, "judge_for_task", AsyncMock(return_value="unsure")
            )
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.start_text("look it up", 0)
            await until(
                lambda: asked_to_resume(client)
                or client.of("done")
                or client.of("confirm_request")
            )
            await asyncio.sleep(0.3)
            assert await page.evaluate("entered") == ([field] if searches else [])
            assert len(asked_to_resume(client)) == (0 if searches else 1)

    asyncio.run(run())


BAR = {
    "window": {"AXRole": "AXWindow", "AXChildren": ["toolbar", "list", "split"]},
    "toolbar": {"AXRole": "AXToolbar", "AXParent": "window"},
    "split": {"AXRole": "AXSplitGroup", "AXParent": "window", "AXChildren": ["page"]},
    "page": {"AXRole": "AXWebArea", "AXParent": "split"},
    "list": {"AXRole": "AXGroup", "AXParent": "window"},
    "address": {"AXRole": "AXTextField", "AXParent": "toolbar", "AXWindow": "window"},
    "message": {"AXRole": "AXTextField", "AXParent": "list", "AXWindow": "window"},
    "in page": {"AXRole": "AXTextField", "AXParent": "page", "AXWindow": "window"},
    "found": {
        "AXRole": "AXTextField",
        "AXSubrole": "AXSearchField",
        "AXParent": "page",
    },
    "note": {"AXRole": "AXTextArea", "AXParent": "toolbar", "AXWindow": "window"},
    "plain window": {"AXRole": "AXWindow", "AXChildren": ["plain toolbar"]},
    "plain toolbar": {"AXRole": "AXToolbar", "AXParent": "plain window"},
    "name": {
        "AXRole": "AXTextField",
        "AXParent": "plain toolbar",
        "AXWindow": "plain window",
    },
    "unread": {"AXRole": "AXTextField", "AXParent": "toolbar"},
}


@pytest.mark.parametrize(
    "field,is_bar",
    [
        ("address", True),
        ("found", True),
        # A chat app with its messages in a page and a native field under them, where Enter sends.
        ("message", False),
        ("in page", False),
        ("note", False),
        ("name", False),
        ("unread", False),
        (None, False),
    ],
)
def test_only_a_search_field_or_the_address_bar_of_a_browser_is_a_bar_field(
    field: str | None, is_bar: bool
) -> None:
    def read(element: str, name: str) -> object:
        return BAR[element].get(name)

    assert executor_checks.is_bar_field(field, read) is is_bar


def test_decision_configuration_reaches_native_judgment_entry_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.executor.requests import RequestOptions

    options = RequestOptions("DECISION_API_KEY", None)
    for module in (first_words, routing):
        monkeypatch.setattr(module, "DECISION_URL", "http://decision/v1")
        monkeypatch.setattr(module, "DECISION_MODEL", "decision")
        monkeypatch.setattr(module, "DECISION_REASONING", "low")
        monkeypatch.setattr(module, "DECISION_REQUEST_OPTIONS", options)
    judge = AsyncMock(return_value="other")
    monkeypatch.setattr(first_words, "judge_for_task", judge)
    monkeypatch.setattr(routing, "judge_for_task", judge)
    route = AsyncMock(return_value={"action": "look"})
    monkeypatch.setattr(routing, "route_request", route)

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            locked = asyncio.create_task(asyncio.sleep(0))
            await locked
            monkeypatch.setattr(gateway, "locked_task", lambda: locked)
            monkeypatch.setattr(gateway, "read_early", Mock())
            monkeypatch.setattr(gateway, "is_same_conversation", lambda: True)
            monkeypatch.setattr(gateway, "is_typed_window", lambda: False)
            await gateway.first_words.judge("early")
            assert (
                await gateway.verdict_while_waiting("answer", asked="Which?") == "other"
            )
            assert (
                await gateway.verdict_while_waiting(
                    "answer", asked="Which?", to_agent=True
                )
                == "other"
            )
            assert (
                await gateway.verdict_while_waiting("yes", asked=routing.CONFIRM_ASKED)
                == "other"
            )
            before = speech.Heard(
                progress=None,
                confirmation_id=0,
                question_id=None,
                conversation_generation=0,
                lead=0,
                caption=None,
                before=None,
                text="side talk",
                job=asyncio.current_task(),
            )
            part = speech.Heard(
                progress=None,
                confirmation_id=0,
                question_id=None,
                conversation_generation=0,
                lead=0,
                caption=None,
                before=before,
                text="new words",
                job=asyncio.current_task(),
            )
            gateway.routed = part
            gateway.pending = asyncio.current_task()
            try:
                final = asyncio.Event()
                final.set()
                assert await gateway.route_during_task(
                    "side talk new words", locked, final
                ) == {"action": "look"}
                await gateway.route_during_task(
                    "resume", locked, final, resume_question=True
                )
            finally:
                gateway.pending = None
                gateway.routed = None

    asyncio.run(run())
    assert len(judge.await_args_list) == 7
    assert all(
        call.args[1:3] == ("http://decision/v1", "decision")
        and call.args[8] == "low"
        and call.kwargs["request_options"] == options
        for call in judge.await_args_list
    )
    assert judge.await_args_list[1].kwargs["asked"] == "Which?"
    assert judge.await_args_list[2].kwargs["to_agent"] is True
    assert "to_agent" not in judge.await_args_list[3].kwargs
    assert judge.await_args_list[-1].kwargs["resume_question"]
    assert route.await_args.args[1:3] == (routing.EXECUTOR_URL, routing.EXECUTOR_MODEL)


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (
            ("帮我把前两份报告", "报告发给小林", "小林。谢谢"),
            "帮我把前两份报告发给小林。谢谢",
        ),
        (("帮我整理报告。", "报告，发给小林"), "帮我整理报告，发给小林"),
        (
            ("Send the first", "first report", "Report to Ann"),
            "Send the first Report to Ann",
        ),
        # Nothing that was heard is left out when the two do not agree.
        (("先整理", "然后发送"), "先整理然后发送"),
        (("Open the", "mail"), "Open the mail"),
    ],
)
def test_the_bar_shows_the_words_at_a_cut_once(
    parts: tuple[str, ...], expected: str
) -> None:
    """Long speech is transcribed in parts that overlap, and the stop checks still get all that was heard."""
    shown: list[str] = []

    async def broadcast(event: dict[str, str]) -> None:
        shown.append(event["text"])

    gateway = Mock(samples={}, broadcast=broadcast, locked_task=Mock(return_value=None))
    source = first_words.FirstWords(gateway)
    long_speech = bytes(int(source.longest_s * 2 * speech.MIC_RATE))

    async def hear(part: str) -> None:
        gateway.transcribe = AsyncMock(return_value=part)
        source.job = asyncio.create_task(source.transcribe(long_speech))
        await source.job

    async def run() -> None:
        for part in parts:
            await hear(part)
        assert shown[-1] == expected
        assert gateway.hearing.partial == " ".join(parts)
        # The next speech has none of these words.
        source.reset()
        await hear(parts[-1])
        assert shown[-1] == parts[-1]

    asyncio.run(run())


@pytest.mark.parametrize("has_bar", [True, False])
def test_the_bar_shows_the_words_of_a_request_while_they_are_said(
    monkeypatch: pytest.MonkeyPatch, has_bar: bool
) -> None:
    """Without a task nothing was read before the first pause, so the bar said no more than that it listens."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            samples = []

            async def transcribe(audio: bytes, **options: str) -> str:
                samples.append(options.get("sample"))
                return "check the first three"

            gateway.transcribe = transcribe
            gateway.bar = Mock() if has_bar else None
            await keep_talking(gateway, seconds=2.0)
            shown = [event["text"] for event in client.of("speech_preview")]
            if has_bar:
                assert shown and set(shown) == {"check the first three"}
            else:
                # Nobody would see it, so the recognizer is left alone.
                assert shown == samples == []
            assert not client.of("speech_stopped") and not client.of("user_text")

    asyncio.run(run())


@pytest.mark.parametrize("more", [None, "tomorrow, not now", SIDE_TALK])
def test_a_send_waits_until_its_spoken_request_is_over(
    monkeypatch: pytest.MonkeyPatch, more: str | None
) -> None:
    """ "Send it to Anna", 1.2 s of silence, "tomorrow, not now": the message had gone out in that pause."""

    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said, step_at = ["send it to Anna"], {}

            async def transcribe(audio: bytes, **options: str) -> str:
                return said[-1]

            async def judge(http, url, model, text, *context, **options) -> str:
                return "ignore" if text == SIDE_TALK else "change"

            async def reply(prompt: str, step: int) -> str:
                if "tomorrow" in prompt:
                    return "done"
                else:
                    step_at[step] = time.monotonic()
                    return {1: tick(1), 2: SEND}.get(step, "done")

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(first_words, "judge_for_task", judge)
            await say(gateway, 0.5)
            quiet_at = time.monotonic()
            await say(gateway, 0, 1.2)
            # The step before the send did not wait.
            assert await ticked(page) == [1] and step_at[2] < quiet_at + 1.2
            assert await page.evaluate("presses") == []
            if more is not None:
                said.append(more)
                await say(gateway, 0.5)
                quiet_at = time.monotonic()
            else:
                pass
            silence = asyncio.create_task(say(gateway, 0, 4))
            await until(lambda: client.of("done"))
            await silence
            if more == "tomorrow, not now":
                assert await page.evaluate("presses") == []
            else:
                assert await page.evaluate("presses") == ["send"]
                waited_s = step_at[3] - quiet_at
                assert -0.2 < waited_s - speech.FINAL_SILENCE_S < 0.7

    asyncio.run(run())


def test_a_yes_needs_no_silence_before_the_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with session(ORDER_PAGE) as (gateway, client, page):
            said, sent_at = ["submit the order"], []

            async def order(route) -> None:
                sent_at.append(time.monotonic())

            async def transcribe(audio: bytes, **options: str) -> str:
                return said[-1]

            async def reply(prompt: str, step: int) -> str:
                return "click 300 300 Submit order" if step == 1 else "done"

            await page.route("http://shop.test/order", order)
            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            await say(gateway, 0.5, 3.0)
            await until(lambda: client.of("confirm_request"))
            said.append("yes")
            await say(gateway, 0.3)
            quiet_at = time.monotonic()
            await say(gateway, 0, 1.2)
            await until(lambda: sent_at)
            assert sent_at[0] - quiet_at < 1.6

    asyncio.run(run())


@pytest.mark.parametrize("words", [None, "send it to Bob", "stop"])
def test_the_send_of_a_typed_request_waits_only_after_speech(
    monkeypatch: pytest.MonkeyPatch, words: str | None
) -> None:
    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            quiet_at = 0.0

            async def transcribe(audio: bytes, **options: str) -> str:
                return words

            async def judge(http, url, model, text, *context, **options) -> str:
                return "change"

            async def reply(prompt: str, step: int) -> str:
                nonlocal quiet_at
                if not quiet_at and words:
                    await say(gateway, 0.5)
                    quiet_at = time.monotonic()
                    await say(gateway, 0, 1.0)
                elif not quiet_at:
                    quiet_at = time.monotonic()
                else:
                    pass
                return "done" if await page.evaluate("presses.length") else SEND

            gateway.transcribe = transcribe
            script_models(monkeypatch, reply)
            monkeypatch.setattr(routing, "judge_for_task", judge)
            monkeypatch.setattr(first_words, "judge_for_task", judge)
            gateway.start_text("send it to Anna", 0)
            await until(lambda: client.of("stopped" if words == "stop" else "done"))
            waited_s = time.monotonic() - quiet_at
            if words == "stop":
                await say(gateway, 0, 2.5)
                assert await page.evaluate("presses") == []
            else:
                assert await page.evaluate("presses") == ["send"]
                assert (waited_s > speech.FINAL_SILENCE_S - 0.2) == (words is not None)

    asyncio.run(run())


def test_a_stop_ends_the_silence_before_a_send(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with session(LIST_PAGE) as (gateway, client, page):
            said = ["send it to Anna"]

            async def transcribe(audio: bytes, **options: str) -> str:
                return said[-1]

            script_models(monkeypatch, AsyncMock(return_value=SEND))
            gateway.transcribe = transcribe
            await say(gateway, 0.5, 1.5)
            said.append("stop")
            await say(gateway, 0.3, 0.8)
            await until(lambda: client.of("stopped"))
            await say(gateway, 0, 2.5)
            assert await page.evaluate("presses") == []

    asyncio.run(run())
