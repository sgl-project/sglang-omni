"""The first step that is planned before MiniCPM-o 5.5 calls for it (gateway/session/first_step.py), with the real executor and scripted models."""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from gateway import front_hooks, minicpm55
from gateway.session import first_step
from playwright.async_api import Error as PlaywrightError
from test_session_tasks import offline  # noqa: F401
from test_session_tasks import script_models, session, until

PAGE = """<body style="margin:0"><button style="position:absolute;left:0;top:0;width:600px;height:400px"
 onclick="window.clicks=(window.clicks||0)+1">Open the list</button>"""
CLICK = "click 200 200 Open the list"


class Call:
    """A full-duplex call in which the user says something and the chat server hears it as the given words."""

    def __init__(self, gateway, client, page) -> None:
        self.gateway, self.client, self.page = gateway, client, page
        self.hooks = gateway.hooks
        self.words, self.whom = "Open the list", minicpm55.SGLIVE
        self.sent: list[dict] = []
        gateway.front = AsyncMock()
        gateway.front.send.side_effect = lambda raw: self.sent.append(json.loads(raw))
        self.hooks.write_down = self.write_down
        self.hooks.whom_for = self.whom_for

    async def write_down(self, sound: dict) -> str:
        return self.words

    async def whom_for(self, sound: dict, written: asyncio.Task[str]) -> str:
        await asyncio.sleep(0.02)
        return self.whom

    def say(self, words: str, *, goes_on: bool = False) -> None:
        self.words = words
        if not goes_on:
            self.hooks.on_speech_start()
        else:
            pass
        self.gateway.speech = [b"\0" * 2560]
        self.gateway.speech_generation += 1
        self.hooks.on_utterance_end(time.perf_counter())

    def finish(self) -> None:
        self.gateway.speech = []
        self.hooks.on_speech_end()

    async def call(self, name: str = "computer", **arguments: str) -> None:
        arguments = arguments or {"request": "open list"}
        await self.hooks.on_front_event(
            {
                "type": "response.function_call_arguments.done",
                "call_id": f"call-{len(self.sent)}",
                "name": name,
                "arguments": json.dumps(arguments),
            }
        )

    async def clicks(self) -> int:
        return await self.page.evaluate("window.clicks || 0")

    def count(self, outcome: str) -> int:
        return self.gateway.speculation[outcome]


@asynccontextmanager
async def calling(monkeypatch: pytest.MonkeyPatch, reply=None, content: str = PAGE):
    plans: list[str] = []

    async def answer(prompt: str, step: int) -> str:
        plans.append(prompt)
        return await reply(prompt, step) if reply else CLICK if step == 1 else "done"

    monkeypatch.setattr(front_hooks, "HOOKS", "gateway.minicpm55:MiniCPMFront")
    monkeypatch.setattr(minicpm55, "VISION_MODEL", "minicpm-o-5.5")
    script_models(monkeypatch, answer)
    async with session(content) as (gateway, client, page):
        call = Call(gateway, client, page)
        call.plans = plans
        yield call


def test_the_step_is_planned_before_the_call_and_done_once_after_it(monkeypatch):
    async def run() -> None:
        async with calling(monkeypatch) as call:
            call.say("Open the list")
            await until(lambda: call.plans)
            call.finish()
            await asyncio.sleep(0.3)
            # Nothing is done or shown before the model has called for it.
            assert await call.clicks() == 0
            assert not any(map(call.client.of, ("action_started", "action", "task")))
            assert not call.gateway.memory.lines()
            await call.call()
            await until(lambda: call.client.of("done"))
            assert await call.clicks() == 1
            assert len(call.plans) == 2 and call.count("adopted") == 1
            kinds = [e["type"] for e in call.client.events]
            assert kinds.index("task") < kinds.index("action_started")

    asyncio.run(run())


def test_without_a_call_it_is_dropped(monkeypatch):
    async def run() -> None:
        monkeypatch.setattr(minicpm55, "FIRST_STEP_WAIT_S", 0.3)
        async with calling(monkeypatch) as call:
            call.say("Open the list")
            await until(lambda: call.plans)
            call.finish()
            await until(lambda: call.count("discarded"))
            assert call.hooks.first_step is None and await call.clicks() == 0
            # A call that comes late is planned on the screen of that moment.
            await call.call()
            await until(lambda: call.client.of("done"))
            assert await call.clicks() == 1 and len(call.plans) == 3

    asyncio.run(run())


def test_words_for_somebody_else_drop_it(monkeypatch):
    async def run() -> None:
        async with calling(monkeypatch) as call:
            call.whom = minicpm55.OTHERS
            call.say("Open the list")
            call.finish()
            await until(lambda: call.count("discarded"))
            await call.call()
            await asyncio.sleep(0.3)
            assert await call.clicks() == 0 and not call.client.of("task")

    asyncio.run(run())


@pytest.mark.parametrize("fails_after_s", [0, 0.1])
def test_it_is_dropped_when_nobody_can_say_whom_the_words_were_for(
    monkeypatch, fails_after_s: float
):
    async def whom_for(sound: dict, written: asyncio.Task[str]) -> str:
        await asyncio.sleep(fails_after_s)
        raise PlaywrightError("no title")

    async def run() -> None:
        monkeypatch.setattr(minicpm55, "FIRST_STEP_WAIT_S", 0.3)
        async with calling(monkeypatch) as call:
            call.hooks.whom_for = whom_for
            call.say("Open the list")
            await until(lambda: call.count("discarded"))
            assert call.count("started") == 1 and call.hooks.first_step is None
            assert await call.clicks() == 0

    asyncio.run(run())


def test_words_that_go_on_are_planned_anew(monkeypatch):
    async def run() -> None:
        async with calling(monkeypatch) as call:
            call.say("Open the")
            await until(lambda: len(call.plans) == 1)
            call.say("Open the list and stop there", goes_on=True)
            await until(lambda: len(call.plans) == 2)
            call.finish()
            await call.call()
            await until(lambda: call.client.of("done"))
            assert await call.clicks() == 1
            assert call.count("discarded") == call.count("adopted") == 1
            assert "and stop there" in call.plans[1]

    asyncio.run(run())


def test_a_correction_while_deciding_whom_the_words_are_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The call clicked Red after the user had corrected it to Blue."""
    content = """<style>button{position:absolute;top:30vh;width:30vw;height:40vh}</style>
    <button style="left:10vw">Red</button><button style="left:60vw">Blue</button>
    <script>const hits=[];onclick=e=>hits.push(e.target.textContent)</script>"""

    async def reply(prompt: str, step: int) -> str:
        if step > 1:
            return "done"
        elif "Blue instead" in prompt:
            return "click 750 500 Blue"
        else:
            return "click 250 500 Red"

    async def run() -> None:
        async with calling(monkeypatch, reply, content) as call:
            deciding = asyncio.Event()
            words_for = call.hooks.words_for

            async def decide() -> str:
                deciding.set()
                return await words_for()

            call.hooks.words_for = decide
            call.say("Click Red.")
            await until(lambda: call.plans)
            call.finish()
            await call.call(request="Click Red.")
            await deciding.wait()
            call.say("Click Red. Actually click Blue instead.")
            call.finish()
            await until(lambda: call.client.of("done"))
            assert await call.page.evaluate("hits") == ["Blue"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "words", ["Stop.", "Yes, go ahead.", "No, not now.", "Hello!", "", "Open [cut]"]
)
def test_no_request_is_not_planned(monkeypatch, words: str):
    async def run() -> None:
        async with calling(monkeypatch) as call:
            call.say(words)
            call.finish()
            await asyncio.sleep(0.2)
            assert not call.count("started") and not call.plans

    asyncio.run(run())


def test_nothing_is_planned_ahead_during_a_task(monkeypatch):
    async def run() -> None:
        release = asyncio.Event()

        async def reply(prompt: str, step: int) -> str:
            await release.wait()
            return "done"

        async with calling(monkeypatch, reply) as call:
            call.say("Open the list")
            call.finish()
            await call.call()
            await until(call.hooks.running)
            call.say("The blue one")
            call.finish()
            await asyncio.sleep(0.2)
            assert call.count("started") == 1
            release.set()

    asyncio.run(run())


def test_a_plan_that_failed_is_made_again(monkeypatch):
    async def run() -> None:
        async def reply(prompt: str, step: int) -> str:
            if len(call.plans) == 1:
                raise ValueError("no reply")
            else:
                return CLICK if step == 1 else "done"

        async with calling(monkeypatch, reply) as call:
            call.say("Open the list")
            await until(
                lambda: call.hooks.first_step and call.hooks.first_step.run.done()
            )
            call.finish()
            await call.call()
            await until(lambda: call.client.of("done"))
            assert await call.clicks() == 1 and not call.client.of("error")

    asyncio.run(run())


def test_a_stop_and_a_typed_task_end_it(monkeypatch):
    async def run() -> None:
        async with calling(monkeypatch) as call:
            call.say("Open the list")
            await until(lambda: call.plans)
            call.finish()
            await call.gateway.stop("button")
            assert call.count("discarded") == 1
            call.say("Open the list")
            await until(lambda: len(call.plans) == 2)
            call.finish()
            call.gateway.start_text("open it", 0)
            await until(lambda: call.client.of("done"))
            assert call.count("discarded") == 2 and await call.clicks() == 1

    asyncio.run(run())


@pytest.mark.parametrize("is_unreadable", [False, True])
def test_another_window_in_front_is_planned_anew(monkeypatch, is_unreadable: bool):
    async def run() -> None:
        async with calling(monkeypatch) as call:
            call.say("Open the list")
            await until(lambda: call.plans)
            call.finish()
            error = PlaywrightError("no window") if is_unreadable else None
            place_now = Mock(return_value=None, side_effect=error)
            monkeypatch.setattr(first_step.FirstStep, "place_now", place_now)
            await call.call()
            await until(lambda: call.client.of("done"))
            assert call.count("discarded") == 1 and await call.clicks() == 1

    asyncio.run(run())


def test_a_step_that_submits_still_asks_first(monkeypatch):
    async def run() -> None:
        async def reply(prompt: str, step: int) -> str:
            return "click 200 200 Submit order" if step == 1 else "done"

        content = PAGE.replace("Open the list", "Submit order")
        async with calling(monkeypatch, reply, content) as call:
            call.say("Submit the order")
            await until(lambda: call.plans)
            call.finish()
            await asyncio.sleep(0.3)
            assert call.gateway.pending_confirm is None
            await call.call()
            await until(lambda: call.gateway.pending_confirm)
            assert await call.clicks() == 0 and call.count("adopted") == 1

    asyncio.run(run())


def test_a_page_that_changed_since_the_plan_is_looked_at_again(monkeypatch):
    async def run() -> None:
        async def reply(prompt: str, step: int) -> str:
            return CLICK if step == 1 else "done"

        async with calling(monkeypatch, reply) as call:
            call.say("Open the list")
            await until(lambda: call.plans)
            await asyncio.sleep(0.3)
            await call.page.set_content(
                PAGE.replace("Open the list", "Delete everything")
            )
            call.finish()
            await call.call()
            await until(lambda: call.client.of("done") or call.gateway.pending_confirm)
            assert await call.clicks() == 0

    asyncio.run(run())


@pytest.mark.parametrize("plans_ahead", [True, False])
def test_the_plan_and_the_call_are_waited_for_side_by_side(
    monkeypatch, plans_ahead: bool
):
    async def run() -> None:
        async def reply(prompt: str, step: int) -> str:
            await asyncio.sleep(0.8 if step == 1 else 0)
            return CLICK if step == 1 else "done"

        monkeypatch.setattr(minicpm55, "PLANS_AHEAD", plans_ahead)
        async with calling(monkeypatch, reply) as call:
            call.say("Open the list")
            call.finish()
            await asyncio.sleep(0.7)
            called = time.perf_counter()
            await call.call()
            await until(lambda: call.client.of("action_started"))
            waited = time.perf_counter() - called
            print(f"WAITED {plans_ahead} {waited:.2f}")
            assert (waited < 0.6) is plans_ahead

    asyncio.run(run())


def test_a_window_that_cannot_be_read_is_not_planned_on(monkeypatch):
    async def run() -> None:
        place_now = Mock(side_effect=PlaywrightError("no window"))
        monkeypatch.setattr(first_step.FirstStep, "place_now", place_now)
        async with calling(monkeypatch) as call:
            call.say("Open the list")
            call.finish()
            await asyncio.sleep(0.1)
            assert not call.count("started")
            await call.call()
            await until(lambda: call.client.of("done"))
            assert await call.clicks() == 1

    asyncio.run(run())
