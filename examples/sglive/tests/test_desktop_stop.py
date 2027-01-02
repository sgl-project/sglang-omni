"""Stop, hold and revision in desktop mode: an old request never reaches the desktop, a current one acts once."""

import asyncio
import contextlib
import io
from array import array
from collections.abc import AsyncIterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from gateway.bar.state import Bar, Phase
from gateway.config import Settings
from gateway.executor import browser
from gateway.executor.executor import IGNORED, Executor
from gateway.executor.tabs import Tabs
from gateway.session import routing
from gateway.session.gateway import Gateway
from patching import FakeObservation, judge_by, patch_all, patched
from PIL import Image
from playwright.async_api import Error as PlaywrightError

LOUD = array("h", [2000] * 2048).tobytes()


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    async def reject(*args, **kwargs) -> None:
        pytest.fail("Unit tests must not contact model services")

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)
    for module in ("session", "executor"):
        patch_all(monkeypatch, module, "DESKTOP", True)
        patch_all(
            monkeypatch, module, "MACOS", True
        )  # the macOS desktop path, with a fake page: runs on any platform
    patch_all(monkeypatch, "executor", "STYLE", "line")
    monkeypatch.setattr(browser, "SETTLE_S", 0)


@dataclass(frozen=True)
class Target:
    window: int
    image_size: tuple = (1280, 800)
    size: tuple = (2560, 1600)
    display_id: int = 1  # on a display; the multi-display code reads it

    def point(self, x: int, y: int) -> tuple[float, float]:
        return x / 1000 * self.size[0], y / 1000 * self.size[1]

    def image_point(self, point: tuple[float, float]) -> tuple[float, float]:
        return (
            point[0] * self.image_size[0] / self.size[0],
            point[1] * self.image_size[1] / self.size[1],
        )


class Desktop:
    """One window at a time; records every input that reached it."""

    url = "desktop://fake"

    def __init__(self) -> None:
        self.window, self.injected = 1, []
        self.dispatch_timing = {}
        self.screen_stream = SimpleNamespace(generation=0)

    def leave_system_prompts(self) -> None:
        pass

    def has_user_acted(self, target: Target) -> bool:
        return False

    def foreground(self) -> Target:
        return Target(self.window)

    def focus(self, target: Target) -> None:
        return None

    def apps_on_other_screens(self) -> list[str]:
        return []

    def windows_on_screen(self, size: tuple[int, int]) -> str:
        return ""

    async def title(self) -> str:
        return "Editor"

    async def wait_for_load_state(self, *args, **kwargs) -> None:
        return None

    async def screenshot(self, *, target: Target | None = None, **_) -> bytes:
        out = io.BytesIO()
        Image.new("RGB", (64, 40), (200, 200, 200)).save(out, "JPEG")
        return out.getvalue()

    async def page_ready(self, target) -> bool:
        return False

    async def elements(self, target: Target | None = None) -> list:
        return []

    async def stop_capture(self, generation=None) -> None:
        pass

    def dispatched(self) -> None:
        pass

    def observation(self, target: Target, permission: int, is_current) -> Mock:
        return FakeObservation(self, target, permission)

    def hit(self, target: Target, action: dict) -> None:
        return None

    def buttons_within(self, target, action: dict, hits: tuple, controls) -> list:
        return []

    def security_switch(self, target, action, hits, controls, entry) -> None:
        return None

    def same_hits(self, target, before: tuple, after: tuple) -> bool:
        return before == after

    async def action_hits(self, target: Target, action: dict) -> tuple:
        return (self.hit(target, action),)

    async def act(self, target: Target, action: dict, control=None, **kwargs) -> None:
        self.injected.append((target.window, action["action"]))

    async def surrounding_text(self, action: dict) -> None:
        return None


def scripted(line: str, gate: asyncio.Event | None = None, started: list | None = None):
    class Scripted(Executor):
        async def deltas(self, client, image: str, text: str):
            if started is not None:
                started.append(self)
            if gate is not None and len(started or []) == 1 and started[0] is self:
                await gate.wait()  # only the first task's reply is slow
            yield f"{line}\n" if not self.metrics else "done ok\n"

    return Scripted


def gateway(desktop: Desktop, transcribe) -> Gateway:
    g = Gateway()
    g.tabs, g.broadcast, g.transcribe = Tabs([desktop]), AsyncMock(), transcribe
    return g


async def end_speech(g: Gateway) -> None:
    for _ in range(5):
        await g.on_mic(bytes(len(LOUD)))


async def speak(g: Gateway) -> None:
    await g.on_mic(LOUD)
    await end_speech(g)


def listening_task(
    monkeypatch: pytest.MonkeyPatch, desktop: Desktop, words: str, router: AsyncMock
) -> Gateway:
    settings = Settings(desktop=True, native_client=True, speech_in_steps=True)
    patch_all(monkeypatch, "session", "settings", settings)
    patch_all(monkeypatch, "session", "judge_for_task", judge_by(router))
    session = gateway(desktop, AsyncMock(return_value=words))
    session.clients.add(Mock())
    session.task = asyncio.current_task()
    session.task_words = ["Pick Friday. Do not submit."]
    session.executor = session.make_executor(True, session.on_executor_event)
    session.executor.may_act.set()
    return session


@pytest.mark.parametrize(
    ("words", "correction"),
    [
        ("Lunch is ready", False),
        ("它怎么又点错了", False),
        ("Look, it missed the heart again", False),
        ("Saturday instead", True),
        ("Change it to Saturday", True),
        ("把日期改到周六", True),
    ],
)
def test_spoken_update_during_a_click(
    monkeypatch: pytest.MonkeyPatch, words: str, correction: bool
) -> None:
    async def scenario() -> None:
        router = AsyncMock(return_value={"action": "ignore"})
        desktop = Desktop()
        session = listening_task(monkeypatch, desktop, words, router)
        agent = session.executor
        assert agent is not None
        prompts: list[str] = []

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                for _ in range(6):
                    await session.on_mic(LOUD)
                assert session.first_words.job is not None
                await session.first_words.job
                await end_speech(session)
                assert session.pending is not None
                await session.pending
                yield "click 100 200 Friday\nclick 500 300 Next\n"
            elif len(prompts) == 2:
                assert words in text
                assert len(desktop.injected) == (0 if correction else 1)
                if correction:
                    yield f'retain ["{words}"]\nclick 300 200 Saturday\nclick 300 200 Saturday\n'
                else:
                    yield "retain none\ndone Selected\n"
            else:
                assert len(prompts) == 3 and "Do not submit" in text
                assert (words in text) == correction
                yield "done Selected\n"

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            assert await agent.run(session.task_words[0]) == "Selected"
        router.assert_not_awaited()
        assert desktop.injected == [(1, "click")]

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize(
    ("early_pause", "final_day"),
    [(False, "Saturday"), (False, "Sunday"), (True, "Saturday")],
)
def test_a_correction_already_in_the_request(
    monkeypatch: pytest.MonkeyPatch, early_pause: bool, final_day: str
) -> None:
    async def scenario() -> None:
        router = AsyncMock()
        desktop = Desktop()
        heard = "Saturday" if early_pause else "Saturday instead"
        session = listening_task(monkeypatch, desktop, heard, router)
        agent = session.executor
        assert agent is not None
        prompts: list[str] = []

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                assert "Saturday instead" in text
                monkeypatch.setattr(
                    session,
                    "transcribe",
                    AsyncMock(return_value=f"{final_day} instead."),
                )
                await end_speech(session)
                assert session.pending is not None
                await session.pending
                yield "click 300 200 Saturday\n"
            else:
                assert len(prompts) == 2 and f"{final_day} instead." in text
                assert len(desktop.injected) == int(final_day == "Saturday")
                yield f'retain ["{final_day} instead"]\ndone Checked\n'

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            for _ in range(6):
                await session.on_mic(LOUD)
            assert session.first_words.job is not None
            await session.first_words.job
            if early_pause:
                monkeypatch.setattr(
                    session, "transcribe", AsyncMock(return_value="Saturday instead.")
                )
                for _ in range(2):
                    await session.on_mic(bytes(len(LOUD)))
                await asyncio.sleep(0)
            else:
                pass
            assert await agent.run(session.task_words[0]) == "Checked"
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_an_early_stop_holds_through_a_later_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        router = AsyncMock()
        session = listening_task(monkeypatch, Desktop(), "Lunch is ready.", router)
        assert session.executor is not None
        permission = session.executor.may_act
        async with session.http:
            await session.on_mic(LOUD)
            await session.first_words.hear("Stop.", is_final=False)
            assert session.is_held_by_words()
            await session.first_words.hear("Lunch is ready.", is_final=False)
            assert not permission.is_set()
            await end_speech(session)
            assert session.pending is not None
            await session.pending
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize(
    "prefix", ["", "progress Checking the calendar\n", "note Calendar is open\n"]
)
def test_long_speech_does_not_wait_on_the_rest_of_a_reply(
    monkeypatch: pytest.MonkeyPatch,
    prefix: str,
) -> None:
    patch_all(monkeypatch, "executor", "NOTES", prefix.startswith("note"))

    async def scenario() -> None:
        router = AsyncMock(return_value={"action": "ignore"})
        desktop = Desktop()
        session = listening_task(monkeypatch, desktop, "Lunch is ready.", router)
        agent = session.executor
        assert agent is not None
        prompts: list[str] = []

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                for _ in range(180):
                    for _ in range(7):
                        await session.on_mic(LOUD)
                    await session.on_mic(bytes(len(LOUD)))
                    await asyncio.sleep(0)
                assert session.first_words.job is not None
                await session.first_words.job
                yield f"{prefix}click 200 300 Calendar\nclick 400 400 Friday\n"
            elif len(prompts) == 2:
                assert "Lunch is ready" in text
                monkeypatch.setattr(
                    session, "transcribe", AsyncMock(return_value="Saturday instead.")
                )
                for _ in range(6):
                    await session.on_mic(LOUD)
                assert session.first_words.job is not None
                await session.first_words.job
                yield "click 400 400 Friday\n"
            elif len(prompts) == 3:
                assert "Saturday instead" in text
                assert desktop.injected == [(1, "click")]
                assert not agent.may_act.understood.is_set()
                await end_speech(session)
                assert session.pending is not None
                await session.pending
                yield "done Selected Friday\n"
            else:
                assert len(prompts) == 4 and "Saturday instead" in text
                yield 'retain ["Saturday instead"]\ndone Left open\n'

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            assert await agent.run(session.task_words[0]) == "Left open"
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize(
    ("more", "count"),
    [
        ("我一会儿就出发", 1),
        ("再改成周日", 0),
    ],
)
def test_long_speech_without_punctuation(
    monkeypatch: pytest.MonkeyPatch, more: str, count: int
) -> None:
    async def scenario() -> None:
        desktop = Desktop()
        router = AsyncMock()
        phrase = "把日期改成周六"
        session = listening_task(monkeypatch, desktop, phrase, router)
        agent = session.executor
        assert agent is not None

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            if more in text:
                assert len(desktop.injected) == count
                if not agent.may_act.understood.is_set():
                    monkeypatch.setattr(
                        session, "transcribe", AsyncMock(return_value=phrase + more)
                    )
                    await end_speech(session)
                    assert session.pending is not None
                    await session.pending
                else:
                    pass
                yield f'retain ["{phrase}"]\ndone Checked\n'
            else:
                assert phrase in text
                monkeypatch.setattr(session, "transcribe", AsyncMock(return_value=more))
                for _ in range(6):
                    await session.on_mic(LOUD)
                assert session.first_words.job is not None
                await session.first_words.job
                yield "click 200 300 Saturday\n"
                yield "click 400 400 Next\n"

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            for _ in range(26):
                await session.on_mic(LOUD)
                await asyncio.sleep(0)
            assert session.first_words.job is not None
            await session.first_words.job
            assert await agent.run(session.task_words[0]) == "Checked"
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("draft", [False, True])
def test_a_second_phrase_can_correct_an_update_before_the_look(
    monkeypatch: pytest.MonkeyPatch, draft: bool
) -> None:
    monkeypatch.setattr(browser, "DRAFT_STEPS", draft)

    async def scenario() -> None:
        desktop = Desktop()
        router = AsyncMock()
        session = listening_task(monkeypatch, desktop, "Lunch is ready.", router)
        agent = session.executor
        assert agent is not None
        deciding = asyncio.Event()
        prompts: list[str] = []
        permission = agent.may_act.wait

        async def wait_for_words() -> bool:
            deciding.set()
            return await permission()

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            deciding.set()
            if "Saturday instead" in text:
                yield 'retain ["Saturday instead"]\ndone Left open\n'
            else:
                yield "retain none\nclick 200 300 Friday\n"

        monkeypatch.setattr(agent.may_act, "wait", wait_for_words)
        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            await speak(session)
            assert session.pending is not None
            await session.pending
            monkeypatch.setattr(
                session, "transcribe", AsyncMock(return_value="Saturday instead.")
            )
            await session.on_mic(LOUD)
            running = asyncio.create_task(agent.run(session.task_words[0]))
            await deciding.wait()
            await end_speech(session)
            assert session.pending is not None
            await session.pending
            assert await running == "Left open"
        assert len(prompts) == 1 and "Lunch is ready." in prompts[0]
        assert desktop.injected == []
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize(
    ("words", "refused", "cannot"),
    [
        ("小王，晚饭吃什么？不要提交。", True, False),
        ("小助手，先別付款", True, False),
        ("Please don't pay yet.", True, False),
        ("小助手，等一下，不对！", True, False),
        ("小助手，错了，错了！", True, False),
        ("小王，它写错了。", False, False),
        ("他说“错了错了”。", False, False),
        ("它写错了，改成周六。", False, False),
        ("Wait, that’s wrong.", True, False),
        ("等等，不对，改成周六。", False, False),
        ("小王，等等，不对。", False, False),
        ("他说“等等，不对”。", False, False),
        ("Wait, switch to Saturday instead.", False, False),
        ("Use the second draft instead, do not send.", True, False),
        ("改成第二份，先别发。", True, False),
        ("Lunch is ready. Don’t pay.", True, False),
        ("Don't submit the form.", True, False),
        ("Do not pay now, please.", True, False),
        ("不要提交订单。", True, True),
        ("小王，不要提交。", False, False),
        ("Sam, don't submit the form.", False, False),
        ("Don't formatters need a test?", False, False),
        ('She said "Use the second draft instead, do not send".', False, False),
        ('She said "do not pay".', False, False),
        ("不要提交", True, True),
    ],
)
def test_a_spoken_refusal_blocks_a_later_payment(
    monkeypatch: pytest.MonkeyPatch, words: str, refused: bool, cannot: bool
) -> None:
    async def scenario() -> None:
        desktop = Desktop()
        router = AsyncMock()
        session = listening_task(monkeypatch, desktop, words, router)
        session.task_words = ["Open the cart and pay"]
        agent = session.executor
        assert agent is not None
        confirm = AsyncMock(return_value=False)
        prompts: list[str] = []

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 3:
                yield "click 300 200 Pay now\n"
            elif len(prompts) == 2:
                assert not desktop.injected and words not in text
                yield "click 200 300 Cart\n"
            elif cannot:
                yield 'retain ["不要提交"]\ncannot 用户不想提交。\n'
            else:
                yield "retain none\nclick 200 300 Cart\n"

        monkeypatch.setattr(agent, "deltas", reply)
        monkeypatch.setattr(agent, "confirm", confirm)
        async with session.http:
            await speak(session)
            assert session.pending is not None
            await session.pending
            assert await agent.run(session.task_words[0]) is None
        router.assert_not_awaited()
        assert len(prompts) == (1 if cannot else 3)
        assert desktop.injected == ([] if cannot else [(1, "click")])
        assert confirm.await_count == int(not refused)

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize(
    "words",
    [
        "等等，不对。",
        "它写错了",
        "错了错了",
        "wait, don't send it",
        "Wait don't send it.",
    ],
)
def test_retain_none_cannot_authorize_a_send_after_an_objection(
    monkeypatch: pytest.MonkeyPatch, words: str
) -> None:
    async def scenario() -> None:
        desktop = Desktop()
        router = AsyncMock()
        session = listening_task(monkeypatch, desktop, words, router)
        session.task_words = ["Send the email."]
        agent = session.executor
        assert agent is not None
        prompts: list[str] = []

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                await speak(session)
                assert session.pending is not None
                await session.pending
                yield "click 300 200 Send\n"
            elif len(prompts) == 2:
                assert words in text and not desktop.injected
                yield "retain none\nclick 300 200 Send\n"
            else:
                assert len(prompts) == 3 and words not in text
                assert not desktop.injected
                yield "click 300 200 Send\n"

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            assert await agent.run(session.task_words[0]) is None
        assert len(prompts) == 3 and not desktop.injected
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_one_chunk_stop_holds_an_inflight_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        desktop = Desktop()
        router = AsyncMock()
        session = listening_task(monkeypatch, desktop, "停", router)
        agent = session.executor
        assert agent is not None
        ready = asyncio.Event()

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            await session.on_mic(LOUD)
            ready.set()
            yield "click 200 300 Friday\n"

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            task = session.task = asyncio.create_task(agent.run(session.task_words[0]))
            await ready.wait()
            assert not agent.may_act.is_set()
            await end_speech(session)
            assert session.pending is not None
            await session.pending
            assert task.cancelled() and agent.stopped.is_set()
        assert desktop.injected == []
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_a_stop_read_ahead_of_a_slow_transcript_needs_no_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        router = AsyncMock()
        desktop = Desktop()
        session = listening_task(monkeypatch, desktop, "Lunch is ready", router)
        agent = session.executor
        assert agent is not None
        started = asyncio.Event()

        async def transcribe(audio: bytes, sample: str = "asr_ms") -> str:
            if sample == "partial_asr_ms":
                return "Lunch is ready"
            elif not started.is_set():
                started.set()
                await asyncio.Event().wait()
            else:
                pass
            return "停"

        monkeypatch.setattr(session, "transcribe", transcribe)
        async with session.http:
            task = session.task = asyncio.create_task(asyncio.Event().wait())
            await session.on_mic(LOUD)
            await session.first_words.hear_now(LOUD)
            await end_speech(session)
            await started.wait()
            await speak(session)
            assert session.hearing is not None
            check = session.hearing.ahead_check
            assert check is not None
            await check
            assert task.cancelled() and agent.stopped.is_set()
        router.assert_not_awaited()
        assert desktop.injected == []

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("when", ["press", "done"])
def test_speech_during_the_last_check(
    monkeypatch: pytest.MonkeyPatch, when: Literal["press", "done"]
) -> None:
    async def scenario() -> None:
        desktop = Desktop()
        router = AsyncMock()
        session = listening_task(monkeypatch, desktop, "Saturday instead", router)
        agent = session.executor
        assert agent is not None
        heard = False

        async def correct() -> None:
            nonlocal heard
            heard = True
            await speak(session)
            assert session.pending is not None
            await session.pending

        async def press(
            target: Target,
            action: dict[str, str | int],
            control: None,
            *,
            listed_controls: list[dict[str, str]],
            may_act: asyncio.Event,
            stopped: asyncio.Event,
            expected_hits: tuple[None, ...],
            expected_text_focus: None,
            accept_rebuilt_field: bool,
        ) -> None:
            await correct()
            if not may_act.is_set():
                raise PlaywrightError("Action interrupted by user input")
            else:
                await Desktop.act(desktop, target, action)

        async def answered(name: str) -> None:
            if name == "executor" and not heard:
                await correct()
            else:
                pass

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            if heard:
                assert "Saturday instead" in text
                yield 'retain ["Saturday instead"]\ndone Left open\n'
            elif when == "press":
                yield "click 200 300 Friday\n"
            else:
                yield "done Selected Friday\n"

        if when == "press":
            monkeypatch.setattr(desktop, "act", press)
        else:
            monkeypatch.setattr(session, "model_answered", answered)
        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            assert await agent.run(session.task_words[0]) == "Left open"
        assert heard and desktop.injected == []
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("stopped", [False, True])
def test_a_transcript_that_arrives_after_stop_starts_no_task(
    stopped: bool,
) -> None:
    async def scenario() -> None:
        desktop, sent, late = Desktop(), asyncio.Event(), asyncio.Event()

        async def transcribe(audio: bytes) -> str:
            sent.set()
            try:
                await late.wait()
            except asyncio.CancelledError:
                pass  # a transport may still deliver its reply after cancellation
            return "save the draft"

        g = gateway(desktop, transcribe)
        route = AsyncMock(return_value={"action": "look"})
        with (
            patched("session", "Executor", scripted("click 500 500 Save")),
            patch.object(routing, "route_request", route),
        ):
            await speak(g)
            await asyncio.wait_for(sent.wait(), 5)
            utterance = g.pending
            if stopped:
                await g.stop("button")
            late.set()
            await asyncio.wait_for(asyncio.gather(utterance, return_exceptions=True), 5)
        await g.http.aclose()
        if stopped:
            assert desktop.injected == [] and route.await_count == 0
        else:
            assert desktop.injected == [(1, "click")]

    asyncio.run(scenario())


def test_a_reply_for_a_replaced_task_is_never_injected() -> None:
    async def scenario() -> None:
        desktop, gate, started = Desktop(), asyncio.Event(), []
        g = gateway(desktop, AsyncMock(return_value="save the draft"))
        route = AsyncMock(return_value={"action": "look"})
        with (
            patched(
                "session", "Executor", scripted("click 500 500 Save", gate, started)
            ),
            patch.object(routing, "route_request", route),
            patch.object(routing, "judge_for_task", judge_by(route)),
        ):
            await speak(g)
            for _ in range(300):
                if started:
                    break
                await asyncio.sleep(0.01)
            first = g.task
            await speak(
                g
            )  # a second request replaces the first while its reply is still out
            second = g.pending
            gate.set()
            await asyncio.wait_for(asyncio.gather(second, return_exceptions=True), 5)
            await asyncio.wait_for(asyncio.gather(first, return_exceptions=True), 5)
        await g.http.aclose()
        assert started[0].stopped.is_set()
        assert desktop.injected == [(1, "click")]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("stage", "transcript"),
    [
        ("recording", ""),
        ("transcribing", ""),
        ("transcribing", "Thanks for watching"),
        ("transcribing", None),
        ("stalled", "停"),
        ("failed", None),
    ],
)
@pytest.mark.parametrize("speech_in_steps", [False, True])
def test_native_typed_correction_wins_over_background_audio(
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    transcript: str | None,
    speech_in_steps: bool,
) -> None:
    """Background audio or a stalled recognizer could block a typed correction."""
    settings = Settings(
        desktop=True,
        native_client=True,
        task_progress=True,
        speech_in_steps=speech_in_steps,
    )
    patch_all(monkeypatch, "session", "settings", settings)

    async def scenario() -> None:
        desktop, gate = Desktop(), asyncio.Event()
        started: list[Executor] = []
        recognizing, recognized = asyncio.Event(), asyncio.Event()

        async def transcribe(audio: bytes) -> str:
            recognizing.set()
            if stage == "stalled":
                try:
                    await recognized.wait()
                except asyncio.CancelledError:
                    # Note (Zihao Wang): a transport can finish a pending read even after cancellation.
                    pass
            elif stage != "failed":
                await recognized.wait()
            else:
                pass
            if transcript is None:
                raise httpx.ReadTimeout("ASR failed")
            else:
                return transcript

        session = gateway(desktop, transcribe)
        session.clients.add(AsyncMock())
        session.desktop_connected = True
        route = AsyncMock(return_value={"action": "look"})
        monkeypatch.setattr(routing, "route_request", route)
        monkeypatch.setattr(routing, "judge_for_task", judge_by(route))
        line = "click 500 500 11am"
        patch_all(monkeypatch, "session", "Executor", scripted(line, gate, started))
        async with session.http:
            session.submit_bar_text("book the 10am one")
            original = session.pending
            assert original is not None
            while not started and not original.done():
                await asyncio.sleep(0)
            await session.on_mic(LOUD)
            if stage in ("transcribing", "stalled"):
                await end_speech(session)
                await recognizing.wait()
            elif stage == "failed":
                for _ in range(2):
                    await session.on_mic(bytes(len(LOUD)))
                await recognizing.wait()
            else:
                pass
            correction = "no, book the 11am one"
            session.schedule_bar_command("compose")
            if stage == "stalled":
                monkeypatch.setattr(routing, "TYPED_STOP_WAIT_SECONDS", 0)
                session.submit_bar_text("make that 10:30")
            else:
                pass
            session.submit_bar_text(correction)
            if stage == "recording":
                await end_speech(session)
            else:
                pass
            assert session.pending is not None
            if stage == "stalled":
                await session.pending
            else:
                recognized.set()
            if session.pending is not None:
                await session.pending
            else:
                pass
            assert [call.args[3] for call in route.await_args_list] == [
                "book the 10am one",
                correction,
            ]
            assert session.task_text == correction and original.cancelled()
            assert desktop.injected == [(1, "click")]

    asyncio.run(asyncio.wait_for(scenario(), 5))


def native_session(desktop: Desktop, panel: Bar) -> tuple[Gateway, Mock]:
    session = Gateway()
    session.tabs = Tabs([desktop])
    session.clients.add(AsyncMock())
    session.desktop_connected = True
    bar = Mock()
    bar.send.side_effect = panel.apply
    bar.process.poll.return_value = None
    session.bar = bar
    return session, bar


@pytest.mark.parametrize("task_progress", [False, True])
def test_ignored_text_during_speech_returns_the_bar_to_the_running_task(
    monkeypatch: pytest.MonkeyPatch, task_progress: bool
) -> None:
    """Typing over background audio left the bar listening even after the task ended."""
    settings = Settings(desktop=True, native_client=True, task_progress=task_progress)
    patch_all(monkeypatch, "session", "settings", settings)

    async def scenario() -> None:
        desktop, gate = Desktop(), asyncio.Event()
        desktop.stop_capture = AsyncMock()
        started: list[Executor] = []
        panel = Bar(chinese=True)
        session, bar = native_session(desktop, panel)
        route = AsyncMock(side_effect=[{"action": "look"}, {"action": "ignore"}])
        monkeypatch.setattr(routing, "route_request", route)
        monkeypatch.setattr(routing, "judge_for_task", judge_by(route))
        executor = scripted("click 500 500 Save", gate, started)
        patch_all(monkeypatch, "session", "Executor", executor)
        async with session.http:
            await session.broadcast({"type": "session_state", "connected": True})
            await session.receive_mic_state({"active": True})
            session.submit_bar_text("save the draft")
            original = session.pending
            assert original is not None
            while not started and not original.done():
                await asyncio.sleep(0)
            await session.on_mic(LOUD)
            assert panel.view().phase is Phase.HEARING
            session.schedule_bar_command("compose")
            session.submit_bar_text("谢谢")
            assert panel.view().phase is Phase.WORKING
            assert session.pending is not None
            await session.pending
            bar.send.assert_any_call(
                {"type": "ignored", "text": "谢谢", "from_text": True}
            )
            assert session.task is original and not original.done()
            assert panel.view().phase is Phase.WORKING
            desktop.stop_capture.assert_not_called()
            gate.set()
            await original
            desktop.stop_capture.assert_awaited_once_with(
                desktop.screen_stream.generation
            )
            assert desktop.injected == [(1, "click")]
            assert panel.view().phase is Phase.IDLE
            assert panel.view().mic_active

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize(
    ("source", "finish_during_input"),
    [
        ("text", False),
        ("text_during_speech", False),
        ("voice", False),
        ("text", True),
        ("voice", True),
        ("command", True),
        ("stop", False),
        ("stop_after_pause", False),
    ],
)
def test_native_progress_preserves_the_task_and_respects_stop(
    monkeypatch: pytest.MonkeyPatch, source: str, finish_during_input: bool
) -> None:
    """Asking for progress in the native capsule used to replace the running task."""
    settings = Settings(desktop=True, native_client=True, task_progress=True)
    patch_all(monkeypatch, "session", "settings", settings)

    async def scenario() -> None:
        desktop, gate, started = Desktop(), asyncio.Event(), []
        question = "能告诉我现在完成了哪些步骤吗？"
        panel = Bar(chinese=True)
        session, bar = native_session(desktop, panel)
        stopping = source in ("stop", "stop_after_pause")
        transcript = (
            "停" if stopping else {"command": "打开下一份草稿"}.get(source, question)
        )
        session.transcribe = AsyncMock(return_value=transcript)
        follow_up = "look" if source == "command" else "progress"
        route = AsyncMock(side_effect=[{"action": "look"}, {"action": follow_up}])
        monkeypatch.setattr(routing, "route_request", route)
        monkeypatch.setattr(routing, "judge_for_task", judge_by(route))
        line = "done Saved" if finish_during_input else "click 500 500 Save"
        patch_all(monkeypatch, "session", "Executor", scripted(line, gate, started))
        async with session.http:
            await session.broadcast({"type": "session_state", "connected": True})
            session.schedule_bar_command("compose")
            session.submit_bar_text("save the draft")
            original = session.pending
            while not started and not original.done():
                await asyncio.sleep(0)
            if source == "text":
                session.schedule_bar_command("compose")
            else:
                await session.on_mic(LOUD)
            if source == "stop_after_pause":
                # Note (Zihao Wang): the stop in the new segment must beat cleanup of the combined transcript.
                await end_speech(session)
                await session.on_mic(LOUD)
                monkeypatch.setattr(routing, "TYPED_STOP_WAIT_SECONDS", 0)
            else:
                pass
            # Typing holds the task. A sound does not: only a verdict on its words can.
            assert session.executor.may_act.is_set() is (source != "text")
            if finish_during_input:
                gate.set()
                # The words may change the task, so it does not report its end before they are judged.
                await asyncio.sleep(0.05)
                assert not original.done()
            else:
                pass
            if source == "text_during_speech":
                session.schedule_bar_command("compose")
                session.submit_bar_text(question)
            elif source == "text":
                session.submit_bar_text(question)
            else:
                await end_speech(session)
            if stopping:
                # The microphone has finished a stop, but ASR has not returned yet.
                pending_stop = session.pending
                session.schedule_bar_command("compose")
                session.submit_bar_text(question)
                assert session.pending is pending_stop
            else:
                pass
            if session.pending is not None:
                await session.pending
            else:
                pass
            assert not session.composing
            if finish_during_input:
                await asyncio.wait([original])
            else:
                pass
            replies = [
                call.args[0]
                for call in bar.send.call_args_list
                if call.args[0].get("requested")
            ]
            view = panel.view()
            # A spoken stop phrase is judged as well, and once more when it was read ahead of its turn.
            assert route.await_count in (2, 3)
            if source == "command":
                assert session.task_text == transcript and not replies
            elif finish_during_input:
                assert view.phase is Phase.IDLE and view.assistant_text == "Saved"
                assert "Saved" in view.status
                assert len(replies) == 1 and not desktop.injected
            elif stopping:
                assert view.phase is Phase.STOPPED
                assert original.cancelled() and not replies and not desktop.injected
            else:
                assert session.task is original and not original.done()
                assert view.phase is Phase.WORKING
                (reply,) = replies
                assert view.assistant_kind == reply["kind"] == "progress"
                assert view.assistant_text and view.assistant_text == reply["text"]
                gate.set()
                await original
                assert desktop.injected == [(1, "click")]

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("switched", [False, True])
def test_a_window_switch_while_confirming_cancels_the_click(
    switched: bool,
) -> None:
    async def scenario() -> None:
        desktop, asked = Desktop(), []

        async def yes(action: dict) -> bool:
            asked.append(action)
            if switched:
                desktop.window = 2  # a dialog took the front while the user answered
            return True

        agent = scripted("ask click 500 500 Send")(
            "", "fake", Tabs([desktop]), AsyncMock(), yes
        )
        agent.may_act.set()
        if switched:
            # The request may end here or ask again about the new window; this yes must not click there.
            with contextlib.suppress(PlaywrightError):
                await asyncio.wait_for(agent.run("Send it"), 5)
            assert len(desktop.injected) == len(asked) - 1
        else:
            await asyncio.wait_for(agent.run("Send it"), 5)
            assert desktop.injected == [(1, "click")]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "source, goes_on", [("speech", True), (None, False), ("text", False)]
)
def test_the_screen_is_captured_as_long_as_the_task_goes_on(
    monkeypatch: pytest.MonkeyPatch, source: str | None, goes_on: bool
) -> None:
    patch_all(monkeypatch, "session", "DESKTOP", True)
    patch_all(monkeypatch, "session", "MACOS", True)

    async def scenario() -> None:
        desktop = Desktop()
        desktop.stop_capture = AsyncMock()
        g = gateway(desktop, AsyncMock())
        g.executor = Executor("", "fake", g.tabs, AsyncMock(), AsyncMock())
        g.executor.may_act.set()
        monkeypatch.setattr(g, "locked_task", lambda: "a running task")
        if source == "speech":
            await g.on_mic(LOUD)
        else:
            g.hold(source=source)
        await asyncio.sleep(0)
        assert g.executor.may_act.is_set() is goes_on
        assert desktop.stop_capture.await_count == (not goes_on)
        await g.http.aclose()

    asyncio.run(scenario())


def test_an_old_release_does_not_end_a_newer_hold() -> None:
    async def scenario() -> None:
        g = gateway(Desktop(), AsyncMock())
        g.executor = Executor("", "fake", g.tabs, AsyncMock(), AsyncMock())
        g.executor.may_act.set()
        g.hold()
        g.speech = [b"chunk"]  # the user is speaking again
        g.release()
        assert not g.executor.may_act.is_set()
        g.speech = []
        g.pending = asyncio.create_task(
            asyncio.sleep(10)
        )  # the new words are being transcribed
        g.release()
        assert not g.executor.may_act.is_set()
        g.pending.cancel()
        g.pending = None
        g.release()
        assert g.executor.may_act.is_set()
        await g.http.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("blocked", [False, True])
def test_a_buffered_microphone_packet_cannot_replace_a_typed_desktop_stop(
    blocked: bool,
) -> None:
    """The desktop kept working when a sound followed a typed stop in the same turn."""

    async def scenario() -> None:
        g = gateway(Desktop(), AsyncMock(return_value=""))
        release = asyncio.Event()
        events = []

        async def deliver(event: dict) -> None:
            events.append(event["type"])
            if blocked and event["type"] == "user_text":
                await release.wait()

        g.broadcast = deliver
        async with g.http:
            active = g.task = asyncio.create_task(asyncio.Event().wait())
            g.start_text("Stop now!", 0)
            command = g.pending
            assert command is not None
            try:
                with patch.object(g, "start_connecting"):
                    await g.on_mic(LOUD)
                await asyncio.wait([active], timeout=1)
                assert active.cancelled()
                assert g.speech == [LOUD]
            finally:
                release.set()
                active.cancel()
                await asyncio.gather(active, command, return_exceptions=True)
            assert events == ["user_text", "speech_started", "stopped"]

    asyncio.run(scenario())


def test_ignore_can_still_decline_an_initial_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        desktop = Desktop()
        session = listening_task(monkeypatch, desktop, "Lunch is ready.", AsyncMock())
        agent = session.executor
        assert agent is not None

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            yield "ignore\n"

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            assert await agent.run("Lunch is ready.") is IGNORED
        assert not desktop.injected

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("ending", ["ignore", "done All set"])
@pytest.mark.parametrize("in_flight", [True, False])
def test_background_speech_does_not_end_or_stall_a_screen_task(
    monkeypatch: pytest.MonkeyPatch, ending: str, in_flight: bool
) -> None:
    """The next look can make progress even before the speaker pauses."""

    async def scenario() -> None:
        desktop = Desktop()
        router = AsyncMock()
        session = listening_task(monkeypatch, desktop, "Lunch is ready.", router)
        agent = session.executor
        assert agent is not None and agent.may_act.speech is not None
        agent.may_act.speech.pause_seconds = 30.0
        prompts: list[str] = []

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                await speak(session)
                assert session.pending is not None
                await session.pending
                yield "click 200 300 Calendar\n"
            elif len(prompts) == 2:
                assert "Lunch is ready" in text
                if in_flight:
                    for _ in range(6):
                        await session.on_mic(LOUD)
                    assert session.first_words.job is not None
                    await session.first_words.job
                    assert not agent.may_act.understood.is_set()
                else:
                    await speak(session)
                    assert session.pending is not None
                    await session.pending
                yield f"retain none\n{ending}\n"
            elif len(prompts) == 3:
                assert agent.may_act.understood.is_set() != in_flight
                assert desktop.injected == [(1, "click")]
                yield "retain none\nclick 400 400 Friday\n"
            elif len(prompts) == 4 and not in_flight and ending == "ignore":
                assert "Lunch is ready" not in text and len(desktop.injected) == 1
                yield "click 400 400 Friday\n"
            elif len(prompts) == 6:
                assert in_flight and "Lunch is ready" not in text
                assert len(desktop.injected) == 2
                yield "done Selected\n"
            else:
                assert len(prompts) <= 5
                assert len(desktop.injected) == 2
                if session.speech:
                    await end_speech(session)
                    assert session.pending is not None
                    await session.pending
                else:
                    pass
                yield "retain none\ndone Selected\n"

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            assert await agent.run(session.task_words[0]) == "Selected"
        assert desktop.injected == [(1, "click"), (1, "click")]
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 4))


@pytest.mark.parametrize(
    ("words", "decision", "expected"),
    [
        ("它怎么又点错了", "retain none\nclick 500 500 Like", [200, 500, 800]),
        ("它怎么又点错了", "retain none\nclick 500 800 Like", [200, 500, 800]),
        (
            "Look, it missed the heart again.",
            "retain none\nclick 500 800 Like",
            [200, 500, 800],
        ),
        ("它怎么又把第一条点错了", "retain none\nclick 500 800 Like", [200, 500, 800]),
        ("小周，下一条你来", "retain none\nclick 500 800 Like", [200, 500, 800]),
        ("小王，跳过下一条。", "retain none\nclick 500 800 Like", [200, 500, 800]),
        (
            "It missed the first one.",
            "retain none\nclick 500 800 Like",
            [200, 500, 800],
        ),
        (
            "它又点错了，跳过下一条。",
            'retain ["跳过下一条"]\nclick 500 800 Like',
            [200, 800],
        ),
        (
            "It missed again, skip the next one.",
            'retain ["skip the next one"]\nclick 500 800 Like',
            [200, 800],
        ),
        ("午饭准备好了。", "retain none\nclick 500 800 Like", [200, 500, 800]),
        (
            "它又点错了跳过第二条",
            'retain ["跳过第二条"]\nclick 500 800 Like',
            [200, 800],
        ),
        (
            "Take the last one.",
            'retain ["Take the last one"]\nclick 500 800 Like',
            [200, 800],
        ),
        ("跳过下一条。", 'retain ["跳过下一条。"]\nclick 500 800 Like', [200, 800]),
        (
            "第三条就不点了吧。",
            'retain ["第三条就不点了吧"]\nclick 500 500 Like',
            [200, 500],
        ),
        (
            "Skip the next item.",
            'retain ["Skip the next item"]\nclick 500 800 Like',
            [200, 800],
        ),
        (
            "Take the last one instead.",
            'retain ["Take the last one instead"]\nclick 500 802 Like\nclick 500 500 Like',
            [200, 802],
        ),
        (
            "李雷，你把那边改成只看第一条吧。",
            "retain none\ndone Checked",
            [200, 500, 800],
        ),
        ("Lunch is ready.", "retain none\ndone Checked", [200, 500, 800]),
        ("Lunch is ready.", "done Checked", [200]),
        ("等等，不对。", "retain none\ndone Checked", [200]),
        (
            "Skip the next item instead.",
            'retain ["Skip the next item instead"]\nclick 500 800 Like',
            [200, 800],
        ),
        (
            "等下，点两条就够了。",
            'retain ["点两条就够了"] total 2\ndone Liked both',
            [200, 500],
        ),
        (
            "A pair will do.",
            'retain ["A pair will do"] total 2\nclick 500 800 Like',
            [200, 500],
        ),
        (
            "Actually, only skip the first two posts.",
            'retain ["skip the first two"]\nclick 500 800 Like',
            [200, 800],
        ),
        (
            "改成只跳过前两条。",
            'retain ["只跳过前两条"]\nclick 500 800 Like',
            [200, 800],
        ),
        (
            "Actually, only like the first two posts.",
            'retain ["only like the first two posts"] total 2\nclick 500 800 Like',
            [200, 500],
        ),
        (
            "改一下，只点赞前两条，第三条不要点。",
            'retain ["只点赞前两条"] total 2\nclick 500 800 Like',
            [200, 500],
        ),
        ("改成只点赞第一条。", 'retain ["只点赞第一条"] total 1\ndone Checked', [200]),
        (
            "Actually, like the last post instead.",
            'retain ["last post instead"]\nclick 500 800 Like',
            [200, 800],
        ),
    ],
)
def test_speech_after_first_click_in_a_plan(
    monkeypatch: pytest.MonkeyPatch, words: str, decision: str, expected: list[int]
) -> None:
    """Dismissing a remark could end the sequence after just one click."""

    async def scenario() -> None:
        router = AsyncMock()
        desktop = Desktop()
        session = listening_task(monkeypatch, desktop, words, router)
        agent = session.executor
        assert agent is not None
        clicks: list[int] = []
        prompts: list[str] = []

        async def act(
            target: Target,
            action: dict[str, int],
            control: object = None,
            **kwargs: object,
        ) -> None:
            clicks.append(action["y"])
            if len(clicks) == 1:
                await speak(session)
                assert session.pending is not None
                await session.pending
            else:
                pass

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                yield "click 500 200 Like\n"
                yield "click 500 500 Like\nclick 500 800 Like\n"
            elif "New speech:" in text:
                assert words in text
                yield decision + "\n"
            else:
                yield "done Checked\n"

        monkeypatch.setattr(desktop, "act", act)
        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            assert await agent.run("Like all three posts in order.") == "Checked"
        if words == "第三条就不点了吧。":
            for prompt in (prompts[1], prompts[-1]):
                assert "第三条就不点了吧" in prompt
        else:
            pass
        assert clicks == expected
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("proposal", ["click 500 800 Like", "done All liked"])
def test_dismissed_speech_cannot_skip_a_post_or_spend_an_action_step(
    monkeypatch: pytest.MonkeyPatch, proposal: str
) -> None:
    """Each reply plans just one click, and a remark follows every click."""
    patch_all(monkeypatch, "executor", "MAX_STEPS", 5)

    async def scenario() -> None:
        desktop = Desktop()
        router = AsyncMock()
        words = "Lunch is ready."
        session = listening_task(monkeypatch, desktop, words, router)
        agent = session.executor
        assert agent is not None
        clicks: list[int] = []
        remarks = 0

        async def act(
            target: Target, action: dict[str, int], *args: object, **kwargs: object
        ) -> None:
            clicks.append(action["y"])
            await speak(session)
            assert session.pending is not None
            await session.pending

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            nonlocal remarks
            if "New speech:" in text:
                assert words in text
                remarks += 1
                yield f"retain none\n{proposal}\n"
            elif len(clicks) < 3:
                assert words not in text
                yield f"click 500 {200 + 300 * len(clicks)} Like\n"
            else:
                assert words not in text
                yield "done Checked\n"

        monkeypatch.setattr(desktop, "act", act)
        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            assert await agent.run("Like all three posts in order.") == "Checked"
        assert clicks == [200, 500, 800]
        assert remarks == 3
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("next_step", ["done Finished", "click 500 500 Star", "wait"])
def test_a_spoken_total_is_checked_without_a_saved_plan(
    monkeypatch: pytest.MonkeyPatch, next_step: str
) -> None:
    async def scenario() -> None:
        router = AsyncMock()
        desktop = Desktop()
        session = listening_task(monkeypatch, desktop, "等下，点两条就够了。", router)
        agent = session.executor
        assert agent is not None
        prompts: list[str] = []
        events = AsyncMock()
        agent.emit = events

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                yield "click 100 100 Open\nclick 500 200 Star\n"
                await speak(session)
                assert session.pending is not None
                await session.pending
            elif len(prompts) == 2:
                yield 'retain ["点两条就够了"] total 2\ndone Starred both\n'
            elif len(prompts) == 3:
                assert "1 of 2" in text
                yield next_step + "\n"
            elif len(prompts) == 4 and next_step == "wait":
                assert "1 of 2" in text
                yield "click 500 500 Star\n"
            elif len(prompts) == (5 if next_step == "wait" else 4):
                assert "2 of 2" in text
                yield "click 500 800 Star\n"
            else:
                assert len(prompts) <= 6
                yield "done Checked\n"

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            await agent.run("Open the page and star three items.")
        results = [
            call.args[0]
            for call in events.await_args_list
            if call.args[0].get("type") == "done"
        ]
        assert len(results) == 1
        if next_step.startswith("done"):
            assert results[0]["status"] == "failed"
            assert "1 of 2" in results[0]["answer"]
            assert len(desktop.injected) == 2
        else:
            assert results[0]["status"] == "completed"
            assert len(desktop.injected) == 3
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 6))


def test_new_speech_after_a_single_click_precedes_the_next_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        router = AsyncMock()
        desktop = Desktop()
        words = "Skip the next item."
        session = listening_task(monkeypatch, desktop, words, router)
        agent = session.executor
        assert agent is not None
        prompts: list[str] = []

        async def finish() -> None:
            await asyncio.sleep(0.15)
            await end_speech(session)
            assert session.pending is not None
            await session.pending

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                yield "click 500 200 Star\n"
                await session.on_mic(LOUD)
                tasks.create_task(finish())
            elif len(prompts) == 2:
                assert words in text
                yield 'retain ["Skip the next item"]\nclick 500 800 Star\n'
            else:
                yield "done Checked\n"

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http, asyncio.TaskGroup() as tasks:
            assert await agent.run("Star three items in order.") == "Checked"
        assert len(desktop.injected) == 2
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize(
    "change", ["none", "delayed", "button", "window", "confirmation", "stop"]
)
def test_interrupt_between_two_streamed_clicks(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    async def scenario() -> None:
        router = AsyncMock()
        desktop = Desktop()
        session = listening_task(monkeypatch, desktop, "Lunch is ready.", router)
        agent = session.executor
        assert agent is not None
        agent.confirm = AsyncMock(return_value=False)
        ready = asyncio.Event()
        presses: list[int] = []

        async def act(
            target: Target, action: dict[str, int], *args: object, **kwargs: object
        ) -> None:
            presses.append(action["y"])
            if change == "button":
                out = io.BytesIO()
                Image.new("RGB", (64, 40), "black").save(out, "JPEG")
                monkeypatch.setattr(
                    desktop, "screenshot", AsyncMock(return_value=out.getvalue())
                )
            elif change == "window":
                desktop.window += 1
            else:
                pass

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            if not presses:
                yield "click 500 200 Like\n"
                await speak(session)
                assert session.pending is not None
                await session.pending
                yield "click 500 500 Like\n"
                if change == "delayed":
                    await asyncio.sleep(1.3)
                else:
                    pass
                yield "click 500 800 Like\n"
            elif "New speech:" in text:
                if change == "confirmation":
                    yield "retain none\nask click 500 800 Send\n"
                elif change == "stop":
                    ready.set()
                    await asyncio.Event().wait()
                else:
                    yield "retain none\nclick 500 500 Like\n"
            elif change in ("button", "window") and presses == [200]:
                assert "Lunch is ready" not in text
                yield "click 500 500 Like\n"
            else:
                yield "done Checked\n"

        monkeypatch.setattr(desktop, "act", act)
        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            task = session.task = asyncio.create_task(agent.run("Like three posts."))
            if change == "stop":
                await ready.wait()
                monkeypatch.setattr(session, "transcribe", AsyncMock(return_value="停"))
                await speak(session)
                assert session.pending is not None
                await session.pending
                assert task.cancelled()
            else:
                await task
        if change == "confirmation":
            agent.confirm.assert_awaited_once()
        else:
            agent.confirm.assert_not_awaited()
        if change in ("stop", "confirmation"):
            assert presses == [200]
        elif change in ("none", "delayed"):
            assert presses == [200, 500, 800]
        else:
            assert presses == [200, 500]
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize(
    ("words", "correction", "total"),
    [
        ("改一下，只点赞前两条，第三条不要点。", True, 2),
        ("改成只点赞第一条。", True, 1),
        ("Lunch is ready.", False, 1),
    ],
)
def test_done_with_a_new_limit_checks_the_actions_already_taken(
    monkeypatch: pytest.MonkeyPatch, words: str, correction: bool, total: int
) -> None:
    async def scenario() -> None:
        desktop = Desktop()
        router = AsyncMock()
        session = listening_task(monkeypatch, desktop, words, router)
        session.task_words = [
            "Like all three posts in order." if correction else "Like the first post."
        ]
        agent = session.executor
        assert agent is not None
        prompts: list[str] = []

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                yield "click 500 500 Like\n"
            elif len(prompts) == 2:
                assert len(desktop.injected) == 1
                await speak(session)
                assert session.pending is not None
                await session.pending
                yield "done Old plan\n"
            elif len(prompts) == 3:
                assert words in text
                if not correction:
                    yield "retain none\ndone Checked\n"
                else:
                    yield f'retain ["{words}"]\ndone Liked two posts\n'
            elif not correction:
                assert len(prompts) == 4 and words not in text
                yield "done Checked\n"
            else:
                assert len(prompts) <= 5
                assert words in text and "New speech:" not in text
                assert f"Successful inputs so far: {len(desktop.injected)}." in text
                if total == 2 and "Successful inputs so far: 1." in text:
                    yield "click 500 500 Like\n"
                else:
                    yield "done Checked\n"

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            assert await agent.run(session.task_words[0]) == "Checked"
        assert desktop.injected == [(1, "click")] * total
        assert len(prompts) == 3 + total
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_ignore_dismisses_the_remark_and_keeps_the_correction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        desktop = Desktop()
        router = AsyncMock()
        session = listening_task(monkeypatch, desktop, "Saturday instead.", router)
        agent = session.executor
        assert agent is not None
        prompts: list[str] = []

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                yield 'retain ["Saturday instead"]\nclick 200 300 Calendar\n'
            elif len(prompts) == 2:
                monkeypatch.setattr(
                    session, "transcribe", AsyncMock(return_value="Lunch is ready.")
                )
                await speak(session)
                assert session.pending is not None
                await session.pending
                yield "done Old plan\n"
            elif len(prompts) == 3:
                assert "Lunch is ready" in text
                yield "retain none\nignore\n"
            elif len(prompts) == 4:
                assert "Saturday instead" in text and "Lunch is ready" not in text
                yield "click 400 400 Saturday\n"
            else:
                assert len(prompts) == 5
                yield "done Selected Saturday\n"

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            await speak(session)
            assert session.pending is not None
            await session.pending
            assert await agent.run(session.task_words[0]) == "Selected Saturday"
        assert desktop.injected == [(1, "click"), (1, "click")]
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 4))


def test_second_done_waits_for_evidence_and_a_partial_correction_wakes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        desktop = Desktop()
        router = AsyncMock()
        session = listening_task(monkeypatch, desktop, "Lunch is ready.", router)
        agent = session.executor
        assert agent is not None
        second = asyncio.Event()
        prompts: list[str] = []

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                await session.on_mic(LOUD)
                yield "done Friday\n"
            elif len(prompts) == 2:
                second.set()
                yield "done Friday\n"
            elif len(prompts) == 3:
                assert not agent.may_act.understood.is_set()
                assert "Saturday instead" in text
                monkeypatch.setattr(
                    session, "transcribe", AsyncMock(return_value="Saturday instead.")
                )
                await end_speech(session)
                assert session.pending is not None
                await session.pending
                yield "click 300 200 Saturday\n"
            else:
                assert len(prompts) == 4 and "Saturday instead" in text
                yield 'retain ["Saturday instead"]\ndone Saturday\n'

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            task = session.task = asyncio.create_task(agent.run(session.task_words[0]))
            await second.wait()
            await asyncio.sleep(0.05)
            assert len(prompts) == 2 and not task.done()
            session.first_words.settled_text = "Saturday instead."
            await session.first_words.hear("Saturday instead.", is_final=False)
            assert await task == "Saturday"
        assert desktop.injected == [(1, "click")]
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))


REVISIONS = {
    # What the user says, the words in it that change the message, and what must be sent.
    "none": ((), "", ("Alex", "15")),
    "recipient": (("Send it to Alex... no, Alice.",), "Alice", ("Alice", "15")),
    "number": (("不对，amount 是 fifty，不是 fifteen。",), "fifty", ("Alex", "50")),
    "long_pause": (("不对，发给", "Alice."), "Alice", ("Alice", "15")),
    "stop": (("停",), "", None),
}


@pytest.mark.parametrize(
    ("revision", "moment"),
    [
        ("none", "reply"),
        *((name, "request") for name in ("recipient", "number", "long_pause")),
        *(
            (name, moment)
            for name in ("recipient", "number", "long_pause", "stop")
            for moment in ("reply", "between")
        ),
    ],
)
def test_a_revised_message_is_sent_once_and_only_as_revised(
    monkeypatch: pytest.MonkeyPatch, revision: str, moment: str
) -> None:
    """The user revises a message before the model request, before its reply is performed, or just before Send."""
    utterances, change, expected = REVISIONS[revision]

    async def scenario() -> None:
        desktop, router = Desktop(), AsyncMock()
        session = listening_task(monkeypatch, desktop, "", router)
        session.task_words = ["Send 15 dollars to Alex."]
        agent = session.executor
        assert agent is not None
        agent.confirm = AsyncMock(return_value=True)
        form = {"To": "", "Amount": ""}
        sent: list[tuple[str, str]] = []
        inputs: list[str] = []
        focused = ""
        revised = False
        inputs_at_revision = 0

        async def say(words: str) -> None:
            monkeypatch.setattr(session, "transcribe", AsyncMock(return_value=words))
            for _ in range(6):
                await session.on_mic(LOUD)
            # A pause inside the sentence, too short to end it.
            for _ in range(2):
                await session.on_mic(bytes(len(LOUD)))
            await session.on_mic(LOUD)

        async def finish_saying() -> None:
            # Time in which the old message would go out if speech did not hold Send.
            await asyncio.sleep(0.05)
            assert not sent
            await end_speech(session)
            assert session.pending is not None
            await session.pending

        async def revise(group: asyncio.TaskGroup) -> None:
            nonlocal revised, inputs_at_revision
            revised, inputs_at_revision = True, len(inputs)
            for words in utterances[:-1]:
                await say(words)
                await end_speech(session)
                assert session.pending is not None
                await session.pending
            await say(utterances[-1])
            group.create_task(finish_saying())

        async def act(
            target: Target,
            action: dict[str, str | int],
            *args: object,
            **kwargs: object,
        ) -> None:
            nonlocal focused
            inputs.append(str(action["action"]))
            if action["action"] == "type":
                form[focused] = str(action["text"])
            elif action["y"] == 800:
                sent.append((form["To"], form["Amount"]))
            elif action["y"] == 200:
                focused = "To"
            else:
                focused = "Amount"
            # The fourth input leaves only Send of the reply's five actions.
            if moment == "between" and len(inputs) == 4 and not revised:
                await revise(group)
            else:
                pass

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            heard = bool(change) and change in text
            recipient, amount = expected if heard else ("Alex", "15")
            if "New speech:" in text:
                yield f'retain ["{change}"]\n'
            else:
                pass
            if moment == "reply" and utterances and not revised:
                await revise(group)
            else:
                pass
            steps = []
            for field, value, y in (("To", recipient, 200), ("Amount", amount, 500)):
                if form[field] != value:
                    click = [] if focused == field else [f"click 500 {y} {field}"]
                    steps += [*click, f"type {value}"]
                else:
                    pass
            steps = ["done Sent"] if sent else [*steps, "click 500 800 Send"]
            # After a correction the executor asks for one action at a time.
            if "Take one action" in text or "Give one action" in text:
                steps = steps[:1]
            else:
                pass
            yield "".join(f"{step}\n" for step in steps)

        async def screenshot(**kwargs: object) -> bytes:
            # Every input shows on the screen, or the executor calls it ineffective.
            out = io.BytesIO()
            Image.new("L", (64, 40), 40 * len(inputs) % 256).save(out, "JPEG")
            return out.getvalue()

        monkeypatch.setattr(desktop, "screenshot", screenshot)
        monkeypatch.setattr(desktop, "act", act)
        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http, asyncio.TaskGroup() as group:
            if moment == "request":
                await revise(group)
                # The whole revision is heard before the model is first asked.
                await asyncio.sleep(0.2)
            else:
                pass
            task = session.task = group.create_task(agent.run(session.task_words[0]))
            await asyncio.wait([task])
            if expected is None:
                assert task.cancelled() and agent.stopped.is_set()
                assert len(inputs) == inputs_at_revision and not sent
            else:
                assert task.result() == "Sent"
                assert sent == [expected]
        router.assert_not_awaited()

    asyncio.run(asyncio.wait_for(scenario(), 5))
