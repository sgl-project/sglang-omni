"""Stop, hold and revision in desktop mode: an old request never reaches the desktop, a current one acts once."""

import asyncio
import contextlib
import io
from array import array
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from gateway.bar.state import Bar, Phase
from gateway.config import Settings
from gateway.executor import browser
from gateway.executor.executor import Executor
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
def test_native_typed_correction_wins_over_background_audio(
    monkeypatch: pytest.MonkeyPatch, stage: str, transcript: str | None
) -> None:
    """Background audio or a stalled recognizer could block a typed correction."""
    settings = Settings(desktop=True, native_client=True, task_progress=True)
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
            gate.set()
            await original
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
