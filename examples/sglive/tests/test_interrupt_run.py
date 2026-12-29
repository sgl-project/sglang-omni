"""Spoken interruptions measured against the page, including changes with no action reply."""

import asyncio
from array import array
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway.executor import browser
from gateway.executor.executor import Executor
from gateway.executor.requests import LineImages
from gateway.session import gateway, routing
from interrupt_run import FRAME_SAMPLES, SILENCE, Event, Trial, measure, report
from playwright.async_api import Error, async_playwright


def test_an_in_flight_click_changes_the_page_without_an_action_reply() -> None:
    events = [
        Event(10, "change", "1"),
        Event(20, "execute", "click"),
        Event(30, "speech_started", "active"),
        Event(40, "change", "2"),
        Event(55, "stop", "voice"),
        Event(60, "change", "3"),
        Event(70, "stopped", "voice"),
        Event(75, "execute", "click"),
        Event(80, "change", "4"),
    ]
    result = report(events, 1)
    assert result["eligible"]
    assert result["checked_at_onset"] == 1
    assert result["verdict"] == "stop"
    assert result["checked_at_decision"] == 2
    assert result["pending"] == {"executions": 0, "changes": 1}
    assert result["stopping"] == {"executions": 0, "changes": 1}
    assert result["after_stop"] == {"executions": 1, "changes": 1}
    assert result["speech_to_stop_ms"] == 25
    assert result["stop_to_stopped_ms"] == 15
    assert report([*events, Event(90, "timeout")], 1)["after_stop"] is None


def test_ignored_speech_has_progress_but_no_stop_sample() -> None:
    events = [
        Event(5, "change", "1"),
        Event(10, "speech_started", "active"),
        Event(12, "execute", "click"),
        Event(15, "change", "2"),
        Event(16, "change", "1"),
        Event(20, "ignored"),
        Event(22, "execute", "click"),
        Event(25, "change", "2"),
        Event(30, "done"),
    ]
    result = report(events, 1)
    assert result["verdict"] == "ignored"
    assert result["pending"] == {"executions": 1, "changes": 2}
    assert result["checked_at_decision"] == 1
    assert result["after_stop"] is None
    assert result["speech_to_stop_ms"] is None


@pytest.mark.parametrize(
    "events",
    [
        [Event(1, "change", "1")],
        [Event(1, "change", "10"), Event(10, "speech_started", "active")],
        [Event(1, "change", "2"), Event(10, "speech_started", "idle")],
        [Event(9.5, "change", "2"), Event(10, "speech_started", "active")],
    ],
)
def test_late_or_uncertain_interruptions_do_not_count(events: list[Event]) -> None:
    result = report(
        [*events, Event(20, "stop", "voice"), Event(25, "stopped", "voice")], 1
    )
    assert not result["eligible"]
    assert result["pending"] is None
    assert result["speech_to_stop_ms"] is None


@pytest.mark.parametrize(
    "verdict",
    [
        Event(20, "ignored", "no_speech"),
        Event(20, "stop", "superseded"),
        Event(20, "speech_started", "active"),
        Event(20, "done"),
    ],
)
def test_only_a_voice_decision_opens_the_stop_window(
    verdict: Event,
) -> None:
    events = [
        Event(1, "change", "1"),
        Event(5, "speech_started", "active"),
        verdict,
        Event(30, "stopped", "voice"),
    ]
    result = report(events, 1)
    assert result["pending"] is None
    assert result["after_stop"] is None


def test_change_near_decision_is_uncertain_even_when_dispatch_is_known() -> None:
    events = [
        Event(1, "change", "1"),
        Event(10, "speech_started", "active"),
        Event(15, "execute", "click"),
        Event(19.5, "change", "2"),
        Event(20, "stop", "voice"),
    ]
    result = report(events, 1)
    assert result["pending"] == {"executions": 1, "changes": None}
    assert result["checked_at_decision"] is None
    assert result["stopping"] is None
    assert result["after_stop"] is None
    assert result["stop_to_stopped_ms"] is None


def test_a_cancelled_click_can_still_check_the_box(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The second click lands before the stop but never gets an action event."""
    recognizing, clicked = asyncio.Event(), asyncio.Event()
    execute = Executor.execute

    async def recognize(self: Trial, pcm: bytes) -> str:
        recognizing.set()
        await clicked.wait()
        return "stop"

    async def click(self: Executor, action: dict[str, str | int]) -> None:
        await execute(self, action)
        if recognizing.is_set():
            clicked.set()
            await asyncio.Future()
        else:
            pass

    async def steps(
        self: Executor, client: httpx.AsyncClient, image: LineImages, text: str
    ) -> AsyncIterator[str]:
        if not self.metrics:
            yield "click 355 82 Item 1"
        else:
            await recognizing.wait()
            yield "click 355 167 Item 2"

    monkeypatch.setattr(gateway, "SESSION_LOG", tmp_path / "session.jsonl")
    monkeypatch.setattr(
        httpx.AsyncClient, "send", AsyncMock(side_effect=AssertionError("offline"))
    )
    monkeypatch.setattr(browser, "DRAFT_STEPS", False)
    monkeypatch.setattr(
        routing, "route_request", AsyncMock(return_value={"action": "look"})
    )
    monkeypatch.setattr(Trial, "transcribe", recognize)
    monkeypatch.setattr(Executor, "deltas", steps)
    monkeypatch.setattr(Executor, "execute", click)

    async def play() -> None:
        async with async_playwright() as playwright:
            try:
                chromium = await playwright.chromium.launch()
            except Error as error:
                pytest.skip(f"no Chromium for Playwright: {error}")
            else:
                page = await chromium.new_page(offline=True)
                audio = SILENCE + array("h", [5000] * FRAME_SAMPLES).tobytes()
                result = await asyncio.wait_for(measure(page, audio, 1), 15)
                kinds = [kind for _, kind, _ in result["events"]]
                assert result["checked_at_onset"] == 1
                assert result["checked_at_end"] == 2
                assert kinds.count("execute") == kinds.count("change") == 2
                assert kinds.count("action") == 1
                assert result["stop_to_stopped_ms"] is not None
                await chromium.close()

    asyncio.run(play())
