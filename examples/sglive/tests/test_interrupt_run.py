"""Spoken interruptions measured against the page, including changes with no action reply."""

import asyncio
import json
import wave
from array import array
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from gateway.config import Settings
from gateway.executor import browser
from gateway.executor.executor import Executor
from gateway.executor.requests import LineImages, start_turn
from gateway.executor.tabs import Tabs
from gateway.session import gateway, routing
from gateway.session.speech import MIC_RATE
from interrupt_run import FRAME_SAMPLES, SILENCE, Event, Trial, main, measure, report
from patching import patch_all, patched
from playwright.async_api import Error, Page, async_playwright


def test_done_keeps_the_answer_separate_from_the_status() -> None:
    trial = Trial(asyncio.Event())
    done = {"type": "done", "status": "completed"}
    trial.observe({**done, "answer": "Only Item 5 is checked."})
    trial.observe(done)
    asyncio.run(trial.http.aclose())

    events = report(trial.events, 0)["events"]
    assert [(kind, detail) for _, kind, detail in events] == [
        ("done", "completed"),
        ("done_answer", "Only Item 5 is checked."),
        ("done", "completed"),
    ]
    assert events[0][0] == events[1][0]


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
        Event(10, "asr_request", "asr"),
        Event(12, "asr_returned", "asr"),
        verdict,
        Event(30, "stopped", "voice"),
    ]
    result = report(events, 1)
    assert result["pending"] is None
    assert result["before_first_asr_request"] is None
    assert result["waiting_for_first_asr_return"] is None
    assert result["after_first_asr_return"] is None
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


def test_asr_calls_use_request_times_even_when_the_partial_finishes_last() -> None:
    """A cancelled partial can be reported after the stop, having started before the full request."""
    trial = Trial(asyncio.Event())
    trial.events.extend(
        [
            Event(95, "change", "1"),
            Event(100, "speech_started", "active"),
            Event(105, "execute", "click"),
            Event(114, "change", "2"),
            Event(128, "execute", "click"),
            Event(131, "change", "3"),
            Event(140, "stop", "voice"),
        ]
    )
    for kind, start_ms, end_ms, outcome in [
        ("step", 97, 108, "returned"),
        ("asr", 120, 130, "returned"),
        ("partial_asr", 110, 145, "cancelled"),
    ]:
        trial.observe(
            {
                "type": "model_call",
                "kind": kind,
                "sent_monotonic_ns": start_ms * 1_000_000,
                "ended_monotonic_ns": end_ms * 1_000_000,
                "outcome": outcome,
            }
        )

    asyncio.run(trial.http.aclose())
    result = report(trial.events, 0.5)
    assert result["pending"] == {"executions": 2, "changes": 2}
    assert result["before_first_asr_request"] == {"executions": 1, "changes": 0}
    assert result["waiting_for_first_asr_return"] == {"executions": 1, "changes": 1}
    assert result["after_first_asr_return"] == {"executions": 0, "changes": 1}
    assert [row for row in result["events"] if row[1].startswith("asr_")] == [
        [10, "asr_request", "partial_asr"],
        [20, "asr_request", "asr"],
        [30, "asr_returned", "asr"],
        [45, "asr_cancelled", "partial_asr"],
    ]


def test_a_change_near_the_partial_reply_only_affects_the_adjoining_windows() -> None:
    events = [
        Event(1, "change", "1"),
        Event(5, "speech_started", "active"),
        Event(10, "asr_request", "partial_asr"),
        Event(14.5, "change", "2"),
        Event(18, "asr_request", "asr"),
        Event(20, "asr_returned", "asr"),
        Event(25, "ignored"),
    ]
    result = report([*events, Event(15, "asr_returned", "partial_asr")], 1)
    assert result["pending"] == {"executions": 0, "changes": 1}
    assert result["before_first_asr_request"] == {"executions": 0, "changes": 0}
    assert result["waiting_for_first_asr_return"] == {"executions": 0, "changes": None}
    assert result["after_first_asr_return"] == {"executions": 0, "changes": None}
    failed = report([*events, Event(15, "asr_raised", "partial_asr")], 1)
    assert failed["waiting_for_first_asr_return"] == {"executions": 0, "changes": 1}


def test_only_asr_replies_and_clicks_after_the_trigger_are_delayed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(gateway, "SESSION_LOG", tmp_path / "session.jsonl")

    async def check() -> None:
        def reply(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(405)
            else:
                return httpx.Response(200, json={"text": "stop"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
        monkeypatch.setattr(gateway, "ModelClient", lambda: client)
        ready = asyncio.Event()
        trial = Trial(ready, asr_delay_ms=300, click_delay_ms=250)
        click = {"type": "action_started", "action": {"action": "click"}}
        start_turn(trial.broadcast, None)
        async with client:
            with patch.object(asyncio, "sleep") as sleep:
                await trial.on_executor_event(click)
                ready.set()
                await trial.on_executor_event(
                    {"type": "action_started", "action": {"action": "wait"}}
                )
                await client.post("https://example.org/v1/chat/completions")
                await client.get("https://example.org/v1/audio/transcriptions")
                sleep.assert_not_awaited()
                await trial.on_executor_event(click)
                sleep.assert_awaited_once_with(0.25)
                sleep.reset_mock()
                assert await trial.transcribe(SILENCE) == "stop"
                sleep.assert_awaited_once_with(0.3)
        assert [
            event.kind for event in trial.events if event.kind.startswith("asr_")
        ] == [
            "asr_request",
            "asr_returned",
        ]

    asyncio.run(check())


@pytest.mark.parametrize("speech_in_steps", [True, False])
def test_replay_speech_reaches_the_next_step_or_the_separate_router(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    speech_in_steps: bool,
) -> None:
    """The replay sent speech to the router even when the browser used the next step."""
    clip = tmp_path / "clip.wav"
    with wave.open(str(clip), "wb") as audio:
        audio.setparams((1, 2, MIC_RATE, 0, "NONE", ""))
        audio.writeframes(SILENCE)
    url = "http://replay/v1"
    args = ["interrupt_run.py", str(clip), "--base-url", url + "/", "--model", "replay"]
    mode = [] if speech_in_steps else ["--no-speech-in-steps"]
    monkeypatch.setattr("sys.argv", [*args, *mode])
    monkeypatch.setattr(gateway, "SESSION_LOG", tmp_path / "session.jsonl")

    async def hear_words(page: Page, *args: object, **kwargs: object) -> dict:
        trial = Trial(asyncio.Event())
        trial.tabs = Tabs([page])
        trial.task = asyncio.current_task()
        trial.task_words = ["Check all ten boxes."]
        trial.executor = trial.make_executor(True, trial.on_executor_event)
        async with trial.http:
            await trial.on_mic(array("h", [5000] * FRAME_SAMPLES).tobytes())
            await trial.first_words.hear("Hi", is_final=False)
            if trial.first_words.judging is not None:
                await trial.first_words.judging
            else:
                pass
            final = asyncio.Event()
            final.set()
            trial.pending = asyncio.create_task(
                trial.route_utterance("Hi Sam", None, final)
            )
            await trial.pending
            if speech_in_steps:
                speech = trial.executor.may_act.speech
                assert speech is not None and "Hi Sam" in speech.observe()
            else:
                assert any(event.kind == "ignored" for event in trial.events)
        return {}

    monkeypatch.setattr("interrupt_run.measure", hear_words)
    with (
        patch("interrupt_run.async_playwright") as playwright,
        patch.object(Trial, "start_connecting"),
        patched("session", "judge_for_task", return_value="ignore") as judge,
    ):
        playwright.return_value.__aenter__.return_value = AsyncMock()
        asyncio.run(main())
    assert json.loads(capsys.readouterr().out)["speech_in_steps"] is speech_in_steps
    judgments = [call.args[1:4] for call in judge.await_args_list]
    expected = [(url, "replay", "Hi"), (url, "replay", "Hi Sam")]
    assert judgments == ([] if speech_in_steps else expected)


def test_a_cancelled_click_can_still_check_the_box(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The second click lands before the stop but never gets an action event."""
    # Note (JerroldH): the default path waits for words, but this transcript waits for the click.
    patch_all(monkeypatch, "session", "settings", Settings(speech_in_steps=False))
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
            yield "click 355 422 Item 5"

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
                assert result["checked_items_at_end"] == [1, 5]
                assert kinds.count("execute") == kinds.count("change") == 2
                assert kinds.count("action") == 1
                assert result["stop_to_stopped_ms"] is not None
                await chromium.close()

    asyncio.run(play())
