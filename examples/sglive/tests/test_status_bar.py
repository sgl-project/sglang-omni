"""Desktop status bar checks. These tests open no window and contact no model service."""

import asyncio
import io
import json
import queue
from array import array
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from gateway.bar import Bar, BarView, Phase, read_views, wave_heights
from gateway.server import Gateway

LOOK = {"type": "task", "text": "send the mail", "route": "look"}
CLICK = {
    "type": "action",
    "step": 2,
    "action": {"action": "click", "x": 512, "y": 300, "element": "Send"},
}


def last_view(events: list[dict]) -> BarView:
    bar = Bar()
    for event in events:
        bar.apply(event)
    return bar.view()


@pytest.mark.parametrize(
    "events,voice",
    [
        ([{"type": "speech_started"}], "…"),
        (
            [{"type": "speech_started"}, {"type": "user_text", "text": "打开邮件"}],
            "打开邮件 …",
        ),
        (
            [
                {"type": "speech_started"},
                {"type": "user_text", "text": "打开邮件"},
                {"type": "speech_stopped"},
            ],
            "打开邮件",
        ),
        # Noise that the recognizer heard no words in must not leave the bar looking as if it still listened.
        ([{"type": "speech_started"}, {"type": "speech_stopped"}], ""),
        # A new utterance replaces the old words at once, before any of its own are recognized.
        (
            [
                {"type": "user_text", "text": "打开邮件"},
                {"type": "speech_started"},
            ],
            "…",
        ),
        ([{"type": "user_text", "text": "typed\n  request"}], "typed request"),
    ],
)
def test_the_voice_line_follows_what_is_heard(events: list[dict], voice: str) -> None:
    assert last_view(events).voice == voice


@pytest.mark.parametrize(
    "events,phase,status",
    [
        ([LOOK], Phase.WORKING, "Looking at the screen…"),
        # Coordinates mean nothing to the person watching, the control's name does.
        ([LOOK, CLICK], Phase.WORKING, "Step 3 · click Send"),
        (
            [LOOK, CLICK, {"type": "done", "answer": "Mail sent."}],
            Phase.IDLE,
            "✓ Mail sent.",
        ),
        ([LOOK, {"type": "done", "answer": ""}], Phase.IDLE, "✓ Done"),
        # A request the router resolved by itself is over once its one action is shown: no done event follows it.
        (
            [
                {"type": "task", "text": "press enter", "route": "press_key"},
                {
                    "type": "action",
                    "step": 0,
                    "action": {"action": "press_key", "key": "Enter"},
                },
            ],
            Phase.IDLE,
            "✓ press_key Enter",
        ),
        (
            [
                LOOK,
                {
                    "type": "confirm_request",
                    "action": {**CLICK["action"], "target": "Send"},
                },
            ],
            Phase.CONFIRMING,
            'Say "confirm" or "cancel": click Send',
        ),
        (
            [
                LOOK,
                {"type": "confirm_request", "action": CLICK["action"]},
                {"type": "declined", "action": CLICK["action"]},
            ],
            Phase.IDLE,
            "Cancelled: click Send",
        ),
        (
            [LOOK, CLICK, {"type": "stopped", "reason": "voice"}],
            Phase.IDLE,
            "■ Stopped (voice)",
        ),
        # Esc pressed for some other reason reaches the gateway as a stop too, with nothing to stop.
        (
            [
                LOOK,
                {"type": "done", "answer": "Mail sent."},
                {"type": "stopped", "reason": "key"},
            ],
            Phase.IDLE,
            "✓ Mail sent.",
        ),
        (
            [LOOK, {"type": "done", "answer": ""}, {"type": "ignored", "text": "嗯"}],
            Phase.IDLE,
            "Ignored: not a request",
        ),
        (
            [LOOK, {"type": "error", "message": "ReadTimeout:\n no reply"}],
            Phase.FAILED,
            "ReadTimeout: no reply",
        ),
        # Words said while a screen task runs can fail to transcribe; the task goes on, and so must its steps on the bar.
        (
            [LOOK, {"type": "error", "message": "ReadTimeout"}, CLICK],
            Phase.WORKING,
            "Step 3 · click Send",
        ),
        # A request that follows a screen task which did end in an error is not a step of that task.
        (
            [
                LOOK,
                {"type": "error", "message": "ReadTimeout"},
                {"type": "task", "text": "press enter", "route": "press_key"},
                {
                    "type": "action",
                    "step": 0,
                    "action": {"action": "press_key", "key": "Enter"},
                },
            ],
            Phase.IDLE,
            "✓ press_key Enter",
        ),
        # Words the router ignores while a screen task runs do not stop it, so the bar keeps showing the task.
        (
            [LOOK, CLICK, {"type": "ignored", "text": "嗯"}],
            Phase.WORKING,
            "Step 3 · click Send",
        ),
        (
            [{"type": "dictation", "on": True}],
            Phase.DICTATING,
            'Say "结束听写" to leave',
        ),
        (
            [
                {"type": "dictation", "on": True},
                {
                    "type": "action",
                    "step": 0,
                    "action": {"action": "type_text", "text": "三点开会"},
                },
            ],
            Phase.DICTATING,
            "✓ type_text 三点开会",
        ),
        (
            [{"type": "dictation", "on": True}, {"type": "dictation", "on": False}],
            Phase.IDLE,
            "Dictation ended",
        ),
    ],
)
def test_the_status_line_follows_the_agent(
    events: list[dict], phase: Phase, status: str
) -> None:
    view = last_view(events)
    assert (view.phase, view.status) == (phase, status)


def test_hearing_shows_over_the_work_it_interrupts_and_gives_way_again() -> None:
    bar = Bar()
    bar.apply(LOOK)
    assert bar.apply({"type": "speech_started"}).phase is Phase.HEARING
    assert bar.apply({"type": "speech_stopped"}).phase is Phase.WORKING


def test_the_wave_rests_when_idle_and_stays_inside_its_circle() -> None:
    moments = [step * 0.05 for step in range(200)]
    assert len({tuple(wave_heights(Phase.IDLE, moment)) for moment in moments}) == 1
    for phase in (Phase.HEARING, Phase.WORKING):
        waves = [wave_heights(phase, moment) for moment in moments]
        assert len({tuple(wave) for wave in waves}) > 1
        assert all(
            len(wave) == 4 and 4 <= min(wave) <= max(wave) <= 16 for wave in waves
        )


def test_a_long_line_is_cut() -> None:
    view = last_view(
        [
            {"type": "user_text", "text": "字" * 500},
            {"type": "done", "answer": "a" * 500},
        ]
    )
    assert len(view.voice) == len(view.status) == 120


def test_event_lines_become_views_and_the_end_of_the_stream_closes_the_bar() -> None:
    lines = [
        {"type": "user_text", "text": "打开邮件"},
        # Events that change nothing on the bar must not redraw it.
        {"type": "front_text", "text": "好的"},
        LOOK,
    ]
    stream = io.BytesIO(
        "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode()
    )
    views: queue.Queue[BarView | None] = queue.Queue()
    read_views(stream, views)
    shown = [views.get_nowait() for _ in range(views.qsize())]
    assert [view and (view.voice, view.status) for view in shown] == [
        ("", "Ready"),
        ("打开邮件", "Ready"),
        ("打开邮件", "Looking at the screen…"),
        None,
    ]


def test_the_gateway_tells_the_bar_everything_but_frames_and_audio() -> None:
    gateway = Gateway()
    gateway.bar = Mock(stdin=io.BytesIO())

    async def run() -> None:
        await gateway.broadcast({"type": "frame", "jpeg": "AAAA"})
        await gateway.broadcast({"type": "front_audio", "pcm": "AAAA"})
        await gateway.broadcast({"type": "user_text", "text": "打开邮件"})
        await gateway.http.aclose()

    asyncio.run(run())
    lines = gateway.bar.stdin.getvalue().splitlines()
    assert [json.loads(line) for line in lines] == [
        {"type": "user_text", "text": "打开邮件"}
    ]


def test_a_bar_that_is_gone_does_not_stop_the_gateway() -> None:
    gateway = Gateway()
    gateway.bar = Mock()
    gateway.bar.stdin.write.side_effect = BrokenPipeError
    client = AsyncMock()
    gateway.clients.add(client)

    async def run() -> None:
        await gateway.broadcast({"type": "user_text", "text": "打开邮件"})
        await gateway.http.aclose()

    asyncio.run(run())
    client.send_text.assert_awaited_once()
    assert gateway.bar is None


def test_the_end_of_speech_is_announced() -> None:
    """Without it the bar cannot tell an utterance with no words from one that is still being spoken."""
    loud = array("h", [3000] * 2048).tobytes()
    silent = bytes(len(loud))

    async def run() -> list[str]:
        gateway = Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"text": ""})
            )
        )
        gateway.broadcast = AsyncMock()
        await gateway.on_mic(loud)
        for _ in range(6):
            await gateway.on_mic(silent)
        await gateway.http.aclose()
        return [call.args[0]["type"] for call in gateway.broadcast.await_args_list]

    assert asyncio.run(run()) == ["speech_started", "speech_stopped"]
