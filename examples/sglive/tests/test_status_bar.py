"""Desktop status bar checks. These tests open no window and contact no model service."""

from __future__ import annotations

import asyncio
import ctypes
import importlib
import io
import json
import queue
import subprocess
import sys
import threading
from array import array
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
from gateway import server
from gateway.bar import image as bar_image
from gateway.bar.colors import MIN_CONTRAST, BarTheme, bar_colors, contrast
from gateway.bar.image import (
    BarFonts,
    draw_base,
    draw_wave,
    drawable,
    fit,
    wrapped_lines,
)
from gateway.bar.state import (
    BAR_HEIGHT,
    CARD_HEIGHT,
    CIRCLE,
    GAP,
    QUEUED_LINES,
    WIDTH,
    Bar,
    BarProcess,
    BarView,
    CursorMotion,
    Phase,
    appkit_display_point,
    cursor_panel_geometry,
    describe,
    panel_anchor,
    panel_origin,
    read_views,
    wave_heights,
)
from gateway.session import bar_control, options
from gateway.session.gateway import Gateway
from patching import patch_all
from PIL import ImageChops, ImageDraw, ImageFont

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
        # Half of a character pair, which a recognizer can return, is nothing a window can draw.
        ([{"type": "user_text", "text": "a\ud800b"}], "ab"),
    ],
)
def test_the_voice_line_follows_what_is_heard(events: list[dict], voice: str) -> None:
    assert last_view(events).voice == voice


@pytest.mark.parametrize(
    "events,phase,status",
    [
        ([LOOK], Phase.WORKING, "Looking at the screen…"),
        # Coordinates mean nothing to the person watching, the control's name does.
        ([LOOK, CLICK], Phase.WORKING, "Step 3 · ✓ click Send"),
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
            "✓ press Enter",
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
            'click Send · Say "confirm" or "cancel"',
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
            Phase.STOPPED,
            "■ Stopped (voice)",
        ),
        (
            [LOOK, CLICK, {"type": "stopped", "reason": "bar"}],
            Phase.STOPPED,
            "■ Stopped",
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
            [
                LOOK,
                {"type": "done", "answer": ""},
                {"type": "ignored", "text": "嗯", "from_text": True},
            ],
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
            "Step 3 · ✓ click Send",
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
            "✓ press Enter",
        ),
        # Words the router ignores while a screen task runs do not stop it, so the bar keeps showing the task.
        (
            [LOOK, CLICK, {"type": "ignored", "text": "嗯"}],
            Phase.WORKING,
            "Step 3 · ✓ click Send",
        ),
        (
            [{"type": "dictation", "on": True}],
            Phase.DICTATING,
            'Say "stop dictation" to leave',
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
            "✓ type 三点开会",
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


def test_current_action_starts_then_reports_an_actual_outcome() -> None:
    bar = Bar()
    bar.apply({"type": "session_state", "connected": True})
    bar.apply({"type": "phase", "phase": "routing"})
    assert bar.view().status == "Understanding your request…"
    bar.apply(LOOK)
    upcoming = {
        **CLICK,
        "type": "action_started",
        "action_id": 1,
    }
    preview = bar.apply(upcoming)
    assert preview.status == "Preparing to click Send"
    failed = bar.apply(
        {**upcoming, "type": "action", "status": "failed", "message": "Focus changed"}
    )
    assert failed.status == "Failed to click Send · Focus changed"
    assert failed.phase is Phase.WORKING
    no_effect = bar.apply(
        {
            "type": "action_feedback",
            "status": "no_effect",
            "message": "Screen unchanged",
        }
    )
    assert no_effect.status == "No visible change · Screen unchanged"
    result = bar.apply(
        {"type": "done", "status": "stuck", "answer": "No visible change"}
    )
    assert result.status == "Task stuck · No visible change"
    assert result.phase is Phase.FAILED


def test_the_chinese_bar_leaves_out_the_english_reason() -> None:
    bar = Bar(chinese=True)
    bar.apply({"type": "task", "text": "点发送", "route": "look"})
    no_effect = bar.apply(
        {
            "type": "action_feedback",
            "status": "no_effect",
            "message": "The screen did not visibly change.",
        }
    )
    assert no_effect.status == "屏幕未发生变化"


@pytest.mark.parametrize(
    "status, expected",
    [("succeeded", "✓ open TextEdit"), ("uncertain", "Result unclear: open TextEdit")],
)
def test_fast_task_completion_keeps_the_action_result(
    status: str, expected: str
) -> None:
    """The bar checked off a slow app even when the gateway could not verify it opened."""
    bar = Bar()
    bar.apply({"type": "task", "text": "open TextEdit", "route": "open_app"})
    action = {"action": "open_app", "name": "TextEdit"}
    assert (
        bar.apply({"type": "action_started", "action": action}).status
        == "Preparing to open TextEdit"
    )
    view = bar.apply({"type": "action", "action": action, "status": status})
    assert view.status == expected
    done = {"type": "done", "status": "completed", "answer": ""}
    assert bar.apply(done).status == expected


def test_panel_is_interactive_until_the_model_locks_pointer_input() -> None:
    bar = Bar()
    assert not bar.view().interactive
    assert bar.apply({"type": "session_state", "connected": True}).interactive
    assert bar.apply({"type": "speech_started"}).interactive
    assert bar.apply({"type": "phase", "phase": "routing"}).interactive
    bar.apply({"type": "speech_stopped"})
    assert bar.apply(LOOK).interactive
    assert bar.apply({"type": "confirm_request", "action": CLICK["action"]}).interactive
    locked = bar.apply({"type": "pointer_lock", "id": 3})
    assert locked.pointer_ack_id == 3 and not locked.interactive
    assert not bar.apply(CLICK).interactive
    paused = bar.apply({"type": "stopped", "reason": "key"})
    assert not paused.interactive and paused.phase is Phase.STOPPED
    assert not bar.apply({"type": "pointer_unlock", "id": 2}).interactive
    assert bar.apply({"type": "pointer_unlock", "id": 3}).interactive


def test_bar_read_views_does_not_drop_repeated_pointer_lock_acknowledgements() -> None:
    events = [
        {"type": "session_state", "connected": True},
        {"type": "pointer_lock", "id": 5},
        {"type": "pointer_lock", "id": 5},
        {"type": "pointer_lock", "id": 6},
        {"type": "pointer_unlock", "id": 5},
        {"type": "pointer_unlock", "id": 6},
    ]
    stream = io.BytesIO("".join(json.dumps(event) + "\n" for event in events).encode())
    views: queue.Queue[BarView | None] = queue.Queue()
    read_views(stream, views)
    output = [views.get_nowait() for _ in range(views.qsize())]
    acknowledgements = [
        view for view in output if view and view.pointer_ack_id is not None
    ]
    assert [view.pointer_ack_id for view in acknowledgements] == [5, 5, 6]
    assert all(not view.interactive for view in acknowledgements)
    assert output[-2].interactive and output[-2].pointer_lock_id is None
    assert output[-1] is None


def test_microphone_status_changes_only_with_session_and_mic_events() -> None:
    bar = Bar(chinese=True)
    bar.apply({"type": "session_state", "connected": True})
    bar.apply({"type": "mic_state", "active": False, "pending": True})
    assert bar.view().mic_pending and not bar.view().mic_active
    bar.apply({"type": "speech_started"})
    assert not bar.view().mic_active
    granted = bar.apply({"type": "mic_state", "active": True})
    assert granted.mic_active and not granted.mic_pending
    refused = bar.apply(
        {"type": "mic_state", "active": False, "message": "麦克风授权失败"}
    )
    assert refused.mic_message == "麦克风授权失败" and not refused.mic_active
    seen = bar.apply({"type": "action_started", "action": CLICK["action"]})
    assert seen.status == "准备 点击 Send"
    ended = bar.apply({"type": "session_state", "connected": False})
    assert not ended.connected and not ended.mic_active and not ended.mic_pending
    assert ended.mic_message == "" and not ended.interactive
    assert not bar.apply({"type": "mic_state", "active": True}).mic_active


def test_dragged_panel_position_survives_changes_in_display_size_and_origin() -> None:
    source = (0, 0, 1440, 900)
    target = (-1920, -180, 1920, 1080)
    size = (560, 112)
    anchor = panel_anchor((440, 394), size, source)
    assert anchor == (0.5, 0.5)
    assert panel_origin(anchor, size, source) == (440, 394)
    assert panel_origin(anchor, size, target) == (-1240, 304)
    assert panel_anchor((-9999, 9999), size, target) == (0, 1)


@pytest.mark.parametrize("finished", [False, True])
@pytest.mark.parametrize("routed", [False, True])
def test_discarded_speech_leaves_the_idle_bar_as_it_was(
    finished: bool, routed: bool
) -> None:
    bar = Bar()
    before = bar.apply({"type": "session_state", "connected": True})
    if finished:
        bar.apply(LOOK)
        before = bar.apply({"type": "done", "answer": "Sent."})
    bar.apply({"type": "speech_started"})
    bar.apply({"type": "phase", "phase": "recognizing"})
    if routed:
        bar.apply({"type": "user_text", "text": "noise", "partial": True})
        bar.apply({"type": "phase", "phase": "routing"})
    after = bar.apply({"type": "speech_stopped", "discarded": True})
    assert after == before


@pytest.mark.parametrize("discarded", [False, True])
@pytest.mark.parametrize("final", [False, True])
def test_mute_and_resume_clear_only_discarded_partial_captions(
    discarded: bool, final: bool
) -> None:
    bar = Bar()
    bar.apply({"type": "session_state", "connected": True})
    bar.apply({"type": "mic_state", "active": True})
    task = bar.apply(LOOK)
    bar.apply({"type": "speech_started"})
    bar.apply({"type": "user_text", "text": "partial", "partial": True})
    if final:
        bar.apply({"type": "user_text", "text": "sent", "partial": False})
    stopped = bar.apply({"type": "speech_stopped", "discarded": discarded})
    paused = bar.apply({"type": "mic_state", "active": False})
    resumed = bar.apply({"type": "mic_state", "active": True})
    expected = "sent" if final else ("" if discarded else "partial")
    for view in (stopped, paused, resumed):
        assert view.voice == expected
        assert view.command == task.command
        assert view.phase is Phase.WORKING
    assert not paused.mic_active and resumed.mic_active
    bar.apply({"type": "speech_started"})
    bar.apply({"type": "user_text", "text": "next", "partial": False})
    assert bar.apply({"type": "speech_stopped"}).voice == "next"


def test_finished_speech_keeps_the_status_until_the_router_answers() -> None:
    bar = Bar()
    bar.apply({"type": "speech_started"})
    bar.apply({"type": "phase", "phase": "recognizing"})
    bar.apply({"type": "user_text", "text": "open", "partial": True})
    bar.apply({"type": "phase", "phase": "routing"})
    view = bar.apply({"type": "speech_stopped"})
    assert view.phase is Phase.WORKING
    assert view.command == "open" and view.status == "Understanding your request…"


def test_discarding_speech_does_not_overwrite_work_that_arrived_during_it() -> None:
    bar = Bar()
    bar.apply({"type": "speech_started"})
    bar.apply({"type": "phase", "phase": "recognizing"})
    bar.apply({"type": "action_started", "action": CLICK["action"]})
    view = bar.apply({"type": "speech_stopped", "discarded": True})
    assert view.phase is Phase.WORKING and view.status == "Preparing to click Send"


@pytest.mark.parametrize("route", ["look", "press_key"])
def test_mic_check_acknowledges_speech_without_starting_or_finishing_a_task(
    route: str,
) -> None:
    bar = Bar()
    ack = {
        "type": "assistant_message",
        "kind": "mic_check",
        "requested": True,
        "text": "I heard you.",
    }
    bar.apply({"type": "speech_started"})
    bar.apply({"type": "phase", "phase": "recognizing"})
    bar.apply({"type": "speech_stopped"})
    idle = bar.apply(ack)
    assert idle.phase is Phase.IDLE and idle.brief == idle.status == ack["text"]
    bar.apply({**LOOK, "route": route})
    before = bar.apply({"type": "action_started", "action": CLICK["action"]})
    bar.apply({"type": "speech_started"})
    bar.apply({"type": "phase", "phase": "recognizing"})
    bar.apply({"type": "speech_stopped"})
    active = bar.apply(ack)
    assert active.phase is Phase.WORKING and active.command == LOOK["text"]
    assert active.status == before.status
    assert active.assistant_text == ack["text"]
    update = {"type": "assistant_message", "kind": "progress", "text": "Checking"}
    assert bar.apply(update).assistant_text == ack["text"]
    result = bar.apply({"type": "done", "answer": "Seven"})
    assert result.assistant_text == "Seven"
    after = bar.apply(ack)
    assert after.brief == ack["text"] and after.assistant_text == "Seven"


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
        # A line the bar cannot read is skipped: the thread that reads must live, or the gateway's pipe fills up.
        "not an event",
        {"type": "action"},
        LOOK,
    ]
    stream = io.BytesIO(
        b"\xff\n"
        + "".join(
            json.dumps(line, ensure_ascii=False) + "\n" for line in lines
        ).encode()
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


FONTS = BarFonts(label=ImageFont.load_default(11), body=ImageFont.load_default(14))
HEARD = BarView(
    voice="open the mail", status="Step 3 · click Send", phase=Phase.WORKING
)


@pytest.mark.parametrize(
    "theme, accent", [("light", None), ("dark", "#3f94ec"), ("black", None)]
)
def test_working_label_contrasts_with_its_tinted_background(
    monkeypatch: pytest.MonkeyPatch, theme: BarTheme, accent: str | None
) -> None:
    """The working label could be readable on the bar but too faint on its pill."""
    colors = bar_colors(theme, accent)
    monkeypatch.setattr(bar_image, "COLORS", colors)
    monkeypatch.setitem(bar_image.PHASE_COLORS, Phase.WORKING, colors.accent)
    with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
        picture = draw_base(HEARD, 1.0, FONTS, controls=True)
    label = next(call for call in text.call_args_list if call.args[2] == "WORKING")
    background = "#" + bytes(picture.getpixel(label.args[1])[:3]).hex()
    foreground = label.kwargs["fill"]
    assert contrast(foreground, background) >= MIN_CONTRAST
    if contrast(colors.accent, background) >= MIN_CONTRAST:
        assert foreground == colors.accent
    else:
        pass


def test_the_picture_has_soft_edges_and_nothing_around_its_shapes() -> None:
    """Edges drawn with whole pixels only, and a color standing in for see-through, looked like a staircase."""
    alpha = draw_base(HEARD, 1.0, FONTS).getchannel("A")
    assert alpha.size == (WIDTH, CARD_HEIGHT + GAP + BAR_HEIGHT)
    # Outside a rounded corner and between the card and the capsule the screen shows through; the shapes hide it.
    assert alpha.getpixel((0, 0)) == alpha.getpixel((WIDTH // 2, CARD_HEIGHT + 3)) == 0
    assert alpha.getpixel((WIDTH // 2, CARD_HEIGHT // 2)) == 255
    assert alpha.getpixel((WIDTH // 2, CARD_HEIGHT + GAP + BAR_HEIGHT // 2)) == 255
    assert set(alpha.crop((0, 0, 16, 16)).tobytes()) - {0, 255}


def test_the_card_is_not_drawn_when_nothing_was_heard() -> None:
    silent = BarView(voice="", status="Ready", phase=Phase.IDLE)
    alpha = draw_base(silent, 1.0, FONTS).getchannel("A")
    assert alpha.crop((0, 0, WIDTH, CARD_HEIGHT + GAP)).getextrema() == (0, 0)
    assert alpha.getpixel((WIDTH // 2, CARD_HEIGHT + GAP + BAR_HEIGHT // 2)) == 255


def test_the_picture_grows_with_the_display_scale() -> None:
    assert draw_base(HEARD, 1.5, FONTS).size == (
        round(WIDTH * 1.5),
        round((CARD_HEIGHT + GAP + BAR_HEIGHT) * 1.5),
    )


def test_the_wave_changes_nothing_outside_its_circle() -> None:
    base = draw_base(HEARD, 1.0, FONTS)
    changed = ImageChops.difference(base, draw_wave(base, Phase.HEARING, 0.3, 1.0))
    left, top, right, bottom = changed.convert("RGB").getbbox()
    pill_top = CARD_HEIGHT + GAP + (BAR_HEIGHT - 34) / 2
    assert 10 <= left and right <= 10 + CIRCLE
    assert pill_top + 3 <= top and bottom <= pill_top + 3 + CIRCLE


def test_a_mark_the_windows_font_lacks_is_drawn_as_one_it_has() -> None:
    """A picture gets no fallback font, so a missing glyph would be drawn as an empty box."""
    assert drawable("✓ Notepad is open") == "√ Notepad is open"


def test_text_too_long_for_its_place_is_cut_to_fit() -> None:
    cut = fit("word " * 60, FONTS.body, 200)
    assert cut.endswith("…") and FONTS.body.getlength(cut) <= 200
    assert fit("short", FONTS.body, 200) == "short"


@pytest.mark.parametrize(
    "text",
    [
        "i " + "l" * 174 + "W",
        "需要哪一份报告？" * 30,
        "e\u0301 " + "l" * 174 + "👩\u200d💻",
    ],
)
def test_windows_wrap_rechecks_carried_word_before_adding_a_wide_cluster(
    text: str,
) -> None:
    width = WIDTH - 28
    lines = wrapped_lines(text, FONTS.body, width)
    assert "".join(lines) == text
    assert all(FONTS.body.getlength(line) <= width for line in lines)
    assert not any(line.startswith(("\u0301", "\u200d", "💻")) for line in lines)


@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_windows_question_is_complete_wrapped_and_keeps_wave_in_bottom_bar(
    monkeypatch: pytest.MonkeyPatch, scale: float
) -> None:
    fonts = BarFonts(
        label=ImageFont.load_default(round(11 * scale)),
        body=ImageFont.load_default(round(14 * scale)),
    )
    text = "Which report should I send? " * 5 + "最后一份报告？\n" + "unbroken" * 20
    question = replace(
        HEARD, assistant_kind="question", question_id=1, assistant_text=text
    )
    rendered = []
    original = ImageDraw.ImageDraw.text

    def capture(self, xy, text, *args, **kwargs):
        rendered.append((xy, text))
        return original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    picture = draw_base(question, scale, fonts, max_height=round(700 * scale))
    lines = wrapped_lines(text, fonts.body, (WIDTH - 28) * scale)
    assert "".join(lines) == text.replace("\n", "")
    assert all(fonts.body.getlength(line) <= (WIDTH - 28) * scale for line in lines)
    assert [line for _, line in rendered[: len(lines)]] == lines
    assert HEARD.voice not in [line for _, line in rendered]
    assert picture.height > round((CARD_HEIGHT + GAP + BAR_HEIGHT) * scale)
    assert picture.height <= round(700 * scale)
    changed = ImageChops.difference(
        picture, draw_wave(picture, Phase.HEARING, 0.3, scale)
    )
    bounds = changed.convert("RGB").getbbox()
    assert bounds and bounds[1] >= picture.height - round(BAR_HEIGHT * scale)
    assert bounds[3] <= picture.height
    assert draw_base(replace(question, assistant_kind=None), scale, fonts).size == (
        round(WIDTH * scale),
        round((CARD_HEIGHT + GAP + BAR_HEIGHT) * scale),
    )


def test_windows_extreme_question_has_visible_browser_fallback_and_ellipsis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    question = replace(
        HEARD, assistant_kind="question", question_id=1, assistant_text="字" * 2000
    )
    rendered = []
    original = ImageDraw.ImageDraw.text

    def capture(self, xy, text, *args, **kwargs):
        rendered.append((xy, text))
        return original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    picture = draw_base(question, 1.0, FONTS, max_height=220)
    assert picture.height <= 220
    assert any(text.endswith("…") for _, text in rendered)
    guidance = [
        (xy, text)
        for xy, text in rendered
        if text.startswith("Full question and reply:")
    ]
    assert len(guidance) == 1 and "browser" in guidance[0][1]
    assert (
        guidance[0][0][1] + sum(FONTS.label.getmetrics())
        <= picture.height - BAR_HEIGHT - GAP
    )


def test_windows_question_stays_visible_while_hearing_and_confirmation_takes_priority() -> (
    None
):
    question = replace(
        HEARD,
        assistant_kind="question",
        question_id=1,
        assistant_text="Which report?",
        phase=Phase.HEARING,
    )
    assert (
        draw_base(question, 1.0, FONTS).tobytes()
        == draw_base(replace(question, voice="different speech"), 1.0, FONTS).tobytes()
    )
    confirming = replace(question, confirming=True)
    assert (
        draw_base(confirming, 1.0, FONTS).tobytes()
        == draw_base(replace(confirming, assistant_kind=None), 1.0, FONTS).tobytes()
    )


def test_windows_dynamic_bitmap_resize_releases_each_selected_gdi_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user, gdi, shcore = MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(user32=user, gdi32=gdi, shcore=shcore),
        raising=False,
    )
    specification = importlib.util.spec_from_file_location(
        "windows_bar_under_test", Path(server.__file__).parent / "bar" / "windows.py"
    )
    windows = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(windows)
    root = Mock()
    root.winfo_id.return_value = 1
    user.GetForegroundWindow.return_value = 10
    user.GetAncestor.return_value = 20
    user.GetWindowLongW.return_value = 0

    def work_area(action, unused, rectangle, flags):
        rectangle._obj.right, rectangle._obj.bottom = 1280, 800

    user.SystemParametersInfoW.side_effect = work_area
    user.GetWindowDisplayAffinity.side_effect = lambda window, affinity: setattr(
        affinity._obj, "value", windows.WDA_EXCLUDEFROMCAPTURE
    )
    shcore.GetDpiForMonitor.side_effect = lambda monitor, kind, x, y: setattr(
        x._obj, "value", 96
    )
    monkeypatch.setattr(windows.tkinter, "Tk", lambda: root)
    monkeypatch.setattr(
        windows.ImageFont,
        "truetype",
        lambda name, size: FONTS.label if name == "consolab.ttf" else FONTS.body,
    )
    views = queue.Queue()
    question = replace(
        HEARD,
        assistant_kind="question",
        question_id=1,
        assistant_text="Which report? " * 60,
    )
    views.put(question)
    monkeypatch.setattr(windows, "start_reading", lambda: views)
    callbacks = []
    root.after.side_effect = lambda delay, callback: callbacks.append(callback)

    def mainloop():
        for view in (replace(question, assistant_text="Which?"), HEARD, None):
            views.put(view)
            callbacks.pop(0)()

    root.mainloop.side_effect = mainloop
    buffers, selected, deleted, sizes = [], [99], [], []

    def create(memory, header, kind, pixels, section, offset):
        width, height = header._obj.biWidth, -header._obj.biHeight
        sizes.append((width, height))
        buffers.append(ctypes.create_string_buffer(width * height * 4))
        pixels._obj.value = ctypes.addressof(buffers[-1])
        return 100 + len(buffers)

    def select(memory, bitmap):
        previous = selected[0]
        selected[0] = bitmap
        return previous

    def delete(bitmap):
        assert bitmap != selected[0]
        deleted.append(bitmap)

    gdi.CreateDIBSection.side_effect = create
    gdi.SelectObject.side_effect = select
    gdi.DeleteObject.side_effect = delete
    windows.main()
    assert len(sizes) == 3 and sizes[0][1] > sizes[1][1] > sizes[2][1]
    assert sizes[-1] == (WIDTH, CARD_HEIGHT + GAP + BAR_HEIGHT)
    assert deleted == [101, 102, 103] and selected == [99]
    gdi.DeleteDC.assert_called_once()
    # The window needs no device context of the screen, so none can leak.
    user.GetDC.assert_not_called()
    user.SetForegroundWindow.assert_not_called()
    assert (
        user.SetWindowDisplayAffinity.call_args.args[1]
        == windows.WDA_EXCLUDEFROMCAPTURE
    )
    style = user.SetWindowLongW.call_args.args[2]
    assert style & windows.BAR_STYLE == windows.BAR_STYLE


@pytest.mark.parametrize(
    "available_fonts, expected_tried",
    [
        pytest.param(
            {"consolab.ttf": FONTS.label, "msyh.ttc": FONTS.body},
            ["consolab.ttf", "msyh.ttc"],
            id="preferred-available",
        ),
        pytest.param(
            {"consolab.ttf": FONTS.label, "segoeui.ttf": FONTS.body},
            ["consolab.ttf", "msyh.ttc", "segoeui.ttf"],
            id="missing-yahei",
        ),
        pytest.param(
            {},
            [
                "consolab.ttf",
                "consola.ttf",
                "lucon.ttf",
                "msyh.ttc",
                "segoeui.ttf",
                "arial.ttf",
            ],
            id="missing-all-truetype",
        ),
    ],
)
def test_windows_bar_falls_back_when_preferred_fonts_are_missing(
    monkeypatch: pytest.MonkeyPatch,
    available_fonts: dict[str, ImageFont.FreeTypeFont],
    expected_tried: list[str],
) -> None:
    """Windows status bar falls back cleanly when optional fonts such as msyh.ttc are absent."""
    user, gdi, shcore = MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(user32=user, gdi32=gdi, shcore=shcore),
        raising=False,
    )
    specification = importlib.util.spec_from_file_location(
        "windows_bar_font_under_test",
        Path(server.__file__).parent / "bar" / "windows.py",
    )
    windows = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(windows)
    root = Mock()
    root.winfo_id.return_value = 1
    user.GetForegroundWindow.return_value = 10
    user.GetAncestor.return_value = 20
    user.GetWindowLongW.return_value = 0

    def work_area(action, unused, rectangle, flags):
        rectangle._obj.right, rectangle._obj.bottom = 1280, 800

    user.SystemParametersInfoW.side_effect = work_area
    user.GetWindowDisplayAffinity.side_effect = lambda window, affinity: setattr(
        affinity._obj, "value", windows.WDA_EXCLUDEFROMCAPTURE
    )
    shcore.GetDpiForMonitor.side_effect = lambda monitor, kind, x, y: setattr(
        x._obj, "value", 96
    )
    monkeypatch.setattr(windows.tkinter, "Tk", lambda: root)

    tried: list[str] = []
    original_truetype = windows.ImageFont.truetype

    def fake_truetype(
        name: str | io.BytesIO,
        size: int = 10,
        layout_engine: ImageFont.Layout | None = None,
    ) -> ImageFont.FreeTypeFont:
        if not isinstance(name, str):
            return original_truetype(name, size, layout_engine=layout_engine)
        tried.append(name)
        if name in available_fonts:
            return available_fonts[name]
        raise OSError(f"cannot open resource: {name}")

    monkeypatch.setattr(windows.ImageFont, "truetype", fake_truetype)

    views: queue.Queue[BarView | None] = queue.Queue()
    views.put(HEARD)
    monkeypatch.setattr(windows, "start_reading", lambda: views)
    callbacks = []
    root.after.side_effect = lambda delay, callback: callbacks.append(callback)

    def mainloop() -> None:
        views.put(None)
        callbacks.pop(0)()

    root.mainloop.side_effect = mainloop
    buffers: list[ctypes.Array[ctypes.c_char]] = []
    sizes: list[tuple[int, int]] = []

    def create(memory, header, kind, pixels, section, offset):
        width, height = header._obj.biWidth, -header._obj.biHeight
        sizes.append((width, height))
        buffers.append(ctypes.create_string_buffer(width * height * 4))
        pixels._obj.value = ctypes.addressof(buffers[-1])
        return 100 + len(buffers)

    gdi.CreateDIBSection.side_effect = create
    gdi.SelectObject.return_value = 99

    windows.main()
    assert tried == expected_tried
    assert sizes == [(WIDTH, CARD_HEIGHT + GAP + BAR_HEIGHT)]


class Pipe:
    """The bar's standard input: it keeps what is written, and can stop taking more or break, as a bar's does."""

    def __init__(self) -> None:
        self.written = b""
        self.is_reading = threading.Event()
        self.is_reading.set()
        self.is_broken = False
        self.closed = threading.Event()

    def write(self, line: bytes) -> None:
        # A write from the thread that runs the gateway is the bug: it stops everything when the bar stops reading.
        assert threading.current_thread() is not threading.main_thread()
        if self.is_broken:
            raise BrokenPipeError
        self.is_reading.wait()
        self.written += line

    def flush(self) -> None:
        assert threading.current_thread() is not threading.main_thread()

    def close(self) -> None:
        self.closed.set()

    def __enter__(self) -> Pipe:
        return self

    def __exit__(self, *error: object) -> None:
        self.close()


def test_the_gateway_tells_the_bar_everything_but_frames_and_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Desktop mode keeps no session log, so this case writes no file.
    patch_all(monkeypatch, "session", "DESKTOP", True)
    pipe = Pipe()
    gateway = Gateway()
    gateway.bar = BarProcess(Mock(stdin=pipe, poll=Mock(return_value=None)))

    async def run() -> None:
        await gateway.broadcast({"type": "frame", "jpeg": "AAAA"})
        await gateway.broadcast({"type": "front_audio", "pcm": "AAAA"})
        await gateway.broadcast({"type": "user_text", "text": "打开邮件"})
        # Half of a character pair cannot be encoded as it is, and must not break the gateway's broadcast.
        await gateway.broadcast({"type": "user_text", "text": "\ud800"})
        await gateway.http.aclose()

    asyncio.run(run())
    gateway.bar.close()
    assert pipe.closed.wait(5)
    assert [json.loads(line) for line in pipe.written.splitlines()] == [
        {"type": "user_text", "text": "打开邮件"},
        {"type": "user_text", "text": "\ud800"},
    ]


def test_a_bar_that_stops_reading_cannot_hold_up_the_gateway() -> None:
    """A bar that no longer read used to block the gateway on its full pipe, and with it the stop."""
    pipe = Pipe()
    pipe.is_reading.clear()
    process = Mock(stdin=pipe)
    gateway = Gateway()
    gateway.bar = BarProcess(process)
    client = AsyncMock()
    gateway.clients.add(client)

    async def run() -> None:
        # One line is with the writer, the queue takes the next ones, and the last finds it full.
        for _ in range(QUEUED_LINES + 2):
            await gateway.broadcast({"type": "user_text", "text": "打开邮件"})
        await gateway.http.aclose()

    asyncio.run(run())
    pipe.is_reading.set()
    assert client.send_text.await_count == QUEUED_LINES + 2
    # A bar that far behind shows a state that is long gone, so it is ended.
    process.terminate.assert_called_once()


def test_a_bar_that_is_gone_does_not_stop_the_gateway() -> None:
    pipe = Pipe()
    pipe.is_broken = True
    # Its pipe is closed all the same, or the unwritten rest of it raises again when the gateway ends.
    gateway = Gateway()
    gateway.bar = BarProcess(Mock(stdin=pipe))
    client = AsyncMock()
    gateway.clients.add(client)

    async def run() -> None:
        await gateway.broadcast({"type": "user_text", "text": "打开邮件"})
        await gateway.http.aclose()

    asyncio.run(run())
    gateway.bar.writer.join(5)
    client.send_text.assert_awaited_once()
    assert not gateway.bar.is_open and pipe.closed.is_set()


def test_closing_lets_the_bar_leave_by_itself_and_ends_one_that_stays() -> None:
    pipe = Pipe()
    leaving = Mock(stdin=pipe)
    BarProcess(leaving).close()
    # The end of its input is what tells the bar to go.
    assert pipe.closed.wait(5)
    leaving.terminate.assert_not_called()

    staying = Mock(stdin=Pipe())
    staying.wait.side_effect = [subprocess.TimeoutExpired("bar", 2), 0]
    BarProcess(staying).close()
    # A bar that is still there has had its chance to leave, so it is not asked again but ended outright.
    staying.kill.assert_called_once()


@pytest.mark.parametrize(
    "is_headed,is_enabled,packages,is_started",
    [
        (True, True, {sys.platform: ("json",)}, True),
        (False, True, {sys.platform: ("json",)}, False),
        (True, False, {sys.platform: ("json",)}, False),
        # A platform with no bar of its own, as Linux is.
        (True, True, {}, False),
        # Browser mode does not require what the bar's window is drawn with.
        (True, True, {sys.platform: ("no_such_package",)}, False),
    ],
)
def test_a_browser_with_a_window_of_its_own_gets_the_bar_and_takes_it_along(
    monkeypatch: pytest.MonkeyPatch,
    is_headed: bool,
    is_enabled: bool,
    packages: dict[str, tuple[str, ...]],
    is_started: bool,
) -> None:
    """The browser's window covers the page with the captions, and a bar left running stays on screen after the gateway."""
    gateway = Gateway()
    process = MagicMock()
    start_bar = Mock(return_value=process)
    monkeypatch.setattr(subprocess, "Popen", start_bar)
    monkeypatch.setattr(server, "gateway", gateway)
    patch_all(monkeypatch, "session", "DESKTOP", False)
    monkeypatch.setattr(server, "HEADED", is_headed)
    monkeypatch.setattr(server, "STATUS_BAR", is_enabled)
    monkeypatch.setattr(server, "BAR_PACKAGES", packages)
    browser = Mock(start=AsyncMock(return_value=AsyncMock()))
    monkeypatch.setattr(server, "async_playwright", Mock(return_value=browser))
    monkeypatch.setattr(server, "Tabs", Mock())
    monkeypatch.setattr(Gateway, "frame_loop", AsyncMock())

    async def run() -> None:
        async with server.lifespan(server.app):
            assert (gateway.bar is not None) == is_started
        await gateway.http.aclose()

    asyncio.run(run())
    assert gateway.bar is None
    if is_started:
        start_bar.assert_called_once_with(
            [
                sys.executable,
                *(["-I", "-B"] if sys.flags.isolated else []),
                "-m",
                bar_control.BAR_MODULE,
                "--bar-theme",
                "dark",
                *(
                    ["--bar-font", "serif"]
                    if sys.platform in {"darwin", "win32"}
                    else []
                ),
                "--controls",
                *(["--cursor"] if sys.platform == "darwin" else []),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=options.ROOT,
        )
        process.wait.assert_called_once()
    else:
        start_bar.assert_not_called()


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


def test_noise_during_confirmation_does_not_erase_prompt() -> None:
    bar = Bar(chinese=True)
    prompt = bar.apply({"type": "confirm_request", "action": CLICK["action"]})
    bar.apply({"type": "speech_started"})
    bar.apply({"type": "phase", "phase": "recognizing"})
    bar.apply({"type": "speech_stopped"})
    assert (
        bar.apply({"type": "ignored", "text": "", "reason": "no_speech"}).status
        == prompt.status
    )
    assert bar.view().phase is Phase.CONFIRMING


def test_agent_pointer_is_seeded_once_and_kept_through_task_states() -> None:
    bar = Bar()
    assert bar.view().cursor_point is None
    bar.apply({"type": "session_state", "connected": True, "desktop_point": [110, 230]})
    assert bar.view().cursor_point == (110, 230)
    bar.apply({"type": "session_state", "connected": True, "desktop_point": [900, 300]})
    assert bar.view().cursor_point == (110, 230)
    for event in (
        LOOK,
        {
            "type": "action_started",
            "action": CLICK["action"],
            "desktop_point": [512, 300],
        },
        {"type": "phase", "phase": "verifying"},
        {"type": "speech_started"},
        {"type": "speech_stopped"},
        {
            "type": "action",
            "step": 3,
            "action": {"action": "type_text", "text": "Hello"},
        },
        {"type": "stopped", "reason": "voice"},
        {"type": "done", "answer": "Done"},
    ):
        assert bar.apply(event).cursor_point == (110, 230)
    assert bar.apply({"type": "session_state", "connected": False}).cursor_point is None
    assert bar.apply(
        {"type": "session_state", "connected": True, "desktop_point": [60, 80]}
    ).cursor_point == (60, 80)


def test_agent_pointer_only_shows_successful_click_feedback() -> None:
    bar = Bar()
    bar.apply({"type": "session_state", "connected": True, "desktop_point": [110, 230]})
    event = {**CLICK, "desktop_point": [512, 300]}
    assert bar.apply({**event, "type": "action_started"}).cursor_point == (110, 230)
    assert bar.apply({**event, "status": "failed"}).pointer_press_count == 0
    assert bar.apply(event).pointer_press_count == 1
    assert bar.view().pointer_press_count == 0
    assert (
        bar.apply(
            {**event, "action": {"action": "double_click", "x": 1, "y": 2}}
        ).pointer_press_count
        == 2
    )


def test_cursor_moves_on_supported_successful_action_result() -> None:
    bar = Bar()
    bar.apply({"type": "session_state", "connected": True, "desktop_point": [110, 230]})
    for action in ("click", "double_click", "scroll"):
        point = (512, 300) if action != "scroll" else (800, 400)
        event = {
            **CLICK,
            "action": {**CLICK["action"], "action": action},
            "desktop_point": point,
            "status": "succeeded",
        }
        view = bar.apply(event)
        assert view.cursor_point == point
        assert (
            view.pointer_press_count
            == {"click": 1, "double_click": 2, "scroll": 0}[action]
        )
    failed = bar.apply({**CLICK, "desktop_point": [2, 3], "status": "failed"})
    assert failed.cursor_point == (800, 400)
    malformed = bar.apply({**CLICK, "desktop_point": [float("inf"), 3]})
    assert malformed.cursor_point == (800, 400)


def test_a_change_of_the_language_reaches_the_status_that_is_already_shown() -> None:
    events = [
        {"type": "task", "text": "Send it", "route": "look"},
        {"type": "language", "language": "zh"},
        {"type": "action_started", "action": CLICK["action"]},
        {"type": "language", "language": "en"},
        {"type": "language", "language": "zh"},
        {"type": "done", "answer": ""},
    ]
    stream = io.BytesIO("".join(json.dumps(event) + "\n" for event in events).encode())
    views: queue.Queue[BarView | None] = queue.Queue()
    read_views(stream, views)
    output = [views.get_nowait() for _ in range(views.qsize())]
    assert [view and (view.status, view.chinese) for view in output] == [
        ("Ready", False),
        ("Looking at the screen…", False),
        ("正在观察屏幕…", True),
        ("准备 点击 Send", True),
        ("Preparing to click Send", False),
        ("准备 点击 Send", True),
        ("✓ 已完成", True),
        None,
    ]


def test_reading_keeps_each_press_event_and_does_not_replay_it_on_status_change() -> (
    None
):
    events = [
        {"type": "session_state", "connected": True, "desktop_point": [12, 34]},
        {**CLICK, "desktop_point": [50, 80]},
        {**CLICK, "desktop_point": [50, 80]},
        {"type": "phase", "phase": "observing"},
    ]
    stream = io.BytesIO("".join(json.dumps(event) + "\n" for event in events).encode())
    views: queue.Queue[BarView | None] = queue.Queue()
    read_views(stream, views)
    output = [views.get_nowait() for _ in range(views.qsize())]
    assert [
        view.pointer_press_count for view in output if view and view.pointer_press_count
    ] == [1, 1]
    assert output[-2].cursor_point == (50, 80)


@pytest.mark.parametrize("distance,duration", [(1, 0.07), (450, 0.1), (3000, 0.22)])
def test_cursor_motion_is_bounded_and_arrives_at_the_real_target(
    distance: float, duration: float
) -> None:
    motion = CursorMotion(
        start_point=(0, 10), target_point=(distance, 10), started_at_seconds=1.0
    )
    assert motion.duration_seconds == pytest.approx(duration)
    assert motion.sample(1.0) == ((0, 10), False)
    midpoint, arrived = motion.sample(1 + duration / 2)
    assert midpoint == pytest.approx((distance / 2, 10))
    assert not arrived
    assert motion.sample(1.0 + duration) == ((distance, 10), True)


def test_stationary_cursor_is_already_at_the_target() -> None:
    motion = CursorMotion(
        start_point=(4, 5), target_point=(4, 5), started_at_seconds=1.0
    )
    assert motion.sample(1.0) == ((4, 5), True)


def test_cursor_tip_uses_display_local_coordinates_and_stays_exact_at_edges() -> None:
    quartz = (-1920, -180, 1920, 1080)
    appkit = (-1920, 0, 1920, 1080)
    point = appkit_display_point((-100, 800), quartz, appkit)
    assert point == (-100, 100)
    assert appkit_display_point((0, 800), quartz, appkit) is None
    for target in ((-1920, 1080), (-1, 1), point):
        origin, tip = cursor_panel_geometry(target, appkit, 44)
        assert origin[0] >= appkit[0] and origin[0] + 44 <= 0
        assert origin[1] >= appkit[1] and origin[1] + 44 <= 1080
        assert (origin[0] + tip[0], origin[1] + tip[1]) == target


def test_drag_updates_agent_cursor_to_actual_end_point_only_after_execution() -> None:
    bar = Bar()
    bar.apply({"type": "session_state", "connected": True, "desktop_point": [110, 230]})
    event = {
        "type": "action",
        "step": 0,
        "action": {"action": "drag"},
        "desktop_point": [300, 400],
        "desktop_end_point": [700, 800],
    }
    assert bar.apply({**event, "type": "action_started"}).cursor_point == (110, 230)
    assert bar.apply({**event, "status": "failed"}).cursor_point == (110, 230)
    assert bar.apply({**event, "status": "succeeded"}).cursor_point == (700, 800)


def test_terminal_error_clears_screen_task_so_follow_up_voice_updates_bar() -> None:
    bar = Bar()
    bar.apply({"type": "session_state", "connected": True})
    bar.apply(LOOK)
    failed = bar.apply(
        {"type": "error", "message": "ReadTimeout: timed out", "terminal": True}
    )
    assert failed.phase is Phase.FAILED and failed.status == "ReadTimeout: timed out"
    assert not bar.is_looking
    recognizing = bar.apply({"type": "phase", "phase": "recognizing"})
    assert (recognizing.phase, recognizing.status) == (
        Phase.WORKING,
        "Recognizing speech…",
    )
    routing = bar.apply({"type": "phase", "phase": "routing"})
    assert (routing.phase, routing.status) == (
        Phase.WORKING,
        "Understanding your request…",
    )
    ignored = bar.apply({"type": "ignored", "text": "", "reason": "no_speech"})
    assert (ignored.phase, ignored.status) == (failed.phase, failed.status)

    bar.apply(LOOK)
    bar.apply({"type": "confirm_request", "action": CLICK["action"]})
    aborted = bar.apply({"type": "error", "message": "Task crashed", "terminal": True})
    assert aborted.phase is Phase.FAILED and not aborted.confirming
    assert not bar.is_looking
    after_abort = bar.apply({"type": "ignored", "text": "", "reason": "no_speech"})
    assert (after_abort.phase, after_abort.status) == (aborted.phase, aborted.status)


@pytest.mark.parametrize(
    "task_event, expected_looking",
    [
        (LOOK, True),
        ({"type": "task", "text": "open TextEdit", "route": "open_app"}, False),
    ],
)
def test_non_terminal_error_during_active_task_keeps_working_stop_state(
    task_event: dict[str, object], expected_looking: bool
) -> None:
    """A concurrent non-terminal error must not switch the macOS stop button back to mic toggle."""
    bar = Bar(chinese=True)
    bar.apply({"type": "session_state", "connected": True})
    bar.apply({"type": "mic_state", "active": True})
    bar.apply(task_event)
    bar.apply({"type": "assistant_message", "kind": "progress", "text": "正在执行任务"})
    view = bar.apply(
        {"type": "error", "message": "ReadTimeout: ASR failed", "terminal": False}
    )
    active_stop_control = view.question_id is not None or view.phase in (
        Phase.WORKING,
        Phase.CONFIRMING,
        Phase.HEARING,
        Phase.DICTATING,
    )
    assert view.phase is Phase.WORKING and active_stop_control
    assert view.status == "ReadTimeout: ASR failed"
    assert view.assistant_text == "" and view.assistant_kind is None
    assert bar.is_looking is expected_looking
    if expected_looking:
        step = bar.apply(CLICK)
        assert step.phase is Phase.WORKING and step.status == "步骤 3 · ✓ 点击 Send"
    stopped = bar.apply({"type": "stopped", "reason": "bar"})
    assert stopped.phase is Phase.STOPPED and not bar.is_looking


def test_non_terminal_error_while_idle_still_reports_failed() -> None:
    view = Bar().apply(
        {"type": "error", "message": "ReadTimeout: ASR failed", "terminal": False}
    )
    assert view.phase is Phase.FAILED and view.status == "ReadTimeout: ASR failed"


@pytest.mark.parametrize("with_look", [False, True])
def test_pending_question_survives_phase_and_ignored_until_terminal_ignored(
    with_look: bool,
) -> None:
    bar = Bar(chinese=True)
    if with_look:
        bar.apply(LOOK)
    question = bar.apply(
        {"type": "assistant_message", "kind": "question", "id": 2, "text": "选哪个？"}
    )
    for event in (
        {"type": "phase", "phase": "recognizing"},
        {"type": "phase", "phase": "routing"},
        {"type": "phase", "phase": "observing"},
        {"type": "ignored", "text": "", "reason": "no_speech"},
        {"type": "ignored", "text": "嗯", "reason": "filler"},
    ):
        view = bar.apply(event)
        assert view.phase is Phase.WORKING
        assert view.status == question.status == "等待回复"
        assert view.question_id == 2 and view.assistant_text == "选哪个？"
    ended = bar.apply({"type": "ignored", "text": "嗯", "terminal": True})
    assert ended.phase is Phase.IDLE and ended.status == "未识别为指令"
    assert ended.question_id is None and ended.assistant_text == ""
    assert ended.assistant_kind is None and not bar.is_looking


def test_terminal_ignored_ends_the_task() -> None:
    bar = Bar(chinese=True)
    bar.apply(LOOK)
    bar.apply({"type": "assistant_message", "kind": "progress", "text": "正在观察"})
    ended = bar.apply({"type": "ignored", "text": "hmm", "terminal": True})
    assert ended.phase is Phase.IDLE and ended.status == "未识别为指令"
    assert ended.assistant_text == "" and ended.assistant_kind is None
    assert not bar.is_looking

    bar.apply(LOOK)
    bar.apply({"type": "confirm_request", "action": CLICK["action"]})
    ended_confirm = bar.apply({"type": "ignored", "text": "hmm", "terminal": True})
    assert ended_confirm.phase is Phase.IDLE and not ended_confirm.confirming
    assert ended_confirm.confirmation_action == "" and not bar.is_looking


def test_disconnect_clears_pointer_lock_so_reconnect_stays_interactive() -> None:
    bar = Bar(chinese=True)
    bar.apply({"type": "session_state", "connected": True})
    locked = bar.apply({"type": "pointer_lock", "id": 1})
    assert locked.pointer_ack_id == 1 and not locked.interactive
    disconnected = bar.apply({"type": "session_state", "connected": False})
    assert disconnected.pointer_lock_id is None and not disconnected.interactive
    reconnected = bar.apply({"type": "session_state", "connected": True})
    assert reconnected.connected and reconnected.interactive
    assert reconnected.pointer_lock_id is None
    stale = bar.apply({"type": "pointer_lock", "id": 1})
    assert stale.pointer_ack_id is None and stale.interactive
    relocked = bar.apply({"type": "pointer_lock", "id": 2})
    assert relocked.pointer_ack_id == 2 and not relocked.interactive


@pytest.mark.parametrize(
    ("action", "english", "chinese"),
    [
        ({"action": "tab", "index": 2}, "switch to tab 2", "切换到标签页 2"),
        (
            {"action": "append", "text": "more text"},
            "append more text",
            "追加 more text",
        ),
        ({"action": "append", "text": ""}, "append", "追加"),
        (
            {"action": "goto", "url": "https://example.com"},
            "go to https://example.com",
            "打开 https://example.com",
        ),
        ({"action": "goto", "url": ""}, "go to", "打开"),
    ],
)
def test_describe_formats_browser_tab_append_and_goto(
    action: dict[str, object], english: str, chinese: str
) -> None:
    assert describe(action, chinese=False) == english
    assert describe(action, chinese=True) == chinese
