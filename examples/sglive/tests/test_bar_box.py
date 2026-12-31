"""The task box above the capsule: one line per thing that got done, and the reply until the next one."""

from __future__ import annotations

import re
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from gateway.bar import state
from gateway.bar.image import (
    BUTTON_LEFT,
    STATUS_LEFT,
    BarFonts,
    Control,
    box_layout,
    command_lines,
    control_at,
    draw_base,
    wrapped_lines,
)
from gateway.bar.state import (
    BAR_HEIGHT,
    BOX_HEIGHT,
    BOX_MIN_HEIGHT,
    BOX_WIDTH,
    GAP,
    LINE_CHARACTERS,
    REQUEST_LINES,
    WIDTH,
    Bar,
    BarView,
    BoxContent,
    BoxDrag,
    Phase,
    ReplyTimer,
    box_content,
    box_edges,
    cut_short,
    without_closed,
)
from PIL import ImageDraw, ImageFont
from test_windows_bar import HEIGHT, LINE, FakeWindows

FONTS = BarFonts(label=ImageFont.load_default(11), body=ImageFont.load_default(13.5))
CONNECTED = {"type": "session_state", "connected": True}
TASK = {"type": "task", "text": "整理三份报告", "route": "look"}
SEND = {"action": "click", "element": "发送"}
NO_REQUEST = "上一条不是给 SGLive 的指令，未执行"


def progress(text: str, **extra: object) -> dict[str, object]:
    return {"type": "assistant_message", "kind": "progress", "text": text, **extra}


def follow(*events: dict[str, object]) -> tuple[Bar, BarView]:
    bar = Bar(chinese=True)
    view = bar.view()
    for event in (CONNECTED, *events):
        view = bar.apply(event)
    return bar, view


def capsule(view: BarView) -> tuple[str, str]:
    return view.brief, view.command


def results(view: BarView) -> BoxContent | None:
    """What the box holds besides the words of the user."""
    return box_content(
        replace(view, request="", said="", rejected="", is_box_old=False)
    )


def test_the_capsule_has_a_steady_state_above_the_request() -> None:
    """The state used to change with every step."""
    bar, view = follow(TASK)
    assert capsule(view) == ("正在思考", "整理三份报告")
    for event in (
        {"type": "action_started", "step": 0, "action": SEND},
        {"type": "action", "step": 0, "action": SEND},
        {"type": "phase", "phase": "observing"},
        {"type": "action_feedback", "status": "no_effect"},
        progress("甲：好了"),
        {"type": "phase", "phase": "verifying"},
    ):
        assert capsule(bar.apply(event)) == ("正在执行", "整理三份报告"), event
    # The box has the whole answer.
    view = bar.apply({"type": "done", "answer": "三份都好了。"})
    assert capsule(view) == ("已完成", "整理三份报告")
    assert capsule(bar.apply(TASK | {"text": "查天气"})) == ("正在思考", "查天气")


@pytest.mark.parametrize(
    "events, brief",
    [
        ([], "轻点开始输入"),
        ([{"type": "mic_state", "active": True}], "正在监听"),
        (
            [{"type": "mic_state", "active": False, "message": "麦克风已断开"}],
            "麦克风已断开",
        ),
        ([{"type": "speech_started"}], "正在听"),
        ([TASK, {"type": "speech_started"}], "正在思考"),
        ([TASK, {"type": "user_text", "text": "进度怎么样"}], "正在理解指令…"),
        ([{"type": "phase", "phase": "routing"}], "正在理解指令…"),
        ([TASK, {"type": "confirm_request", "action": SEND}], "等待确认"),
        (
            [
                TASK,
                {"type": "confirm_request", "action": SEND},
                {"type": "declined", "action": SEND},
            ],
            "已取消",
        ),
        (
            [
                {
                    "type": "assistant_message",
                    "kind": "question",
                    "id": 1,
                    "text": "谁？",
                }
            ],
            "等待回复",
        ),
        ([TASK, {"type": "stopped", "reason": "key"}], "已停止"),
        ([TASK, {"type": "error", "message": "E", "terminal": True}], "没有完成"),
        ([TASK, {"type": "done", "status": "stuck", "answer": "E"}], "没有完成"),
        ([TASK, {"type": "done", "answer": ""}], "已完成"),
        ([{"type": "dictation", "on": True}], "说“结束听写”退出"),
        ([{"type": "dictation", "on": False}], "听写已结束"),
        ([{"type": "ignored", "text": "嗯"}], NO_REQUEST),
    ],
)
def test_the_state_is_a_few_fixed_words(
    events: list[dict[str, object]], brief: str
) -> None:
    assert follow(*events)[1].brief == brief


def test_an_action_that_may_not_have_worked_is_not_done() -> None:
    task = {"type": "task", "text": "打开日历", "route": "open_app"}
    opened = {"action": "open_app", "name": "日历"}
    action = {"type": "action", "step": 0, "action": opened}
    ending = {"type": "done", "status": "completed", "answer": ""}
    bar, view = follow(task, action, ending)
    assert view.brief == "已完成" and results(view) is None
    view = follow(task, action | {"status": "uncertain"}, ending)[1]
    assert view.brief == "结果待确认"
    assert results(view).text == "结果待确认：打开 日历"
    failed = action | {"status": "failed", "message": "没有这个应用"}
    view = follow(task, failed)[1]
    assert view.brief == "没有完成"
    assert results(view).text == "执行失败：打开 日历 · 没有这个应用"


def test_words_that_were_not_understood_keep_the_last_result() -> None:
    error = {"type": "error", "message": "没听清", "terminal": True}
    bar, done = follow(TASK, {"type": "done", "answer": "都好了。"})
    view = bar.apply(error)
    assert results(view).text == "都好了。\n\n没听清"
    assert view.assistant_revision > done.assistant_revision
    # A background error that comes again must not open a box that the user closed.
    assert bar.apply(error).assistant_revision == view.assistant_revision
    assert results(bar.apply(TASK)) == results(done)
    bar, _ = follow(error)
    assert results(bar.apply(TASK)) is None
    # The failure of a task stays like any other result of it.
    bar, failed = follow(TASK, error)
    assert results(failed).text == "没听清"
    assert results(bar.apply(TASK)) == results(failed)
    assert results(bar.apply(progress("甲：好了"))).text == "甲：好了"


def test_an_answer_about_the_progress_repeats_no_line_and_does_not_get_old() -> None:
    """The lines were shown twice, and then only one of the two changed."""

    def answer(text: str) -> dict[str, object]:
        return progress(text, requested=True, snapshot=True)

    bar, before = follow(TASK, progress("甲：好了。"), progress("乙：检查中"))
    view = bar.apply(answer("甲：好了；乙：检查中"))
    assert results(view) == results(before)
    # Closed by hand, the lines open again.
    assert view.assistant_revision > before.assistant_revision
    for text in (
        "已汇报：甲：好了；乙：检查中。当前尝试：第 3 步 · 点击 · 结果待确认",
        "Reported: 甲：好了; 乙：检查中. Current attempt: 第 3 步 · 点击 · 结果待确认",
    ):
        view = bar.apply(answer(text))
        assert results(view).text.endswith("检查中\n\n第 3 步 · 点击 · 结果待确认")
    view = bar.apply({"type": "action_started", "step": 3, "action": SEND})
    assert results(view) == results(before)
    bar.apply(answer("正在查看屏幕，暂无操作结果。"))
    assert results(bar.apply(progress("乙：好了"))).text == "甲：好了。\n乙：好了"
    # A line that is not on the screen is kept.
    assert follow(TASK, answer("丙：好了"))[1].assistant_text == "丙：好了"


def test_the_next_task_does_not_take_away_the_last_reply() -> None:
    """The first action of the next task took the last reply for an old answer about the progress."""
    asked = progress("还在核对第二份", requested=True, snapshot=True)
    done = {"type": "done", "answer": "三份都整理好了。"}
    bar, before = follow(TASK, asked, done)
    left = results(before)
    assert left.text == "三份都整理好了。"
    bar.apply(TASK | {"text": "查天气"})
    for kind in ("action_started", "action"):
        shown = results(bar.apply({"type": kind, "step": 0, "action": SEND}))
        assert shown == replace(left, title=TASK["text"])
    assert results(bar.apply(progress("北京：晴"))).text == "北京：晴"


@pytest.mark.parametrize("ending", ["done", "stopped"])
def test_speech_without_a_request_leaves_the_capsule_as_it_was(ending: str) -> None:
    """The capsule used to change to the start of the old reply, cut to one line."""
    end = {"type": ending, "answer": "三份都整理好了。\n第一份", "reason": "key"}
    bar, before = follow(TASK, end)
    hearing = bar.apply({"type": "speech_started"})
    assert capsule(hearing) == ("正在听", "整理三份报告")
    after = bar.apply({"type": "speech_stopped"})
    expected = "已完成" if ending == "done" else "已停止"
    for view in (before, after):
        assert capsule(view) == (expected, "整理三份报告")


@pytest.mark.parametrize("route", ["look", "press_key"])
def test_only_another_task_replaces_the_accepted_command(route: str) -> None:
    command = "核对日期和编号，" * 24 + "保留最后一条"
    bar, _ = follow(TASK | {"text": command, "route": route})
    for event, shown in (
        ({"type": "speech_started"}, command),
        ({"type": "ignored", "reason": "no_speech"}, command),
        ({"type": "speech_stopped"}, command),
        ({"type": "user_text", "text": "我在打电话"}, command),
        ({"type": "ignored", "text": "我在打电话"}, command),
        ({"type": "user_text", "text": "进度怎么样"}, command),
        (progress("还在核对。", requested=True), command),
        ({"type": "done", "answer": "已核对。"}, command),
        ({"type": "speech_started"}, command),
        ({"type": "user_text", "text": "打开", "partial": True}, command),
        ({"type": "speech_stopped"}, "打开"),
        ({"type": "user_text", "text": "打开列表"}, "打开列表"),
    ):
        assert bar.apply(event).command == shown, event
        assert bar.command == command
    assert bar.apply(TASK | {"text": "打开列表"}).command == "打开列表"
    assert bar.apply(CONNECTED | {"connected": False}).command == ""


def test_the_first_transcript_is_a_preview_until_accepted() -> None:
    bar, view = follow({"type": "user_text", "text": "有人说话", "partial": True})
    assert view.command == "有人说话"
    assert not bar.apply({"type": "ignored", "text": "有人说话"}).command


COUGH = [
    {"type": "speech_started"},
    {"type": "phase", "phase": "recognizing"},
    {"type": "speech_stopped"},
    {"type": "ignored", "text": "", "reason": "no_speech"},
]
SIDE_TALK = [
    {"type": "speech_started"},
    {"type": "phase", "phase": "recognizing"},
    {"type": "user_text", "text": "我在打电话"},
    {"type": "phase", "phase": "routing"},
    {"type": "speech_stopped"},
    {"type": "ignored", "text": "我在打电话"},
]


@pytest.mark.parametrize("sound", [COUGH, COUGH[-1:]])
@pytest.mark.parametrize(
    "ending, brief",
    [
        ({"type": "done", "answer": "都整理好了。"}, "已完成"),
        ({"type": "done", "status": "failed", "answer": "打不开"}, "没有完成"),
        ({"type": "stopped", "reason": "key"}, "已停止"),
    ],
)
def test_sound_that_is_no_request_leaves_the_ended_one_as_it_was(
    ending: dict[str, object], brief: str, sound: list[dict[str, object]]
) -> None:
    bar, ended = follow(TASK, ending)
    assert capsule(ended) == (brief, TASK["text"])
    for _ in range(2):
        for event in sound:
            view = bar.apply(event)
        assert capsule(view) == capsule(ended)
        assert (view.phase, view.status) == (ended.phase, ended.status)
        assert box_content(view) == box_content(ended)


def test_words_after_a_task_show_how_far_they_were_read() -> None:
    bar, _ = follow(TASK, {"type": "done", "answer": "都整理好了。"})
    shown = []
    for event in SIDE_TALK[:-1]:
        view = bar.apply(event)
        shown.append((view.brief, view.command, view.phase, view.status))
    assert shown == [
        ("正在听", TASK["text"], Phase.HEARING, "✓ 都整理好了。"),
        ("正在识别语音…", TASK["text"], Phase.HEARING, "正在识别语音…"),
        ("正在识别语音…", "我在打电话", Phase.HEARING, "正在识别语音…"),
        ("正在理解指令…", "我在打电话", Phase.HEARING, "正在理解指令…"),
        ("正在理解指令…", "我在打电话", Phase.WORKING, "正在理解指令…"),
    ]
    stopped = bar.apply({"type": "stopped", "reason": "key"})
    assert capsule(stopped) == ("已停止", TASK["text"])


def test_side_talk_that_began_before_the_end_leaves_the_result() -> None:
    bar, _ = follow(TASK, *SIDE_TALK[:2])
    ended = bar.apply({"type": "done", "answer": "都整理好了。"})
    for event in SIDE_TALK[2:]:
        view = bar.apply(event)
    assert capsule(view) == (NO_REQUEST, TASK["text"])
    assert view.status == ended.status and view.phase is Phase.IDLE
    assert results(view) == results(ended)


@pytest.mark.parametrize(
    "before", [[], [TASK, {"type": "done", "answer": "都整理好了。"}]]
)
@pytest.mark.parametrize(
    "request_events",
    [
        [
            # A sound too short to be a word, then typing.
            {"type": "speech_started"},
            {"type": "speech_stopped"},
            {"type": "user_text", "text": "那个什么"},
            {"type": "phase", "phase": "routing"},
            {"type": "ignored", "text": "那个什么", "from_text": True},
        ],
        [
            *SIDE_TALK[:2],
            {"type": "speech_stopped"},
            {"type": "user_text", "text": "那个什么"},
            {"type": "task", "text": "那个什么", "route": "look"},
            {"type": "ignored", "text": "那个什么", "terminal": True},
        ],
    ],
    ids=["typed", "spoken"],
)
def test_a_request_that_was_not_understood_is_shown_with_its_own_words(
    before: list[dict[str, object]], request_events: list[dict[str, object]]
) -> None:
    bar, view = follow(*before, *request_events)
    assert capsule(view) == (NO_REQUEST, "那个什么")
    for event in COUGH:
        view = bar.apply(event)
    assert capsule(view) == (NO_REQUEST, "那个什么")
    if before:
        # The old answer stays, under the request it belongs to.
        assert box_content(view).text.startswith("都整理好了。\n\n“那个什么”")
        assert box_content(view).title == TASK["text"]


def test_a_reply_without_a_task_is_in_the_box_only() -> None:
    _, view = follow({"type": "done", "answer": "今天晴。"})
    assert capsule(view) == ("已完成", "")
    assert box_content(view).text == "今天晴。"


def test_the_windows_capsule_shows_no_old_reply_after_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bar, _ = follow(TASK, {"type": "done", "answer": "都整理好了。"})
    drawn: list[str] = []
    original = ImageDraw.ImageDraw.text

    def record(self, xy, text, *args, **kwargs) -> None:
        drawn.append(text)
        original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    for event in ("speech_started", "speech_stopped"):
        drawn.clear()
        view = replace(bar.apply({"type": event}), rows=(), assistant_text="")
        draw_base(view, 1.0, FONTS, controls=True)
        assert not [text for text in drawn if "都整理好了" in text], (event, drawn)
    assert drawn[-1] == "已完成"


def test_each_thing_has_one_line_that_changes_in_place() -> None:
    _, view = follow(
        TASK,
        progress("报告甲：检查中"),
        progress("报告乙：检查中"),
        progress("报告甲：已提交"),
        progress("看完两份"),
        progress("看完两份"),
    )
    assert view.rows == ("报告甲：已提交", "报告乙：检查中", "看完两份")
    assert view.command == "整理三份报告" and not results(view).title


def test_reply_title_returns_when_only_the_end_of_the_command_changes() -> None:
    prefix = "核对报告" * LINE_CHARACTERS
    reply = {"type": "done", "answer": "核对每一行的编号。" * 20}
    bar, view = follow(TASK | {"text": prefix + "甲"}, reply)
    assert not results(view).title
    previous = box_layout(replace(view, request=""), 1.0, FONTS)
    assert not previous.header_height
    other = bar.apply(TASK | {"text": prefix + "乙"})
    assert results(other).title == cut_short(prefix + "甲", LINE_CHARACTERS)
    current = box_layout(replace(other, request="", is_box_old=False), 1.0, FONTS)
    assert current.header_height and current.lines == previous.lines


@pytest.mark.parametrize(
    "events, row",
    [
        ([], "等待确认：点击 发送"),
        ([{"type": "action_started", "action": SEND}], "等待确认：点击 发送"),
        ([{"type": "action", "step": 0, "action": SEND}], "✓ 点击 发送"),
        (
            [{"type": "action", "step": 0, "action": SEND, "status": "uncertain"}],
            "结果待确认：点击 发送",
        ),
        (
            [{"type": "action", "step": 0, "action": SEND, "status": "failed"}],
            "执行失败：点击 发送",
        ),
        (
            [
                {"type": "action", "step": 0, "action": SEND},
                {"type": "action_feedback", "status": "no_effect"},
            ],
            "屏幕未发生变化：点击 发送",
        ),
        (
            [
                {"type": "action", "step": 0, "action": SEND},
                {"type": "action_started", "action": {"action": "wait"}},
                {"type": "action_feedback", "status": "no_effect"},
            ],
            "✓ 点击 发送",
        ),
        ([{"type": "declined", "action": SEND}], "已取消：点击 发送"),
        ([{"type": "stopped", "reason": "key"}], "未完成：点击 发送"),
    ],
)
def test_a_confirmed_action_keeps_its_line_and_tells_how_it_went(
    events: list[dict[str, object]], row: str
) -> None:
    _, view = follow(TASK, {"type": "confirm_request", "action": SEND}, *events)
    assert view.rows == (row,)
    # While the user is asked, only the question is shown.
    assert (box_content(view) is None) is view.confirming


def test_the_reply_stays_until_the_next_one() -> None:
    bar, first = follow(
        TASK, progress("甲：好了"), {"type": "done", "answer": "都好了。"}
    )
    assert results(first).text == "甲：好了\n\n都好了。"
    for event in (
        {"type": "speech_started"},
        {"type": "speech_stopped"},
        {"type": "ignored", "text": "嗯", "terminal": True},
        {"type": "task", "text": "打开日历", "route": "look"},
        {"type": "action", "step": 0, "action": SEND},
        {"type": "stopped", "reason": "key"},
    ):
        view = bar.apply(event)
        # The old reply still says which task it belongs to.
        expected = "" if view.command == TASK["text"] else TASK["text"]
        assert results(view) == replace(results(first), title=expected), event
    bar.apply({"type": "task", "text": "查天气", "route": "look"})
    view = bar.apply({"type": "done", "answer": "今天晴。"})
    assert view.command == "查天气" and not results(view).title
    assert results(view).text == "今天晴。"
    assert view.assistant_revision > first.assistant_revision
    ended = bar.apply({"type": "session_state", "connected": False})
    assert results(ended) is None
    # A box closed by hand is closed for its own session only.
    assert ended.assistant_revision > view.assistant_revision


def test_the_last_line_says_what_the_user_has_to_do() -> None:
    bar, view = follow(
        TASK,
        progress("甲：好了"),
        {"type": "assistant_message", "kind": "question", "id": 1, "text": "发给谁？"},
    )
    assert box_content(view).text.endswith("发给谁？")
    assert box_content(view).needs == "点击输入条回复"
    view = bar.apply({"type": "mic_state", "active": True})
    assert box_content(view).needs == "直接说出答案，或点击输入条回复"
    view = bar.apply({"type": "question_answered", "id": 1})
    assert view.rows == ("甲：好了",) and box_content(view).needs == ""


def test_an_answered_status_question_is_no_line_of_the_task() -> None:
    _, view = follow(TASK, progress("甲：好了"), progress("第 2 步", requested=True))
    assert view.rows == ("甲：好了",) and view.assistant_text == "第 2 步"


def test_a_long_status_and_line_end_with_an_ellipsis() -> None:
    """The capsule ended in a comma with room left, as if nothing were missing."""
    name = "林小满，" + "关于海港花园项目的说明" * 14
    declined = {"type": "declined", "action": {"action": "click", "element": name}}
    _, view = follow(declined)
    assert view.status.startswith("已取消：点击 林小满，关于海港花园")
    assert view.status.endswith("…") and len(view.status) == LINE_CHARACTERS
    _, view = follow(TASK, progress("甲：" + "all " * 40))
    assert view.rows[0].endswith("all…")


@pytest.mark.parametrize(
    "text, limit, shown",
    [
        ("Reply to the harbor team", 18, "Reply to the…"),
        ("Reply to the harbor team", 14, "Reply to the…"),
        ("点击 林小满，然后发送", 8, "点击 林小满…"),
        ("open https://example.com/a/long/address", 20, "open https://exampl…"),
    ],
)
def test_a_text_is_cut_after_a_whole_word_and_never_ends_in_a_comma(
    text: str, limit: int, shown: str
) -> None:
    assert cut_short(text, limit) == shown and len(shown) <= limit


def test_the_windows_capsule_fills_its_room_with_a_long_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drawn: list[str] = []
    original = ImageDraw.ImageDraw.text

    def record(self, xy, text, *args, **kwargs) -> None:
        drawn.append(text)
        original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    room = BUTTON_LEFT - 8 - STATUS_LEFT
    message = "麦克风打不开，" + "请检查系统设置里的权限" * 12
    _, view = follow({"type": "mic_state", "active": False, "message": message})
    draw_base(view, 1.0, FONTS, controls=True)
    assert drawn[-1].startswith("麦克风打不开，请检查") and drawn[-1].endswith("…")
    assert room - 30 < FONTS.body.getlength(drawn[-1]) <= room


def test_the_windows_capsule_grows_upward_with_a_long_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It had one line for the request, which lost its end."""
    pytest.importorskip("tkinter")
    drawn: list[str] = []
    original = ImageDraw.ImageDraw.text

    def record(self, xy, text, *args, **kwargs) -> None:
        drawn.append(text)
        original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    windows = FakeWindows(monkeypatch)
    command = "核对每一项的日期和编号，" * 14 + "保留最后一条"
    bar, idle = follow()

    def stop_place() -> tuple[int, int]:
        """The lower right corner, which the buttons are at."""
        x, y = windows.places[-1]
        width, height = windows.module.WIDTH, windows.root.geometry.call_args.args[0]
        return x + width, y + int(height.split("x")[1].split("+")[0])

    def script() -> None:
        windows.show(idle)
        corner, start = stop_place(), windows.places[-1]
        drawn.clear()
        bar.apply({"type": "speech_started"})
        windows.show(bar.apply({"type": "speech_preview", "text": command}))
        assert command in "".join(drawn) and windows.places[-1][1] < start[1] - 20
        assert stop_place() == corner
        for event in (
            progress("甲：好了"),
            {"type": "confirm_request", "action": SEND},
            {"type": "declined", "action": SEND},
        ):
            windows.show(bar.apply(event))
            assert stop_place() == corner, event
        windows.sent()
        # Clicks on the upper lines open the text field too.
        x, y = corner
        left, top = windows.places[-1]
        for name in ("<ButtonPress-1>", "<ButtonRelease-1>"):
            windows.mouse(name, STATUS_LEFT + 5, y - top - BAR_HEIGHT - 20)
        assert windows.field.open.called
        windows.show(bar.apply(TASK | {"text": command * 60}))
        assert windows.places[-1][1] >= 0 and stop_place() == corner

    windows.run(script)


def test_a_reply_of_two_sentences_needs_no_scrolling() -> None:
    answer = (
        "两本快到期的书都续借好了，新的到期日分别是 1 月 18 日和 1 月 20 日。"
        "其他四本都在一月底以后到期，现在不用续借，到时候我可以再提醒你一次。"
    )
    _, view = follow(TASK, {"type": "done", "answer": answer})
    layout = box_layout(view, 1.0, FONTS, box_size=(BOX_WIDTH, BOX_HEIGHT))
    assert layout.last_first_line == 0 and layout.height < BOX_HEIGHT


def test_the_reply_goes_only_after_the_seconds_the_user_chose() -> None:
    bar, view = follow(TASK, {"type": "done", "answer": "都好了。"})
    is_reading = False

    def is_over(seconds: float) -> bool:
        return timer.is_over(view, seconds, lambda: is_reading)

    timer = ReplyTimer(["bar", "--controls"])
    assert not is_over(0) and not is_over(1e9)
    timer = ReplyTimer(["bar", "--controls", "--reply-seconds", "5"])
    assert not is_over(100) and not is_over(104.9) and is_over(105)
    is_reading = True
    assert not is_over(200)
    is_reading = False
    assert not is_over(204) and is_over(205)
    # Neither a new reply, nor something to answer, nor a task that still runs is timed.
    view = bar.apply({"type": "done", "answer": "又好了。"})
    assert not is_over(300) and is_over(305)
    for event in (
        {"type": "confirm_request", "action": SEND},
        {"type": "task", "text": "整理报告", "route": "look"},
        progress("甲：检查中"),
        {"type": "assistant_message", "kind": "question", "id": 1, "text": "哪份？"},
    ):
        view = bar.apply(event)
        assert not is_over(1000) and not is_over(2000), event


def long_reply() -> BarView:
    done = {"type": "done", "answer": "第一行\n" + "很长的回复 " * 400}
    return replace(follow(TASK, done)[1], request="")


def test_a_long_reply_scrolls_inside_a_box_of_fixed_height() -> None:
    view = long_reply()
    layout = box_layout(view, 1.0, FONTS)
    assert layout.last_first_line > 0
    top = draw_base(view, 1.0, FONTS, controls=True)
    end = draw_base(view, 1.0, FONTS, controls=True, first_line=layout.last_first_line)
    assert top.size == end.size == (WIDTH, BOX_HEIGHT + GAP + BAR_HEIGHT)
    assert top.tobytes() != end.tobytes()
    # The screen shows through the box and the capsule, but not so much that their text gets lost.
    for y in (4, BOX_HEIGHT + GAP + 4):
        assert 180 < top.getpixel((WIDTH // 2, y))[3] < 230


def test_only_a_box_without_a_question_can_be_closed() -> None:
    view = long_reply()
    assert control_at(WIDTH - 16, 16, 300, view) is Control.DISMISS
    assert control_at(BUTTON_LEFT, 16, 300, view) is None
    question = replace(view, assistant_kind="question", question_id=1)
    assert control_at(WIDTH - 16, 16, 300, question) is None
    assert control_at(WIDTH - 16, 16, 300) is None


def test_the_windows_cross_dismisses_only_the_current_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error above the Windows capsule stayed visible after clicking its close button."""
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    error = {"type": "error", "message": "Recognition timed out", "terminal": True}
    bar, view = follow(error)

    def height() -> int:
        return windows.user.UpdateLayeredWindow.call_args.args[3]._obj.cy

    def script() -> None:
        windows.show(view)
        assert height() > HEIGHT
        windows.mouse("<ButtonPress-1>", WIDTH - 16, 16)
        windows.mouse("<ButtonRelease-1>", WIDTH - 16, 16)
        assert height() == HEIGHT
        windows.show(bar.apply(error))
        assert height() == HEIGHT
        windows.show(bar.apply({**error, "message": "Recognizer unavailable"}))
        assert height() > HEIGHT

    windows.run(script)


def test_the_windows_box_scrolls_and_stays_closed_until_the_next_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)

    def height() -> int:
        return windows.module.user32.UpdateLayeredWindow.call_args.args[3]._obj.cy

    def picture() -> bytes:
        return windows.buffers[-1].raw

    def script() -> None:
        view = long_reply()
        windows.show(view)
        assert height() == BOX_HEIGHT + GAP + BAR_HEIGHT
        top = picture()
        windows.mouse_wheel(-120)
        assert picture() != top
        windows.mouse_wheel(1200)
        assert picture() == top
        windows.mouse("<ButtonPress-1>", WIDTH - 16, 16)
        windows.mouse("<ButtonRelease-1>", WIDTH - 16, 16)
        assert height() == HEIGHT
        # A line more in the same box does not bring it back.
        windows.show(replace(view, rows=("甲：好了",)))
        assert height() == HEIGHT
        windows.show(replace(view, assistant_revision=view.assistant_revision + 1))
        assert height() == BOX_HEIGHT + GAP + BAR_HEIGHT
        # The capsule kept its place at the bottom, so its button is still where it was.
        windows.mouse("<ButtonPress-1>", BUTTON_LEFT + 5, height() - HEIGHT + LINE)
        windows.mouse("<ButtonRelease-1>", BUTTON_LEFT + 5, height() - HEIGHT + LINE)
        assert windows.sent()[-1]["command"] == "toggle_mic"

    windows.run(script)


@pytest.mark.parametrize("delta", [-120, -30, -240])
def test_wheel_reaches_every_reply_line_when_the_task_title_returns(
    monkeypatch: pytest.MonkeyPatch,
    delta: int,
) -> None:
    """A short caption skipped every third line after the next task brought back its title."""
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    rows = [f"报告 {number}: Reviewed" for number in range(1, 9)]
    bar, reply = follow(TASK, {"type": "done", "answer": "\n".join(rows)})

    def script() -> None:
        windows.show(reply)
        windows.mouse("<ButtonPress-1>", 100, 2)
        windows.mouse("<B1-Motion>", 100, BOX_HEIGHT)
        windows.mouse("<ButtonRelease-1>", 100, 2)
        with patch.object(
            ImageDraw.ImageDraw,
            "text",
            autospec=True,
            side_effect=ImageDraw.ImageDraw.text,
        ) as draw_text:
            bar.apply({"type": "task", "text": "打开日历", "route": "open_app"})
            windows.show(bar.apply({"type": "done", "answer": ""}))
            for _ in rows:
                windows.mouse_wheel(delta)
        assert set(rows) <= {call.args[2] for call in draw_text.call_args_list}
        updates = windows.user.UpdateLayeredWindow.call_count
        windows.mouse_wheel(delta)
        assert windows.user.UpdateLayeredWindow.call_count == updates

    windows.run(script)


def test_a_space_in_chinese_text_does_not_end_the_line_early() -> None:
    text = "1. 第 1 个要点" + "很长" * 30
    lines = wrapped_lines(text, FONTS.body, 200)
    assert len(lines[0]) > len("1. 第 1 ") + 1 and "".join(lines) == text


def test_no_line_starts_with_punctuation() -> None:
    text = (
        "把长任务拆成小步，每一步都能单独检查（出错时）。”只需要重做那一步，不用从头再来！"
        * 3
    )
    for width in range(60, 400, 7):
        lines = wrapped_lines(text, FONTS.body, width)
        assert "".join(lines) == text
        assert not [line for line in lines if line[0] in "，。）”！"], width
        assert all(FONTS.body.getlength(line) <= width for line in lines)


@pytest.mark.parametrize(
    "point, far, edges",
    [
        ((2, 100), -1, (-1, 0)),
        ((338, 100), -1, (1, 0)),
        ((170, 2), -1, (0, -1)),
        ((330, 9), -1, (1, -1)),
        ((170, 238), 1, (0, 1)),
        ((9, 230), 1, (-1, 1)),
        # The edge at the capsule stays there, and the text is no edge.
        ((170, 238), -1, None),
        ((170, 2), 1, None),
        ((170, 100), 1, None),
    ],
)
def test_the_sides_and_the_edge_away_from_the_capsule_can_be_dragged(
    point: tuple[float, float], far: int, edges: tuple[int, int] | None
) -> None:
    assert box_edges(point, (340, 240), far) == edges


@pytest.mark.parametrize(
    "size, frame, edges, moved, expected",
    [
        ((340, 240), (550, 64, 340, 240), (0, 1), (90, 50), (340, 290)),
        # Both sides move, and the one in the hand stays under the pointer.
        ((340, 240), (550, 64, 340, 240), (1, 0), (50, 90), (440, 240)),
        ((340, 240), (550, 64, 340, 240), (-1, 1), (-50, 50), (440, 290)),
        ((440, 300), (500, 64, 440, 300), (1, 1), (-900, -900), (340, BOX_MIN_HEIGHT)),
        ((340, 240), (550, 64, 340, 240), (1, 1), (9000, 9000), (1440, 836)),
        # A side at the edge of the screen has no way to go, so only the other one moves.
        ((340, 240), (1100, 64, 340, 240), (-1, 0), (-50, 0), (390, 240)),
        ((340, 240), (550, 64, 340, 240), (1, 0), (0, 0), (340, 240)),
        # Pulling at a short text for its width must not make the next long reply lower.
        ((340, 240), (550, 64, 340, 90), (1, 1), (50, 5), (440, 240)),
        ((340, 240), (550, 64, 340, 90), (0, 1), (0, 200), (340, 290)),
    ],
)
def test_a_dragged_edge_of_the_box_follows_the_pointer_on_the_screen(
    size: tuple[float, float],
    frame: tuple[float, float, float, float],
    edges: tuple[int, int],
    moved: tuple[float, float],
    expected: tuple[float, float],
) -> None:
    drag = BoxDrag(
        size=size,
        frame=frame,
        edges=edges,
        pointer=(700, 200),
        center=720 if frame[0] < 1000 else 1300,
        screen=(0, 0, 1440, 900),
        minimum_width=340,
    )
    assert drag.size_at((700 + moved[0], 200 + moved[1])) == expected


def test_a_box_at_the_edge_of_the_screen_shrinks_without_a_jump() -> None:
    drag = BoxDrag(
        size=(900, 240),
        frame=(540, 64, 900, 240),
        edges=(1, 0),
        pointer=(1438, 200),
        center=1300,
        screen=(0, 0, 1440, 900),
        minimum_width=340,
    )
    assert drag.size_at((1428, 200)) == (890, 240)


def test_a_wide_box_leaves_the_capsule_as_it_is() -> None:
    view = long_reply()
    size = (WIDTH + 200, BOX_HEIGHT + 100)
    layout = box_layout(view, 1.0, FONTS, box_size=size)
    normal = box_layout(view, 1.0, FONTS)
    assert len(layout.lines) < len(normal.lines)
    assert layout.visible_lines > normal.visible_lines
    wide = draw_base(view, 1.0, FONTS, controls=True, box=layout, capsule_left=120)
    assert wide.size == (WIDTH + 200, BOX_HEIGHT + 100 + GAP + BAR_HEIGHT)
    capsule = wide.crop((120, wide.height - BAR_HEIGHT, 120 + WIDTH, wide.height))
    alone = draw_base(view, 1.0, FONTS, controls=True)
    assert capsule.tobytes() == (
        alone.crop((0, alone.height - BAR_HEIGHT, WIDTH, alone.height)).tobytes()
    )
    # Clicks beside the capsule reach the window under it.
    assert wide.getpixel((60, wide.height - 20))[3] == 0
    assert wide.getpixel((wide.width - 20, wide.height - 20))[3] == 0


@pytest.mark.parametrize("scale", [1.0, 1.25, 1.5])
def test_a_long_line_is_wrapped_where_its_measured_width_ends(scale: float) -> None:
    font = FONTS.body.font_variant(size=13.5 * scale)
    text = "看看 word 这里，WAVE To. iiii——" * 40
    for width in (90, 333.3, 800):
        for line, following in zip(
            lines := wrapped_lines(text, font, width), lines[1:]
        ):
            assert font.getlength(line) <= width
            word = following.split(" ")[0]
            assert font.getlength(line + word[:20] + "      ") > width


def test_dragging_an_edge_of_the_windows_box_resizes_it_for_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)

    def size() -> tuple[int, int]:
        shown = windows.module.user32.UpdateLayeredWindow.call_args.args[3]._obj
        return shown.cx, shown.cy

    def pointer(name: str, x: float, y: float) -> None:
        left, top = windows.places[-1]
        windows.handlers[name](
            SimpleNamespace(x=x - left, y=y - top, x_root=x, y_root=y)
        )

    def pull(start: tuple[float, float], *steps: tuple[float, float]) -> None:
        pointer("<ButtonPress-1>", *start)
        for step in steps:
            pointer("<B1-Motion>", *step)
        pointer("<ButtonRelease-1>", *steps[-1])

    def script() -> None:
        around = GAP + BAR_HEIGHT
        view = long_reply()
        windows.show(view)
        windows.sent()
        left, top = windows.places[-1]
        bottom = top + size()[1]
        middle = top + 100
        pointer("<Motion>", left + 2, middle)
        assert windows.root.configure.call_args.kwargs == {"cursor": "size_we"}
        pointer("<Motion>", left + 300, middle)
        assert windows.root.configure.call_args.kwargs == {"cursor": ""}
        pull((left + 2, middle), (left - 40, middle), (left - 98, middle))
        assert size() == (WIDTH + 200, BOX_HEIGHT + around)
        # The box grew to both sides of a capsule that did not move.
        assert windows.places[-1] == (left - 100, top)
        # The corner over the cross resizes too, and closes nothing.
        right = left + WIDTH + 100
        pull((right - 5, top + 5), (right - 5, top - 95))
        assert size() == (WIDTH + 200, BOX_HEIGHT + 100 + around)
        assert windows.places[-1] == (left - 100, top - 100)
        assert not windows.field.close.called and windows.sent() == []
        before = windows.buffers[-1].raw
        windows.mouse_wheel(-120)
        assert windows.buffers[-1].raw != before
        # A short text has no empty space under it, and a later reply gets the chosen size.
        windows.show(replace(view, assistant_text="好了。", assistant_revision=50))
        assert size()[0] == WIDTH + 200 and size()[1] < 120 + around
        windows.show(replace(view, assistant_text="", rows=()))
        assert size() == (WIDTH, HEIGHT) and windows.places[-1][0] == left
        windows.show(replace(view, assistant_revision=51))
        assert size() == (WIDTH + 200, BOX_HEIGHT + 100 + around)
        # The capsule is still clicked where it is drawn.
        windows.mouse("<ButtonPress-1>", 100 + BUTTON_LEFT + 5, size()[1] - 24)
        windows.mouse("<ButtonRelease-1>", 100 + BUTTON_LEFT + 5, size()[1] - 24)
        assert windows.sent()[-1]["command"] == "toggle_mic"
        windows.mouse("<ButtonPress-1>", WIDTH + 200 - 16, 16)
        windows.mouse("<ButtonRelease-1>", WIDTH + 200 - 16, 16)
        assert size() == (WIDTH, HEIGHT)
        assert windows.places[-1][1] + HEIGHT == bottom

    windows.run(script)


def test_a_wide_windows_box_stays_on_the_screen_beside_its_capsule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The capsule goes to the edge of the screen, and the box over it only as far as it fits."""
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    drawn: list[float] = []
    original = windows.module.draw_base

    def draw(*args, **kwargs):
        drawn.append(kwargs["capsule_left"])
        return original(*args, **kwargs)

    monkeypatch.setattr(windows.module, "draw_base", draw)

    def script() -> None:
        windows.show(long_reply())
        windows.mouse("<ButtonPress-1>", 2, 100)
        windows.mouse("<B1-Motion>", -98, 100)
        windows.mouse("<ButtonRelease-1>", 0, 100)
        assert drawn[-1] == 100
        left, _ = windows.places[-1]
        windows.mouse("<ButtonPress-1>", 300, 280)
        windows.mouse("<B1-Motion>", 5300, 280)
        windows.mouse("<ButtonRelease-1>", 300, 280)
        assert windows.places[-1][0] == 1280 - WIDTH - 200 and drawn[-1] == 200
        windows.mouse("<ButtonPress-1>", 300, 280)
        windows.mouse("<B1-Motion>", 0, 280)
        assert left < windows.places[-1][0] + drawn[-1] < 1280 - WIDTH

    windows.run(script)


def test_the_reader_keeps_the_place_while_the_windows_box_is_resized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    text = "".join(f"第{number}句话在这里说完了。" for number in range(300))
    first: list[str] = []
    original = windows.module.draw_base

    def draw(view, scale, fonts, **kwargs):
        first.append(kwargs["box"].lines[kwargs["first_line"]])
        return original(view, scale, fonts, **kwargs)

    monkeypatch.setattr(windows.module, "draw_base", draw)

    def script() -> None:
        windows.show(follow(TASK, {"type": "done", "answer": text})[1])
        windows.mouse_wheel(-1200)
        start = text.index(first[-1])
        windows.mouse("<ButtonPress-1>", 2, 100)
        for _ in range(6):
            windows.mouse("<B1-Motion>", -20, 100)
            assert text.index(first[-1]) <= start < text.index(first[-1]) + 120
        # Pointer input that belongs to the agent ends the drag.
        size = windows.module.user32.UpdateLayeredWindow.call_args.args[3]._obj.cx
        windows.show(
            replace(
                follow(TASK, {"type": "done", "answer": text})[1], interactive=False
            )
        )
        windows.mouse("<B1-Motion>", -50, 100)
        shown = windows.module.user32.UpdateLayeredWindow.call_args.args[3]._obj.cx
        assert shown == size

    windows.run(script)


def test_the_windows_bar_is_hidden_after_exclusion_and_first_layered_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows 10 rejects WDA_EXCLUDEFROMCAPTURE after SW_HIDE or UpdateLayeredWindow, and hiding before the first UpdateLayeredWindow causes error 87 on later updates."""
    pytest.importorskip("tkinter")
    windows = FakeWindows(monkeypatch)
    windows.run(lambda: None)
    calls = [name for name, *_ in windows.user.method_calls]
    assert (
        calls.index("SetWindowLongW")
        < calls.index("SetWindowDisplayAffinity")
        < calls.index("UpdateLayeredWindow")
        < calls.index("ShowWindow")
    )


@pytest.mark.parametrize("late", [False, True])
def test_a_side_answer_and_the_task_result_can_arrive_in_either_order(
    late: bool,
) -> None:
    side = progress("43", requested=True, side_answer=True)
    done = {"type": "done", "answer": "蓝组有七项。"}
    events = (done, side) if late else (side, done)
    bar, view = follow(TASK, progress("甲：好了"), *events)
    text = box_content(view).text
    assert "43" in text and "蓝组有七项。" in text
    assert view.is_box_over and view.rows == ("甲：好了",)
    assert capsule(view) == ("已完成", "整理三份报告")
    assert "43" not in box_content(bar.apply(TASK)).text


def test_a_side_answer_survives_updates_but_does_not_answer_a_question() -> None:
    side = progress("43", requested=True, side_answer=True)
    bar, view = follow(
        TASK, progress("进行中", requested=True), side, progress("甲：好了")
    )
    assert results(view).text == "甲：好了\n\n43"
    question = {
        "type": "assistant_message",
        "kind": "question",
        "id": 1,
        "text": "谁？",
    }
    bar.apply(question)
    view = bar.apply(side)
    assert view.question_id == 1 and "43" not in results(view).text
    assert results(view).text.endswith("谁？")
    bar, view = follow(TASK, {"type": "confirm_request", "action": SEND}, side)
    assert view.confirming and results(view) is None
    bar, view = follow(TASK, {"type": "stopped", "reason": "bar"}, side)
    assert results(view) is None


DRAWN = {"action": "draw", "x": 500, "y": 500, "element": "a cat on a roof"}


def test_the_reply_about_a_drawing_does_not_cover_it() -> None:
    bar = Bar()
    bar.apply({"type": "session_state", "connected": True})
    bar.apply({"type": "task", "text": "Draw a cat", "route": "look"})
    bar.apply({"type": "action_started", "step": 0, "action": DRAWN})
    view = bar.apply({"type": "pointer", "desktop_point": (300, 200)})
    assert view.cursor_point == (300, 200) and view.has_acted
    bar.apply({"type": "action", "step": 0, "action": DRAWN, "status": "succeeded"})
    view = bar.apply({"type": "done", "answer": "The cat is drawn."})
    assert view.assistant_text == "The cat is drawn." and view.reply_point is None


def test_the_next_reply_is_at_the_pointer_again() -> None:
    bar = Bar()
    bar.apply({"type": "session_state", "connected": True})
    bar.apply({"type": "task", "text": "Draw a cat", "route": "look"})
    bar.apply({"type": "pointer", "desktop_point": (300, 200)})
    bar.apply({"type": "done", "answer": "The cat is drawn."})
    bar.apply({"type": "task", "text": "Open mail", "route": "look"})
    click = {"action": "click", "x": 1, "y": 1, "element": "Mail"}
    bar.apply({"type": "action", "step": 0, "action": click, "desktop_point": (50, 60)})
    assert bar.apply({"type": "done", "answer": "Open."}).reply_point == (50, 60)


def test_the_step_beside_the_pointer_leaves_when_the_pen_starts() -> None:
    bar = Bar()
    bar.apply({"type": "session_state", "connected": True})
    look = {"type": "task", "text": "Draw a cat", "route": "look"}
    assert bar.apply(look).step
    assert not bar.apply({"type": "action_started", "step": 0, "action": DRAWN}).step
    assert not bar.apply({"type": "phase", "phase": "verifying"}).step
    bar.apply({"type": "done", "answer": "Drawn."})
    assert bar.apply(look).step


def test_a_reply_beside_the_pointer_makes_room_when_the_next_task_draws() -> None:
    bar = Bar()
    bar.apply({"type": "session_state", "connected": True})
    bar.apply({"type": "task", "text": "Open mail", "route": "look"})
    click = {"action": "click", "x": 1, "y": 1, "element": "Mail"}
    bar.apply({"type": "action", "step": 0, "action": click, "desktop_point": (50, 60)})
    assert bar.apply({"type": "done", "answer": "Open."}).reply_point == (50, 60)
    bar.apply({"type": "task", "text": "Draw a cat", "route": "look"})
    view = bar.apply({"type": "pointer", "desktop_point": (300, 200)})
    assert view.assistant_text == "Open." and view.reply_point is None


def test_the_step_is_back_when_the_drawing_failed_or_the_task_goes_on_without_the_pen() -> (
    None
):
    bar = Bar()
    bar.apply({"type": "session_state", "connected": True})
    bar.apply({"type": "task", "text": "Draw a cat", "route": "look"})
    bar.apply({"type": "action_started", "step": 0, "action": DRAWN})
    failed = {"status": "failed", "message": "nothing was drawn"}
    view = bar.apply({"type": "action", "step": 0, "action": DRAWN, **failed})
    assert "nothing was drawn" in view.step
    bar.apply({"type": "action_started", "step": 1, "action": DRAWN})
    bar.apply({"type": "action", "step": 1, "action": DRAWN, "status": "succeeded"})
    click = {"action": "click", "x": 1, "y": 1, "element": "Save"}
    assert (
        "Save" in bar.apply({"type": "action_started", "step": 2, "action": click}).step
    )


def test_the_step_is_back_when_the_drawing_was_skipped() -> None:
    bar = Bar()
    bar.apply({"type": "session_state", "connected": True})
    bar.apply({"type": "task", "text": "Draw a cat", "route": "look"})
    bar.apply({"type": "action_started", "step": 0, "action": DRAWN})
    assert bar.apply({"type": "action_feedback", "status": "skipped"}).step


def said(text: str, *, partial: bool = False) -> dict[str, object]:
    return {"type": "user_text", "text": text, "partial": partial}


@pytest.mark.parametrize("request_text", ["打开日历", "核对日期和编号，" * 40])
def test_a_request_goes_from_the_capsule_to_the_box_when_it_is_finished(
    request_text: str,
) -> None:
    """A short request stayed in the capsule and only a long one had a box."""
    bar, view = follow(
        {"type": "speech_started"}, {"type": "speech_preview", "text": request_text}
    )
    assert (view.brief, view.preview) == ("正在听", request_text)
    assert box_content(view) is None
    # The recognizer has still to read the end of it.
    assert bar.apply({"type": "speech_stopped"}).preview == request_text
    steps = (
        (said(request_text), "正在理解指令…"),
        ({"type": "phase", "phase": "polishing"}, "正在润色…"),
        ({"type": "phase", "phase": "routing"}, "正在理解指令…"),
        ({"type": "task", "text": request_text, "route": "look"}, "正在思考"),
    )
    for event, brief in steps:
        view = bar.apply(event)
        assert (view.brief, view.preview) == (brief, ""), event
        assert box_content(view).text == request_text, event
    view = bar.apply({"type": "done", "answer": "好了。"})
    assert box_content(view).text == f"{request_text}\n\n好了。"


@pytest.mark.parametrize(
    "verdict",
    [
        {"type": "speech_verdict", "accepted": [], "dismissed": ["今晚吃什么？"]},
        {"type": "ignored", "text": "今晚吃什么？"},
    ],
    ids=["model", "router"],
)
def test_words_that_are_no_request_are_reported_while_the_task_goes_on(
    monkeypatch: pytest.MonkeyPatch, verdict: dict[str, object]
) -> None:
    """The bar said nothing about them, so the user could not tell whether they had changed the task."""
    clock = SimpleNamespace(monotonic=lambda: 100.0)
    monkeypatch.setattr(state, "time", clock)
    bar, view = follow(TASK, progress("甲：好了"), {"type": "speech_started"})
    assert view.brief == "正在思考"
    view = bar.apply({"type": "speech_preview", "text": "今晚吃"})
    assert (view.brief, view.preview) == ("正在听", "今晚吃")
    bar.apply({"type": "speech_stopped"})
    view = bar.apply(said("今晚吃什么？"))
    assert view.brief == "正在理解指令…" and view.preview == ""
    before = "整理三份报告\n\n甲：好了\n\n"
    assert box_content(view).text == f"{before}刚才说：今晚吃什么？"
    view = bar.apply(verdict)
    assert view.brief == NO_REQUEST and view.command == TASK["text"]
    assert box_content(view).text == (
        f"{before}“今晚吃什么？”\n不是给 SGLive 的指令，未执行，原任务继续。"
    )
    action = {"type": "action_started", "step": 1, "action": SEND}
    assert bar.apply(action).brief == NO_REQUEST
    clock.monotonic = lambda: 106.0
    assert bar.apply(action).brief == "正在执行"


def test_a_correction_joins_the_task_and_newer_words_still_wait() -> None:
    bar, _ = follow(TASK, said("只要前两份"), said("今晚吃什么？"))
    accepted = {"type": "speech_verdict", "accepted": ["只要前两份"], "dismissed": []}
    view = bar.apply(accepted)
    assert view.rows == ("已加入当前任务：只要前两份",)
    assert view.said.endswith("今晚吃什么？") and view.brief == "正在理解指令…"


def test_a_closed_reply_stays_closed_when_the_user_speaks() -> None:
    bar, done = follow(TASK, {"type": "done", "answer": "都好了。"})
    closed = done.assistant_revision, done.words_revision
    assert box_content(without_closed(done, closed)) is None
    view = without_closed(bar.apply(said("嗯")), closed)
    assert box_content(view).text == "嗯"
    view = without_closed(bar.apply({"type": "ignored", "text": "嗯"}), closed)
    assert "都好了" not in box_content(view).text


def test_the_windows_capsule_shows_the_newest_six_lines() -> None:
    _, view = follow(
        {"type": "speech_started"},
        {"type": "speech_preview", "text": "\n".join(map(str, range(1, 10)))},
    )
    assert command_lines(view, 1.0, FONTS) == ["4", "5", "6", "7", "8", "9"]


def test_a_long_request_shows_its_start_and_end_on_windows() -> None:
    long_request = "".join(f"第{number}件事要做好，" for number in range(200))
    _, view = follow({"type": "user_text", "text": long_request, "partial": False})
    text = "".join(box_layout(view, 1.0, FONTS).lines)
    start, note, end = re.split(r" …（省略 (\d+) 字指令）… ", text)
    assert long_request.startswith(start) and long_request.endswith(end) and end
    assert int(note) == pytest.approx(len(long_request) - len(start + end), abs=2)
    assert len(box_layout(view, 1.0, FONTS).lines) == REQUEST_LINES
    # The answer after it is not shortened.
    answer = replace(view, assistant_text="好。" * 400)
    assert "".join(box_layout(answer, 1.0, FONTS).lines).count("好。") == 400
