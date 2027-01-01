"""Selecting and copying the text of a caption on Windows, as on a Mac.

Chenyang Zhao approved each of these behaviours. Do not change or remove a test here without their permission.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from gateway.bar.image import copy_button_frame
from gateway.bar.state import Bar
from test_beside_pointer import QUESTION, TASK, click, done
from test_windows_bar import FONTS, FakeWindows

MAILS = [
    "1. 银行：应还 3,284 元，1 月 8 日前还清",
    "2. 房东：1 月 3 日上午来检查暖气",
    "3. GitHub：关注的仓库发布了 0.9 版本",
    "4. 航空公司：航班改为 9:20 起飞",
]
REPLY = "\n".join(MAILS)
PICKED = "3,284 元，1 月 8 日"
LONG = "\n".join(f"{number}. 促销邮件，可以不看" for number in range(1, 60))


class Caption:
    """The open caption: free beside the pointer, or over the capsule in the window of the bar."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, is_over: bool) -> None:
        pytest.importorskip("tkinter")
        self.windows = FakeWindows(monkeypatch)
        self.is_over = is_over
        self.bar = Bar(chinese=True)
        self.bar.apply({"type": "session_state", "connected": True})
        self.now = 1000.0
        monkeypatch.setattr(self.windows.module.time, "monotonic", lambda: self.now)
        self.drawn: list[dict] = []
        original = self.windows.module.draw_base

        def draw(view, scale, fonts, **options):
            if options.get("box") is not None:
                self.drawn.append(options)
            else:
                pass
            return original(view, scale, fonts, **options)

        monkeypatch.setattr(self.windows.module, "draw_base", draw)

    def follow(self, *events: dict[str, object]) -> None:
        for event in events:
            self.windows.show(self.bar.apply(event))

    def start(self, *events: dict[str, object]) -> None:
        self.follow(TASK, *([] if self.is_over else [click(400, 300)]), *events)

    def tick(self, seconds: float = 0) -> None:
        self.now += seconds
        self.windows.polls.pop()()

    @property
    def layout(self):
        return self.drawn[-1]["box"]

    @property
    def selection(self):
        return self.drawn[-1]["selection"]

    @property
    def selected(self) -> str:
        if self.selection is None:
            return ""
        else:
            return self.layout.text[self.selection.start : self.selection.end]

    @property
    def label(self) -> str:
        return self.selection.label if self.selection is not None else ""

    @property
    def place(self) -> tuple[int, int]:
        if self.is_over:
            return self.windows.places[-1]
        else:
            return self.windows.reply.frame[:2]

    def mouse(self, name: str, x: float, y: float) -> None:
        """At a pixel of the caption."""
        handlers = (self.windows if self.is_over else self.windows.reply).handlers
        left, top = self.place
        handlers[name](SimpleNamespace(x=x, y=y, x_root=left + x, y_root=top + y))

    def drag(self, *points: tuple[float, float]) -> None:
        self.mouse("<ButtonPress-1>", *points[0])
        for point in points[1:]:
            self.mouse("<B1-Motion>", *point)
        self.mouse("<ButtonRelease-1>", *points[-1])

    def point_of(self, text: str, at_end: bool = False) -> tuple[float, float]:
        """The edge of this text, which is in one shown line."""
        first = self.drawn[-1]["first_line"]
        layout = self.layout
        shown = layout.lines[first : first + layout.visible_lines]
        row, line = next(item for item in enumerate(shown) if text in item[1])
        before = line[: line.index(text) + (len(text) if at_end else 0)]
        y = 16 + layout.header_height + (row + 0.5) * layout.line_height
        return 16 + FONTS.body.getlength(before), y

    def press_copy(self) -> None:
        left, top, right, bottom = copy_button_frame(
            self.layout, self.label, 1.0, FONTS
        )
        self.drag(((left + right) / 2, (top + bottom) / 2))

    def copied(self) -> list[str]:
        return [
            call.args[0] for call in self.windows.root.clipboard_append.call_args_list
        ]


@pytest.fixture(params=[False, True], ids=["free", "over the capsule"])
def caption(monkeypatch: pytest.MonkeyPatch, request) -> Caption:
    return Caption(monkeypatch, request.param)


def test_a_drag_over_the_words_selects_them_and_the_button_copies_them(
    caption: Caption,
) -> None:
    def script() -> None:
        caption.start(done(REPLY))
        place = caption.place
        assert caption.selection is None
        first, last = caption.point_of(PICKED), caption.point_of(PICKED, True)
        for start, end in ((first, last), (last, first)):
            caption.drag(start, end)
            assert (caption.selected, caption.label) == (PICKED, "复制")
            assert caption.place == place
        left, top, right, bottom = copy_button_frame(caption.layout, "复制", 1.0, FONTS)
        width = caption.layout.width
        # Under the cross and beside the words.
        assert right <= width and left >= width - 52 and top > 32
        caption.press_copy()
        assert caption.copied() == [PICKED]
        caption.windows.root.clipboard_clear.assert_called_once_with()
        caption.tick(1.8)
        assert caption.label == "已复制"
        caption.tick(0.3)
        assert caption.label == ""
        # The next selection can be copied too, and a click on the words ends it.
        caption.drag(caption.point_of("GitHub"), caption.point_of("GitHub", True))
        assert (caption.selected, caption.label) == ("GitHub", "复制")
        caption.drag(caption.point_of("房东"))
        assert caption.selection is None and len(caption.copied()) == 1
        assert not caption.windows.field.open.called

    caption.windows.run(script)


def test_copied_text_has_the_lines_of_the_reply_and_not_those_of_the_box(
    caption: Caption,
) -> None:
    wrapped = "这一句话很长，需要换行。" * 6
    text = f"{wrapped}\n\n好了👨‍👩‍👧，明天见"

    def script() -> None:
        caption.start(done(text))
        assert len(caption.layout.lines) > 3
        end = caption.point_of("明天见", True)
        caption.drag(caption.point_of("这一句"), (end[0] + 200, end[1]))
        caption.press_copy()
        # An emoji of several characters is taken whole.
        x, y = caption.point_of("了", True)
        caption.drag((x, y), (caption.point_of("，明")[0], y))
        caption.press_copy()
        assert caption.copied() == [text, "👨‍👩‍👧"]

    caption.windows.run(script)


def test_a_selection_goes_on_past_the_edge_and_nothing_changes_under_it(
    caption: Caption,
) -> None:
    def script() -> None:
        caption.start(done(LONG))
        for _ in range(30):
            if caption.is_over:
                caption.windows.mouse_wheel(1200)
            else:
                caption.windows.reply.handlers["<MouseWheel>"](
                    SimpleNamespace(delta=1200)
                )
        x, y = caption.point_of("1. 促销")
        caption.mouse("<ButtonPress-1>", x, y)
        caption.mouse("<B1-Motion>", x + 300, caption.layout.height + 5)
        place, seen = caption.place, caption.layout.visible_lines
        for _ in range(4):
            caption.tick(0.05)
        assert caption.drawn[-1]["first_line"] == 4
        # The next answer waits until the user lets go.
        caption.follow(TASK | {"text": "下一个"}, done("好了。"))
        caption.tick(1)
        assert caption.layout.text == LONG and caption.place == place
        caption.mouse("<ButtonRelease-1>", x + 300, caption.layout.height + 5)
        assert caption.label == "复制" and LONG.startswith(caption.selected)
        assert caption.selected.count("\n") >= seen + 2
        caption.tick()
        assert caption.layout.text != LONG and caption.selection is None

    caption.windows.run(script)


def test_more_of_the_same_reply_leaves_the_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caption = Caption(monkeypatch, is_over=False)
    typed = [REPLY[: len(MAILS[0])], REPLY]
    shown = typed[0]
    monkeypatch.setattr(
        caption.windows.module.ReplyTyping,
        "shown",
        lambda _, view, now: caption.windows.module.replace(
            view, assistant_text=view.assistant_text and shown
        ),
    )

    def script() -> None:
        nonlocal shown
        caption.start(done(REPLY))
        start, end = caption.point_of(PICKED), caption.point_of(PICKED, True)
        caption.mouse("<ButtonPress-1>", *start)
        shown = typed[1]
        caption.tick()
        # The text under the pointer stands still.
        assert caption.layout.text == typed[0]
        caption.mouse("<B1-Motion>", *end)
        caption.mouse("<ButtonRelease-1>", *end)
        caption.tick()
        assert caption.layout.text == typed[1]
        assert (caption.selected, caption.label) == (PICKED, "复制")

    caption.windows.run(script)


def test_the_agent_ends_a_selection_and_another_text_has_none(
    caption: Caption,
) -> None:
    def script() -> None:
        caption.start(QUESTION | {"text": "GitHub 还是邮件？"})
        caption.mouse("<ButtonPress-1>", *caption.point_of("GitHub"))
        caption.mouse("<B1-Motion>", *caption.point_of("GitHub", True))
        view = caption.bar.view()
        caption.windows.show(caption.windows.module.replace(view, interactive=False))
        caption.mouse("<B1-Motion>", *caption.point_of("邮件", True))
        assert caption.selected == "GitHub"
        caption.follow({"type": "question_answered", "id": 1})
        caption.follow(QUESTION | {"id": 2, "text": "GitHub 今天还是明天？"})
        assert caption.selection is None

    caption.windows.run(script)
