"""Tests for opt-in desktop screen annotations sharing the browser annotate command syntax."""

from __future__ import annotations

import ast
import asyncio
import io
import json
import pathlib
import sys

import pytest
from gateway.bar.annotate import draw_annotations
from gateway.bar.state import Bar, describe
from gateway.executor import actions, browser, executor, model
from PIL import Image, ImageFont


def test_desktop_annotate_is_off_by_default_and_never_interrupts_dictation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    line = "annotate circle 120 260 200 360 | VGA port"
    monkeypatch.setattr(actions, "DESKTOP", True)
    monkeypatch.setattr(actions, "ANNOTATE", False)
    assert not actions.is_command(line)
    assert not actions.is_command("annotate clear")
    with pytest.raises(ValueError):
        actions.parse_action("annotate clear.")
    with pytest.raises(ValueError):
        actions.parse_action(line)

    monkeypatch.setattr(actions, "ANNOTATE", True)
    assert actions.is_command(line)
    assert not actions.is_command(line, in_text=True)
    # Browser text syntax is rejected in desktop mode.
    with pytest.raises(ValueError):
        actions.parse_action("annotate circle HTTP")


@pytest.mark.parametrize(
    "line",
    ["annotate clear.", "annotate arrow 160 880。", "annotate circle 120 260 200 360."],
)
def test_desktop_annotation_with_a_full_stop(
    monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    """A final full stop prevented clearing marks or drawing an unlabeled mark."""
    monkeypatch.setattr(actions, "DESKTOP", True)
    monkeypatch.setattr(actions, "ANNOTATE", True)
    assert actions.is_command(line)
    assert not actions.is_command(line, in_text=True)
    assert actions.parse_action(line) == actions.parse_action(line[:-1])


def test_parse_desktop_annotate_commands_shares_browser_syntax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(actions, "DESKTOP", True)
    monkeypatch.setattr(actions, "ANNOTATE", True)

    assert actions.parse_action("annotate clear") == {
        "action": "annotate",
        "kind": "clear",
    }
    assert actions.parse_action("annotate highlight 100 200 400 300 | Key metric") == {
        "action": "annotate",
        "kind": "highlight",
        "x": 100,
        "y": 200,
        "to_x": 400,
        "to_y": 300,
        "note": "Key metric",
    }
    assert actions.parse_action("annotate circle 120, 260, 200, 360 | VGA 线") == {
        "action": "annotate",
        "kind": "circle",
        "x": 120,
        "y": 260,
        "to_x": 200,
        "to_y": 360,
        "note": "VGA 线",
    }
    assert actions.parse_action("annotate arrow 240 820 to 160 880 | GPU port") == {
        "action": "annotate",
        "kind": "arrow",
        "x": 240,
        "y": 820,
        "to_x": 160,
        "to_y": 880,
        "note": "GPU port",
    }
    assert actions.parse_action("annotate arrow 160 880 | Plug here") == {
        "action": "annotate",
        "kind": "arrow",
        "x": 160,
        "y": 880,
        "note": "Plug here",
    }
    with pytest.raises(ValueError):
        actions.parse_action("annotate highlight 100 200 | needs four coords")
    with pytest.raises(ValueError):
        actions.parse_action("annotate arrow 1,000 200 | thousands comma")
    assert actions.parse_action("annotate arrow 160 880 | Fig. 2.")["note"] == "Fig. 2."
    with pytest.raises(ValueError):
        actions.parse_action("annotate arrow 160 880. | Label")
    with pytest.raises(ValueError):
        actions.parse_action("annotate arrow 100 200 | " + "x" * 121)


def test_from_pixels_scales_desktop_annotate_coordinates() -> None:
    client = model.ModelCalls.__new__(model.ModelCalls)
    client.model = "deepseek-flash"
    client.image_size = (1280, 720)

    region = client.from_pixels(
        {
            "action": "annotate",
            "kind": "circle",
            "x": 128,
            "y": 72,
            "to_x": 640,
            "to_y": 360,
            "note": "Port",
        }
    )
    assert (region["x"], region["y"], region["to_x"], region["to_y"]) == (
        100,
        100,
        500,
        500,
    )

    single_arrow = client.from_pixels(
        {"action": "annotate", "kind": "arrow", "x": 640, "y": 180, "note": "Here"}
    )
    assert (single_arrow["x"], single_arrow["y"]) == (500, 250)


def test_executor_streams_desktop_annotations_and_finishes_in_one_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for module in (actions, browser, executor, model):
        if hasattr(module, "DESKTOP"):
            monkeypatch.setattr(module, "DESKTOP", True)
        if hasattr(module, "ANNOTATE"):
            monkeypatch.setattr(module, "ANNOTATE", True)
        if hasattr(module, "MACOS"):
            monkeypatch.setattr(module, "MACOS", False)
        if hasattr(module, "CLIENT"):
            monkeypatch.setattr(module, "CLIENT", False)

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (20, 20, 20)).save(buf, format="JPEG")
    frame = buf.getvalue()

    class StubMouse:
        def point(self, x: int, y: int) -> tuple[int, int]:
            return (x, y)

    class StubPage:
        url = "desktop://screen"
        mouse = StubMouse()

        async def title(self) -> str:
            return "Screen"

        async def screenshot(self, **kwargs) -> bytes:
            return frame

        async def elements(self) -> list:
            return []

        def foreground(self) -> int:
            return 1

    class StubTabs:
        generation = 0
        opened = False
        opening = False
        dialogs: tuple = ()

        def __init__(self) -> None:
            self.page = StubPage()

        async def describe(self) -> str:
            return "desktop"

    emitted: list[dict] = []
    model_calls = 0

    async def emit(event: dict) -> None:
        emitted.append(event)

    async def confirm(action: dict, text: str) -> bool:
        return True

    async def fake_ask_for_action(self, client, task, history, outcome, shot, **kwargs):
        nonlocal model_calls
        model_calls += 1
        yield (
            {
                "action": "annotate",
                "kind": "circle",
                "x": 100,
                "y": 200,
                "to_x": 300,
                "to_y": 400,
                "note": "VGA port",
            },
            "annotate circle 100 200 300 400 | VGA port",
        )
        yield (
            {
                "action": "annotate",
                "kind": "arrow",
                "x": 500,
                "y": 600,
                "note": "GPU port",
            },
            "annotate arrow 500 600 | GPU port",
        )
        yield (
            {"action": "done", "answer": "Marked both ports."},
            "done Marked both ports.",
        )

    monkeypatch.setattr(executor.Executor, "ask_for_action", fake_ask_for_action)
    monkeypatch.setattr(
        executor.Executor, "screenshot", lambda self: asyncio.sleep(0, result=frame)
    )
    monkeypatch.setattr(executor.Executor, "read_focus", lambda self: None)
    monkeypatch.setattr(
        executor.Executor, "read_page_lines", lambda self: asyncio.sleep(0, result=())
    )

    async def run() -> str | None:
        ex = executor.Executor(
            "http://127.0.0.1:1/v1",
            "test-model",
            StubTabs(),
            emit,
            confirm,
        )
        ex.may_act.set()
        return await ex.run("Point out the ports")

    answer = asyncio.run(run())
    assert answer == "Marked both ports."
    assert model_calls == 1
    ann_events = [e for e in emitted if e.get("type") == "annotate"]
    assert len(ann_events) == 2
    assert ann_events[0]["append"] is False
    assert ann_events[1]["append"] is True


@pytest.mark.parametrize(
    "size, scale, bounds, center",
    [
        ((1920, 1080), 1.25, [376, 251, 383, 262], (728, 277)),
        ((1366, 768), 1.5, [292, 111, 303, 129], (406, 92)),
    ],
    ids=["ID", "AI"],
)
def test_highlight_short_desktop_word(
    size: tuple[int, int], scale: float, bounds: list[int], center: tuple[int, int]
) -> None:
    """Highlighting a short word with nearly square bounds raised instead of drawing it."""
    image = draw_annotations(
        [{"kind": "highlight", "bbox": bounds}], size, scale, ImageFont.load_default(14)
    )
    assert image.getpixel(center)[3] > 0


def test_draw_annotations_renders_shapes_without_platform_imports() -> None:
    font = ImageFont.load_default(14)
    items = [
        {"kind": "highlight", "bbox": [100, 120, 420, 220], "label": "高亮区域"},
        {"kind": "circle", "bbox": [520, 260, 640, 360], "label": "这里插错了"},
        {"kind": "arrow", "from": [700, 500], "to": [600, 340], "label": "两点箭头"},
        {"kind": "arrow", "to": [360, 290], "label": "单点指向"},
    ]
    image = draw_annotations(items, (1280, 720), 1.0, font)
    assert image.size == (1280, 720)
    assert image.mode == "RGBA"
    assert image.getpixel((2, 2))[3] == 0
    assert image.getbbox() is not None

    source = (
        pathlib.Path(__file__).resolve().parents[1] / "gateway" / "bar" / "annotate.py"
    ).read_text(encoding="utf-8")
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
        else:
            pass
    assert not (imported & {"ctypes", "tkinter", "winreg", "msvcrt"})


def test_bar_state_appends_describes_and_clears_annotations() -> None:
    bar = Bar(chinese=True)
    bar.apply({"type": "session_state", "connected": True})
    first = [{"kind": "circle", "bbox": [100, 100, 300, 200], "label": "电源口"}]
    second = [{"kind": "arrow", "to": [500, 500], "label": "接这里"}]

    view = bar.apply({"type": "annotate", "items": first, "seconds": 12})
    assert view.annotate_revision == 1
    assert json.loads(view.annotations_json) == first

    appended = bar.apply(
        {"type": "annotate", "items": second, "seconds": 12, "append": True}
    )
    assert appended.annotate_revision == 2
    assert json.loads(appended.annotations_json) == first + second

    cleared = bar.apply({"type": "clear_annotations"})
    assert cleared.annotations_json == ""
    assert cleared.annotate_deadline is None
    assert cleared.annotate_revision == 3

    bar.apply({"type": "annotate", "items": first, "seconds": 0})
    stopped = bar.apply({"type": "stopped", "reason": "user"})
    assert stopped.annotations_json == ""

    assert (
        describe({"action": "annotate", "kind": "clear"}, chinese=True)
        == "清除屏幕标注"
    )
    assert (
        describe({"action": "annotate", "kind": "circle", "note": "VGA port"}, False)
        == "annotate: VGA port"
    )


@pytest.mark.parametrize(
    "seconds, elapsed_seconds, clear_first, expected_labels",
    [
        (12, 5, False, ["A", "B"]),
        (12, 12, False, ["B"]),
        (12, 13, False, ["B"]),
        (0, 13, False, ["A", "B"]),
        (12, 5, True, ["B"]),
    ],
)
def test_bar_appends_only_to_visible_annotations(
    monkeypatch: pytest.MonkeyPatch,
    seconds: int,
    elapsed_seconds: int,
    clear_first: bool,
    expected_labels: list[str],
) -> None:
    """Adding a mark in the same task brought back marks that had disappeared."""
    now = 0.0
    monkeypatch.setattr("time.monotonic", lambda: now)
    bar = Bar()
    first = [{"kind": "arrow", "to": [100, 100], "label": "A"}]
    second = [{"kind": "arrow", "to": [200, 200], "label": "B"}]
    bar.apply({"type": "annotate", "items": first, "seconds": seconds})
    if clear_first:
        bar.apply({"type": "clear_annotations"})
    else:
        pass

    now = elapsed_seconds
    view = bar.apply({"type": "annotate", "items": second, "append": True})
    marks = json.loads(view.annotations_json)
    assert [mark["label"] for mark in marks] == expected_labels
    assert view.annotate_deadline == now + 12


@pytest.mark.skipif(sys.platform != "win32", reason="Windows layered overlay check")
def test_windows_annotation_overlay_stays_click_through() -> None:
    import ctypes
    import tkinter
    from ctypes import wintypes

    from gateway.bar.windows import CLICK_THROUGH, GWL_EXSTYLE, PictureWindow, user32

    root = tkinter.Tk()
    root.withdraw()
    try:
        under = tkinter.Toplevel(root)
        under.overrideredirect(True)
        under.attributes("-topmost", True)
        under.geometry("200x200+120+120")
        under.update()
        under_hwnd = user32.GetAncestor(under.winfo_id(), 2)
        rect = wintypes.RECT()
        user32.GetWindowRect(under_hwnd, ctypes.byref(rect))
        width = max(1, rect.right - rect.left)
        height = max(1, rect.bottom - rect.top)

        overlay = PictureWindow(tkinter.Toplevel(root), "1x1+0+0", is_shown=False)
        try:
            opaque = Image.new("RGBA", (width, height), (255, 80, 80, 255))
            overlay.show(opaque, rect.left, rect.top)
            overlay.set_visible(True)
            root.update()

            style = user32.GetWindowLongW(overlay.handle, GWL_EXSTYLE)
            assert style & CLICK_THROUGH
            assert overlay.is_excluded

            user32.WindowFromPoint.argtypes = [wintypes.POINT]
            user32.WindowFromPoint.restype = wintypes.HWND
            hit = user32.WindowFromPoint(
                wintypes.POINT(rect.left + width // 2, rect.top + height // 2)
            )
            assert hit != overlay.handle
            assert user32.GetAncestor(hit, 2) == under_hwnd
        finally:
            overlay.close()
    finally:
        root.destroy()
