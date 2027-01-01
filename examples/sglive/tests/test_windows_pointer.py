"""Windows independent agent pointer rendering, animation, bar wiring and Win32 overlay checks."""

from __future__ import annotations

import ast
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.bar.state import Bar, BarView, Phase
from gateway.bar.windows_pointer import (
    CURSOR_SIZE,
    DOUBLE_PRESS_GAP_SECONDS,
    POINTER_CACHE_LIMIT,
    PRESS_SECONDS,
    WindowsAgentPointer,
    draw_pointer,
    point_in_bounds,
    pointer_flip,
    pointer_geometry,
)
from PIL import Image
from test_windows_bar import FakeWindows


class FakeSurface:
    """In-memory pointer surface that records every picture, position and visibility change."""

    def __init__(self) -> None:
        self.shown: list[tuple[Image.Image, int, int]] = []
        self.visibility: list[bool] = []
        self.is_shown = False
        self.closed = False

    def show(self, picture: Image.Image, left: int, top: int) -> None:
        self.shown.append((picture, left, top))

    def set_visible(self, is_shown: bool) -> None:
        self.is_shown = is_shown
        self.visibility.append(is_shown)

    def close(self) -> None:
        self.closed = True


def test_draw_pointer_renders_without_platform_imports() -> None:
    source = (
        Path(__file__).resolve().parent.parent
        / "gateway"
        / "bar"
        / "windows_pointer.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
        else:
            pass
    assert not (imported & {"ctypes", "tkinter", "winreg", "msvcrt"})

    normal = draw_pointer(CURSOR_SIZE, CURSOR_SIZE // 2, CURSOR_SIZE // 2)
    pressed = draw_pointer(
        CURSOR_SIZE, CURSOR_SIZE // 2, CURSOR_SIZE // 2, pressed=True
    )
    assert normal.size == (CURSOR_SIZE, CURSOR_SIZE)
    assert normal.mode == "RGBA"
    assert normal.getpixel((0, 0))[3] == 0
    assert normal.getpixel((CURSOR_SIZE // 2, CURSOR_SIZE // 2))[3] > 200
    assert normal.getpixel((CURSOR_SIZE // 2 + 2, CURSOR_SIZE // 2 + 6)) == (
        255,
        255,
        255,
        255,
    )
    normal_box = normal.getbbox()
    pressed_box = pressed.getbbox()
    assert normal_box is not None and pressed_box is not None
    assert (pressed_box[2] - pressed_box[0]) < (normal_box[2] - normal_box[0])
    assert (pressed_box[3] - pressed_box[1]) < (normal_box[3] - normal_box[1])


@pytest.mark.parametrize("scale", [1.0, 1.25, 1.5, 2.0])
def test_pointer_geometry_and_flip_stay_aligned_across_scales(scale: float) -> None:
    panel_size = round(CURSOR_SIZE * scale)
    bounds = (0, 0, 1920, 1080)
    cases = [
        ((0, 0), (1, 1)),
        ((10, 10), (1, 1)),
        ((500, 400), (1, 1)),
        ((1919, 10), (-1, 1)),
        ((10, 1079), (1, -1)),
        ((1919, 1079), (-1, -1)),
    ]
    for point, expected_flip in cases:
        origin_left, origin_top, tip_x, tip_y = pointer_geometry(
            point, bounds, panel_size
        )
        assert 0 <= origin_left <= 1920 - panel_size
        assert 0 <= origin_top <= 1080 - panel_size
        assert origin_left + tip_x == point[0]
        assert origin_top + tip_y == point[1]
        horizontal, vertical = pointer_flip(tip_x / scale, tip_y / scale)
        assert (horizontal, vertical) == expected_flip
        picture = draw_pointer(
            panel_size,
            tip_x,
            tip_y,
            horizontal=horizontal,
            vertical=vertical,
            pressed=False,
        )
        assert picture.size == (panel_size, panel_size)
        tip_alpha = max(
            picture.getpixel((tip_x + dx * horizontal, tip_y + dy * vertical))[3]
            for dx in (0, 1)
            for dy in (0, 1)
        )
        assert tip_alpha >= 200


def test_windows_agent_pointer_animates_presses_draws_caches_and_hides() -> None:
    surface = FakeSurface()
    pointer = WindowsAgentPointer(surface, scale=1.25, bounds=(0, 0, 1920, 1080))
    panel_size = round(CURSOR_SIZE * 1.25)

    assert not pointer.is_animating
    assert not surface.is_shown

    # Initial session point snaps into place without starting a motion animation.
    seed = BarView(
        voice="",
        status="Ready",
        phase=Phase.IDLE,
        connected=True,
        cursor_point=(400, 300),
    )
    pointer.apply(seed, now=10.0)
    pointer.refresh(now=10.0)
    assert surface.is_shown
    assert not pointer.is_animating
    assert pointer.shown_cursor_point == (400, 300)
    first_picture, first_left, first_top = surface.shown[-1]
    assert first_picture.size == (panel_size, panel_size)
    assert first_left + panel_size // 2 == 400
    assert first_top + panel_size // 2 == 300

    # Repeated idle view at the same point hits the picture cache and does not redraw.
    draws_before = len(surface.shown)
    pointer.apply(seed, now=10.05)
    pointer.refresh(now=10.05)
    assert len(surface.shown) == draws_before

    # Moving click animates smoothly, then presses once arrived.
    click = BarView(
        voice="",
        status="Working",
        phase=Phase.WORKING,
        connected=True,
        cursor_point=(1000, 700),
        pointer_press_count=1,
        has_acted=True,
        step="Step 1 · ✓ click OK",
    )
    pointer.apply(click, now=10.1)
    assert pointer.is_animating
    pointer.refresh(now=10.15)
    mid_point = pointer.shown_cursor_point
    assert mid_point is not None
    assert 400 < mid_point[0] < 1000
    assert 300 < mid_point[1] < 700
    assert not pointer.pressed

    # Arrival triggers the press pulse and renders a smaller pressed arrow.
    pointer.refresh(now=10.5)
    assert pointer.shown_cursor_point == (1000, 700)
    assert pointer.pressed
    assert pointer.is_animating
    pressed_picture = surface.shown[-1][0]
    assert pressed_picture.getbbox() != first_picture.getbbox()

    # Release completes the single click animation.
    pointer.refresh(now=10.5 + PRESS_SECONDS + 0.01)
    assert not pointer.pressed
    assert not pointer.is_animating

    # Double click at the same point pulses twice with a gap between presses.
    double_click = BarView(
        voice="",
        status="Working",
        phase=Phase.WORKING,
        connected=True,
        cursor_point=(1000, 700),
        pointer_press_count=2,
        has_acted=True,
    )
    pointer.apply(double_click, now=11.0)
    pointer.refresh(now=11.0)
    assert pointer.pressed
    gap = PRESS_SECONDS + DOUBLE_PRESS_GAP_SECONDS
    pointer.refresh(now=11.0 + PRESS_SECONDS + 0.01)
    assert not pointer.pressed
    pointer.refresh(now=11.0 + gap + 0.01)
    assert pointer.pressed
    pointer.refresh(now=11.0 + gap + PRESS_SECONDS + 0.01)
    assert not pointer.pressed
    assert not pointer.is_animating

    # Pen drawing skips animation and snaps straight to the pen point.
    pen = BarView(
        voice="",
        status="Working",
        phase=Phase.WORKING,
        connected=True,
        cursor_point=(250, 260),
        is_drawing=True,
        has_acted=True,
    )
    pointer.apply(pen, now=12.0)
    assert pointer.motion is None
    assert not pointer.is_animating
    assert pointer.shown_cursor_point == (250, 260)

    # Cache stays bounded even when visiting many border pixel offsets.
    for offset in range(POINTER_CACHE_LIMIT + 10):
        pointer.place_cursor((offset % 20, 400))
    assert len(pointer.picture_cache) <= POINTER_CACHE_LIMIT

    # Off-display points hide the panel without drawing a blank image or polluting the cache,
    # and a later first on-screen click snaps directly instead of flying in from off-screen.
    offscreen_surface = FakeSurface()
    offscreen_pointer = WindowsAgentPointer(
        offscreen_surface, scale=1.0, bounds=(0, 0, 1280, 800)
    )
    for outside in ((-200, 400), (1280, 400), (500, -1), (500, 800)):
        assert not point_in_bounds(outside, (0, 0, 1280, 800))
        offscreen_pointer.apply(
            BarView(
                voice="",
                status="Ready",
                phase=Phase.IDLE,
                connected=True,
                cursor_point=outside,
            ),
            now=1.0,
        )
        assert not offscreen_surface.is_shown
        assert offscreen_surface.shown == []
        assert offscreen_pointer.shown_cursor_point is None
        assert len(offscreen_pointer.picture_cache) == 0
    offscreen_pointer.apply(
        BarView(
            voice="",
            status="Working",
            phase=Phase.WORKING,
            connected=True,
            cursor_point=(500, 400),
            pointer_press_count=1,
            has_acted=True,
        ),
        now=1.2,
    )
    assert offscreen_pointer.motion is None
    assert offscreen_pointer.shown_cursor_point == (500, 400)
    assert offscreen_surface.is_shown
    offscreen_pointer.close()

    # Off-bounds click target from an on-screen pointer hides immediately without motion or press polling.
    draws_before_off = len(surface.shown)
    off_click = BarView(
        voice="",
        status="Working",
        phase=Phase.WORKING,
        connected=True,
        cursor_point=(1920, 400),
        pointer_press_count=1,
        has_acted=True,
    )
    pointer.apply(off_click, now=12.5)
    pointer.refresh(now=12.5)
    assert not surface.is_shown
    assert pointer.shown_cursor_point is None
    assert pointer.motion is None
    assert pointer.pending_press_count == 0
    assert not pointer.pressed
    assert not pointer.is_animating
    assert len(surface.shown) == draws_before_off

    # Restore on-screen pointer for disconnect test.
    pointer.place_cursor((250, 260))

    # Disconnecting hides the panel and clears cursor state.
    disconnected = BarView(
        voice="",
        status="Ready",
        phase=Phase.IDLE,
        connected=False,
        cursor_point=(250, 260),
    )
    pointer.apply(disconnected, now=13.0)
    assert not surface.is_shown
    assert pointer.shown_cursor_point is None

    pointer.close()
    assert surface.closed


def test_windows_bar_shows_animates_and_hides_the_agent_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    bar = FakeWindows(monkeypatch, has_cursor=True)
    now = [100.0]
    monkeypatch.setattr(bar.module.time, "monotonic", lambda: now[0])

    def cursor_box() -> tuple[int, int, int, int]:
        left, top, width, height = bar.cursor.frame
        image = Image.frombytes("RGBA", (width, height), bar.cursor.picture)
        return image.getbbox() or (0, 0, 0, 0)

    def script() -> None:
        assert not bar.cursor.is_shown
        assert bar.cursor.style & bar.module.CLICK_THROUGH

        # Connect with an initial desktop point: cursor appears immediately at idle poll cadence.
        state = Bar()
        connected = state.apply(
            {
                "type": "session_state",
                "connected": True,
                "desktop_point": (120, 160),
            }
        )
        bar.show(connected)
        assert bar.cursor.is_shown
        assert not (bar.style & bar.module.CLICK_THROUGH)
        assert bar.cursor.style & bar.module.CLICK_THROUGH
        assert bar.cursor.frame[:2] == (120 - CURSOR_SIZE // 2, 160 - CURSOR_SIZE // 2)
        assert bar.delays[-1] == bar.module.POLL_MILLISECONDS

        # Start a task and complete a click: pointer glides and step pill follows the gliding point.
        state.apply({"type": "task", "text": "Click OK", "route": "look"})
        state.apply(
            {
                "type": "action_started",
                "step": 0,
                "action": {"action": "click", "x": 700, "y": 420, "element": "OK"},
            }
        )
        clicked = state.apply(
            {
                "type": "action",
                "step": 0,
                "action": {"action": "click", "x": 700, "y": 420, "element": "OK"},
                "status": "succeeded",
                "desktop_point": (720, 420),
            }
        )
        normal_bbox = cursor_box()
        bar.show(clicked)
        assert bar.delays[-1] == bar.module.POINTER_POLL_MILLISECONDS
        now[0] += 0.05
        bar.polls.pop()()
        first_x, first_y = bar.cursor.frame[:2]
        assert 120 - CURSOR_SIZE // 2 < first_x < 720 - CURSOR_SIZE // 2
        # Step pill anchors beside the gliding agent pointer.
        assert bar.step.is_shown
        assert bar.step.frame[0] > first_x

        # Advance past motion duration to trigger the press pulse: cursor arrives and presses smaller.
        now[0] += 0.12
        bar.polls.pop()()
        arrived_x, arrived_y = bar.cursor.frame[:2]
        assert arrived_x + CURSOR_SIZE // 2 == 720
        assert arrived_y + CURSOR_SIZE // 2 == 420
        pressed_bbox = cursor_box()
        assert (pressed_bbox[2] - pressed_bbox[0]) < (normal_bbox[2] - normal_bbox[0])
        assert bar.delays[-1] == bar.module.POINTER_POLL_MILLISECONDS

        # Advance past press duration: pointer releases and returns to idle poll cadence.
        now[0] += 0.15
        bar.polls.pop()()
        released_bbox = cursor_box()
        assert released_bbox == normal_bbox
        assert bar.delays[-1] == bar.module.POLL_MILLISECONDS

        # Pointer lock toggles click-through on interactive panels while leaving cursor permanently click-through.
        locked = state.apply({"type": "pointer_lock", "id": 1})
        bar.show(locked)
        assert bar.style & bar.module.CLICK_THROUGH
        assert bar.cursor.style & bar.module.CLICK_THROUGH
        unlocked = state.apply({"type": "pointer_unlock", "id": 1})
        bar.show(unlocked)
        assert not (bar.style & bar.module.CLICK_THROUGH)
        assert bar.cursor.style & bar.module.CLICK_THROUGH

        # Pen event during drawing snaps straight to the pen point without animation delay.
        state.apply(
            {
                "type": "action_started",
                "step": 1,
                "action": {"action": "draw", "element": "a cat"},
            }
        )
        drawing = state.apply({"type": "pointer", "desktop_point": (310, 220)})
        bar.show(drawing)
        assert bar.cursor.frame[:2] == (310 - CURSOR_SIZE // 2, 220 - CURSOR_SIZE // 2)
        assert bar.delays[-1] == bar.module.POLL_MILLISECONDS

        # Off-bounds click (e.g. normalized x=1000 on 1280x800) hides immediately and keeps idle polling.
        offscreen_click = state.apply(
            {
                "type": "action",
                "step": 2,
                "action": {"action": "click", "x": 1000, "y": 420, "element": "Edge"},
                "status": "succeeded",
                "desktop_point": (1280, 420),
            }
        )
        bar.show(offscreen_click)
        assert not bar.cursor.is_shown
        assert bar.delays[-1] == bar.module.POLL_MILLISECONDS

        # Disconnect hides the agent pointer.
        disconnected = state.apply({"type": "session_state", "connected": False})
        bar.show(disconnected)
        assert not bar.cursor.is_shown

    bar.run(script)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows layered overlay check")
def test_real_windows_agent_pointer_stays_click_through_excluded_and_non_activating() -> (
    None
):
    import ctypes
    import tkinter
    from ctypes import wintypes

    from gateway.bar.windows import (
        CLICK_THROUGH,
        GWL_EXSTYLE,
        PictureWindow,
        is_hidden_from_capture,
        shcore,
        user32,
    )

    shcore.SetProcessDpiAwareness(2)
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.WindowFromPoint.argtypes = [wintypes.POINT]
    user32.WindowFromPoint.restype = wintypes.HWND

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

        panel = PictureWindow(tkinter.Toplevel(root), "1x1+0+0", is_shown=False)
        closed = False
        try:
            pointer = WindowsAgentPointer(panel, scale=1.0, bounds=(0, 0, 1920, 1080))
            assert panel.is_excluded
            assert is_hidden_from_capture(panel.handle)
            assert not panel.is_shown

            foreground_before = user32.GetForegroundWindow()
            center_x = rect.left + (rect.right - rect.left) // 2
            center_y = rect.top + (rect.bottom - rect.top) // 2
            pointer.place_cursor((center_x, center_y))
            root.update()

            assert panel.is_shown
            assert panel.size == (pointer.panel_size_pixels, pointer.panel_size_pixels)
            assert user32.GetForegroundWindow() == foreground_before
            assert user32.GetWindowLongW(panel.handle, GWL_EXSTYLE) & CLICK_THROUGH
            assert is_hidden_from_capture(panel.handle)

            origin_left, origin_top, tip_x, tip_y = pointer_geometry(
                (center_x, center_y), (0, 0, 1920, 1080), pointer.panel_size_pixels
            )
            rendered = draw_pointer(
                pointer.panel_size_pixels, tip_x, tip_y, horizontal=1, vertical=1
            )
            # Check both the opaque tip pixel and an opaque interior body pixel.
            assert rendered.getpixel((tip_x + 2, tip_y + 6)) == (255, 255, 255, 255)
            for sample_x, sample_y in (
                (origin_left + tip_x, origin_top + tip_y),
                (origin_left + tip_x + 2, origin_top + tip_y + 6),
            ):
                hit = user32.WindowFromPoint(wintypes.POINT(sample_x, sample_y))
                assert hit != panel.handle
                assert user32.GetAncestor(hit, 2) == under_hwnd

            # Moving the pointer and raising it above an active topmost window keeps focus unchanged,
            # keeps click-through intact, and places the pointer above the underlying topmost window.
            pointer.place_cursor((center_x + 40, center_y + 30))
            panel.raise_topmost()
            root.update()
            assert user32.GetForegroundWindow() == foreground_before
            assert user32.GetWindowLongW(panel.handle, GWL_EXSTYLE) & CLICK_THROUGH
            user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
            user32.GetWindow.restype = wintypes.HWND
            seen_panel = False
            handle = user32.GetTopWindow(0)
            while handle:
                if handle == panel.handle:
                    seen_panel = True
                elif handle == under_hwnd:
                    assert seen_panel
                    break
                else:
                    pass
                handle = user32.GetWindow(handle, 2)
            hit_after_raise = user32.WindowFromPoint(
                wintypes.POINT(center_x + 40, center_y + 30)
            )
            assert hit_after_raise != panel.handle
            assert user32.GetAncestor(hit_after_raise, 2) == under_hwnd

            pointer.place_cursor(None)
            root.update()
            assert not panel.is_shown
            panel.raise_topmost()  # no-op while hidden
            pointer.close()
            closed = True
        finally:
            if not closed:
                panel.close()
            else:
                pass
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop input")
def test_windows_desktop_initial_pointer_and_pointer_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.desktop import windows as desktop
    from gateway.executor.options import VIEWPORT

    reads = 0
    position = (640, 400)

    class CountingController:
        @property
        def position(self) -> tuple[int, int]:
            nonlocal reads
            reads += 1
            return position

    monkeypatch.setattr(desktop.mouse, "Controller", CountingController)
    monkeypatch.setattr(desktop.ImageGrab, "grab", lambda: Mock(size=(2560, 1600)))
    page = desktop.DesktopPage()

    assert page.pointer_location() == (640.0, 400.0)
    assert page.pointer_position() == (640.0, 400.0)
    reads = 0
    assert page.initial_pointer() == {
        "desktop_point": (640.0, 400.0),
        "px": (640.0 / 2560 * VIEWPORT["width"], 400.0 / 1600 * VIEWPORT["height"]),
    }
    assert reads == 1

    # Off-primary-display pointer still seeds desktop_point without px in one read.
    position = (-200, 400)
    assert page.pointer_location() == (-200.0, 400.0)
    assert page.pointer_position() is None
    reads = 0
    assert page.initial_pointer() == {"desktop_point": (-200.0, 400.0)}
    assert reads == 1

    # Non-numeric or unavailable controller position returns None safely.
    position = Mock()  # type: ignore[assignment]
    assert page.pointer_location() is None
    assert page.pointer_position() is None
    assert page.initial_pointer() == {}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop input")
def test_windows_desktop_scroll_without_coordinates_reports_pointer_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import io

    from gateway.desktop import windows as desktop
    from gateway.executor import browser
    from gateway.executor.executor import Executor
    from gateway.executor.options import VIEWPORT
    from gateway.executor.tabs import Tabs
    from patching import patch_all
    from PIL import Image

    controller = Mock(position=(1280, 800))
    monkeypatch.setattr(desktop.mouse, "Controller", lambda: controller)
    monkeypatch.setattr(desktop.ImageGrab, "grab", lambda: Mock(size=(2560, 1600)))
    for name, value in (("DESKTOP", True), ("MACOS", False), ("CLIENT", False)):
        patch_all(monkeypatch, "executor", name, value)
    patch_all(monkeypatch, "executor", "WINDOWS", sys.platform == "win32")
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    shot = io.BytesIO()
    Image.new("RGB", (VIEWPORT["width"], VIEWPORT["height"]), "white").save(
        shot, "JPEG"
    )
    page = Mock(
        mouse=desktop.DesktopMouse(),
        foreground=Mock(return_value=1),
        screenshot=AsyncMock(return_value=shot.getvalue()),
        title=AsyncMock(return_value="Editor"),
        url="desktop://windows",
        windows_on_screen=Mock(return_value=""),
        page_ready=AsyncMock(return_value=False),
        wait_for_load_state=AsyncMock(),
        evaluate=AsyncMock(return_value=[]),
        elements=AsyncMock(return_value=[]),
        wait_for_user=AsyncMock(),
        acting_on=Mock(return_value=nullcontext()),
        has_user_acted=Mock(return_value=False),
        pointer_position=Mock(return_value=(1280.0, 800.0)),
        image_point=Mock(return_value=(640.0, 400.0)),
    )
    emit = AsyncMock()
    agent = Executor("", "test", Tabs([page]), emit, AsyncMock(return_value=True))
    agent.allowed = AsyncMock(return_value=True)
    agent.screen_note = AsyncMock(return_value="")
    agent.execute = AsyncMock(return_value=None)
    actions = iter(
        [
            {"action": "scroll", "dy": 30},
            {"action": "done", "answer": "finished"},
        ]
    )

    async def ask_model(*args: object):
        action = next(actions)
        yield action, action["action"]

    monkeypatch.setattr(agent, "ask_model", ask_model)
    agent.may_act.set()
    asyncio.run(agent.run("Scroll down"))
    scroll_events = [
        call.args[0]
        for call in emit.await_args_list
        if call.args[0]["type"] in ("action_started", "action")
        and call.args[0]["action"]["action"] == "scroll"
    ]
    assert len(scroll_events) == 2
    for event in scroll_events:
        assert event["desktop_point"] == (1280.0, 800.0)
        assert event["px"] == (640.0, 400.0)
