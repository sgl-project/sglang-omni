"""Unit tests for opt-in Windows background window capture and three-layer dispatch."""

from __future__ import annotations

import asyncio
import ctypes
import importlib.util
import io
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

from PIL import Image
from playwright.async_api import Error as PlaywrightError
import pytest

from gateway import config
from gateway.desktop import windows_background
from gateway.executor.checks import Unanswered
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from patching import patch_all


class FakeKeyNamespace:
    def __getattr__(self, name: str) -> str:
        return name


def load_windows_desktop_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import gateway.desktop.windows natively on win32 or with Win32 stand-ins on Linux CI."""
    if sys.platform == "win32":
        from gateway.desktop import windows as windows_desktop

        return windows_desktop
    else:
        pass

    windll_stub = SimpleNamespace(
        kernel32=MagicMock(),
        user32=MagicMock(),
        dwmapi=MagicMock(),
        shell32=MagicMock(),
        ole32=MagicMock(),
        version=MagicMock(),
        shcore=MagicMock(),
    )
    monkeypatch.setattr(ctypes, "windll", windll_stub, raising=False)
    monkeypatch.setattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE, raising=False)

    class FakeGuid(ctypes.Structure):
        _fields_ = [("data", ctypes.c_ubyte * 16)]

        def __init__(self, _value: str = "") -> None:
            super().__init__()

    class FakeIUnknown(ctypes.Structure):
        pass

    fake_comtypes = ModuleType("comtypes")
    fake_comtypes.COMError = OSError
    fake_comtypes.GUID = FakeGuid
    fake_comtypes.IUnknown = FakeIUnknown
    fake_comtypes.COMMETHOD = lambda *args, **kwargs: args
    fake_comtypes.HRESULT = ctypes.c_long
    monkeypatch.setitem(sys.modules, "comtypes", fake_comtypes)

    fake_keyboard = ModuleType("pynput.keyboard")
    fake_keyboard.Key = FakeKeyNamespace()
    fake_keyboard.KeyCode = SimpleNamespace(from_vk=lambda code: f"vk:{code}")
    fake_keyboard.Controller = MagicMock
    fake_keyboard.Listener = MagicMock

    fake_mouse = ModuleType("pynput.mouse")
    fake_mouse.Button = SimpleNamespace(left="left", right="right")
    fake_mouse.Controller = MagicMock
    fake_mouse.Listener = SimpleNamespace(
        WM_MOUSEWHEEL=0x020A,
        WM_MOUSEHWHEEL=0x020E,
        WM_LBUTTONDOWN=0x0201,
        WM_RBUTTONDOWN=0x0204,
        WM_MBUTTONDOWN=0x0207,
        WM_XBUTTONDOWN=0x020B,
        WM_MOUSEMOVE=0x0200,
    )

    fake_pynput = ModuleType("pynput")
    fake_pynput.keyboard = fake_keyboard
    fake_pynput.mouse = fake_mouse
    monkeypatch.setitem(sys.modules, "pynput", fake_pynput)
    monkeypatch.setitem(sys.modules, "pynput.keyboard", fake_keyboard)
    monkeypatch.setitem(sys.modules, "pynput.mouse", fake_mouse)

    fake_volume = ModuleType("gateway.desktop.windows_volume")
    fake_volume.set_muted = Mock(return_value=False)
    fake_volume.set_volume = Mock(return_value=50)
    monkeypatch.setitem(sys.modules, "gateway.desktop.windows_volume", fake_volume)

    module_path = (
        Path(windows_background.__file__).resolve().parent / "windows.py"
    )
    specification = importlib.util.spec_from_file_location(
        "gateway_desktop_windows_standin", module_path
    )
    assert specification is not None and specification.loader is not None
    loaded = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, specification.name, loaded)
    specification.loader.exec_module(loaded)
    return loaded


@pytest.fixture
def windows_desktop(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    return load_windows_desktop_module(monkeypatch)


def make_background_page(
    windows_desktop: ModuleType,
    *,
    background_window: bool = True,
    task_window: int | None = 1001,
    front_window: int | None = 2002,
    has_task: bool = True,
) -> object:
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.background_window = background_window
    page.task_window = task_window
    page.front_window_handle = front_window
    page.acting_since = 0.0
    page.last_point = None
    page.last_unchanged_uia = None
    page.target = None
    page.no_controls = set()
    page.monitor = SimpleNamespace(
        generation=0,
        acted_at=0.0,
        pressed_at=0.0,
        bar=None,
        task_process_id=None,
    )
    page.mouse = SimpleNamespace(
        size=(1280, 800),
        aim=None,
        bar=None,
        click=AsyncMock(),
        dblclick=AsyncMock(),
        drag=AsyncMock(),
        move=Mock(),
        wheel=AsyncMock(),
    )
    page.keyboard = SimpleNamespace(
        controller=SimpleNamespace(press=Mock(), release=Mock()),
        press=AsyncMock(),
        type=AsyncMock(),
        hold=AsyncMock(),
    )
    page.has_task = lambda: has_task
    return page


def test_background_window_config_defaults_off_and_opts_in() -> None:
    default_settings = config.from_command_line([])
    assert default_settings.background_window is False
    enabled_settings = config.from_command_line(["--desktop", "--background-window"])
    assert enabled_settings.desktop is True
    assert enabled_settings.background_window is True


@pytest.mark.parametrize(
    ("combo", "expected"),
    [
        ("alt+tab", True),
        ("Alt+F4", True),
        ("win+r", True),
        ("win", True),
        ("control+alt+delete", True),
        ("control+shift+escape", True),
        ("printscreen", True),
        ("control+c", False),
        ("enter", False),
        ("shift+tab", False),
        ("a", False),
    ],
)
def test_system_shortcut_classification(combo: str, expected: bool) -> None:
    assert windows_background.is_system_shortcut(combo) is expected


@pytest.mark.parametrize(
    "blocked_class",
    [
        "ApplicationFrameWindow",
        "Windows.UI.Core.CoreWindow",
        "Microsoft.UI.Content.DesktopChildSiteBridge",
        "InputSiteWindowClass",
    ],
)
def test_resolve_post_target_skips_blocked_frameworks(
    monkeypatch: pytest.MonkeyPatch, blocked_class: str
) -> None:
    monkeypatch.setattr(windows_background, "is_window_usable", lambda hwnd: True)
    monkeypatch.setattr(
        windows_background, "read_window_class", lambda hwnd: blocked_class
    )
    assert windows_background.resolve_post_target(100, 300, 400) is None


def test_resolve_post_target_routes_chromium_to_render_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    classes = {100: "Chrome_WidgetWin_1", 200: "Chrome_RenderWidgetHostHWND"}
    monkeypatch.setattr(windows_background, "is_window_usable", lambda hwnd: True)
    monkeypatch.setattr(
        windows_background, "read_window_class", lambda hwnd: classes[hwnd]
    )
    monkeypatch.setattr(
        windows_background, "find_chromium_render_child", lambda hwnd: 200
    )
    monkeypatch.setattr(
        windows_background.user32,
        "ScreenToClient",
        lambda hwnd, pt: 1,
        raising=False,
    )
    target = windows_background.resolve_post_target(100, 500, 320)
    assert target is not None
    assert target.window_handle == 200
    assert target.class_name == "Chrome_RenderWidgetHostHWND"
    assert target.is_chromium is True


def test_post_scroll_skips_chromium_and_allows_win32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted: list[tuple[int, int, int, int]] = []
    monkeypatch.setattr(
        windows_background.user32,
        "PostMessageW",
        lambda hwnd, msg, wp, lp: posted.append((hwnd, msg, wp, lp)) or 1,
        raising=False,
    )
    monkeypatch.setattr(
        windows_background,
        "resolve_post_target",
        lambda hwnd, x, y: windows_background.PostTarget(
            window_handle=200,
            client_x=10,
            client_y=20,
            class_name="Chrome_RenderWidgetHostHWND",
            is_chromium=True,
        ),
    )
    ok, _ = windows_background.post_scroll(100, 300, 400, 120)
    assert ok is False
    assert posted == []

    monkeypatch.setattr(
        windows_background,
        "resolve_post_target",
        lambda hwnd, x, y: windows_background.PostTarget(
            window_handle=300,
            client_x=10,
            client_y=20,
            class_name="ListBox",
            is_chromium=False,
        ),
    )
    ok, _ = windows_background.post_scroll(100, 300, 400, 200)
    assert ok is True
    assert len(posted) == 1
    assert posted[0][0] == 300
    assert posted[0][1] == windows_background.WM_MOUSEWHEEL


def test_post_text_rejects_multiline_and_posts_utf16_chars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ok, _ = windows_background.post_text(100, 50, 60, "a\nb")
    assert ok is False

    messages: list[tuple[int, int, int]] = []
    monkeypatch.setattr(
        windows_background,
        "resolve_post_target",
        lambda hwnd, x, y: windows_background.PostTarget(
            window_handle=300,
            client_x=12,
            client_y=18,
            class_name="Edit",
            is_chromium=False,
        ),
    )
    monkeypatch.setattr(
        windows_background.user32,
        "PostMessageW",
        lambda hwnd, msg, wp, lp: messages.append((hwnd, msg, wp)) or 1,
        raising=False,
    )
    monkeypatch.setattr(windows_background.time, "sleep", lambda _s: None)
    ok, _ = windows_background.post_text(100, 50, 60, "A中")
    assert ok is True
    char_codes = [wp for _, msg, wp in messages if msg == windows_background.WM_CHAR]
    assert char_codes == [ord("A"), ord("中")]


def test_composite_window_capture_preserves_screen_coordinates() -> None:
    window_image = Image.new("RGB", (200, 100), (10, 200, 40))
    captured = windows_background.CapturedWindow(
        image=window_image,
        window_bounds=(-50, 100, 150, 200),
    )
    canvas = windows_background.composite_window_capture(captured, (640, 480))
    assert canvas.size == (640, 480)
    assert canvas.getpixel((0, 100)) == (10, 200, 40)
    assert canvas.getpixel((149, 199)) == (10, 200, 40)
    assert canvas.getpixel((150, 199)) == (0, 0, 0)
    assert canvas.getpixel((10, 99)) == (0, 0, 0)


def test_followed_window_pins_task_window_and_clears_when_idle(
    windows_desktop: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(windows_desktop, "is_window_usable", lambda hwnd: hwnd == 1001)
    monkeypatch.setattr(
        windows_desktop, "window_process_id", lambda hwnd: 500 if hwnd == 1001 else 600
    )
    page = make_background_page(
        windows_desktop,
        background_window=True,
        task_window=None,
        front_window=None,
        has_task=True,
    )
    assert page.followed_window(1001) == 1001
    assert page.is_behind is False
    assert page.monitor.task_process_id is None

    # User switches to another window while the task runs.
    page.monitor.acted_at = 100.0
    page.acting_since = 95.0
    assert page.followed_window(2002) == 1001
    assert page.is_behind is True
    assert page.monitor.task_process_id == 500
    assert "only the windows of this one" in page.windows_on_screen((1280, 800))

    # Task ends -> tracking resets to actual foreground.
    page.has_task = lambda: False
    assert page.followed_window(2002) == 2002
    assert page.task_window is None
    assert page.is_behind is False
    assert page.monitor.task_process_id is None


def test_leave_system_prompts_checks_real_foreground_when_behind(
    windows_desktop: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = make_background_page(windows_desktop, task_window=1001, front_window=9999)
    monkeypatch.setattr(windows_desktop, "is_secure_desktop", lambda: False)
    monkeypatch.setattr(
        windows_desktop.user32, "GetForegroundWindow", lambda: 9999, raising=False
    )
    monkeypatch.setattr(
        windows_desktop, "window_process_id", lambda hwnd: 888 if hwnd == 9999 else 111
    )
    monkeypatch.setattr(
        windows_desktop, "window_class_name", lambda hwnd: "Credential Dialog Xaml Host"
    )
    monkeypatch.setattr(windows_desktop, "on_screen_windows", lambda: [])
    monkeypatch.setattr(
        windows_desktop,
        "windows_system_asks",
        lambda front_pid, *_args, **_kwargs: front_pid == 888,
    )
    with pytest.raises(PlaywrightError):
        page.leave_system_prompts()


def test_physical_input_ignores_other_process_when_task_process_set(
    windows_desktop: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_filters: dict[str, object] = {}

    class FakeListener:
        def __init__(self, *, win32_event_filter) -> None:
            captured_filters[
                "key" if len(captured_filters) == 0 else "mouse"
            ] = win32_event_filter

        def start(self) -> None:
            return None

    monkeypatch.setattr(windows_desktop.keyboard, "Listener", FakeListener)
    monkeypatch.setattr(windows_desktop.mouse, "Listener", FakeListener)
    monkeypatch.setattr(
        windows_desktop.user32, "GetForegroundWindow", lambda: 2002, raising=False
    )
    monkeypatch.setattr(
        windows_desktop,
        "window_process_id",
        lambda hwnd: 200 if hwnd == 2002 else 100,
    )
    monkeypatch.setattr(windows_desktop, "process_at", lambda x, y: 200)

    events: list[tuple[bool, bool]] = []
    listeners = windows_desktop.on_physical_input(
        lambda is_esc, is_client=False: events.append((is_esc, is_client))
    )
    listeners.task_process_id = 100

    key_filter = captured_filters["key"]
    key_filter(windows_desktop.WM_KEYDOWN, SimpleNamespace(flags=0, vkCode=0x41))
    assert listeners.generation == 0
    assert events[-1] == (False, True)

    # Escape still stops even when the user is in another app.
    key_filter(windows_desktop.WM_KEYDOWN, SimpleNamespace(flags=0, vkCode=0x1B))
    assert events[-1] == (True, False)


def test_act_click_three_layer_escalation_and_readback(
    windows_desktop: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = make_background_page(windows_desktop, task_window=1001, front_window=2002)
    monkeypatch.setattr(page, "leave_system_prompts", lambda: None)
    monkeypatch.setattr(windows_desktop, "is_window_usable", lambda hwnd: True)
    monkeypatch.setattr(
        windows_desktop.user32, "GetForegroundWindow", lambda: 2002, raising=False
    )
    monkeypatch.setattr(windows_desktop, "window_process_id", lambda hwnd: 100)

    fake_uia = SimpleNamespace(
        THREAD=None,
        execute_click_at=lambda *args, **kwargs: windows_background.UiaActionResult(
            status="confirmed", pattern="invoke", detail="ok", desktop_point=(320, 240)
        ),
    )
    monkeypatch.setattr(sys.modules["gateway.desktop"], "uia", fake_uia, raising=False)
    monkeypatch.setitem(sys.modules, "gateway.desktop.uia", fake_uia)
    post_mock = Mock(return_value=(True, "posted"))
    monkeypatch.setattr(windows_desktop, "post_click", post_mock)

    fence = windows_desktop.Window(1001, 0)

    # Case 1: Layer 1 confirmed -> stops at UIA without calling PostMessage or SendInput.
    result = asyncio.run(page.act(fence, {"action": "click", "x": 250, "y": 300}))
    assert result["execution_method"] == "uia:invoke"
    assert post_mock.call_count == 0
    assert page.mouse.click.await_count == 0

    # Case 2: Layer 1 unchanged -> raises Unanswered, never silently double-clicks.
    fake_uia.execute_click_at = (
        lambda *args, **kwargs: windows_background.UiaActionResult(
            status="unchanged",
            pattern="invoke",
            detail="UIA invoke returned without local control change",
            desktop_point=(320, 240),
        )
    )
    with pytest.raises(Unanswered, match="without local control change"):
        asyncio.run(page.act(fence, {"action": "click", "x": 250, "y": 300}))
    assert post_mock.call_count == 0
    assert page.mouse.click.await_count == 0

    # Case 3: Layer 1 explicit unsupported at a fresh point -> escalates to Layer 2 PostMessage.
    fake_uia.execute_click_at = (
        lambda *args, **kwargs: windows_background.UiaActionResult(
            status="unsupported", pattern="", detail="no invoke pattern"
        )
    )
    result = asyncio.run(page.act(fence, {"action": "click", "x": 600, "y": 400}))
    assert result["execution_method"] == "post_message"
    assert post_mock.call_count == 1
    assert page.mouse.click.await_count == 0

    # Case 4: Layer 1 unsupported + Layer 2 blocked while behind -> refuses instead of SendInput.
    monkeypatch.setattr(
        windows_desktop, "post_click", lambda *args, **kwargs: (False, "blocked")
    )
    with pytest.raises(PlaywrightError, match="working in another app"):
        asyncio.run(page.act(fence, {"action": "click", "x": 250, "y": 300}))
    assert page.mouse.click.await_count == 0

    # Case 5: Same window brought to front -> escalates cleanly to Layer 3 SendInput.
    monkeypatch.setattr(
        windows_desktop.user32, "GetForegroundWindow", lambda: 1001, raising=False
    )
    monkeypatch.setattr(windows_desktop, "user_holds_button", lambda: False)
    result = asyncio.run(page.act(fence, {"action": "click", "x": 250, "y": 300}))
    assert result["execution_method"] == "send_input"
    assert page.mouse.click.await_count == 1


def test_act_type_and_scroll_escalation(
    windows_desktop: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = make_background_page(windows_desktop, task_window=1001, front_window=2002)
    page.last_point = (400, 300)
    monkeypatch.setattr(page, "leave_system_prompts", lambda: None)
    monkeypatch.setattr(windows_desktop, "is_window_usable", lambda hwnd: True)
    monkeypatch.setattr(
        windows_desktop.user32, "GetForegroundWindow", lambda: 2002, raising=False
    )
    monkeypatch.setattr(windows_desktop, "window_process_id", lambda hwnd: 100)

    fake_uia = SimpleNamespace(
        THREAD=None,
        execute_set_value_at=lambda *args, **kwargs: windows_background.UiaActionResult(
            status="confirmed", pattern="value", detail="ok"
        ),
        execute_scroll_at=lambda *args, **kwargs: windows_background.UiaActionResult(
            status="unsupported", pattern="scroll", detail="unsupported"
        ),
    )
    monkeypatch.setattr(sys.modules["gateway.desktop"], "uia", fake_uia, raising=False)
    monkeypatch.setitem(sys.modules, "gateway.desktop.uia", fake_uia)
    fence = windows_desktop.Window(1001, 0)

    # Layer 1 UIA ValuePattern succeeds without touching clipboard or SendInput.
    typed = asyncio.run(page.act(fence, {"action": "type", "text": "hello 中文"}))
    assert typed["execution_method"] == "uia:value"
    assert page.keyboard.type.await_count == 0

    # Layer 1 scroll unsupported -> escalates to Layer 2 post_scroll.
    monkeypatch.setattr(
        windows_desktop, "post_scroll", lambda *args, **kwargs: (True, "scrolled")
    )
    scrolled = asyncio.run(
        page.act(fence, {"action": "scroll", "x": 500, "y": 500, "dy": 200})
    )
    assert scrolled["execution_method"] == "post_message"
    assert page.mouse.wheel.await_count == 0

    # System shortcut behind another app is refused cleanly.
    with pytest.raises(PlaywrightError, match="working in another app"):
        asyncio.run(page.act(fence, {"action": "key", "key": "alt+tab"}))


def test_uia_classify_com_hresult_separates_unsupported_from_ambiguous() -> None:
    assert windows_background.classify_com_hresult(-2146233079) == "unsupported"
    assert windows_background.classify_com_hresult(-2147220990) == "unanswered"


def test_screenshot_refuses_minimized_background_window(
    windows_desktop: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = make_background_page(windows_desktop, task_window=1001, front_window=2002)
    monkeypatch.setattr(page, "leave_system_prompts", lambda: None)
    monkeypatch.setattr(windows_desktop, "is_window_usable", lambda hwnd: True)
    monkeypatch.setattr(
        windows_desktop.user32, "GetForegroundWindow", lambda: 2002, raising=False
    )
    monkeypatch.setattr(
        windows_desktop.user32, "IsIconic", lambda hwnd: 1, raising=False
    )
    monkeypatch.setattr(windows_desktop, "window_process_id", lambda hwnd: 100)
    with pytest.raises(PlaywrightError, match="minimized"):
        asyncio.run(page.screenshot())


def test_unchanged_l1_click_retry_escalates_to_l2_and_l3(
    windows_desktop: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = make_background_page(windows_desktop, task_window=1001, front_window=2002)
    monkeypatch.setattr(page, "leave_system_prompts", lambda: None)
    monkeypatch.setattr(windows_desktop, "is_window_usable", lambda hwnd: True)
    monkeypatch.setattr(
        windows_desktop.user32, "GetForegroundWindow", lambda: 2002, raising=False
    )
    monkeypatch.setattr(windows_desktop, "window_process_id", lambda hwnd: 100)
    monkeypatch.setattr(windows_desktop, "user_holds_button", lambda: False)

    uia_calls = Mock(
        return_value=windows_background.UiaActionResult(
            status="unchanged",
            pattern="invoke",
            detail="no local state change",
            desktop_point=(320, 240),
        )
    )
    fake_uia = SimpleNamespace(THREAD=None, execute_click_at=uia_calls)
    monkeypatch.setattr(sys.modules["gateway.desktop"], "uia", fake_uia, raising=False)
    monkeypatch.setitem(sys.modules, "gateway.desktop.uia", fake_uia)
    post_mock = Mock(return_value=(True, "posted"))
    monkeypatch.setattr(windows_desktop, "post_click", post_mock)

    fence = windows_desktop.Window(1001, 0)

    # First click hits L1, sees unchanged, stops without calling L2.
    with pytest.raises(Unanswered, match="escalate to the next input layer"):
        asyncio.run(page.act(fence, {"action": "click", "x": 250, "y": 300}))
    assert uia_calls.call_count == 1
    assert post_mock.call_count == 0

    # Model inspects screenshot and retries nearby spot -> skips L1 and escalates to L2.
    retried = asyncio.run(page.act(fence, {"action": "click", "x": 255, "y": 305}))
    assert retried["execution_method"] == "post_message"
    assert uia_calls.call_count == 1
    assert post_mock.call_count == 1
    assert page.last_unchanged_uia is None

    # Next click after escalation cleared tries L1 again.
    with pytest.raises(Unanswered):
        asyncio.run(page.act(fence, {"action": "click", "x": 250, "y": 300}))
    assert uia_calls.call_count == 2

    # Clicking a far-away spot does NOT skip L1.
    with pytest.raises(Unanswered):
        asyncio.run(page.act(fence, {"action": "click", "x": 700, "y": 700}))
    assert uia_calls.call_count == 3

    # Retry at same foreground spot when L2 is blocked escalates cleanly to L3 SendInput.
    monkeypatch.setattr(
        windows_desktop.user32, "GetForegroundWindow", lambda: 1001, raising=False
    )
    monkeypatch.setattr(
        windows_desktop, "post_click", lambda *args, **kwargs: (False, "blocked")
    )
    escalated_l3 = asyncio.run(page.act(fence, {"action": "click", "x": 702, "y": 702}))
    assert escalated_l3["execution_method"] == "send_input"
    assert uia_calls.call_count == 3
    assert page.mouse.click.await_count == 1


def test_unchanged_l1_type_and_scroll_retry_escalate_and_timeout_does_not(
    windows_desktop: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = make_background_page(windows_desktop, task_window=1001, front_window=2002)
    page.last_point = (400, 300)
    monkeypatch.setattr(page, "leave_system_prompts", lambda: None)
    monkeypatch.setattr(windows_desktop, "is_window_usable", lambda hwnd: True)
    monkeypatch.setattr(
        windows_desktop.user32, "GetForegroundWindow", lambda: 2002, raising=False
    )
    monkeypatch.setattr(windows_desktop, "window_process_id", lambda hwnd: 100)

    type_uia = Mock(
        return_value=windows_background.UiaActionResult(
            status="unchanged", pattern="value", detail="unchanged"
        )
    )
    scroll_uia = Mock(
        return_value=windows_background.UiaActionResult(
            status="unchanged", pattern="scroll", detail="unchanged"
        )
    )
    click_timeout_uia = Mock(
        return_value=windows_background.UiaActionResult(
            status="unanswered", pattern="invoke", detail="timed out"
        )
    )
    fake_uia = SimpleNamespace(
        THREAD=None,
        execute_set_value_at=type_uia,
        execute_scroll_at=scroll_uia,
        execute_click_at=click_timeout_uia,
    )
    monkeypatch.setattr(sys.modules["gateway.desktop"], "uia", fake_uia, raising=False)
    monkeypatch.setitem(sys.modules, "gateway.desktop.uia", fake_uia)
    monkeypatch.setattr(
        windows_desktop, "post_text", lambda *args, **kwargs: (True, "typed")
    )
    monkeypatch.setattr(
        windows_desktop, "post_scroll", lambda *args, **kwargs: (True, "scrolled")
    )
    fence = windows_desktop.Window(1001, 0)

    # Type: first try unchanged -> second identical try escalates to L2 post_message.
    with pytest.raises(Unanswered):
        asyncio.run(page.act(fence, {"action": "type", "text": "hello"}))
    assert type_uia.call_count == 1
    typed = asyncio.run(page.act(fence, {"action": "type", "text": "hello"}))
    assert typed["execution_method"] == "post_message"
    assert type_uia.call_count == 1

    # Scroll: first try unchanged -> second same-point try escalates to L2 post_message.
    with pytest.raises(Unanswered):
        asyncio.run(
            page.act(fence, {"action": "scroll", "x": 500, "y": 500, "dy": 200})
        )
    assert scroll_uia.call_count == 1
    scrolled = asyncio.run(
        page.act(fence, {"action": "scroll", "x": 502, "y": 502, "dy": 200})
    )
    assert scrolled["execution_method"] == "post_message"
    assert scroll_uia.call_count == 1

    # Timeout (unanswered) does NOT arm skip-L1 memory on retry.
    with pytest.raises(Unanswered):
        asyncio.run(page.act(fence, {"action": "click", "x": 200, "y": 200}))
    assert page.last_unchanged_uia is None
    with pytest.raises(Unanswered):
        asyncio.run(page.act(fence, {"action": "click", "x": 200, "y": 200}))
    assert click_timeout_uia.call_count == 2


def test_executor_background_window_wiring_and_default_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Executor routes to page.act() when opted in and leaves non-background pages untouched."""
    blank_buffer = Image.new("RGB", (64, 40), (30, 30, 30))
    stream = io.BytesIO()
    blank_buffer.save(stream, format="JPEG")
    jpeg_bytes = stream.getvalue()

    class StubBackgroundPage:
        url = "desktop://windows"
        background_window = True

        def __init__(self) -> None:
            self.act_calls: list[dict[str, object]] = []
            self.mouse = SimpleNamespace(
                size=(1280, 800),
                point=lambda x, y: (int(x), int(y)),
                click=AsyncMock(),
            )
            self.keyboard = SimpleNamespace(press=AsyncMock(), type=AsyncMock())

        def foreground(self) -> int:
            return 1001

        def is_same_window(self, target: int) -> bool:
            return target == 1001

        def has_user_acted(self, target: int) -> bool:
            return False

        async def wait_for_user(self, *, shares_keys: bool) -> None:
            return None

        async def screenshot(self, **_kwargs: object) -> bytes:
            return jpeg_bytes

        async def title(self) -> str:
            return "Background Target"

        async def elements(self) -> list[dict[str, object]]:
            return []

        async def action_hits(
            self, target: int, action: dict[str, object]
        ) -> tuple[object, ...]:
            return ()

        def windows_on_screen(self, size: tuple[int, int]) -> str:
            return "\nThe user is working in another app, so the screenshot shows only the windows of this one."

        async def act(
            self,
            fence: int,
            action: dict[str, object],
            entry: dict[str, object] | None = None,
        ) -> dict[str, object]:
            self.act_calls.append(dict(action))
            if len(self.act_calls) == 1:
                raise Unanswered("UIA invoke returned without local control change")
            else:
                return {"execution_method": "post_message", "desktop_point": (320, 240)}

    async def run_opted_in() -> tuple[list[dict[str, object]], list[str], str]:
        page = StubBackgroundPage()
        tabs = Tabs([page])
        events: list[dict[str, object]] = []

        async def emit(event: dict[str, object]) -> None:
            events.append(event)

        runner = Executor("", "local", tabs, emit, AsyncMock())
        runner.may_act.set()
        replies = iter(
            ("click 250 300 Submit\n", "click 250 300 Submit\n", "done finished")
        )
        prompts_seen: list[str] = []

        async def fake_deltas(messages: list[dict[str, object]], *_args: object):
            prompts_seen.append(str(messages))
            yield next(replies)

        monkeypatch.setattr(Executor, "deltas", fake_deltas)
        patch_all(monkeypatch, "executor", "STYLE", "line")
        patch_all(monkeypatch, "executor", "DESKTOP", True)
        patch_all(monkeypatch, "executor", "WINDOWS", True)
        patch_all(monkeypatch, "executor", "MACOS", False)
        patch_all(monkeypatch, "executor", "BACKGROUND_WINDOW", True)

        answer = await runner.run("click Submit")
        context_text = await tabs.describe_for_executor((1280, 800))
        return page.act_calls, prompts_seen, f"{answer}|{context_text}"

    act_calls, prompts_seen, combined = asyncio.run(run_opted_in())
    assert len(act_calls) == 2
    assert "without local control change" in prompts_seen[1]
    assert combined.startswith("finished|")
    assert "only the windows of this one" in combined

    # When BACKGROUND_WINDOW is False, Tabs.context never accesses page.background_window.
    class MinimalDesktopWithoutFlag:
        url = "desktop://windows"

        async def title(self) -> str:
            return "Plain Desktop"

    async def run_default_off() -> str:
        tabs = Tabs([MinimalDesktopWithoutFlag()])
        patch_all(monkeypatch, "executor", "DESKTOP", True)
        patch_all(monkeypatch, "executor", "MACOS", False)
        patch_all(monkeypatch, "executor", "BACKGROUND_WINDOW", False)
        return await tabs.describe_for_executor((1280, 800))

    assert "Plain Desktop" in asyncio.run(run_default_off())
