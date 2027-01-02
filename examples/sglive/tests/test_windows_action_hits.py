"""Windows UIA hit-testing confirms risky clicks and detects confirmation target changes."""

from __future__ import annotations

import asyncio
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.executor import checks, executor
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from playwright.async_api import Error as PlaywrightError

if sys.platform == "win32":
    import comtypes
    from gateway.desktop import uia
    from gateway.desktop import windows as windows_desktop

ON_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop")


@dataclass(frozen=True)
class FakeHit:
    runtime_id: tuple[int, ...]
    disabled: bool = False


def patch_windows_desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (checks, executor):
        monkeypatch.setattr(module, "DESKTOP", True)
        monkeypatch.setattr(module, "MACOS", False)
        monkeypatch.setattr(module, "CLIENT", False)
    monkeypatch.setattr(checks, "WINDOWS", True)


async def no_events(event: dict) -> None:
    pass


def test_windows_checks_confirms_unlabelled_risky_click_from_action_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    asked: list[dict] = []
    events: list[dict] = []
    hit = (FakeHit((1, 2)), "Pay now")

    class FakeWindowsPage:
        def foreground(self) -> int:
            return 100

        async def action_hits(self, target: int, action: dict) -> tuple:
            return (hit,)

        def same_hits(self, target: int, before: tuple, after: tuple) -> bool:
            return before == after

    async def confirm(prompt: dict) -> bool:
        asked.append(prompt)
        return len(asked) > 1

    async def on_event(event: dict) -> None:
        events.append(event)

    async def run() -> None:
        runner = Executor("", "", Tabs([FakeWindowsPage()]), on_event, confirm)
        runner.may_act.set()
        first = {"action": "click", "x": 500, "y": 500, "element": "blue button"}
        assert not await runner.allowed(first, 100)
        assert asked[0]["target"] == "Pay now"
        assert first["target"] == "Pay now"
        assert events[-1]["type"] == "declined"

        second = {"action": "click", "x": 500, "y": 500}
        assert await runner.allowed(second, 100)
        assert asked[1]["target"] == "Pay now"
        assert len(runner.irreversible) == 1

    asyncio.run(run())


def test_windows_checks_cancels_when_confirmation_target_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    responses = iter(
        [
            ((FakeHit((1, 2)), "Delete forever"),),
            ((FakeHit((1, 9)), "Pay now"),),
        ]
    )

    class ShiftingWindowsPage:
        def foreground(self) -> int:
            return 100

        async def action_hits(self, target: int, action: dict) -> tuple:
            return next(responses)

        def same_hits(self, target: int, before: tuple, after: tuple) -> bool:
            return before == after

    async def run() -> None:
        runner = Executor(
            "",
            "",
            Tabs([ShiftingWindowsPage()]),
            no_events,
            AsyncMock(return_value=True),
        )
        runner.may_act.set()
        with pytest.raises(PlaywrightError, match="confirmation target changed"):
            await runner.allowed({"action": "click", "x": 500, "y": 500}, 100)

    asyncio.run(run())


def test_windows_checks_marks_disabled_hit_and_skips_irreversible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)

    class DisabledPayPage:
        def foreground(self) -> int:
            return 100

        async def action_hits(self, target: int, action: dict) -> tuple:
            return ((FakeHit((3, 4), disabled=True), "Place order"),)

        def same_hits(self, target: int, before: tuple, after: tuple) -> bool:
            return before == after

    async def run() -> None:
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "", Tabs([DisabledPayPage()]), no_events, confirm)
        runner.may_act.set()
        action = {"action": "click", "x": 400, "y": 400}
        assert await runner.allowed(action, 100)
        assert confirm.await_count == 1
        assert action["disabled"] is True
        assert runner.irreversible == []

    asyncio.run(run())


@pytest.mark.parametrize("label", ["Settings", "Send", "Delete"])
def test_windows_checks_non_risky_click_skips_confirmation(
    monkeypatch: pytest.MonkeyPatch, label: str
) -> None:
    patch_windows_desktop(monkeypatch)

    class SafeButtonPage:
        def foreground(self) -> int:
            return 100

        async def action_hits(self, target: int, action: dict) -> tuple:
            return ((FakeHit((5, 6)), label),)

        def same_hits(self, target: int, before: tuple, after: tuple) -> bool:
            return before == after

    async def run() -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([SafeButtonPage()]), no_events, confirm)
        runner.may_act.set()
        assert await runner.allowed({"action": "click", "x": 200, "y": 200}, 100)
        assert confirm.await_count == 0

    asyncio.run(run())


def test_windows_checks_enter_uses_action_hits_without_redundant_focused_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    asked: list[dict] = []

    class HitFocusedPage:
        def foreground(self) -> int:
            return 100

        async def focused_label(self) -> str:
            raise AssertionError("focused_label should not run when action_hits exists")

        async def action_hits(self, target: int, action: dict) -> tuple:
            return ((FakeHit((7, 8)), "Pay now"),)

        def same_hits(self, target: int, before: tuple, after: tuple) -> bool:
            return before == after

    async def confirm(prompt: dict) -> bool:
        asked.append(prompt)
        return True

    async def run() -> None:
        runner = Executor("", "", Tabs([HitFocusedPage()]), no_events, confirm)
        runner.may_act.set()
        assert await runner.allowed({"action": "click", "x": 300, "y": 300}, 100)
        assert await runner.allowed({"action": "enter"}, 100)
        assert [item["target"] for item in asked] == ["Pay now", "Pay now"]
        assert [item.get("again", False) for item in asked] == [False, True]

    asyncio.run(run())


class FakeUIAElement:
    def __init__(
        self,
        control_type: int,
        name: str = "",
        runtime_id: tuple[int, ...] = (),
        *,
        enabled: bool = True,
        invoke: bool = False,
        parent: FakeUIAElement | None = None,
    ) -> None:
        self.CurrentControlType = control_type
        self.CurrentName = name
        self.CurrentIsEnabled = enabled
        self._runtime_id = runtime_id
        self._invoke = invoke
        self.parent = parent

    def GetRuntimeId(self) -> tuple[int, ...]:
        return self._runtime_id

    def GetCurrentPropertyValueEx(self, prop_id: int, ignore_default: bool) -> object:
        if (
            sys.platform == "win32"
            and prop_id == uia.UIA.UIA_IsInvokePatternAvailablePropertyId
        ):
            return self._invoke
        return None


class FakeWalker:
    @staticmethod
    def GetParentElement(element: FakeUIAElement) -> FakeUIAElement | None:
        return element.parent


@ON_WINDOWS
def test_describe_hit_reads_direct_and_nested_buttons() -> None:
    window = FakeUIAElement(uia.UIA.UIA_WindowControlTypeId, "Mail", (1,))
    button = FakeUIAElement(
        uia.UIA.UIA_ButtonControlTypeId, "Send", (2,), parent=window
    )
    text_child = FakeUIAElement(
        uia.UIA.UIA_TextControlTypeId, "Send", (3,), parent=button
    )
    icon_child = FakeUIAElement(uia.UIA.UIA_ImageControlTypeId, "", (4,), parent=button)

    direct = uia.describe_hit(button, FakeWalker)
    assert direct == {
        "runtime_id": (2,),
        "chain": ((2,),),
        "labels": ("Send",),
        "disabled": False,
        "is_page": False,
    }

    nested_text = uia.describe_hit(text_child, FakeWalker)
    assert nested_text == {
        "runtime_id": (2,),
        "chain": ((3,), (2,)),
        "labels": ("Send",),
        "disabled": False,
        "is_page": False,
    }

    nested_icon = uia.describe_hit(icon_child, FakeWalker)
    assert nested_icon == {
        "runtime_id": (2,),
        "chain": ((4,), (2,)),
        "labels": ("Send",),
        "disabled": False,
        "is_page": False,
    }


@ON_WINDOWS
def test_describe_hit_uses_child_text_when_button_name_is_empty_and_tracks_disabled() -> (
    None
):
    button = FakeUIAElement(uia.UIA.UIA_ButtonControlTypeId, "", (10,), enabled=False)
    label = FakeUIAElement(
        uia.UIA.UIA_TextControlTypeId, "Delete", (11,), enabled=True, parent=button
    )
    hit = uia.describe_hit(label, FakeWalker)
    assert hit is not None
    assert hit["runtime_id"] == (10,)
    assert hit["labels"] == ("Delete",)
    assert hit["disabled"] is True


@ON_WINDOWS
@pytest.mark.parametrize(
    "control_type",
    [
        "UIA_WindowControlTypeId",
        "UIA_DocumentControlTypeId",
        "UIA_PaneControlTypeId",
    ],
)
def test_describe_hit_ignores_page_and_window_titles(control_type: str) -> None:
    page = FakeUIAElement(
        getattr(uia.UIA, control_type), "Delete notes - Notepad", (20,)
    )
    hit = uia.describe_hit(page, FakeWalker)
    assert hit == {
        "runtime_id": (20,),
        "chain": ((20,),),
        "labels": (),
        "disabled": False,
        "is_page": True,
    }


@ON_WINDOWS
def test_describe_hit_ignores_static_article_text_and_edit_names() -> None:
    document = FakeUIAElement(uia.UIA.UIA_DocumentControlTypeId, "Docs", (30,))
    wrapper = FakeUIAElement(
        uia.UIA.UIA_GroupControlTypeId, "", (33,), invoke=True, parent=document
    )
    paragraph = FakeUIAElement(
        uia.UIA.UIA_TextControlTypeId,
        "How to delete your account and send feedback",
        (31,),
        parent=wrapper,
    )
    edit = FakeUIAElement(
        uia.UIA.UIA_EditControlTypeId, "Search delete logs", (32,), parent=document
    )
    mail_item = FakeUIAElement(
        uia.UIA.UIA_ListItemControlTypeId,
        "GitHub noreply 发送至 我 Please verify",
        (34,),
        invoke=True,
        parent=document,
    )
    file_row = FakeUIAElement(
        uia.UIA.UIA_ListItemControlTypeId,
        "payment_receipt.pdf",
        (35,),
        invoke=True,
        parent=document,
    )
    browser_tab = FakeUIAElement(
        uia.UIA.UIA_TabItemControlTypeId,
        "Delete branch - GitHub",
        (36,),
        invoke=True,
        parent=document,
    )

    assert uia.describe_hit(paragraph, FakeWalker)["labels"] == ()
    assert uia.describe_hit(edit, FakeWalker)["labels"] == ()
    assert uia.describe_hit(edit, FakeWalker, for_focus=True)["labels"] == ()
    assert uia.describe_hit(mail_item, FakeWalker)["labels"] == ()
    assert uia.describe_hit(file_row, FakeWalker)["labels"] == ()
    assert uia.describe_hit(browser_tab, FakeWalker)["labels"] == ()


@ON_WINDOWS
def test_describe_hit_recognizes_invoke_pattern_and_focused_custom_controls() -> None:
    custom_invoke = FakeUIAElement(
        uia.UIA.UIA_CustomControlTypeId, "删除", (40,), invoke=True
    )
    assert uia.describe_hit(custom_invoke, FakeWalker)["labels"] == ("删除",)

    custom_plain = FakeUIAElement(
        uia.UIA.UIA_GroupControlTypeId, "Submit", (41,), invoke=False
    )
    assert uia.describe_hit(custom_plain, FakeWalker)["labels"] == ()
    assert uia.describe_hit(custom_plain, FakeWalker, for_focus=True)["labels"] == (
        "Submit",
    )


@ON_WINDOWS
def test_windows_page_action_hits_handles_click_drag_focus_offgrid_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.mouse = SimpleNamespace(size=(1920, 1080))
    seen_points: list[tuple[int, int]] = []

    def fake_hit_point(x: int, y: int) -> dict | None:
        seen_points.append((x, y))
        if x < 500:
            return {
                "runtime_id": (1,),
                "chain": ((1,),),
                "labels": ("Card",),
                "disabled": False,
                "is_page": False,
            }
        return {
            "runtime_id": (2,),
            "chain": ((2,),),
            "labels": ("Now", "Pay now"),
            "disabled": True,
            "is_page": False,
        }

    def fake_hit_focused() -> dict | None:
        return {
            "runtime_id": (3,),
            "chain": ((3,),),
            "labels": ("Place order",),
            "disabled": False,
            "is_page": False,
        }

    monkeypatch.setattr(uia, "hit_point", fake_hit_point)
    monkeypatch.setattr(uia, "hit_focused", fake_hit_focused)

    async def run() -> None:
        click_hits = await page.action_hits(1, {"action": "click", "x": 500, "y": 500})
        assert seen_points[-1] == (960, 540)
        assert click_hits[0][1] == "Pay now"
        assert click_hits[0][0].disabled is True

        drag_hits = await page.action_hits(
            1, {"action": "drag", "x": 100, "y": 100, "to_x": 800, "to_y": 500}
        )
        assert len(drag_hits) == 2
        assert drag_hits[0][1] == "Card"
        assert drag_hits[1][1] == "Pay now"

        edge_hits = await page.action_hits(1, {"action": "click", "x": 1000, "y": 1000})
        assert seen_points[-1] == (1919, 1079)
        assert edge_hits[0] is not None

        assert await page.action_hits(1, {"action": "click", "x": -1, "y": 500}) == (
            None,
        )
        assert await page.action_hits(1, {"action": "scroll", "dy": 300}) == ()
        assert await page.action_hits(1, {"action": "key", "key": "ArrowLeft"}) == ()

        enter_hits = await page.action_hits(1, {"action": "enter"})
        assert enter_hits[0][1] == "Place order"

        def fail_hit(x: int, y: int) -> dict | None:
            raise comtypes.COMError(-2147467259, "fail", ())

        monkeypatch.setattr(uia, "hit_point", fail_hit)
        assert await page.action_hits(1, {"action": "click", "x": 500, "y": 500}) == (
            None,
        )

    asyncio.run(run())


@ON_WINDOWS
def test_windows_page_same_hits() -> None:
    same_hits = windows_desktop.DesktopPage.same_hits
    Hit = windows_desktop.WindowsHit

    btn = (Hit((2,), ((2,),)), "Pay now")
    child = (Hit((2,), ((3,), (2,))), "Pay now")
    other = (Hit((9,), ((9,),)), "Pay now")
    renamed_risky = (Hit((2,), ((2,),)), "Delete forever")
    renamed_from_safe = (Hit((2,), ((2,),)), "Pay now")
    safe_btn = (Hit((2,), ((2,),)), "Continue")
    page_hit = (Hit((1,), ((1,),), is_page=True), "")

    assert same_hits(1, (btn,), (btn,)) is True
    assert same_hits(1, (None,), (None,)) is True
    assert same_hits(1, (child,), (btn,)) is True
    assert same_hits(1, (btn,), (child,)) is True
    assert same_hits(1, (btn,), (other,)) is False
    assert same_hits(1, (None,), (btn,)) is False
    assert same_hits(1, (btn,), (None,)) is False
    assert same_hits(1, (btn,), (renamed_risky,)) is False
    assert same_hits(1, (safe_btn,), (renamed_from_safe,)) is False
    assert same_hits(1, (page_hit,), (btn,)) is False
    assert same_hits(1, (btn,), (page_hit,)) is False


@ON_WINDOWS
def test_real_windows_page_allowed_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.mouse = SimpleNamespace(size=(1000, 1000))
    page.no_controls = set()
    page.monitor = None
    monkeypatch.setattr(page, "foreground", lambda: 123)

    current_hits = [
        {
            "runtime_id": (10,),
            "chain": ((10,),),
            "labels": ("Card",),
            "disabled": False,
            "is_page": False,
        },
        {
            "runtime_id": (20,),
            "chain": ((20,),),
            "labels": ("Delete forever",),
            "disabled": False,
            "is_page": False,
        },
    ]
    call_index = 0

    def fake_hit_point(x: int, y: int) -> dict | None:
        nonlocal call_index
        result = current_hits[min(call_index, len(current_hits) - 1)]
        call_index += 1
        return result

    monkeypatch.setattr(uia, "hit_point", fake_hit_point)

    async def run() -> None:
        asked: list[dict] = []

        async def confirm(prompt: dict) -> bool:
            asked.append(prompt)
            # Simulate the destination shifting to a different control while the user confirms.
            current_hits.extend(
                [
                    {
                        "runtime_id": (10,),
                        "chain": ((10,),),
                        "labels": ("Card",),
                        "disabled": False,
                        "is_page": False,
                    },
                    {
                        "runtime_id": (99,),
                        "chain": ((99,),),
                        "labels": ("Pay now",),
                        "disabled": False,
                        "is_page": False,
                    },
                ]
            )
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        with pytest.raises(PlaywrightError, match="confirmation target changed"):
            await runner.allowed(
                {"action": "drag", "x": 100, "y": 100, "to_x": 800, "to_y": 500}, 123
            )
        assert asked[0]["target"] == "Delete forever"

    asyncio.run(run())


@ON_WINDOWS
def test_windows_action_hits_locks_bar_for_click_under_bar_without_moving_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    events: list[str] = []
    locked = False
    controller = Mock(position=(10, 10))
    monkeypatch.setattr(windows_desktop.mouse, "Controller", lambda: controller)
    monkeypatch.setattr(
        windows_desktop.ImageGrab, "grab", lambda: Mock(size=(1000, 1000))
    )

    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.mouse = windows_desktop.DesktopMouse()
    page.no_controls = set()
    page.monitor = None
    monkeypatch.setattr(page, "foreground", lambda: 123)

    async def lock_pointer() -> int:
        nonlocal locked
        events.append("lock")
        locked = True
        return 7

    def unlock_pointer(pointer_id: int) -> None:
        nonlocal locked
        events.append(f"unlock:{pointer_id}")
        locked = False

    page.pointer_bar = Mock(
        window_process_id=42,
        lock_pointer=AsyncMock(side_effect=lock_pointer),
        unlock_pointer=Mock(side_effect=unlock_pointer),
    )

    def fake_process_at(x: int, y: int) -> int:
        # Bar covers x >= 400 when unlocked; once click-through, the underlying app owns the point.
        if x >= 400 and not locked:
            return 42
        return 99

    current_button = {
        "runtime_id": (20,),
        "chain": ((20,),),
        "labels": ("Pay now",),
        "disabled": False,
        "is_page": False,
    }

    def fake_hit_point(x: int, y: int) -> dict | None:
        events.append(f"hit:{x},{y}:{locked}")
        if x >= 400 and not locked:
            return {
                "runtime_id": (1,),
                "chain": ((1,),),
                "labels": (),
                "disabled": False,
                "is_page": True,
            }
        return current_button

    monkeypatch.setattr(windows_desktop, "process_at", fake_process_at)
    monkeypatch.setattr(uia, "hit_point", fake_hit_point)

    async def run() -> None:
        # Point outside the bar skips pointer lock completely.
        safe_hits = await page.action_hits(123, {"action": "click", "x": 100, "y": 500})
        assert safe_hits[0][1] == "Pay now"
        assert events == ["hit:100,500:False"]
        events.clear()

        # Unlabelled click under the bar locks pointer before hit-testing, triggers confirmation,
        # and catches target replacement behind the bar after confirmation.
        asked: list[dict] = []

        async def confirm(prompt: dict) -> bool:
            nonlocal current_button
            asked.append(prompt)
            current_button = {
                "runtime_id": (21,),
                "chain": ((21,),),
                "labels": ("Delete forever",),
                "disabled": False,
                "is_page": False,
            }
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        with pytest.raises(PlaywrightError, match="confirmation target changed"):
            await runner.allowed(
                {"action": "click", "x": 500, "y": 500, "element": "button"}, 123
            )
        assert asked[0]["target"] == "Pay now"
        assert events == [
            "lock",
            "hit:500,500:True",
            "unlock:7",
            "lock",
            "hit:500,500:True",
            "unlock:7",
        ]
        # UIA hit-testing must never move the user's cursor.
        assert controller.position == (10, 10)

    asyncio.run(run())


@ON_WINDOWS
def test_windows_action_hits_locks_bar_once_for_drag_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    locked = False
    still_blocking = False

    controller = Mock(position=(0, 0))
    monkeypatch.setattr(windows_desktop.mouse, "Controller", lambda: controller)
    monkeypatch.setattr(
        windows_desktop.ImageGrab, "grab", lambda: Mock(size=(1000, 1000))
    )
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.mouse = windows_desktop.DesktopMouse()

    async def lock_pointer() -> int:
        nonlocal locked
        events.append("lock")
        locked = True
        return 11

    def unlock_pointer(pointer_id: int) -> None:
        nonlocal locked
        events.append(f"unlock:{pointer_id}")
        locked = False

    bar = Mock(
        window_process_id=42,
        lock_pointer=AsyncMock(side_effect=lock_pointer),
        unlock_pointer=Mock(side_effect=unlock_pointer),
    )
    page.pointer_bar = bar

    monkeypatch.setattr(
        windows_desktop,
        "process_at",
        lambda x, y: 42 if (not locked or still_blocking) else 99,
    )
    monkeypatch.setattr(
        uia,
        "hit_point",
        lambda x, y: (
            events.append(f"hit:{x},{y}")
            or {
                "runtime_id": (x,),
                "chain": ((x,),),
                "labels": ("Card" if x < 500 else "Delete forever",),
                "disabled": False,
                "is_page": False,
            }
        ),
    )

    async def run() -> None:
        nonlocal still_blocking
        drag_hits = await page.action_hits(
            1, {"action": "drag", "x": 100, "y": 100, "to_x": 800, "to_y": 500}
        )
        assert [item[1] for item in drag_hits] == ["Card", "Delete forever"]
        assert events == ["lock", "hit:100,100", "hit:800,500", "unlock:11"]

        # If the panel stays over the point after bar_ack, fail closed and still unlock.
        events.clear()
        still_blocking = True
        with pytest.raises(PlaywrightError, match="Desktop panel is still visible"):
            await page.action_hits(1, {"action": "click", "x": 500, "y": 500})
        assert events == ["lock", "unlock:11"]

        # If locking times out, fail closed without calling uia.hit_point.
        events.clear()
        still_blocking = False
        bar.lock_pointer.side_effect = TimeoutError
        with pytest.raises(PlaywrightError, match="did not release pointer control"):
            await page.action_hits(1, {"action": "click", "x": 500, "y": 500})
        assert events == []

        # Also works when a test replaces mouse with a lightweight namespace carrying bar.
        bar.lock_pointer.side_effect = lock_pointer
        page.mouse = SimpleNamespace(size=(1000, 1000), bar=bar)
        events.clear()
        hit = await page.hit_point(500, 500)
        assert hit is not None and hit[1] == "Delete forever"
        assert events == ["lock", "hit:500,500", "unlock:11"]

    asyncio.run(run())


_PROBE_TIMEOUT_S = 10.0

_TARGET_APP_PROBE_SCRIPT = """
import ctypes, sys, threading
from ctypes import wintypes

ctypes.windll.shcore.SetProcessDpiAwareness(2)
user32 = ctypes.windll.user32
WNDPROC = ctypes.WINFUNCTYPE(
    ctypes.c_longlong, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
)
user32.DefWindowProcW.argtypes = [
    wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
]
user32.DefWindowProcW.restype = ctypes.c_longlong

class WNDCLASSW(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
    ]

proc = WNDPROC(lambda h, m, w, l: user32.DefWindowProcW(h, m, w, l))
hinst = ctypes.windll.kernel32.GetModuleHandleW(None)
wc = WNDCLASSW(0, proc, 0, 0, hinst, None, None, None, None, "SGLiveTargetAppProbe")
user32.RegisterClassW(ctypes.byref(wc))
hwnd = user32.CreateWindowExW(
    0x00000008,
    "SGLiveTargetAppProbe",
    "Checkout",
    0x10CF0000,
    140,
    140,
    340,
    180,
    0,
    0,
    hinst,
    0,
)
btn = user32.CreateWindowExW(
    0, "BUTTON", "Pay now", 0x50000000, 20, 20, 220, 80, hwnd, 101, hinst, 0
)
rect = wintypes.RECT()
user32.GetWindowRect(btn, ctypes.byref(rect))
cx, cy = (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
print(
    f"READY {hwnd} {rect.left} {rect.top} {rect.right - rect.left} {rect.bottom - rect.top} {cx} {cy}",
    flush=True,
)

quit_flag = threading.Event()
def reader():
    for line in sys.stdin:
        if line.strip() == "quit":
            quit_flag.set()
            user32.PostMessageW(hwnd, 0x0010, 0, 0)
            return
threading.Thread(target=reader, daemon=True).start()

msg = wintypes.MSG()
while not quit_flag.is_set() and user32.GetMessageW(ctypes.byref(msg), 0, 0, 0) > 0:
    user32.TranslateMessage(ctypes.byref(msg))
    user32.DispatchMessageW(ctypes.byref(msg))
"""

_BAR_PROBE_SCRIPT = """
import ctypes, os, queue, sys, threading, tkinter
from PIL import Image
from gateway.bar.windows import PictureWindow, TextField, user32

ctypes.windll.shcore.SetProcessDpiAwareness(2)
target_hwnd, left, top, width, height = map(int, sys.argv[1:6])
root = tkinter.Tk()
panel = PictureWindow(root, f"{width}x{height}+{left}+{top}", is_shown=True)
if not panel.is_excluded:
    panel.close()
    root.destroy()
    print("SKIP no_capture_exclusion", flush=True)
    raise SystemExit(0)
panel.show(Image.new("RGBA", (width, height), (30, 30, 30, 230)), left, top)
panel.set_click_through(False)
field = TextField(root, 1.0)
field.changed = lambda: field.place(left, top, width, height)
root.update()
print(f"READY {os.getpid()}", flush=True)

commands = queue.Queue()
threading.Thread(
    target=lambda: [commands.put(line.strip()) for line in sys.stdin], daemon=True
).start()

def poll():
    try:
        cmd = commands.get_nowait()
    except queue.Empty:
        root.after(10, poll)
        return
    if cmd == "lock":
        panel.set_click_through(True)
        field.close(submit=False)
        root.update()
        print("OK lock", flush=True)
    elif cmd == "unlock":
        panel.set_click_through(False)
        root.update()
        print("OK unlock", flush=True)
    elif cmd == "open_field":
        user32.SetForegroundWindow(target_hwnd)
        root.update()
        field.open(None)
        root.update()
        print("OK open_field", flush=True)
    elif cmd == "quit":
        panel.close()
        root.destroy()
        return
    root.after(10, poll)

root.after(10, poll)
root.mainloop()
"""


class _ProbeProcess:
    """Subprocess wrapper with bounded timeouts for line-based probe protocols."""

    def __init__(self, script: str, *args: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-c", script, *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr: list[str] = []
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._lines.put(line.strip())
        finally:
            self._lines.put(None)

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr.append(line.rstrip())

    def read_until(
        self,
        predicate: Callable[[str], bool],
        waiting_for: str,
        timeout_s: float = _PROBE_TIMEOUT_S,
    ) -> str:
        deadline = time.monotonic() + timeout_s
        seen: list[str] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(
                    f"Timed out after {timeout_s}s waiting for {waiting_for} "
                    f"(returncode={self.proc.poll()}, seen={seen!r}, stderr={self._stderr!r})"
                )
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                raise AssertionError(
                    f"Timed out after {timeout_s}s waiting for {waiting_for} "
                    f"(returncode={self.proc.poll()}, seen={seen!r}, stderr={self._stderr!r})"
                ) from None
            if line is None:
                raise AssertionError(
                    f"Probe process exited before {waiting_for} "
                    f"(returncode={self.proc.poll()}, seen={seen!r}, stderr={self._stderr!r})"
                )
            seen.append(line)
            if predicate(line):
                return line

    def send_command(self, command: str, timeout_s: float = _PROBE_TIMEOUT_S) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()
        self.read_until(
            lambda line: line == f"OK {command}",
            f"OK {command}",
            timeout_s=timeout_s,
        )

    def close(self) -> None:
        if self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)


def _has_interactive_windows_desktop() -> bool:
    """Whether this process runs on an active, non-secure interactive Windows desktop."""
    station = windows_desktop.user_object_name(
        windows_desktop.user32.GetProcessWindowStation()
    )
    if not station or station.lower() != "winsta0":
        return False
    if windows_desktop.is_secure_desktop():
        return False
    return (
        windows_desktop.user32.GetSystemMetrics(0) > 0
        and windows_desktop.user32.GetSystemMetrics(1) > 0
    )


@ON_WINDOWS
def test_real_windows_uia_hit_point_sees_control_behind_bar_after_pointer_lock() -> (
    None
):
    pytest.importorskip("tkinter")
    if not _has_interactive_windows_desktop():
        pytest.skip("Interactive Windows desktop is unavailable in this session")
    import ctypes

    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    app_probe = _ProbeProcess(_TARGET_APP_PROBE_SCRIPT)
    bar_probe: _ProbeProcess | None = None
    try:
        ready = app_probe.read_until(
            lambda line: line.startswith("READY "), "target app READY"
        )
        _, hwnd_s, left_s, top_s, width_s, height_s, cx_s, cy_s = ready.split()
        cx, cy = int(cx_s), int(cy_s)

        bar_probe = _ProbeProcess(
            _BAR_PROBE_SCRIPT, hwnd_s, left_s, top_s, width_s, height_s
        )
        bar_ready = bar_probe.read_until(
            lambda line: line.startswith(("READY ", "SKIP ")), "bar probe READY"
        )
        if bar_ready.startswith("SKIP "):
            pytest.skip("WDA_EXCLUDEFROMCAPTURE is unavailable in this session")
        bar_pid = int(bar_ready.split()[1])

        # Without pointer lock, the interactive PictureWindow obscures the button below.
        assert windows_desktop.process_at(cx, cy) == bar_pid
        blocked = uia.THREAD.submit(uia.hit_point, cx, cy).result(timeout=5)
        assert blocked is not None
        assert blocked["labels"] == ()
        assert blocked["is_page"] is True

        # With DesktopPage.action_hits locking the real bar process, UIA sees Pay now.
        page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
        page.mouse = windows_desktop.DesktopMouse()

        async def lock_pointer() -> int:
            assert bar_probe is not None
            bar_probe.send_command("lock")
            return 1

        def unlock_pointer(pointer_id: int) -> None:
            assert bar_probe is not None
            bar_probe.send_command("unlock")

        page.pointer_bar = Mock(
            window_process_id=bar_pid,
            lock_pointer=AsyncMock(side_effect=lock_pointer),
            unlock_pointer=Mock(side_effect=unlock_pointer),
        )
        width, height = page.mouse.size
        gx = (cx + 0.5) / width * 1000
        gy = (cy + 0.5) / height * 1000

        async def run() -> None:
            # First test interactive PictureWindow covering Pay now.
            (hit,) = await page.action_hits(0, {"action": "click", "x": gx, "y": gy})
            assert hit is not None and hit[1] == "Pay now"

            # Next test an open TextField covering Pay now as well.
            assert bar_probe is not None
            bar_probe.send_command("open_field")
            assert windows_desktop.process_at(cx, cy) == bar_pid
            (hit_after_field,) = await page.action_hits(
                0, {"action": "click", "x": gx, "y": gy}
            )
            assert hit_after_field is not None and hit_after_field[1] == "Pay now"

        asyncio.run(run())
    finally:
        for probe in (bar_probe, app_probe):
            if probe is not None:
                probe.close()
