"""Windows UIA hit-testing confirms risky clicks and detects confirmation target changes."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock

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
def test_describe_hit_excludes_enclosing_containers_from_chain() -> None:
    same_hits = windows_desktop.DesktopPage.same_hits
    window = FakeUIAElement(uia.UIA.UIA_WindowControlTypeId, "Settings", (1,))
    group = FakeUIAElement(uia.UIA.UIA_GroupControlTypeId, "", (100,), parent=window)
    checkbox_a = FakeUIAElement(
        uia.UIA.UIA_CheckBoxControlTypeId, "Delete forever", (201,), parent=group
    )
    checkbox_a_label = FakeUIAElement(
        uia.UIA.UIA_TextControlTypeId, "Delete forever", (211,), parent=checkbox_a
    )
    checkbox_b = FakeUIAElement(
        uia.UIA.UIA_CheckBoxControlTypeId, "Delete forever", (202,), parent=group
    )
    custom_a = FakeUIAElement(
        uia.UIA.UIA_CustomControlTypeId, "Pay now", (203,), invoke=True, parent=group
    )
    sibling_text = FakeUIAElement(
        uia.UIA.UIA_TextControlTypeId, "Order summary", (204,), parent=group
    )
    focused_a = FakeUIAElement(
        uia.UIA.UIA_CustomControlTypeId, "Submit", (205,), invoke=False, parent=group
    )
    focused_b = FakeUIAElement(
        uia.UIA.UIA_CustomControlTypeId, "Submit", (206,), invoke=False, parent=group
    )
    file_list = FakeUIAElement(
        uia.UIA.UIA_ListControlTypeId, "Items View", (300,), parent=window
    )
    item_a = FakeUIAElement(
        uia.UIA.UIA_ListItemControlTypeId, "draft.txt", (301,), parent=file_list
    )
    item_b = FakeUIAElement(
        uia.UIA.UIA_ListItemControlTypeId, "important.pdf", (302,), parent=file_list
    )

    hit_cb_a = windows_desktop.hit_entry(uia.describe_hit(checkbox_a, FakeWalker))
    hit_cb_a_child = windows_desktop.hit_entry(
        uia.describe_hit(checkbox_a_label, FakeWalker)
    )
    hit_cb_b = windows_desktop.hit_entry(uia.describe_hit(checkbox_b, FakeWalker))
    hit_custom_a = windows_desktop.hit_entry(uia.describe_hit(custom_a, FakeWalker))
    hit_sibling_text = windows_desktop.hit_entry(
        uia.describe_hit(sibling_text, FakeWalker)
    )
    hit_focused_a = windows_desktop.hit_entry(
        uia.describe_hit(focused_a, FakeWalker, for_focus=True)
    )
    hit_focused_b = windows_desktop.hit_entry(
        uia.describe_hit(focused_b, FakeWalker, for_focus=True)
    )
    hit_item_a = windows_desktop.hit_entry(
        uia.describe_hit(item_a, FakeWalker, for_focus=True)
    )
    hit_item_b = windows_desktop.hit_entry(
        uia.describe_hit(item_b, FakeWalker, for_focus=True)
    )

    assert hit_cb_a is not None and (100,) not in hit_cb_a[0].chain
    assert hit_cb_a_child is not None and (100,) not in hit_cb_a_child[0].chain
    assert hit_custom_a is not None and (100,) not in hit_custom_a[0].chain
    assert hit_focused_a is not None and (100,) not in hit_focused_a[0].chain
    assert hit_item_a is not None and (300,) not in hit_item_a[0].chain

    assert same_hits(1, (hit_cb_a,), (hit_cb_a_child,)) is True
    assert same_hits(1, (hit_cb_a,), (hit_cb_b,)) is False
    assert same_hits(1, (hit_custom_a,), (hit_sibling_text,)) is False
    assert same_hits(1, (hit_focused_a,), (hit_focused_b,)) is False
    assert same_hits(1, (hit_item_a,), (hit_item_b,)) is False


@ON_WINDOWS
def test_windows_checks_cancels_sibling_checkbox_swap_in_same_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.mouse = SimpleNamespace(size=(1000, 1000))
    page.no_controls = set()
    page.monitor = None
    monkeypatch.setattr(page, "foreground", lambda: 123)

    window = FakeUIAElement(uia.UIA.UIA_WindowControlTypeId, "Dialog", (1,))
    group = FakeUIAElement(uia.UIA.UIA_GroupControlTypeId, "", (100,), parent=window)
    cb_before = FakeUIAElement(
        uia.UIA.UIA_CheckBoxControlTypeId, "Delete forever", (201,), parent=group
    )
    cb_after = FakeUIAElement(
        uia.UIA.UIA_CheckBoxControlTypeId, "Delete forever", (202,), parent=group
    )
    elements = iter([cb_before, cb_after])
    monkeypatch.setattr(
        uia, "hit_point", lambda x, y: uia.describe_hit(next(elements), FakeWalker)
    )

    async def run() -> None:
        runner = Executor("", "", Tabs([page]), no_events, AsyncMock(return_value=True))
        runner.may_act.set()
        with pytest.raises(PlaywrightError, match="confirmation target changed"):
            await runner.allowed({"action": "click", "x": 500, "y": 500}, 123)

    asyncio.run(run())


@ON_WINDOWS
@pytest.mark.parametrize(
    ("action", "expected_error"),
    [
        ({"action": "key", "key": "Shift+Delete"}, "Keyboard focus changed"),
        ({"action": "press_key", "key": "Shift+Delete"}, "Keyboard focus changed"),
        (
            {"action": "hold", "key": "Shift+Delete", "ms": 200},
            "Keyboard focus changed",
        ),
        ({"action": "key", "key": "Delete", "ask": True}, "Keyboard focus changed"),
        (
            {"action": "key", "key": "Control+Enter", "ask": True},
            "confirmation target changed",
        ),
        ({"action": "type", "text": "hello", "ask": True}, "Keyboard focus changed"),
    ],
)
def test_windows_checks_cancels_sensitive_keyboard_action_when_focus_changes(
    monkeypatch: pytest.MonkeyPatch, action: dict, expected_error: str
) -> None:
    patch_windows_desktop(monkeypatch)
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.mouse = SimpleNamespace(size=(1000, 1000))
    page.no_controls = set()
    page.monitor = None
    monkeypatch.setattr(page, "foreground", lambda: 123)

    window = FakeUIAElement(uia.UIA.UIA_WindowControlTypeId, "Explorer", (1,))
    file_list = FakeUIAElement(
        uia.UIA.UIA_ListControlTypeId, "Items View", (300,), parent=window
    )
    item_before = FakeUIAElement(
        uia.UIA.UIA_ListItemControlTypeId, "draft.txt", (301,), parent=file_list
    )
    item_after = FakeUIAElement(
        uia.UIA.UIA_ListItemControlTypeId, "important.pdf", (302,), parent=file_list
    )
    focused_items = iter([item_before, item_after])
    monkeypatch.setattr(
        uia,
        "hit_focused",
        lambda: uia.describe_hit(next(focused_items), FakeWalker, for_focus=True),
    )

    async def run() -> None:
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        with pytest.raises(PlaywrightError, match=expected_error):
            await runner.allowed(dict(action), 123)
        assert confirm.await_count == 1

    asyncio.run(run())


@ON_WINDOWS
def test_windows_checks_allows_risky_shortcut_when_focus_stays_same(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.mouse = SimpleNamespace(size=(1000, 1000))
    page.no_controls = set()
    page.monitor = None
    monkeypatch.setattr(page, "foreground", lambda: 123)

    window = FakeUIAElement(uia.UIA.UIA_WindowControlTypeId, "Explorer", (1,))
    file_list = FakeUIAElement(
        uia.UIA.UIA_ListControlTypeId, "Items View", (300,), parent=window
    )
    item = FakeUIAElement(
        uia.UIA.UIA_ListItemControlTypeId, "draft.txt", (301,), parent=file_list
    )
    monkeypatch.setattr(
        uia,
        "hit_focused",
        lambda: uia.describe_hit(item, FakeWalker, for_focus=True),
    )

    async def run() -> None:
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        action = {"action": "key", "key": "Shift+Delete"}
        assert await runner.allowed(action, 123) is True
        assert confirm.await_count == 1
        assert len(runner.irreversible) == 1

    asyncio.run(run())


@ON_WINDOWS
def test_windows_checks_cancels_window_switch_during_focus_recheck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    foreground = 123
    monkeypatch.setattr(page, "foreground", lambda: foreground)
    monkeypatch.setattr(page, "leave_system_prompts", lambda: None)
    confirm = AsyncMock(return_value=True)

    async def hit_focused() -> tuple | None:
        nonlocal foreground
        hit = windows_desktop.hit_entry({"runtime_id": (301,)})
        if confirm.await_count:
            await asyncio.sleep(0)
            foreground = 456
        return hit

    monkeypatch.setattr(page, "hit_focused", hit_focused)

    async def run() -> None:
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        with pytest.raises(PlaywrightError, match="Foreground window changed"):
            await runner.allowed({"action": "key", "key": "Shift+Delete"}, 123)
        assert not runner.irreversible

    asyncio.run(run())


@ON_WINDOWS
@pytest.mark.parametrize(
    ("before", "after", "allowed"),
    [
        (None, None, True),
        ({"runtime_id": ()}, {"runtime_id": ()}, True),
        ({"runtime_id": (301,)}, None, False),
        (None, {"runtime_id": (301,)}, False),
    ],
)
def test_windows_risky_shortcut_with_missing_focus_identity(
    monkeypatch: pytest.MonkeyPatch,
    before: dict | None,
    after: dict | None,
    allowed: bool,
) -> None:
    patch_windows_desktop(monkeypatch)
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    monkeypatch.setattr(page, "foreground", lambda: 123)
    focused = iter((before, after))
    monkeypatch.setattr(uia, "hit_focused", lambda: next(focused))

    async def run() -> None:
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        action = {"action": "key", "key": "Shift+Delete"}
        if allowed:
            assert await runner.allowed(action, 123) is True
            assert runner.irreversible == [action]
        else:
            with pytest.raises(PlaywrightError, match="Keyboard focus changed"):
                await runner.allowed(action, 123)
            assert not runner.irreversible
        assert confirm.await_count == 1

    asyncio.run(run())
