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


class FakeTreeElement(FakeUIAElement):
    def __init__(
        self,
        control_type: int,
        name: str = "",
        runtime_id: tuple[int, ...] = (),
        *,
        enabled: bool = True,
        invoke: bool = False,
        parent: FakeTreeElement | None = None,
        value: str | None = None,
        offscreen: bool = False,
        password: bool = False,
    ) -> None:
        super().__init__(
            control_type,
            name,
            runtime_id,
            enabled=enabled,
            invoke=invoke,
            parent=parent,
        )
        self.children: list[FakeTreeElement] = []
        self._value = value
        self._offscreen = offscreen
        self._password = password
        if parent is not None:
            parent.children.append(self)

    def GetCurrentPropertyValueEx(self, prop_id: int, ignore_default: bool) -> object:
        if sys.platform != "win32":
            return None
        if prop_id == uia.UIA.UIA_ValueValuePropertyId:
            return self._value
        if prop_id == uia.UIA.UIA_IsOffscreenPropertyId:
            return self._offscreen
        if prop_id == uia.UIA.UIA_IsPasswordPropertyId:
            return self._password
        return super().GetCurrentPropertyValueEx(prop_id, ignore_default)


class FakeTreeWalker(FakeWalker):
    @staticmethod
    def GetFirstChildElement(
        element: FakeTreeElement | None,
    ) -> FakeTreeElement | None:
        return element.children[0] if element and element.children else None

    @staticmethod
    def GetNextSiblingElement(
        element: FakeTreeElement | None,
    ) -> FakeTreeElement | None:
        if element is None or element.parent is None:
            return None
        siblings = element.parent.children
        index = siblings.index(element)
        return siblings[index + 1] if index + 1 < len(siblings) else None


@ON_WINDOWS
@pytest.mark.parametrize(
    ("url", "button_name", "expected_checkout"),
    [
        ("https://shop.test/checkout", "Continue", True),
        ("https://shop.test/shop/checkout/basket", "Next", True),
        ("https://shop.test/checkout", "", True),
        ("https://shop.test/checkout", "Back", False),
        ("https://shop.test/checkout", "Cancel", False),
        ("https://shop.test/checkout", "返回", False),
        ("https://docs.stripe.com/payments", "Continue", False),
        ("https://github.com/actions/checkout", "Continue", False),
        ("https://shop.test/products", "Continue", False),
    ],
)
def test_describe_hit_detects_windows_checkout_buttons(
    url: str, button_name: str, expected_checkout: bool
) -> None:
    window = FakeTreeElement(uia.UIA.UIA_WindowControlTypeId, "Chrome", (1,))
    doc = FakeTreeElement(
        uia.UIA.UIA_DocumentControlTypeId, "Shop", (2,), parent=window, value=url
    )
    group = FakeTreeElement(uia.UIA.UIA_GroupControlTypeId, "", (3,), parent=doc)
    button = FakeTreeElement(
        uia.UIA.UIA_ButtonControlTypeId, button_name, (4,), parent=group
    )
    hit = uia.describe_hit(button, FakeTreeWalker)
    assert hit is not None
    assert bool(hit.get("checkout")) is expected_checkout


@ON_WINDOWS
def test_describe_hit_checks_nested_payment_iframe_and_skips_chrome_and_links() -> None:
    window = FakeTreeElement(uia.UIA.UIA_WindowControlTypeId, "Chrome", (1,))
    chrome_btn = FakeTreeElement(
        uia.UIA.UIA_ButtonControlTypeId, "Minimize", (2,), parent=window
    )
    outer_doc = FakeTreeElement(
        uia.UIA.UIA_DocumentControlTypeId,
        "Cart",
        (3,),
        parent=window,
        value="https://shop.test/cart",
    )
    pay_frame = FakeTreeElement(
        uia.UIA.UIA_DocumentControlTypeId,
        "Stripe",
        (4,),
        parent=outer_doc,
        value="https://buy.stripe.com/session",
    )
    iframe_btn = FakeTreeElement(
        uia.UIA.UIA_ButtonControlTypeId, "Continue", (5,), parent=pay_frame
    )
    checkout_doc = FakeTreeElement(
        uia.UIA.UIA_DocumentControlTypeId,
        "Checkout",
        (6,),
        parent=window,
        value="https://shop.test/checkout",
    )
    help_link = FakeTreeElement(
        uia.UIA.UIA_HyperlinkControlTypeId, "Terms", (7,), parent=checkout_doc
    )

    assert not uia.describe_hit(chrome_btn, FakeTreeWalker).get("checkout")
    assert uia.describe_hit(iframe_btn, FakeTreeWalker).get("checkout") is True
    assert not uia.describe_hit(help_link, FakeTreeWalker).get("checkout")


@ON_WINDOWS
@pytest.mark.parametrize(
    ("name", "nearby", "asks"),
    [
        ("Subscribe", "$12/month", True),
        ("Subscribe", "Newsletter", False),
        ("Upgrade plan", "每月 18 元", True),
        ("Delete", "Trash", True),
        ("Delete", "Inbox", False),
        ("删除", "此操作无法撤销", True),
        ("删 除", "此操作无法撤销", True),
    ],
)
def test_describe_hit_detects_windows_contextual_risk_from_siblings(
    name: str, nearby: str, asks: bool
) -> None:
    window = FakeTreeElement(uia.UIA.UIA_WindowControlTypeId, "App", (1,))
    group = FakeTreeElement(uia.UIA.UIA_GroupControlTypeId, "", (2,), parent=window)
    FakeTreeElement(uia.UIA.UIA_TextControlTypeId, nearby, (3,), parent=group)
    button = FakeTreeElement(uia.UIA.UIA_ButtonControlTypeId, name, (4,), parent=group)

    hit = uia.describe_hit(button, FakeTreeWalker)
    assert hit is not None
    assert bool(hit.get("contextual_risk")) is asks
    assert not hit.get("checkout")


@ON_WINDOWS
def test_describe_hit_skips_password_and_offscreen_siblings() -> None:
    window = FakeTreeElement(uia.UIA.UIA_WindowControlTypeId, "App", (1,))
    group = FakeTreeElement(uia.UIA.UIA_GroupControlTypeId, "", (2,), parent=window)
    FakeTreeElement(
        uia.UIA.UIA_EditControlTypeId,
        "$99/month",
        (3,),
        parent=group,
        password=True,
    )
    FakeTreeElement(
        uia.UIA.UIA_TextControlTypeId,
        "This cannot be undone",
        (4,),
        parent=group,
        offscreen=True,
    )
    button = FakeTreeElement(
        uia.UIA.UIA_ButtonControlTypeId, "Delete", (5,), parent=group
    )

    hit = uia.describe_hit(button, FakeTreeWalker)
    assert hit is not None
    assert not hit.get("contextual_risk")


@ON_WINDOWS
def test_windows_checks_confirms_checkout_click_and_enter_but_allows_field_click_and_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.mouse = SimpleNamespace(size=(1000, 1000))
    page.no_controls = set()
    page.monitor = None
    monkeypatch.setattr(page, "foreground", lambda: 123)

    window = FakeTreeElement(uia.UIA.UIA_WindowControlTypeId, "Chrome", (1,))
    doc = FakeTreeElement(
        uia.UIA.UIA_DocumentControlTypeId,
        "Checkout",
        (2,),
        parent=window,
        value="https://shop.test/checkout",
    )
    cont_btn = FakeTreeElement(
        uia.UIA.UIA_ButtonControlTypeId, "Continue", (3,), parent=doc
    )
    back_btn = FakeTreeElement(
        uia.UIA.UIA_ButtonControlTypeId, "Back", (4,), parent=doc
    )
    promo_input = FakeTreeElement(
        uia.UIA.UIA_EditControlTypeId, "Promo code", (5,), parent=doc
    )

    point_target = [cont_btn]
    monkeypatch.setattr(
        uia, "hit_point", lambda x, y: uia.describe_hit(point_target[0], FakeTreeWalker)
    )
    monkeypatch.setattr(
        uia,
        "hit_focused",
        lambda: uia.describe_hit(promo_input, FakeTreeWalker, for_focus=True),
    )

    async def run() -> None:
        asked: list[dict] = []

        async def confirm(prompt: dict) -> bool:
            asked.append(prompt)
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        runner.approves_all = True

        # Clicking Continue on a checkout page asks even when approves_all is True.
        assert await runner.allowed({"action": "click", "x": 200, "y": 200}, 123)
        assert asked[-1]["target"] == "Continue"
        assert asked[-1]["checkout"] is True
        assert asked[-1].get("extra") is not True

        # Clicking Back on a checkout page does not ask.
        point_target[0] = back_btn
        assert await runner.allowed({"action": "click", "x": 300, "y": 200}, 123)
        assert len(asked) == 1

        # Clicking a text field on a checkout page does not ask.
        point_target[0] = promo_input
        assert await runner.allowed({"action": "click", "x": 400, "y": 200}, 123)
        assert len(asked) == 1

        # Pressing Space inside a text field on a checkout page does not ask.
        assert await runner.allowed({"action": "key", "key": "Space"}, 123)
        assert len(asked) == 1

        # Pressing Enter inside a text field on a checkout page asks.
        assert await runner.allowed({"action": "enter"}, 123)
        assert len(asked) == 2
        assert asked[-1]["checkout"] is True

    asyncio.run(run())


@ON_WINDOWS
def test_windows_checks_confirms_contextual_risk_without_checkout_label_and_rejects_escalation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.mouse = SimpleNamespace(size=(1000, 1000))
    page.no_controls = set()
    page.monitor = None
    monkeypatch.setattr(page, "foreground", lambda: 123)

    window = FakeTreeElement(uia.UIA.UIA_WindowControlTypeId, "Settings", (1,))
    group = FakeTreeElement(uia.UIA.UIA_GroupControlTypeId, "", (2,), parent=window)
    FakeTreeElement(
        uia.UIA.UIA_TextControlTypeId,
        "This action cannot be undone",
        (3,),
        parent=group,
    )
    del_btn = FakeTreeElement(
        uia.UIA.UIA_ButtonControlTypeId, "Delete", (4,), parent=group
    )
    monkeypatch.setattr(
        uia, "hit_point", lambda x, y: uia.describe_hit(del_btn, FakeTreeWalker)
    )

    async def run() -> None:
        asked: list[dict] = []

        async def confirm(prompt: dict) -> bool:
            asked.append(prompt)
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        assert await runner.allowed({"action": "click", "x": 500, "y": 500}, 123)
        assert len(asked) == 1
        assert asked[0]["target"] == "Delete"
        assert not asked[0].get("checkout")
        assert len(runner.irreversible) == 1

    asyncio.run(run())

    Hit = windows_desktop.WindowsHit
    safe = (Hit((4,), ((4,),)), "Continue")
    checkout = (Hit((4,), ((4,),), checkout=True), "Continue")
    checkout_renamed = (Hit((4,), ((4,),), checkout=True), "Submit")
    contextual = (Hit((4,), ((4,),), contextual_risk=True), "Delete")
    contextual_renamed = (Hit((4,), ((4,),), contextual_risk=True), "Remove")
    safe_delete = (Hit((4,), ((4,),)), "Delete")
    assert windows_desktop.DesktopPage.same_hits(1, (safe,), (checkout,)) is False
    assert (
        windows_desktop.DesktopPage.same_hits(1, (checkout,), (checkout_renamed,))
        is False
    )
    assert (
        windows_desktop.DesktopPage.same_hits(1, (safe_delete,), (contextual,)) is False
    )
    assert (
        windows_desktop.DesktopPage.same_hits(1, (contextual,), (contextual_renamed,))
        is False
    )


@ON_WINDOWS
def test_describe_hit_reads_paragraph_group_sibling_and_focused_custom_checkout() -> (
    None
):
    window = FakeTreeElement(uia.UIA.UIA_WindowControlTypeId, "Chrome", (1,))
    doc = FakeTreeElement(
        uia.UIA.UIA_DocumentControlTypeId,
        "Checkout",
        (2,),
        parent=window,
        value="https://shop.test/checkout",
    )
    dialog = FakeTreeElement(uia.UIA.UIA_GroupControlTypeId, "", (3,), parent=doc)
    paragraph = FakeTreeElement(uia.UIA.UIA_GroupControlTypeId, "", (4,), parent=dialog)
    FakeTreeElement(
        uia.UIA.UIA_TextControlTypeId,
        "This action cannot be undone",
        (5,),
        parent=paragraph,
    )
    del_btn = FakeTreeElement(
        uia.UIA.UIA_ButtonControlTypeId, "Delete", (6,), parent=dialog
    )
    focused_custom = FakeTreeElement(
        uia.UIA.UIA_CustomControlTypeId, "Continue", (7,), invoke=False, parent=doc
    )

    del_hit = uia.describe_hit(del_btn, FakeTreeWalker)
    assert del_hit is not None
    assert del_hit.get("contextual_risk") is True
    assert del_hit.get("checkout") is True

    custom_hit = uia.describe_hit(focused_custom, FakeTreeWalker, for_focus=True)
    assert custom_hit is not None
    assert custom_hit.get("checkout") is True


@ON_WINDOWS
def test_windows_checks_ask_mark_on_checkout_button_is_not_marked_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.mouse = SimpleNamespace(size=(1000, 1000))
    page.no_controls = set()
    page.monitor = None
    monkeypatch.setattr(page, "foreground", lambda: 123)

    window = FakeTreeElement(uia.UIA.UIA_WindowControlTypeId, "Chrome", (1,))
    doc = FakeTreeElement(
        uia.UIA.UIA_DocumentControlTypeId,
        "Checkout",
        (2,),
        parent=window,
        value="https://shop.test/checkout",
    )
    cont_btn = FakeTreeElement(
        uia.UIA.UIA_ButtonControlTypeId, "Continue", (3,), parent=doc
    )
    monkeypatch.setattr(
        uia, "hit_point", lambda x, y: uia.describe_hit(cont_btn, FakeTreeWalker)
    )

    async def run() -> None:
        asked: list[dict] = []

        async def confirm(prompt: dict) -> bool:
            asked.append(prompt)
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        assert await runner.allowed(
            {"action": "click", "x": 200, "y": 200, "ask": True}, 123
        )
        assert len(asked) == 1
        assert asked[0]["checkout"] is True
        assert asked[0].get("extra") is not True
        assert runner.irreversible == []

    asyncio.run(run())


@ON_WINDOWS
def test_windows_same_hits_rejects_empty_label_transitions_for_checkout_and_contextual() -> (
    None
):
    Hit = windows_desktop.WindowsHit
    same_hits = windows_desktop.DesktopPage.same_hits

    checkout_named = (Hit((4,), ((4,),), checkout=True), "Continue")
    checkout_empty = (Hit((4,), ((4,),), checkout=True), "")
    contextual_named = (Hit((4,), ((4,),), contextual_risk=True), "Delete")
    contextual_empty = (Hit((4,), ((4,),), contextual_risk=True), "")
    ordinary_named = (Hit((4,), ((4,),)), "Settings")
    ordinary_empty = (Hit((4,), ((4,),)), "")

    assert same_hits(1, (checkout_named,), (checkout_named,)) is True
    assert same_hits(1, (checkout_empty,), (checkout_named,)) is False
    assert same_hits(1, (checkout_named,), (checkout_empty,)) is False
    assert same_hits(1, (contextual_empty,), (contextual_named,)) is False
    assert same_hits(1, (contextual_named,), (contextual_empty,)) is False
    # Ordinary non-risky controls keep the existing empty-label compatibility behavior.
    assert same_hits(1, (ordinary_empty,), (ordinary_named,)) is True
    assert same_hits(1, (ordinary_named,), (ordinary_empty,)) is True


@ON_WINDOWS
def test_describe_hit_ignores_malformed_document_urls_and_nested_password_text() -> (
    None
):
    window = FakeTreeElement(uia.UIA.UIA_WindowControlTypeId, "Chrome", (1,))
    outer_doc = FakeTreeElement(
        uia.UIA.UIA_DocumentControlTypeId,
        "Checkout",
        (2,),
        parent=window,
        value="https://shop.test/checkout",
    )
    bad_iframe = FakeTreeElement(
        uia.UIA.UIA_DocumentControlTypeId,
        "Broken Frame",
        (3,),
        parent=outer_doc,
        value="http://[::1",
    )
    cont_btn = FakeTreeElement(
        uia.UIA.UIA_ButtonControlTypeId, "Continue", (4,), parent=bad_iframe
    )
    card_input = FakeTreeElement(
        uia.UIA.UIA_EditControlTypeId, "Card number", (5,), parent=bad_iframe
    )
    btn_hit = uia.describe_hit(cont_btn, FakeTreeWalker)
    assert btn_hit is not None
    assert btn_hit.get("checkout") is True

    input_hit = uia.describe_hit(card_input, FakeTreeWalker, for_focus=True)
    assert input_hit is not None
    assert input_hit.get("checkout_enter") is True

    # Standalone malformed Document URL must not raise ValueError.
    solo_bad_doc = FakeTreeElement(
        uia.UIA.UIA_DocumentControlTypeId,
        "Bad",
        (6,),
        parent=window,
        value="http://[::1/checkout",
    )
    solo_btn = FakeTreeElement(
        uia.UIA.UIA_ButtonControlTypeId, "Continue", (7,), parent=solo_bad_doc
    )
    solo_hit = uia.describe_hit(solo_btn, FakeTreeWalker)
    assert solo_hit is not None
    assert not solo_hit.get("checkout")

    # Nested password-marked Text inside an unnamed Group must not trigger contextual risk.
    settings_win = FakeTreeElement(uia.UIA.UIA_WindowControlTypeId, "Settings", (10,))
    panel = FakeTreeElement(
        uia.UIA.UIA_GroupControlTypeId, "", (11,), parent=settings_win
    )
    nested_group = FakeTreeElement(
        uia.UIA.UIA_GroupControlTypeId, "", (12,), parent=panel
    )
    FakeTreeElement(
        uia.UIA.UIA_TextControlTypeId,
        "permanently deleted $99",
        (13,),
        parent=nested_group,
        password=True,
    )
    del_btn = FakeTreeElement(
        uia.UIA.UIA_ButtonControlTypeId, "Delete", (14,), parent=panel
    )
    del_hit = uia.describe_hit(del_btn, FakeTreeWalker)
    assert del_hit is not None
    assert not del_hit.get("contextual_risk")


@ON_WINDOWS
def test_checkout_custom_controls_do_not_match_through_a_shared_group() -> None:
    document = FakeTreeElement(
        uia.UIA.UIA_DocumentControlTypeId,
        "Shop",
        (1,),
        value="https://shop.test/checkout",
    )
    group = FakeTreeElement(uia.UIA.UIA_GroupControlTypeId, "", (2,), parent=document)
    first, second = [
        FakeTreeElement(
            uia.UIA.UIA_CustomControlTypeId,
            "Continue",
            (number,),
            invoke=True,
            parent=group,
        )
        for number in (3, 4)
    ]
    label = FakeTreeElement(
        uia.UIA.UIA_TextControlTypeId, "Continue", (5,), parent=first
    )

    def hit(element: FakeTreeElement) -> tuple:
        entry = windows_desktop.hit_entry(uia.describe_hit(element, FakeTreeWalker))
        assert entry is not None and entry[0].checkout
        return (entry,)

    same_hits = windows_desktop.DesktopPage.same_hits
    assert same_hits(1, hit(first), hit(label))
    assert not same_hits(1, hit(first), hit(second))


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
