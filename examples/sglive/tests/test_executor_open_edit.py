"""A done on a Mac while a pop-up or a text field of the app is still open."""

import asyncio
import io
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.executor import browser
from gateway.executor.checks import is_open_edit
from gateway.executor.executor import Executor
from gateway.executor.prompts import UNSAVED_DONE
from gateway.executor.tabs import Tabs
from patching import FakeObservation, patch_all
from PIL import Image

# As the Mac reports them: the details of a new event in the Month and the Day view of Calendar, the tags in Finder.
TREE = {
    "window": {"AXRole": "AXWindow", "AXChildren": ["toolbar", "page"]},
    "toolbar": {"AXRole": "AXToolbar", "AXParent": "window"},
    "page": {"AXRole": "AXWebArea", "AXParent": "window"},
    "pop-up": {"AXRole": "AXPopover", "AXParent": "toolbar"},
    "panel": {"AXRole": "AXGroup", "AXParent": "window"},
    "month": {"AXRole": "AXTextField", "AXParent": "pop-up", "AXWindow": "window"},
    "month time": {"AXRole": "AXGroup", "AXParent": "pop-up"},
    "day": {"AXRole": "AXTextField", "AXParent": "panel", "AXWindow": "window"},
    "address": {"AXRole": "AXTextField", "AXParent": "toolbar", "AXWindow": "window"},
    "in page": {"AXRole": "AXTextField", "AXParent": "page", "AXWindow": "window"},
    "document": {"AXRole": "AXTextArea", "AXParent": "panel", "AXWindow": "window"},
}


@pytest.mark.parametrize(
    "focus,is_open",
    [
        ("month", True),
        ("month time", True),
        ("day", True),
        ("address", False),
        ("in page", False),
        ("document", False),
        (None, False),
    ],
)
def test_only_a_pop_up_or_a_field_of_the_app_is_an_open_edit(
    focus: str | None, is_open: bool
) -> None:
    def read(element: str, name: str) -> object:
        return TREE[element].get(name)

    assert is_open_edit(focus, read) is is_open


@pytest.mark.parametrize("is_open", [True, False])
def test_a_done_with_an_open_edit_is_questioned_once(
    monkeypatch: pytest.MonkeyPatch, is_open: bool
) -> None:
    """A new event was reported as added while its details were open, and Calendar never saved it."""
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    picture = io.BytesIO()
    Image.new("RGB", (1280, 800)).save(picture, "JPEG")
    page, prompts = Mock(), []
    page.screen_stream = Mock(generation=0)
    page.stop_capture = AsyncMock()
    page.observation = lambda target, permission, current: FakeObservation(
        page, target, permission
    )
    page.foreground.return_value = Mock(size=(1280, 800), image_size=(1280, 800))
    page.apps_on_other_screens.return_value = []
    page.windows_on_screen.return_value = ""
    page.title = AsyncMock(return_value="Calendar")
    page.act = AsyncMock()
    page.page_ready = AsyncMock(return_value=False)
    page.elements = AsyncMock(return_value=[])
    page.screenshot = AsyncMock(return_value=picture.getvalue())
    page.has_open_edit.return_value = is_open
    replies = iter(["type Lecture\n", "done Added it\n", "done Still open\n"])

    async def deltas(self, *args):
        prompts.append(args[-1])
        yield next(replies)

    monkeypatch.setattr(Executor, "deltas", deltas)
    actor = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    actor.may_act.set()
    actor.allowed = AsyncMock(return_value=True)
    answer = asyncio.run(actor.run("add the lecture"))
    assert answer == ("Still open" if is_open else "Added it")
    assert [UNSAVED_DONE in prompt for prompt in prompts] == [False, False, True][
        : 3 if is_open else 2
    ]
