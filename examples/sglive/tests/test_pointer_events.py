"""Pointer events report the action target and actual scroll location."""

import asyncio
import io
import sys
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.executor import browser
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.model_profiles import model_profile
from patching import FakeObservation, patch_all
from PIL import Image
from playwright.async_api import Error as PlaywrightError

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS pointer events")


def test_drag_and_scroll_event_coordinates(monkeypatch: pytest.MonkeyPatch) -> None:
    from gateway.desktop import macos

    patch_all(monkeypatch, "executor", "MACOS", True)
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    target = macos.Target(5, 6, (100, 200, 1100, 1000), 1, (100, 200, 1100, 1000), 0)

    async def run() -> None:
        shot = io.BytesIO()
        Image.new("RGB", target.image_size, "white").save(shot, "JPEG")
        page = Mock(
            foreground=Mock(return_value=target),
            focus=Mock(return_value=1),
            screenshot=AsyncMock(return_value=shot.getvalue()),
            page_ready=AsyncMock(return_value=False),
            elements=AsyncMock(return_value=[]),
            pointer_position=Mock(return_value=(350, 500)),
            act=AsyncMock(
                side_effect=[
                    {"execution_method": "pointer"},
                    {"execution_method": "pointer", "desktop_point": (400, 600)},
                ]
            ),
        )
        page.title = AsyncMock(return_value="Test window")
        page.apps_on_other_screens = Mock(return_value=[])
        page.has_open_edit = Mock(return_value=False)
        page.screen_stream = Mock(generation=0)
        page.observation.side_effect = (
            lambda target, permission, current: FakeObservation(
                page, target, permission
            )
        )
        page.windows_on_screen = Mock(return_value="")
        page.stop_capture = AsyncMock()
        emit = AsyncMock()
        agent = Executor("", "test", Tabs([page]), emit, AsyncMock(return_value=True))
        agent.allowed = AsyncMock(return_value=True)
        agent.listed_place = Mock(return_value=None)
        agent.moved_on = AsyncMock(return_value=False)
        agent.screen_note = AsyncMock(return_value="")
        actions = iter(
            [
                {
                    "action": "drag",
                    "x": 100,
                    "y": 200,
                    "to_x": 800,
                    "to_y": 900,
                },
                {"action": "scroll", "dy": 30},
                {"action": "done", "answer": "finished"},
            ]
        )

        async def ask_model(*args):
            action = next(actions)
            yield action, action["action"]

        monkeypatch.setattr(agent, "ask_model", ask_model)
        agent.may_act.set()
        await agent.run("Drag and scroll")
        events = [
            call.args[0]
            for call in emit.await_args_list
            if call.args[0]["type"] in ("action_started", "action")
        ]
        assert len(events) == 4
        for drag in events[:2]:
            assert drag["desktop_point"] == (200, 360)
            assert drag["desktop_end_point"] == (900, 920)
            assert drag["px"] == pytest.approx((128, 204.8))
            assert drag["px_end"] == pytest.approx((1024, 921.6))
        assert events[2]["desktop_point"] == (350, 500)
        assert events[3]["desktop_point"] == (400, 600)
        assert events[3]["px"] == pytest.approx((384, 512))
        assert events[3]["execution_method"] == "pointer"

    asyncio.run(run())


@pytest.mark.parametrize(
    "model", ["deepseek-chat", "claude-sonnet-5", "Qwen/Qwen3.8-27B"]
)
def test_a_scroll_at_a_place_on_a_moving_page(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """The model's coordinates reach the display and its history, and an animation under them holds nothing up."""
    from gateway.desktop import macos

    patch_all(monkeypatch, "executor", "MACOS", True)
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    target = macos.Target(5, 6, (100, 200, 1100, 1000), 1, (100, 200, 1100, 1000), 0)
    place = "960 512" if model_profile(model).pixel_coordinates else "750 500"
    texts = []

    def shot(**kwargs) -> bytes:
        shade = 255 if page.screenshot.await_count % 2 else 0
        frame = io.BytesIO()
        Image.new("L", target.image_size, shade).save(frame, "JPEG")
        return frame.getvalue()

    async def deltas(client, image, text):
        texts.append(text)
        yield f"scroll {place} 300 ticket list\n" if len(texts) == 1 else "done ok\n"

    page = Mock(
        foreground=Mock(return_value=target),
        focus=Mock(return_value=1),
        screenshot=AsyncMock(side_effect=shot),
        title=AsyncMock(return_value="Tickets"),
        page_ready=AsyncMock(return_value=False),
        elements=AsyncMock(return_value=[]),
        pointer_position=Mock(return_value=(350, 500)),
        apps_on_other_screens=Mock(return_value=[]),
        has_open_edit=Mock(return_value=False),
        windows_on_screen=Mock(return_value=""),
        action_hits=AsyncMock(return_value=(None,)),
        buttons_within=Mock(return_value=[]),
        security_switch=Mock(return_value=None),
        act=AsyncMock(return_value={"desktop_point": (850, 600)}),
    )
    page.title = AsyncMock(return_value="Test window")
    page.screen_stream = Mock(generation=0)
    page.observation.side_effect = lambda target, permission, current: FakeObservation(
        page, target, permission
    )
    page.stop_capture = AsyncMock()
    emit = AsyncMock()

    async def run() -> None:
        agent = Executor("", model, Tabs([page]), emit, AsyncMock(return_value=True))
        monkeypatch.setattr(agent, "deltas", deltas)
        agent.may_act.set()
        assert await agent.run("Sort the tickets") == "ok"

    asyncio.run(run())
    action = {"action": "scroll", "x": 750, "y": 500, "dy": 300}
    assert [call.args[1] for call in page.act.await_args_list] == [action]
    events = [call.args[0] for call in emit.await_args_list]
    started = next(event for event in events if event["type"] == "action_started")
    assert started["desktop_point"] == (850, 600)
    assert started["px"] == (960, 512)
    assert f"scroll {place} 300 ticket list" in texts[1]


def test_actual_pointer_and_accessibility_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.desktop import macos

    target = macos.Target(5, 6, (-1000, 0, 0, 800), 1, (-1000, 0, 0, 800), 0)
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.clicked = {}
    page.dispatching = False
    page.action_generation = 0
    page.check = Mock()
    page.monitor = Mock(generation=target.generation)
    event = object()
    monkeypatch.setattr(macos.Q, "CGEventCreate", lambda _: event)
    location = Mock(return_value=(-750, 300))
    monkeypatch.setattr(macos.Q, "CGEventGetLocation", location)
    assert page.pointer_position(target) == (-750, 300)
    page.foreground = Mock(return_value=target)
    assert page.initial_pointer() == {
        "desktop_point": (-750, 300),
        "px": (320, 384),
    }
    location.return_value = (0, 300)
    assert page.pointer_position(target) is None
    assert page.initial_pointer() == {"desktop_point": (0, 300)}
    page.foreground.side_effect = PlaywrightError("No active window")
    assert page.initial_pointer() == {"desktop_point": (0, 300)}
    monkeypatch.setattr(macos.ax, "press_control", Mock(return_value=True))
    click = AsyncMock()
    monkeypatch.setattr(macos, "click", click)

    result = asyncio.run(page.act(target, {"action": "click", "x": 500, "y": 500}, {}))
    assert result == {"execution_method": "accessibility", "desktop_point": (-500, 400)}
    click.assert_not_called()
