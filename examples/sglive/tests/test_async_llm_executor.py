"""Unit tests for the opt-in --agent-backend async_llm SGLive executor."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import websockets

SGLIVE_ROOT = Path(__file__).resolve().parents[1]
if str(SGLIVE_ROOT) not in sys.path:
    sys.path.insert(0, str(SGLIVE_ROOT))

from gateway import config  # noqa: E402
from gateway.async_llm_executor import AsyncLLMExecutor  # noqa: E402


def test_config_requires_ws_for_async_llm() -> None:
    with pytest.raises(SystemExit):
        config.from_command_line(["--agent-backend", "async_llm"])


def test_config_accepts_async_llm_desktop() -> None:
    cfg = config.from_command_line(
        [
            "--agent-backend",
            "async_llm",
            "--async-llm-ws",
            "ws://127.0.0.1:18000/v1/realtime",
            "--desktop",
            "--no-status-bar",
        ]
    )
    assert cfg.agent_backend == "async_llm"
    assert cfg.async_llm_ws == "ws://127.0.0.1:18000/v1/realtime"
    assert cfg.desktop is True


class _FakePage:
    def __init__(self) -> None:
        self.actions: list[dict] = []

    def foreground(self) -> SimpleNamespace:
        return SimpleNamespace(pid=42, display=(0.0, 0.0, 1000.0, 800.0))

    async def elements(self, target: object) -> list[dict]:
        return [
            {
                "role": "button",
                "name": "OK",
                "rect": (100.0, 200.0, 200.0, 240.0),
                "state": "enabled",
                "element": object(),
            }
        ]

    def focus(self, target: object) -> object:
        return object()

    async def act(self, target: object, action: dict, **kwargs: object) -> dict:
        self.actions.append(action)
        return {"execution_method": "pointer"}


def test_async_llm_executor_runs_tool_loop() -> None:
    async def scenario() -> None:
        seen_client_events: list[dict] = []
        turn = 0

        async def handler(ws: websockets.ServerConnection) -> None:
            nonlocal turn
            async for raw in ws:
                msg = json.loads(raw)
                seen_client_events.append(msg)
                if (
                    msg.get("type") == "response.create"
                    or (
                        msg.get("type") == "conversation.item.create"
                        and msg.get("item", {}).get("type") == "message"
                    )
                ):
                    turn += 1
                    if turn == 1:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.output_item.done",
                                    "item": {
                                        "type": "function_call",
                                        "call_id": "c1",
                                        "name": "observe",
                                        "arguments": "{}",
                                    },
                                }
                            )
                        )
                    elif turn == 2:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.output_item.done",
                                    "item": {
                                        "type": "function_call",
                                        "call_id": "c2",
                                        "name": "click_element",
                                        "arguments": json.dumps({"element_id": 1}),
                                    },
                                }
                            )
                        )
                    elif turn == 3:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.output_text.delta",
                                    "delta": "Clicked OK.",
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.output_item.done",
                                    "item": {
                                        "type": "function_call",
                                        "call_id": "c3",
                                        "name": "finish_task",
                                        "arguments": json.dumps(
                                            {"answer": "Done clicking OK."}
                                        ),
                                    },
                                }
                            )
                        )
                    await ws.send(json.dumps({"type": "response.done"}))

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            page = _FakePage()
            tabs = SimpleNamespace(page=page)
            emitted: list[dict] = []

            async def emit(event: dict) -> None:
                emitted.append(event)

            async def confirm(*args: object, **kwargs: object) -> bool:
                return True

            ex = AsyncLLMExecutor(
                base_url="",
                model="Qwen4-SharedCache-Agent",
                tabs=tabs,  # type: ignore[arg-type]
                emit=emit,
                confirm=confirm,
                ws_url=f"ws://127.0.0.1:{port}/v1/realtime",
            )
            ex.may_act.set()
            result = await ex.run("Click OK")
            assert result == "Done clicking OK."
            assert len(page.actions) == 1
            assert page.actions[0]["action"] == "click"
            # Center of (100,200,200,240) on 1000x800 display must be (150, 275) in [0, 1000] scale.
            assert page.actions[0]["x"] == 150
            assert page.actions[0]["y"] == 275
            assert emitted[-1]["type"] == "done"
            assert emitted[-1]["status"] == "completed"
            assert any(e.get("type") == "session.update" for e in seen_client_events)
            outputs = [
                e for e in seen_client_events if e.get("type") == "conversation.item.create"
            ]
            assert any(
                e["item"].get("type") == "function_call_output" for e in outputs
            )

    asyncio.run(scenario())


def test_click_element_falls_back_to_pointer_when_axgroup_covered() -> None:
    class _CoveredPage(_FakePage):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[bool] = []

        async def act(self, target: object, action: dict, **kwargs: object) -> dict:
            has_ctrl = kwargs.get("control") is not None
            self.calls.append(has_ctrl)
            if has_ctrl:
                raise RuntimeError("Control is covered by AXGroup ''; look again")
            self.actions.append(action)
            return {"execution_method": "pointer"}

    async def scenario() -> None:
        page = _CoveredPage()
        tabs = SimpleNamespace(page=page)
        emitted: list[dict] = []

        async def emit(ev: dict) -> None:
            emitted.append(ev)

        async def confirm(*a: object, **k: object) -> bool:
            return True

        ex = AsyncLLMExecutor(
            base_url="",
            model="Qwen4-SharedCache-Agent",
            tabs=tabs,  # type: ignore[arg-type]
            emit=emit,
            confirm=confirm,
            ws_url="ws://127.0.0.1:1/v1/realtime",
        )
        ex.may_act.set()
        await ex._observe_desktop()
        res, done = await ex._execute_tool("click_element", {"element_id": 1}, 1)
        assert done is None
        assert res["ok"] is True
        assert res["method"] == "pointer_fallback"
        assert page.calls == [True, False]
        assert page.actions == [{"action": "click", "x": 150, "y": 275}]

    asyncio.run(scenario())


def test_pure_vision_mode_uses_direct_pointer_without_ax(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[tuple[str, object]] = []

    async def fake_click(px: float, py: float, double: bool, before_press: object, flags: int = 0) -> None:
        recorded.append(("click", (round(px), round(py), double)))

    async def fake_hover(px: float, py: float) -> None:
        recorded.append(("hover", (round(px), round(py))))

    def fake_scroll(dy: int) -> None:
        recorded.append(("scroll", dy))

    async def fake_type(text: str, check: object = None) -> None:
        recorded.append(("type", text))

    def fake_keypress(combo: str) -> None:
        recorded.append(("key", combo))

    from gateway.desktop import macos_input

    monkeypatch.setattr(macos_input, "click", fake_click)
    monkeypatch.setattr(macos_input, "hover", fake_hover)
    monkeypatch.setattr(macos_input, "scroll", fake_scroll)
    monkeypatch.setattr(macos_input, "type_characters", fake_type)
    monkeypatch.setattr(macos_input, "keypress", fake_keypress)

    class _FakeBar:
        def __init__(self) -> None:
            self.events: list[dict] = []

        def send(self, event: dict) -> None:
            self.events.append(event)

    class _NoAxPage(_FakePage):
        def __init__(self) -> None:
            super().__init__()
            self.pointer_bar = _FakeBar()

        async def elements(self, target: object) -> list[dict]:
            raise AssertionError("elements() must NOT be called in pure-vision mode")

    async def scenario() -> None:
        cfg = config.from_command_line(
            [
                "--agent-backend",
                "async_llm",
                "--async-llm-ws",
                "ws://127.0.0.1:1/v1/realtime",
                "--desktop",
                "--no-status-bar",
                "--async-llm-pure-vision",
            ]
        )
        monkeypatch.setattr(config, "settings", cfg)
        import gateway.async_llm_executor as mod

        monkeypatch.setattr(mod, "settings", cfg)
        page = _NoAxPage()
        emitted: list[dict] = []

        async def emit(ev: dict) -> None:
            emitted.append(ev)

        ex = AsyncLLMExecutor(
            base_url="",
            model="Qwen4-SharedCache-Agent",
            tabs=SimpleNamespace(page=page),  # type: ignore[arg-type]
            emit=emit,
            confirm=lambda *a, **k: asyncio.sleep(0, result=True),
            ws_url="ws://127.0.0.1:1/v1/realtime",
        )
        ex.may_act.set()
        # First click at a new position moves white pointer first without clicking.
        res_c, _ = await ex._execute_tool("click", {"x": 500, "y": 250}, 1)
        assert res_c["ok"] is True
        assert res_c["moved_only"] is True
        # Confirm click at same position actually clicks.
        res_c_confirm, _ = await ex._execute_tool("click", {}, 2)
        assert res_c_confirm["ok"] is True
        assert res_c_confirm["clicked_at"] == [500, 200]
        # Explicit move -> click() clicks at exact white pointer position.
        res_m, _ = await ex._execute_tool("move", {"coordinate": [600, 500]}, 3)
        assert res_m["ok"] is True
        res_c3, _ = await ex._execute_tool("click", {}, 4)
        assert res_c3["ok"] is True
        assert res_c3["clicked_at"] == [600, 400]
        # Scroll accepts amount/direction alias and emits multi-tick wheel events.
        res_s, _ = await ex._execute_tool(
            "scroll", {"amount": 480, "direction": "down", "coordinate": [500, 500]}, 5
        )
        assert res_s["ok"] is True
        assert res_s["dy"] == 480
        assert res_s["ticks"] >= 4
        # Scroll with only dy defaults hover to [500, 500].
        res_s2, _ = await ex._execute_tool("scroll", {"dy": 500}, 6)
        assert res_s2["ok"] is True
        assert res_s2["ticks"] >= 4
        res_t, _ = await ex._execute_tool("type_text", {"text": "line1\nline2"}, 7)
        assert res_t["ok"] is True
        assert any(e.get("type") == "pointer" for e in page.pointer_bar.events)
        assert page.pointer_bar.events[0] == {
            "type": "pointer",
            "desktop_point": [500.0, 200.0],
        }
        action_events = [e for e in emitted if e.get("type") == "action"]
        assert all(e["status"] == "succeeded" for e in action_events)
        assert action_events[0]["desktop_point"] == [500.0, 200.0]
        assert action_events[1]["desktop_point"] == [500.0, 200.0]
        scroll_ticks_1 = [v for k, v in recorded if k == "scroll"]
        assert len(scroll_ticks_1) == res_s["ticks"] + res_s2["ticks"]
        assert sum(scroll_ticks_1[: res_s["ticks"]]) == 480
        assert sum(scroll_ticks_1[res_s["ticks"] :]) >= 480
        non_scroll = [item for item in recorded if item[0] != "scroll"]
        assert non_scroll == [
            ("hover", (500, 200)),
            ("click", (500, 200, False)),
            ("hover", (600, 400)),
            ("click", (600, 400, False)),
            ("hover", (500, 400)),
            ("hover", (500, 400)),
            ("type", "line1"),
            ("key", "Enter"),
            ("type", "line2"),
        ]

    asyncio.run(scenario())


def test_pure_vision_screenshot_draws_grid_and_crosshair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    import io
    from PIL import Image

    raw_buf = io.BytesIO()
    Image.new("RGB", (640, 480), (20, 20, 20)).save(raw_buf, format="JPEG")
    raw_bytes = raw_buf.getvalue()

    class _ShotPage(_FakePage):
        async def screenshot(self, type: str = "jpeg", quality: int = 60, timeout: float = 0) -> bytes:
            return raw_bytes

    async def scenario() -> None:
        cfg = config.from_command_line(
            [
                "--agent-backend",
                "async_llm",
                "--async-llm-ws",
                "ws://127.0.0.1:1/v1/realtime",
                "--desktop",
                "--no-status-bar",
                "--async-llm-pure-vision",
            ]
        )
        import gateway.async_llm_executor as mod

        monkeypatch.setattr(mod, "settings", cfg)
        ex = AsyncLLMExecutor(
            base_url="",
            model="Qwen4-SharedCache-Agent",
            tabs=SimpleNamespace(page=_ShotPage()),  # type: ignore[arg-type]
            emit=lambda ev: asyncio.sleep(0),
            confirm=lambda *a, **k: asyncio.sleep(0, result=True),
            ws_url="ws://127.0.0.1:1/v1/realtime",
        )
        ex._last_norm_xy = (500.0, 500.0)
        url = await ex._capture_image_data_url()
        assert url is not None and url.startswith("data:image/jpeg;base64,")
        decoded = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        assert decoded.size == (640, 480)
        # Center yellow dot at (320, 240) should no longer be dark gray.
        r, g, b = decoded.getpixel((320, 240))
        assert r > 150 and g > 150 and b < 100

    asyncio.run(scenario())
