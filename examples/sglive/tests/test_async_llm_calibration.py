"""Unit tests for AsyncLLM startup mouse/coordinate calibration handshake."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import websockets
from PIL import Image

SGLIVE_ROOT = Path(__file__).resolve().parents[1]
if str(SGLIVE_ROOT) not in sys.path:
    sys.path.insert(0, str(SGLIVE_ROOT))

from gateway.async_llm_calibration import (  # noqa: E402
    CALIBRATION_TARGETS,
    CalibrationSample,
    MouseCalibration,
    fit_calibration,
    render_calibration_image,
    run_startup_calibration,
)
from gateway.async_llm_executor import AsyncLLMExecutor  # noqa: E402
from gateway.warmup import warm_models  # noqa: E402


def _make_sample(
    tx: float, ty: float, rx: float, ry: float, tool: str = "move"
) -> CalibrationSample:
    return CalibrationSample(
        target_x=tx,
        target_y=ty,
        raw_x=rx,
        raw_y=ry,
        tool_name=tool,
        latency_ms=100.0,
    )


def test_fit_calibration_aligned_norm1000() -> None:
    samples = [
        _make_sample(200, 220, 203, 218),
        _make_sample(500, 500, 497, 504),
        _make_sample(800, 780, 802, 777),
    ]
    cal = fit_calibration(samples, img_size=(960, 600), display_size=(1440.0, 900.0))
    assert cal.ok is True
    assert cal.coord_mode == "norm1000"
    assert cal.reason == "aligned"
    assert cal.scale_x == 1.0 and cal.offset_x == 0.0
    assert cal.scale_y == 1.0 and cal.offset_y == 0.0
    assert cal.mean_err_before < 15.0
    assert cal.to_norm(500, 500) == (500.0, 500.0)


def test_fit_calibration_recovers_affine_bias() -> None:
    # Model systematically outputs raw = 0.85 * target + 40 on X and 0.9 * target - 30 on Y.
    samples = [
        _make_sample(tx, ty, 0.85 * tx + 40.0, 0.9 * ty - 30.0)
        for tx, ty in CALIBRATION_TARGETS
    ]
    cal = fit_calibration(samples, img_size=(960, 600), display_size=(1440.0, 900.0))
    assert cal.ok is True
    assert cal.coord_mode == "norm1000"
    assert cal.reason == "calibrated"
    assert cal.mean_err_after < 1.0
    assert cal.mean_err_after < cal.mean_err_before
    nx, ny = cal.to_norm(0.85 * 500 + 40.0, 0.9 * 500 - 30.0)
    assert nx == pytest.approx(500.0, abs=1.0)
    assert ny == pytest.approx(500.0, abs=1.0)


def test_fit_calibration_detects_image_px() -> None:
    img_w, img_h = 960, 600
    samples = [
        _make_sample(tx, ty, tx * img_w / 1000.0, ty * img_h / 1000.0)
        for tx, ty in CALIBRATION_TARGETS
    ]
    cal = fit_calibration(samples, img_size=(img_w, img_h), display_size=(1440.0, 900.0))
    assert cal.ok is True
    assert cal.coord_mode == "image_px"
    assert cal.mean_err_before < 1.0
    nx, ny = cal.to_norm(480.0, 300.0)
    assert nx == pytest.approx(500.0, abs=1.0)
    assert ny == pytest.approx(500.0, abs=1.0)


def test_fit_calibration_detects_display_px() -> None:
    disp_w, disp_h = 1512.0, 982.0
    samples = [
        _make_sample(tx, ty, tx * disp_w / 1000.0, ty * disp_h / 1000.0)
        for tx, ty in CALIBRATION_TARGETS
    ]
    cal = fit_calibration(samples, img_size=(960, 623), display_size=(disp_w, disp_h))
    assert cal.ok is True
    assert cal.coord_mode == "display_px"
    assert cal.mean_err_before < 1.0
    nx, ny = cal.to_norm(756.0, 491.0)
    assert nx == pytest.approx(500.0, abs=1.0)
    assert ny == pytest.approx(500.0, abs=1.0)


def test_fit_calibration_rejects_bogus_outliers() -> None:
    samples = [
        _make_sample(200, 220, 950, 50),
        _make_sample(500, 500, 100, 900),
        _make_sample(800, 780, 300, 100),
    ]
    cal = fit_calibration(samples, img_size=(960, 600), display_size=(1440.0, 900.0))
    assert cal.ok is False
    assert "rejected" in cal.reason
    assert cal.to_norm(420, 330) == (420.0, 330.0)


def test_fit_calibration_insufficient_samples() -> None:
    cal = fit_calibration([_make_sample(500, 500, 500, 500)])
    assert cal.ok is False
    assert "insufficient" in cal.reason


def test_fit_calibration_median_guard_ignores_single_outlier() -> None:
    # Two exact probes + one noisy Y probe must NOT warp the whole Y axis.
    samples = [
        _make_sample(200, 220, 200, 150),
        _make_sample(500, 500, 500, 500),
        _make_sample(800, 780, 800, 780),
    ]
    cal = fit_calibration(samples, img_size=(960, 623), display_size=(1512.0, 982.0))
    assert cal.ok is True
    assert cal.reason == "aligned_median"
    assert cal.scale_x == 1.0 and cal.offset_x == 0.0
    assert cal.scale_y == 1.0 and cal.offset_y == 0.0


def test_render_calibration_image_returns_jpeg_data_url() -> None:
    base = Image.new("RGB", (1440, 900), (20, 30, 40))
    data_url, size = render_calibration_image(base, (500, 500))
    assert data_url.startswith("data:image/jpeg;base64,")
    assert size == (960, 600)


def test_run_startup_calibration_end_to_end_mock_ws() -> None:
    async def scenario() -> None:
        received_events: list[dict] = []
        probe_idx = 0

        async def handler(ws) -> None:
            nonlocal probe_idx
            async for raw in ws:
                event = json.loads(raw)
                received_events.append(event)
                etype = event.get("type")
                if etype == "session.update":
                    continue
                should_reply = False
                if etype == "conversation.item.create":
                    item = event.get("item") or {}
                    if item.get("type") == "message":
                        should_reply = True
                elif etype == "response.create":
                    should_reply = True
                if should_reply and probe_idx < len(CALIBRATION_TARGETS):
                    tx, ty = CALIBRATION_TARGETS[probe_idx]
                    probe_idx += 1
                    # Simulate a systematic offset (+60 on X, -40 on Y).
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_item.done",
                                "item": {
                                    "type": "function_call",
                                    "call_id": f"call_{probe_idx}",
                                    "name": "move",
                                    "arguments": json.dumps(
                                        {"coordinate": [tx + 60, ty - 40]}
                                    ),
                                },
                            }
                        )
                    )
                    await ws.send(json.dumps({"type": "response.done"}))

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            ws_url = f"ws://127.0.0.1:{port}/v1/realtime"
            gateway = SimpleNamespace(tabs=None)
            cal = await run_startup_calibration(gateway, ws_url=ws_url, timeout_s=5.0)
            assert cal.ok is True
            assert len(cal.samples) == 3
            assert cal.mean_err_after < 1.0
            nx, ny = cal.to_norm(560, 460)
            assert nx == pytest.approx(500.0, abs=1.0)
            assert ny == pytest.approx(500.0, abs=1.0)
            assert any(e.get("type") == "session.update" for e in received_events)

    asyncio.run(scenario())


def test_executor_applies_calibration_in_parse_and_drag() -> None:
    cal = MouseCalibration(
        coord_mode="norm1000",
        scale_x=1.0,
        offset_x=-50.0,
        scale_y=1.0,
        offset_y=25.0,
        mean_err_before=55.9,
        mean_err_after=0.0,
        ok=True,
        reason="calibrated",
    )
    target = SimpleNamespace(display=(0.0, 0.0, 1000.0, 1000.0), generation=1)
    page = SimpleNamespace(foreground=lambda: target, pointer_bar=None, monitor=None)
    tabs = SimpleNamespace(page=page)
    emitted: list[dict] = []

    async def emit(event: dict) -> None:
        emitted.append(event)

    async def confirm(*args, **kwargs) -> bool:
        return True

    executor = AsyncLLMExecutor(
        "http://127.0.0.1:18000",
        "qwen4",
        tabs,  # type: ignore[arg-type]
        emit,
        confirm,
        ws_url="ws://127.0.0.1:18000/v1/realtime",
        calibration=cal,
    )
    executor.may_act.set()
    assert executor._parse_norm_xy({"coordinate": [550, 475]}) == (500.0, 500.0)
    assert executor._parse_norm_xy({"x": 350, "y": 275}) == (300.0, 300.0)

    drag_calls: list[tuple[float, float, float, float]] = []

    async def fake_drag(sx, sy, ex, ey, before_press):
        drag_calls.append((sx, sy, ex, ey))

    fake_input = types.ModuleType("gateway.desktop.macos_input")
    fake_input.drag = fake_drag  # type: ignore[attr-defined]

    async def run_drag() -> None:
        with (
            patch("gateway.async_llm_executor.settings") as mock_settings,
            patch.dict(sys.modules, {"gateway.desktop.macos_input": fake_input}),
        ):
            mock_settings.async_llm_pure_vision = True
            await executor._execute_pure_vision_tool(
                "drag", {"x": 250, "y": 175, "to_x": 750, "to_y": 675}, step_idx=1
            )

    asyncio.run(run_drag())
    assert drag_calls == [(200.0, 200.0, 700.0, 700.0)]


def test_executor_includes_calibration_prompt_note_in_session_update() -> None:
    cal = MouseCalibration(
        coord_mode="norm1000",
        mean_err_before=42.0,
        mean_err_after=1.5,
        ok=True,
        reason="calibrated",
    )

    async def scenario() -> None:
        seen_instructions: list[str] = []

        async def handler(ws) -> None:
            async for raw in ws:
                event = json.loads(raw)
                if event.get("type") == "session.update":
                    seen_instructions.append(event["session"]["instructions"])
                elif event.get("type") == "conversation.item.create":
                    item = event.get("item") or {}
                    if item.get("type") == "message":
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.output_item.done",
                                    "item": {
                                        "type": "function_call",
                                        "call_id": "call_done",
                                        "name": "finish_task",
                                        "arguments": json.dumps({"answer": "ok"}),
                                    },
                                }
                            )
                        )
                        await ws.send(json.dumps({"type": "response.done"}))
                        return

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            ws_url = f"ws://127.0.0.1:{port}/v1/realtime"
            page = SimpleNamespace(screenshot=None)
            tabs = SimpleNamespace(page=page)

            async def emit(event: dict) -> None:
                pass

            async def confirm(*args, **kwargs) -> bool:
                return True

            executor = AsyncLLMExecutor(
                ws_url,
                "qwen4",
                tabs,  # type: ignore[arg-type]
                emit,
                confirm,
                ws_url=ws_url,
                calibration=cal,
            )
            executor.may_act.set()
            with patch("gateway.async_llm_executor.settings") as mock_settings:
                mock_settings.async_llm_pure_vision = True
                mock_settings.async_llm_vision = True
                mock_settings.async_llm_ws = ws_url
                mock_settings.async_llm_api_key_env = "AGENT_BRIDGE_API_KEY"
                mock_settings.max_steps = 5
                await executor.run("test task")

        assert len(seen_instructions) == 1
        assert cal.prompt_note() in seen_instructions[0]

    asyncio.run(scenario())


def test_warm_models_runs_or_skips_calibration() -> None:
    fake_cal = MouseCalibration(
        coord_mode="norm1000",
        mean_err_before=10.0,
        mean_err_after=10.0,
        ok=True,
        reason="aligned",
    )

    async def scenario() -> None:
        gateway = SimpleNamespace(tabs=SimpleNamespace(page=None))
        with (
            patch("gateway.config.settings") as mock_settings,
            patch(
                "gateway.async_llm_calibration.run_startup_calibration",
                new=AsyncMock(return_value=fake_cal),
            ) as mock_cal,
        ):
            mock_settings.agent_backend = "async_llm"
            mock_settings.async_llm_calibrate = True
            mock_settings.async_llm_vision = False
            mock_settings.async_llm_pure_vision = True
            mock_settings.async_llm_ws = "ws://127.0.0.1:18000/v1/realtime"
            report = await warm_models(gateway, "")
            mock_cal.assert_awaited_once_with(gateway)
            assert gateway.async_llm_calibration is fake_cal
            assert "async_llm calibration: ok" in report

        gateway2 = SimpleNamespace(tabs=SimpleNamespace(page=None))
        with patch("gateway.config.settings") as mock_settings:
            mock_settings.agent_backend = "async_llm"
            mock_settings.async_llm_calibrate = False
            mock_settings.async_llm_vision = False
            mock_settings.async_llm_pure_vision = True
            mock_settings.async_llm_ws = "ws://127.0.0.1:18000/v1/realtime"
            report2 = await warm_models(gateway2, "")
            assert report2 == "async_llm: skipped HTTP router/executor warm-up"

    asyncio.run(scenario())
