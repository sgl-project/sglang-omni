"""AsyncLLM / OpenAI GA Realtime executor adapter for SGLive.

Bridges SGLive's Gateway, floating bar, Voxt client, and native macOS/browser
``DesktopPage`` actuator to an ``sglang_omni.agent`` AsyncAgentCoordinator server
(for example Qwen4-SharedCache-Agent with MTP K=4 over ``/v1/realtime``).

Activated only when ``--agent-backend async_llm`` is set; the default SGLive
backend (``--agent-backend default``) remains completely unchanged.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import websockets
from gateway.async_llm_calibration import MouseCalibration, draw_coordinate_grid
from gateway.config import settings
from gateway.executor.executor import ActionPermission, Emit, StepMetric
from gateway.executor.tabs import Tabs

logger = logging.getLogger(__name__)

MAX_OBSERVE_CONTROLS = 45
DEFAULT_INSTRUCTIONS = (
    "You are a fast, precise macOS desktop agent controlling the user's real "
    "mouse, keyboard, and apps. Each user task and each action result already "
    "includes the latest compact live window snapshot (lines like "
    "`#3 button \"Save\" @(620,410)`), so DO NOT call observe redundantly unless "
    "nothing was provided or you need a fresh read after waiting. "
    "Use open_app(app_name='Stickies') to switch apps; "
    "click_element(element_id=3) for listed controls; "
    "click_point(x=..., y=...) for raw coordinates; "
    "type_text(text='...') to type into the focused field; "
    "press_key(key='n', modifiers=['cmd']) for shortcuts "
    "(always pass `key` as a string like 'a', 'n', 'Enter', and `modifiers` as a list like ['cmd']). "
    "Act decisively in minimal steps, and call finish_task(answer='...') immediately once complete."
)

PURE_VISION_INSTRUCTIONS = (
    "You are a fast, precise macOS desktop agent using PURE VISION and direct "
    "mouse/keyboard control (no accessibility tree). Every user message and "
    "every action result includes a fresh screenshot of the display with a "
    "labeled [0..1000] cyan coordinate grid (lines every 100 units along X and Y "
    "with labels on all four edges; (0, 0) = top-left, (1000, 1000) = bottom-right). "
    "IMPORTANT: Even though the image is rectangular, BOTH X and Y span [0..1000] "
    "(500 is the exact vertical middle, NOT pixel height). Always read the cyan "
    "axis labels on the nearest grid lines. "
    "MANDATORY TWO-STEP CLICK RULE: "
    "1) Read the grid lines to pick [x, y], and always call move(coordinate=[x, y]) "
    "FIRST to move the SGLive white pointer to your target. The next screenshot "
    "draws a bright RED crosshair ring + (x, y) label at the EXACT white pointer location. "
    "2) Inspect the red crosshair in that screenshot: if it is off-target, call "
    "move(coordinate=[new_x, new_y]) to adjust; ONLY when the red crosshair sits "
    "directly on the target, call click() (with no coordinate) to click the white "
    "pointer's exact position! "
    "Tools: open_app(app_name='Google Chrome'); move(coordinate=[x, y]); "
    "click(double=false) (clicks current white pointer position); "
    "drag(x=..., y=..., to_x=..., to_y=...); "
    "scroll(dy=500, coordinate=[500, 500]) (positive dy scrolls DOWN, negative UP; amount/direction also accepted); "
    "type_text(text='...') (newlines press Enter); "
    "press_key(key='n', modifiers=['cmd']) (key is string, modifiers is list); "
    "wait(seconds=0.5); finish_task(answer='...'). "
    "Act decisively and call finish_task immediately once the goal is complete."
)

PURE_VISION_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "open_app",
        "description": "Open or bring a macOS application to the front by name (e.g. 'Stickies', 'Calculator', 'Safari').",
        "parameters": {
            "type": "object",
            "properties": {"app_name": {"type": "string"}},
            "required": ["app_name"],
        },
    },
    {
        "type": "function",
        "name": "click",
        "description": "Move the mouse pointer to normalized screenshot coordinates and click. Pass coordinate=[x, y] in [0, 1000].",
        "parameters": {
            "type": "object",
            "properties": {
                "coordinate": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "double": {"type": "boolean"},
            },
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "move",
        "description": "Move the mouse pointer to normalized screenshot coordinates. Pass coordinate=[x, y] in [0, 1000].",
        "parameters": {
            "type": "object",
            "properties": {
                "coordinate": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "x": {"type": "integer"},
                "y": {"type": "integer"},
            },
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "drag",
        "description": "Drag the real mouse from (x, y) to (to_x, to_y) in [0, 1000] coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "to_x": {"type": "integer"},
                "to_y": {"type": "integer"},
            },
            "required": ["x", "y", "to_x", "to_y"],
        },
    },
    {
        "type": "function",
        "name": "scroll",
        "description": "Scroll vertically by dy pixels (positive down, negative up; amount and direction='down'|'up' also accepted). Optional coordinate=[x, y] in [0, 1000] (defaults to [500, 500]).",
        "parameters": {
            "type": "object",
            "properties": {
                "dy": {"type": "integer"},
                "amount": {"type": "integer"},
                "direction": {"type": "string", "enum": ["down", "up"]},
                "coordinate": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "x": {"type": "integer"},
                "y": {"type": "integer"},
            },
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "type_text",
        "description": "Type text directly with the keyboard (newlines press Enter).",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "type": "function",
        "name": "press_key",
        "description": "Press a key or keyboard shortcut (e.g. key='Enter', or key='n' with modifiers=['cmd']).",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "modifiers": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["key"],
        },
    },
    {
        "type": "function",
        "name": "wait",
        "description": "Wait briefly for animations/loading and take a fresh screenshot.",
        "parameters": {
            "type": "object",
            "properties": {"seconds": {"type": "number"}},
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "finish_task",
        "description": "Call when the user's request is finished with a short final summary.",
        "parameters": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        },
    },
]

DESKTOP_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "observe",
        "description": "Inspect the foreground macOS window and return indexed UI controls with screen coordinates.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "type": "function",
        "name": "open_app",
        "description": "Open or bring a macOS application to the front by name (e.g. 'Stickies', 'Calculator', 'Safari').",
        "parameters": {
            "type": "object",
            "properties": {"app_name": {"type": "string"}},
            "required": ["app_name"],
        },
    },
    {
        "type": "function",
        "name": "click_element",
        "description": "Click a UI control listed by the most recent observe call using its element id.",
        "parameters": {
            "type": "object",
            "properties": {
                "element_id": {"type": "integer"},
                "double": {"type": "boolean"},
            },
            "required": ["element_id"],
        },
    },
    {
        "type": "function",
        "name": "click_point",
        "description": "Move the real mouse pointer to (x, y) in display coordinates and click.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "double": {"type": "boolean"},
            },
            "required": ["x", "y"],
        },
    },
    {
        "type": "function",
        "name": "type_text",
        "description": "Type text into the currently focused field using the real keyboard.",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "type": "function",
        "name": "press_key",
        "description": "Press a key or keyboard shortcut (e.g. key='Enter', or key='n' with modifiers=['cmd']).",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "modifiers": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["key"],
        },
    },
    {
        "type": "function",
        "name": "scroll",
        "description": "Scroll vertically by dy pixels (positive scrolls down, negative scrolls up) at optional (x, y).",
        "parameters": {
            "type": "object",
            "properties": {
                "dy": {"type": "integer"},
                "x": {"type": "number"},
                "y": {"type": "number"},
            },
            "required": ["dy"],
        },
    },
    {
        "type": "function",
        "name": "drag",
        "description": "Drag the mouse from (x, y) to (to_x, to_y).",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "to_x": {"type": "number"},
                "to_y": {"type": "number"},
            },
            "required": ["x", "y", "to_x", "to_y"],
        },
    },
    {
        "type": "function",
        "name": "finish_task",
        "description": "Call when the user's request is finished with a short final summary.",
        "parameters": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        },
    },
]


def _format_key_combo(key: str, modifiers: list[str] | None) -> str:
    if not modifiers:
        return key
    mapping = {
        "cmd": "Meta",
        "command": "Meta",
        "meta": "Meta",
        "ctrl": "Control",
        "control": "Control",
        "alt": "Alt",
        "option": "Alt",
        "shift": "Shift",
    }
    norm = [mapping.get(m.lower(), m) for m in modifiers if m]
    return "+".join([*norm, key]) if norm else key


@dataclass
class AsyncLLMExecutor:
    """Drop-in replacement for SGLive's ``Executor`` backed by ``/v1/realtime``."""

    base_url: str
    model: str
    tabs: Tabs
    emit: Emit
    confirm: Callable[..., Awaitable[bool]]
    ask: Callable[[str], Awaitable[str]] | None = field(default=None, kw_only=True)
    accept_request: Callable[[], Awaitable[bool]] | None = field(
        default=None, kw_only=True
    )
    key_variable: str = field(default="AGENT_BRIDGE_API_KEY", kw_only=True)
    reasoning: str | None = field(default=None, kw_only=True)
    screen: Any = field(default=None, kw_only=True)
    http: Any = field(default=None, kw_only=True)
    ws_url: str = field(default="", kw_only=True)
    calibration: MouseCalibration | None = field(default=None, kw_only=True)
    claude: bool = field(default=False, init=False)

    clarifications: list[tuple[str, str]] = field(default_factory=list, init=False)
    stopped: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    may_act: ActionPermission = field(default_factory=ActionPermission, init=False)
    untyped_dictation: tuple[tuple[int, int], list[dict]] | None = field(
        default=None, init=False
    )
    metrics: list[StepMetric] = field(default_factory=list, init=False)
    table: list[dict] = field(default_factory=list, init=False)
    show_pen: Callable[[tuple[float, float]], None] | None = field(
        default=None, init=False
    )
    page_top: float = field(default=0, init=False)
    irreversible: list[dict] = field(default_factory=list, init=False)
    is_superseded: bool = field(default=False, init=False)
    approves_all: bool = field(default=False, init=False)
    click_count: tuple[int, int] | None = field(default=None, init=False)

    _last_target: Any = field(default=None, init=False)
    _last_controls: list[dict[str, Any]] = field(default_factory=list, init=False)
    _last_obs_id: str = field(default="", init=False)
    _last_norm_xy: tuple[float, float] | None = field(default=None, init=False)
    _pointer_confirmed_xy: tuple[float, float] | None = field(default=None, init=False)

    def _ws_endpoint(self) -> str:
        return self.ws_url or settings.async_llm_ws or self.base_url

    def _ws_headers(self) -> dict[str, str]:
        env_name = settings.async_llm_api_key_env or self.key_variable
        api_key = os.environ.get(env_name, "")
        if api_key:
            return {"Authorization": f"Bearer {api_key}"}
        return {}

    async def _still_ours(self) -> None:
        if self.stopped.is_set() or self.is_superseded:
            raise asyncio.CancelledError

    async def _observe_desktop(self) -> dict[str, Any]:
        page = self.tabs.page
        target = page.foreground()
        controls = await page.elements(target)
        self._last_target = target
        self._last_controls = list(controls)
        self._last_obs_id = uuid.uuid4().hex[:12]
        left, top, right, bottom = target.display
        lines: list[str] = []
        self.table = []
        kept: list[dict[str, Any]] = []
        for ctrl in controls:
            r_left, r_top, r_right, r_bottom = ctrl["rect"]
            w = r_right - r_left
            h = r_bottom - r_top
            if w <= 1 or h <= 1:
                continue
            role = str(ctrl.get("role", "")).strip()
            name = str(ctrl.get("name", "")).strip().replace("\n", " ")[:60]
            state = str(ctrl.get("state", "")).strip().replace("\n", " ")[:30]
            if not name and role not in ("field", "text", "checkbox", "radio", "dropdown"):
                continue
            idx = len(kept) + 1
            cx = round((r_left + r_right) / 2.0)
            cy = round((r_top + r_bottom) / 2.0)
            kept.append(ctrl)
            self.table.append(
                {
                    "id": idx,
                    "role": role,
                    "name": name,
                    "state": state,
                    "x": cx,
                    "y": cy,
                    "box": [round(r_left), round(r_top), round(r_right), round(r_bottom)],
                }
            )
            state_tag = f" [{state}]" if state else ""
            lines.append(f'#{idx} {role} "{name}" @({cx},{cy}){state_tag}')
            if idx >= MAX_OBSERVE_CONTROLS:
                break
        self._last_controls = kept
        header = (
            f"obs={self._last_obs_id} pid={target.pid} "
            f"screen={round(right - left)}x{round(bottom - top)} n={len(kept)}"
        )
        return {
            "snapshot": header + ("\n" + "\n".join(lines) if lines else "\n(no controls)"),
            "element_count": len(kept),
        }

    async def _safe_observe_snapshot(self, settle_s: float = 0.0) -> str:
        if settle_s > 0:
            await asyncio.sleep(settle_s)
        try:
            obs = await self._observe_desktop()
            return str(obs["snapshot"])
        except Exception as exc:
            return f"(observe unavailable: {exc})"

    async def _capture_image_data_url(self) -> str | None:
        if not (settings.async_llm_vision or settings.async_llm_pure_vision):
            return None
        shot_fn = getattr(self.tabs.page, "screenshot", None)
        if not callable(shot_fn):
            return None
        try:
            # IMPORTANT: DesktopPage.screenshot timeout is in MILLISECONDS (0 = default 2000ms + retries).
            raw = await shot_fn(type="jpeg", quality=60, timeout=0)
            if not raw:
                return None
            from PIL import Image, ImageDraw

            img = Image.open(io.BytesIO(raw)).convert("RGB")
            max_edge = 960
            w, h = img.size
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                img = img.resize(
                    (max(32, int(w * scale)), max(32, int(h * scale))),
                    Image.Resampling.LANCZOS,
                )
            if settings.async_llm_pure_vision:
                dw, dh = img.size
                draw_coordinate_grid(img)
                draw = ImageDraw.Draw(img)
                if self._last_norm_xy is not None:
                    cx = max(0, min(dw - 1, round(self._last_norm_xy[0] * dw / 1000.0)))
                    cy = max(0, min(dh - 1, round(self._last_norm_xy[1] * dh / 1000.0)))
                    r = 14
                    draw.ellipse(
                        (cx - r, cy - r, cx + r, cy + r), outline=(255, 0, 0), width=3
                    )
                    draw.line(
                        (cx - r - 6, cy, cx + r + 6, cy), fill=(255, 0, 0), width=2
                    )
                    draw.line(
                        (cx, cy - r - 6, cx, cy + r + 6), fill=(255, 0, 0), width=2
                    )
                    draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=(255, 255, 0))
                    lbl = f"({round(self._last_norm_xy[0])},{round(self._last_norm_xy[1])})"
                    lx = cx + r + 4 if cx + r + 68 < dw else max(2, cx - r - 68)
                    ly = max(2, min(dh - 16, cy - 7))
                    draw.rectangle((lx - 2, ly - 1, lx + 62, ly + 13), fill=(200, 0, 0))
                    draw.text((lx, ly), lbl, fill=(255, 255, 255))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=72)
            raw_jpg = buf.getvalue()
            b64 = base64.b64encode(raw_jpg).decode("ascii")
            print(
                f"[PureVision] screenshot OK {img.size[0]}x{img.size[1]} ({len(raw_jpg)} bytes, crosshair={self._last_norm_xy})",
                flush=True,
            )
            return f"data:image/jpeg;base64,{b64}"
        except Exception as exc:
            print(f"[AsyncLLMExecutor] screenshot skipped: {exc}", flush=True)
            logger.warning(f"[AsyncLLMExecutor] screenshot capture skipped: {exc}")
            return None

    def _to_target_coords(self, target: Any, x: float, y: float) -> tuple[int, int]:
        # DesktopPage.Target.point(x, y) expects integer coordinates in [0, 1000].
        left, top, right, bottom = target.display
        width = max(1.0, right - left)
        height = max(1.0, bottom - top)
        nx = round(max(0.0, min(1000.0, (x - left) * 1000.0 / width)))
        ny = round(max(0.0, min(1000.0, (y - top) * 1000.0 / height)))
        return int(nx), int(ny)

    def _apply_calibration(self, x: float, y: float) -> tuple[float, float]:
        if self.calibration is not None and self.calibration.ok:
            return self.calibration.to_norm(x, y)
        return float(x), float(y)

    def _parse_norm_xy(self, args: dict[str, Any]) -> tuple[float, float]:
        coord = args.get("coordinate")
        if isinstance(coord, (list, tuple)) and len(coord) >= 2:
            return self._apply_calibration(float(coord[0]), float(coord[1]))
        if "x" in args and "y" in args:
            return self._apply_calibration(float(args["x"]), float(args["y"]))
        raise ValueError(f"missing coordinate=[x, y] or x/y in args={args!r}")

    def _display_point_from_norm(self, target: Any, x: float, y: float) -> tuple[float, float]:
        left, top, right, bottom = target.display
        width = max(1.0, right - left)
        height = max(1.0, bottom - top)
        nx = max(0.0, min(1000.0, float(x)))
        ny = max(0.0, min(1000.0, float(y)))
        px = min(right - 1.0, left + nx * width / 1000.0)
        py = min(bottom - 1.0, top + ny * height / 1000.0)
        return px, py

    def _update_white_pointer(self, px: float, py: float) -> None:
        if self.show_pen is not None:
            self.show_pen((px, py))
        bar = getattr(self.tabs.page, "pointer_bar", None)
        if bar is not None:
            try:
                bar.send({"type": "pointer", "desktop_point": [float(px), float(py)]})
            except Exception:
                pass

    def _check_pure_input_guard(self, target: Any) -> None:
        if self.stopped.is_set() or self.is_superseded:
            raise asyncio.CancelledError
        monitor = getattr(self.tabs.page, "monitor", None)
        if monitor is not None and hasattr(target, "generation"):
            if target.generation != monitor.generation:
                raise RuntimeError("User took control; action cancelled")

    async def _execute_pure_vision_tool(
        self, name: str, args: dict[str, Any], step_idx: int
    ) -> tuple[dict[str, Any], str | None]:
        """Pure-vision direct CGEvent mouse + keyboard execution (zero AX tree)."""
        t0 = time.perf_counter()
        page = self.tabs.page
        action_desc: dict[str, Any] = {"action": name, **args}
        try:
            await self.may_act.wait()
            await self._still_ours()
            if name == "finish_task":
                return {"ok": True, "finished": True}, str(args.get("answer") or "Done.")
            if name == "open_app":
                app_name = str(args.get("app_name") or args.get("app") or "").strip()
                if not app_name:
                    return {"error": "missing app_name"}, None
                from gateway.desktop import macos

                await macos.open_app(app_name, self._still_ours)
                await asyncio.sleep(0.5)
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {"action": "open_app", "app": app_name},
                        "status": "succeeded",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                return {"ok": True, "app_name": app_name}, None
            if name == "wait":
                secs = max(0.1, min(5.0, float(args.get("seconds", 0.5))))
                await asyncio.sleep(secs)
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {"action": "wait", "seconds": secs},
                        "status": "succeeded",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                return {"ok": True, "waited_s": secs}, None

            from gateway.desktop import macos_input

            target = page.foreground()

            async def before_press() -> None:
                self._check_pure_input_guard(target)

            if name in ("click", "click_point"):
                has_explicit = "coordinate" in args or ("x" in args and "y" in args)
                if has_explicit:
                    nx, ny = self._parse_norm_xy(args)
                elif self._pointer_confirmed_xy is not None:
                    nx, ny = self._pointer_confirmed_xy
                else:
                    return {
                        "ok": False,
                        "error": "No pointer position yet. Call move(coordinate=[x, y]) first.",
                    }, None
                # Enforce two-step move -> confirm -> click at the exact SGLive white pointer.
                needs_confirm = self._pointer_confirmed_xy is None or (
                    has_explicit
                    and (
                        abs(nx - self._pointer_confirmed_xy[0]) > 15
                        or abs(ny - self._pointer_confirmed_xy[1]) > 15
                    )
                )
                if needs_confirm:
                    self._last_norm_xy = (nx, ny)
                    self._pointer_confirmed_xy = (nx, ny)
                    px, py = self._display_point_from_norm(target, nx, ny)
                    self._update_white_pointer(px, py)
                    print(
                        f"[PureVision] step={step_idx} move-before-click "
                        f"norm=[{round(nx)},{round(ny)}] -> px=({round(px)},{round(py)})",
                        flush=True,
                    )
                    self._check_pure_input_guard(target)
                    await macos_input.hover(px, py)
                    await asyncio.sleep(0.15)
                    await self.emit(
                        {
                            "type": "action",
                            "step": step_idx,
                            "action": {
                                "action": "move",
                                "x": int(round(nx)),
                                "y": int(round(ny)),
                                "px": round(px),
                                "py": round(py),
                            },
                            "desktop_point": [float(px), float(py)],
                            "status": "succeeded",
                            "model_ms": (time.perf_counter() - t0) * 1000,
                            "prompt_tokens": 0,
                        }
                    )
                    return {
                        "ok": True,
                        "moved_only": True,
                        "pointer_norm": [round(nx), round(ny)],
                        "message": (
                            "Moved white pointer to target first (not clicked yet). "
                            "Verify the red crosshair in the screenshot covers your target, "
                            "then call click() to confirm, or move(coordinate=[...]) to adjust."
                        ),
                    }, None
                # Click at the exact confirmed white pointer position.
                nx, ny = self._pointer_confirmed_xy
                self._last_norm_xy = (nx, ny)
                px, py = self._display_point_from_norm(target, nx, ny)
                self._update_white_pointer(px, py)
                double = bool(args.get("double", False))
                print(
                    f"[PureVision] step={step_idx} {'double_click' if double else 'click'} "
                    f"norm=[{round(nx)},{round(ny)}] -> px=({round(px)},{round(py)})",
                    flush=True,
                )
                await macos_input.click(px, py, double, before_press, 0)
                await asyncio.sleep(0.22)
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {
                            "action": "double_click" if double else "click",
                            "x": int(round(nx)),
                            "y": int(round(ny)),
                            "px": round(px),
                            "py": round(py),
                            "method": "pure_pointer",
                        },
                        "desktop_point": [float(px), float(py)],
                        "status": "succeeded",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                return {
                    "ok": True,
                    "clicked_norm": [round(nx), round(ny)],
                    "clicked_at": [round(px), round(py)],
                }, None
            if name == "move":
                nx, ny = self._parse_norm_xy(args)
                self._last_norm_xy = (nx, ny)
                self._pointer_confirmed_xy = (nx, ny)
                px, py = self._display_point_from_norm(target, nx, ny)
                self._update_white_pointer(px, py)
                print(
                    f"[PureVision] step={step_idx} move "
                    f"norm=[{round(nx)},{round(ny)}] -> px=({round(px)},{round(py)})",
                    flush=True,
                )
                self._check_pure_input_guard(target)
                await macos_input.hover(px, py)
                await asyncio.sleep(0.12)
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {
                            "action": "move",
                            "x": int(round(nx)),
                            "y": int(round(ny)),
                            "px": round(px),
                            "py": round(py),
                        },
                        "desktop_point": [float(px), float(py)],
                        "status": "succeeded",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                return {
                    "ok": True,
                    "pointer_norm": [round(nx), round(ny)],
                    "moved_to": [round(px), round(py)],
                    "hint": "Check the red crosshair in the screenshot; call click() if aligned.",
                }, None
            if name == "drag":
                cx0, cy0 = self._apply_calibration(args["x"], args["y"])
                cx1, cy1 = self._apply_calibration(args["to_x"], args["to_y"])
                sx, sy = self._display_point_from_norm(target, cx0, cy0)
                ex, ey = self._display_point_from_norm(target, cx1, cy1)
                self._update_white_pointer(ex, ey)
                await macos_input.drag(sx, sy, ex, ey, before_press)
                await asyncio.sleep(0.2)
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": action_desc,
                        "desktop_point": [float(sx), float(sy)],
                        "desktop_end_point": [float(ex), float(ey)],
                        "status": "succeeded",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                return {"ok": True}, None
            if name == "scroll":
                raw_dy = args.get("dy")
                if raw_dy is None:
                    raw_dy = args.get("amount", 500)
                dy = int(raw_dy)
                direction = str(args.get("direction", "")).strip().lower()
                if direction == "up" and dy > 0:
                    dy = -dy
                elif direction == "down" and dy < 0:
                    dy = -dy
                if "coordinate" in args or ("x" in args and "y" in args):
                    nx, ny = self._parse_norm_xy(args)
                else:
                    nx, ny = 500.0, 500.0
                self._last_norm_xy = (nx, ny)
                self._pointer_confirmed_xy = (nx, ny)
                px, py = self._display_point_from_norm(target, nx, ny)
                self._update_white_pointer(px, py)
                self._check_pure_input_guard(target)
                await macos_input.hover(px, py)
                ticks = max(4, min(12, max(1, abs(dy)) // 60))
                step_px = int(round(dy / ticks)) if ticks > 0 else dy
                if step_px == 0 and dy != 0:
                    step_px = 1 if dy > 0 else -1
                for _ in range(ticks):
                    self._check_pure_input_guard(target)
                    macos_input.scroll(step_px)
                    await asyncio.sleep(0.025)
                print(
                    f"[PureVision] step={step_idx} scroll dy={dy} ticks={ticks} "
                    f"at px=({round(px)},{round(py)})",
                    flush=True,
                )
                await asyncio.sleep(0.2)
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {
                            "action": "scroll",
                            "dy": dy,
                            "x": int(round(nx)),
                            "y": int(round(ny)),
                        },
                        "desktop_point": [float(px), float(py)],
                        "status": "succeeded",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                return {"ok": True, "dy": dy, "ticks": ticks}, None
            if name == "type_text":
                text = str(args.get("text", "")).replace("\r\n", "\n").replace("\r", "\n")
                parts = text.split("\n")
                for idx, chunk in enumerate(parts):
                    if chunk:
                        await macos_input.type_characters(
                            chunk, lambda: self._check_pure_input_guard(target)
                        )
                    if idx + 1 < len(parts):
                        self._check_pure_input_guard(target)
                        macos_input.keypress("Enter")
                        await asyncio.sleep(0.05)
                await asyncio.sleep(0.15)
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {"action": "type", "text": text[:60]},
                        "status": "succeeded",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                return {"ok": True, "typed_len": len(text)}, None
            if name == "press_key":
                key = str(args.get("key", ""))
                mods = args.get("modifiers")
                combo = _format_key_combo(
                    key, [str(m) for m in mods] if isinstance(mods, list) else None
                )
                self._check_pure_input_guard(target)
                macos_input.keypress(combo)
                await asyncio.sleep(0.2)
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {"action": "press_key", "key": combo},
                        "status": "succeeded",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                return {"ok": True, "key": combo}, None
            return {"error": f"unsupported pure-vision tool {name!r}"}, None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"[AsyncLLMExecutor] pure-vision tool {name} failed: {exc}")
            await self.emit(
                {
                    "type": "action",
                    "step": step_idx,
                    "action": action_desc,
                    "status": "failed",
                    "message": str(exc)[:160],
                    "model_ms": (time.perf_counter() - t0) * 1000,
                    "prompt_tokens": 0,
                }
            )
            return {"error": str(exc)[:240]}, None

    async def _execute_tool(
        self, name: str, args: dict[str, Any], step_idx: int
    ) -> tuple[dict[str, Any], str | None]:
        """Execute one committed tool call on the live Mac desktop.

        Returns ``(tool_output_dict, finished_answer_or_None)``.
        """
        if settings.async_llm_pure_vision:
            return await self._execute_pure_vision_tool(name, args, step_idx)
        t0 = time.perf_counter()
        page = self.tabs.page
        action_desc: dict[str, Any] = {"action": name, **args}
        try:
            await self.may_act.wait()
            await self._still_ours()
            if name == "observe":
                obs = await self._observe_desktop()
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {"action": "observe", "elements": obs["element_count"]},
                        "status": "ok",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                return obs, None
            if name == "open_app":
                app_name = str(args.get("app_name") or args.get("app") or "").strip()
                if not app_name:
                    return {"error": "missing app_name"}, None
                from gateway.desktop import macos

                await macos.open_app(app_name, self._still_ours)
                await asyncio.sleep(0.35)
                snap = await self._safe_observe_snapshot()
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {"action": "open_app", "app": app_name},
                        "status": "ok",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                return {"ok": True, "app_name": app_name, "screen": snap}, None
            if name == "click_element":
                el_id = int(args.get("element_id", 0))
                if self._last_target is None or not (
                    1 <= el_id <= len(self._last_controls)
                ):
                    return {"error": f"unknown element_id {el_id}; call observe first"}, None
                ctrl = self._last_controls[el_id - 1]
                r_left, r_top, r_right, r_bottom = ctrl["rect"]
                cx, cy = (r_left + r_right) / 2.0, (r_top + r_bottom) / 2.0
                target = page.foreground()
                nx, ny = self._to_target_coords(target, cx, cy)
                double = bool(args.get("double", False))
                act_kind = "double_click" if double else "click"
                method = "accessibility"
                try:
                    res = await page.act(
                        target,
                        {"action": act_kind, "x": nx, "y": ny},
                        control=ctrl,
                        listed_controls=self._last_controls,
                        may_act=self.may_act,
                        stopped=self.stopped,
                    )
                    if isinstance(res, dict) and res.get("execution_method"):
                        method = str(res["execution_method"])
                except Exception as ax_exc:
                    if "covered by" not in str(ax_exc).lower():
                        raise
                    print(
                        f"[AsyncLLMExecutor] AX hit-test blocked ({ax_exc}); falling back to direct pointer click at ({round(cx)}, {round(cy)})",
                        flush=True,
                    )
                    await page.act(
                        target,
                        {"action": act_kind, "x": nx, "y": ny},
                        may_act=self.may_act,
                        stopped=self.stopped,
                    )
                    method = "pointer_fallback"
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {
                            "action": act_kind,
                            "element_id": el_id,
                            "name": ctrl.get("name", ""),
                            "method": method,
                        },
                        "status": "ok",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                snap = await self._safe_observe_snapshot(settle_s=0.18)
                return {
                    "ok": True,
                    "clicked": ctrl.get("name", ""),
                    "method": method,
                    "screen": snap,
                }, None
            if name == "click_point":
                target = page.foreground()
                x = float(args["x"])
                y = float(args["y"])
                nx, ny = self._to_target_coords(target, x, y)
                double = bool(args.get("double", False))
                act_kind = "double_click" if double else "click"
                await page.act(
                    target,
                    {"action": act_kind, "x": nx, "y": ny},
                    may_act=self.may_act,
                    stopped=self.stopped,
                )
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {"action": act_kind, "x": x, "y": y},
                        "status": "ok",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                snap = await self._safe_observe_snapshot(settle_s=0.18)
                return {"ok": True, "x": x, "y": y, "screen": snap}, None
            if name == "type_text":
                text = str(args.get("text", ""))
                target = page.foreground()
                focus = page.focus(target)
                await page.act(
                    target,
                    {"action": "type", "text": text},
                    may_act=self.may_act,
                    stopped=self.stopped,
                    expected_text_focus=focus,
                )
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {"action": "type", "text": text[:60]},
                        "status": "ok",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                snap = await self._safe_observe_snapshot(settle_s=0.12)
                return {"ok": True, "typed_len": len(text), "screen": snap}, None
            if name == "press_key":
                key = str(args.get("key", ""))
                mods = args.get("modifiers")
                combo = _format_key_combo(
                    key, [str(m) for m in mods] if isinstance(mods, list) else None
                )
                target = page.foreground()
                await page.act(
                    target,
                    {"action": "press_key", "key": combo},
                    may_act=self.may_act,
                    stopped=self.stopped,
                )
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": {"action": "press_key", "key": combo},
                        "status": "ok",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                snap = await self._safe_observe_snapshot(settle_s=0.18)
                return {"ok": True, "key": combo, "screen": snap}, None
            if name == "scroll":
                target = page.foreground()
                payload: dict[str, Any] = {"action": "scroll", "dy": int(args["dy"])}
                if "x" in args and "y" in args:
                    nx, ny = self._to_target_coords(
                        target, float(args["x"]), float(args["y"])
                    )
                    payload["x"], payload["y"] = nx, ny
                await page.act(
                    target, payload, may_act=self.may_act, stopped=self.stopped
                )
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": payload,
                        "status": "ok",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                snap = await self._safe_observe_snapshot(settle_s=0.15)
                return {"ok": True, "dy": int(args["dy"]), "screen": snap}, None
            if name == "drag":
                target = page.foreground()
                nx, ny = self._to_target_coords(
                    target, float(args["x"]), float(args["y"])
                )
                tx, ty = self._to_target_coords(
                    target, float(args["to_x"]), float(args["to_y"])
                )
                await page.act(
                    target,
                    {"action": "drag", "x": nx, "y": ny, "to_x": tx, "to_y": ty},
                    may_act=self.may_act,
                    stopped=self.stopped,
                )
                await self.emit(
                    {
                        "type": "action",
                        "step": step_idx,
                        "action": action_desc,
                        "status": "ok",
                        "model_ms": (time.perf_counter() - t0) * 1000,
                        "prompt_tokens": 0,
                    }
                )
                snap = await self._safe_observe_snapshot(settle_s=0.18)
                return {"ok": True, "screen": snap}, None
            if name == "finish_task":
                answer = str(args.get("answer") or "Done.")
                return {"ok": True, "finished": True}, answer
            return {"error": f"unsupported tool {name!r}"}, None
        except asyncio.CancelledError:
            try:
                if "ws" in locals() and ws is not None:
                    await ws.send(json.dumps({"type": "response.cancel"}))
            except Exception:
                pass
            raise
        except Exception as exc:
            logger.warning(f"[AsyncLLMExecutor] tool {name} failed: {exc}")
            await self.emit(
                {
                    "type": "action",
                    "step": step_idx,
                    "action": action_desc,
                    "status": "failed",
                    "message": str(exc)[:160],
                    "model_ms": (time.perf_counter() - t0) * 1000,
                    "prompt_tokens": 0,
                }
            )
            return {"error": str(exc)[:240]}, None

    async def run(self, task: str) -> str | None:
        ws_url = self._ws_endpoint()
        headers = self._ws_headers()
        step_idx = 0
        answer: str | None = None
        logger.info(f"[AsyncLLMExecutor] connecting {ws_url} task={task!r}")
        await self.emit({"type": "phase", "phase": "acting"})
        try:
            async with websockets.connect(
                ws_url,
                additional_headers=headers if headers else None,
                max_size=16 * 1024 * 1024,
            ) as ws:
                pure_vision = bool(settings.async_llm_pure_vision)
                instructions = (
                    PURE_VISION_INSTRUCTIONS if pure_vision else DEFAULT_INSTRUCTIONS
                )
                if (
                    pure_vision
                    and self.calibration is not None
                    and self.calibration.ok
                ):
                    note = self.calibration.prompt_note()
                    if note:
                        instructions = f"{instructions}\n{note}"
                await ws.send(
                    json.dumps(
                        {
                            "type": "session.update",
                            "session": {
                                "type": "realtime",
                                "instructions": instructions,
                                "tools": (
                                    PURE_VISION_TOOLS
                                    if pure_vision
                                    else DESKTOP_TOOLS
                                ),
                                "tool_choice": "auto",
                            },
                        }
                    )
                )
                if pure_vision:
                    initial_prompt = (
                        f"{task}\n\n[Pure Vision Mode] Use the attached screenshot. "
                        "Coordinates (x, y) are in [0, 1000]."
                    )
                else:
                    initial_snap = await self._safe_observe_snapshot()
                    initial_prompt = f"{task}\n\n[Current Screen]\n{initial_snap}"
                user_content: list[dict[str, Any]] = [
                    {"type": "input_text", "text": initial_prompt}
                ]
                init_img = await self._capture_image_data_url()
                if init_img is not None:
                    print(
                        f"[AsyncLLMExecutor] attached initial screenshot ({len(init_img)} chars)",
                        flush=True,
                    )
                    user_content.append(
                        {"type": "input_image", "image_url": init_img}
                    )
                await ws.send(
                    json.dumps(
                        {
                            "type": "conversation.item.create",
                            "item": {
                                "type": "message",
                                "role": "user",
                                "content": user_content,
                            },
                        }
                    )
                )
                # OpenAIRealtimeSessionHandler auto-starts a response when a
                # user message item is created, so do NOT send a duplicate response.create here.

                pending_calls: list[tuple[str, str, dict[str, Any]]] = []
                text_buf: list[str] = []
                empty_nudges = 0
                while not self.stopped.is_set() and not self.is_superseded:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=0.2)
                    except asyncio.TimeoutError:
                        continue
                    event = json.loads(raw)
                    etype = event.get("type", "")
                    if etype in ("response.output_text.delta", "response.text.delta"):
                        delta = str(event.get("delta", ""))
                        if delta:
                            text_buf.append(delta)
                    elif etype == "response.output_item.done":
                        item = event.get("item") or {}
                        if item.get("type") == "function_call":
                            call_id = str(item.get("call_id") or "")
                            fn_name = str(item.get("name") or "")
                            raw_args = item.get("arguments") or "{}"
                            try:
                                parsed_args = (
                                    json.loads(raw_args)
                                    if isinstance(raw_args, str)
                                    else dict(raw_args)
                                )
                            except json.JSONDecodeError:
                                parsed_args = {}
                            if not isinstance(parsed_args, dict):
                                parsed_args = {}
                            pending_calls.append((call_id, fn_name, parsed_args))
                    elif etype == "response.done":
                        if text_buf:
                            msg = "".join(text_buf).strip()
                            text_buf.clear()
                            if msg:
                                await self.emit(
                                    {
                                        "type": "assistant_message",
                                        "kind": "progress",
                                        "text": msg,
                                    }
                                )
                        if not pending_calls:
                            if pure_vision and empty_nudges < 2:
                                empty_nudges += 1
                                nudge_content: list[dict[str, Any]] = [
                                    {
                                        "type": "input_text",
                                        "text": (
                                            "Do not stop with plain text. Look at the latest "
                                            "screenshot and issue the next tool call (e.g. click, "
                                            "type_text, press_key, scroll), or call finish_task(answer=...) "
                                            "if the entire task is done."
                                        ),
                                    }
                                ]
                                nudge_img = await self._capture_image_data_url()
                                if nudge_img is not None:
                                    nudge_content.append(
                                        {"type": "input_image", "image_url": nudge_img}
                                    )
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "conversation.item.create",
                                            "item": {
                                                "type": "message",
                                                "role": "user",
                                                "content": nudge_content,
                                            },
                                        }
                                    )
                                )
                                continue
                            break
                        empty_nudges = 0
                        calls_to_run = pending_calls
                        pending_calls = []
                        for call_id, fn_name, fn_args in calls_to_run:
                            step_idx += 1
                            if step_idx > settings.max_steps:
                                answer = f"Stopped after {settings.max_steps} steps."
                                break
                            result, done_answer = await self._execute_tool(
                                fn_name, fn_args, step_idx
                            )
                            out_item: dict[str, Any] = {
                                "type": "function_call_output",
                                "call_id": call_id,
                                "output": json.dumps(result, ensure_ascii=False),
                            }
                            if done_answer is None and fn_name != "finish_task":
                                step_img = await self._capture_image_data_url()
                                if step_img is not None:
                                    out_item["image_url"] = step_img
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "conversation.item.create",
                                        "item": out_item,
                                    }
                                )
                            )
                            if done_answer is not None:
                                answer = done_answer
                                break
                        if answer is not None:
                            break
                        await ws.send(json.dumps({"type": "response.create"}))
                    elif etype == "error":
                        err_msg = str(
                            (event.get("error") or {}).get("message") or event
                        )
                        logger.warning(f"[AsyncLLMExecutor] server error: {err_msg}")
                        await self.emit(
                            {
                                "type": "done",
                                "status": "failed",
                                "answer": f"AsyncLLM error: {err_msg}",
                            }
                        )
                        return err_msg
                if self.stopped.is_set() or self.is_superseded:
                    try:
                        await ws.send(json.dumps({"type": "response.cancel"}))
                    except Exception:
                        pass
                    return None
        except asyncio.CancelledError:
            try:
                if "ws" in locals() and ws is not None:
                    await ws.send(json.dumps({"type": "response.cancel"}))
            except Exception:
                pass
            raise
        except Exception as exc:
            logger.exception("[AsyncLLMExecutor] connection failed")
            await self.emit(
                {
                    "type": "done",
                    "status": "failed",
                    "answer": f"AsyncLLM connection failed: {exc}",
                }
            )
            return str(exc)

        final_answer = answer or "Done."
        await self.emit(
            {"type": "done", "status": "completed", "answer": final_answer}
        )
        return final_answer
