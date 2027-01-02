"""Startup mouse/coordinate calibration handshake for AsyncLLM pure-vision mode.

When SGLive starts with ``--agent-backend async_llm`` and vision/pure-vision
enabled, it captures a desktop screenshot (or falls back to a synthetic canvas
matching the display aspect ratio), overlays the exact ``[0..1000]`` cyan grid
used at runtime plus a high-contrast target bullseye at known ground-truth
coordinates, and asks the remote Qwen4 ``/v1/realtime`` server to emit a mouse
tool call (``move`` / ``click``) pointing at each target.

From the returned coordinates, SGLive detects whether the model outputs
normalized ``[0..1000]`` coordinates, resized ``image_px``, or ``display_px``,
fits a bounded per-axis affine correction if needed, and applies it to every
subsequent mouse action.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any

import websockets
from gateway.config import settings
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)

CALIBRATION_TARGETS: tuple[tuple[int, int], ...] = (
    (200, 220),
    (500, 500),
    (800, 780),
)
MAX_IMAGE_EDGE = 960
DEFAULT_IMG_SIZE: tuple[int, int] = (960, 600)
DEFAULT_DISPLAY_SIZE: tuple[float, float] = (1440.0, 900.0)

CALIBRATION_INSTRUCTIONS = (
    "You are performing a quick mouse coordinate calibration handshake. "
    "The attached screenshot has a cyan [0..1000] coordinate grid (lines every "
    "100 units with labels along all four edges; (0, 0) = top-left, "
    "(1000, 1000) = bottom-right) and ONE bright magenta bullseye marked TARGET. "
    "IMPORTANT: Even though the image is rectangular, BOTH X and Y span [0..1000] "
    "(500 is the exact vertical middle, NOT pixel height). Read the cyan horizontal "
    "label for Y and vertical label for X, then call move(coordinate=[x, y]) pointing "
    "to the exact center of the TARGET bullseye. Output ONLY the tool call; do not reply with plain text."
)

CALIBRATION_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "move",
        "description": (
            "Move the mouse pointer to normalized screenshot coordinates. "
            "Pass coordinate=[x, y] in [0, 1000]."
        ),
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
        "name": "click",
        "description": (
            "Move the mouse pointer to normalized screenshot coordinates and click. "
            "Pass coordinate=[x, y] in [0, 1000]."
        ),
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
]


def draw_coordinate_grid(img: Image.Image) -> None:
    """Draw a high-contrast [0..1000] cyan grid with labels on all four edges."""
    dw, dh = img.size
    draw = ImageDraw.Draw(img)
    for g in range(100, 1000, 100):
        gx = max(0, min(dw - 1, round(g * dw / 1000.0)))
        gy = max(0, min(dh - 1, round(g * dh / 1000.0)))
        draw.line((gx, 0, gx, dh - 1), fill=(0, 255, 255), width=2)
        draw.line((0, gy, dw - 1, gy), fill=(0, 255, 255), width=2)
        tag = str(g)
        # Top and bottom X-axis labels centered on gx
        draw.rectangle((gx - 14, 1, gx + 15, 16), fill=(0, 0, 0))
        draw.text((gx - 11, 2), tag, fill=(0, 255, 255))
        draw.rectangle((gx - 14, dh - 17, gx + 15, dh - 2), fill=(0, 0, 0))
        draw.text((gx - 11, dh - 15), tag, fill=(0, 255, 255))
        # Left and right Y-axis labels centered on gy
        draw.rectangle((1, gy - 8, 30, gy + 7), fill=(0, 0, 0))
        draw.text((3, gy - 6), tag, fill=(0, 255, 255))
        draw.rectangle((dw - 31, gy - 8, dw - 2, gy + 7), fill=(0, 0, 0))
        draw.text((dw - 29, gy - 6), tag, fill=(0, 255, 255))


def _resize_to_max_edge(img: Image.Image, max_edge: int = MAX_IMAGE_EDGE) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_edge:
        scale = max_edge / float(max(w, h))
        rgb = rgb.resize(
            (max(32, int(w * scale)), max(32, int(h * scale))),
            Image.Resampling.LANCZOS,
        )
    return rgb


def render_calibration_image(
    base_img: Image.Image,
    target_xy: tuple[int, int],
    label: str = "TARGET",
) -> tuple[str, tuple[int, int]]:
    """Render a calibration JPEG data URL with grid + high-contrast bullseye.

    Intentionally does NOT print numeric coordinates on the badge so the model
    must localize the target visually instead of reading the answer.
    """
    img = _resize_to_max_edge(base_img)
    dw, dh = img.size
    draw_coordinate_grid(img)
    draw = ImageDraw.Draw(img)

    tx = max(0, min(dw - 1, round(target_xy[0] * dw / 1000.0)))
    ty = max(0, min(dh - 1, round(target_xy[1] * dh / 1000.0)))

    outer_r = 18
    inner_r = 8
    dot_r = 3
    draw.ellipse(
        (tx - outer_r, ty - outer_r, tx + outer_r, ty + outer_r),
        outline=(255, 0, 200),
        width=3,
    )
    draw.ellipse(
        (tx - inner_r, ty - inner_r, tx + inner_r, ty + inner_r),
        outline=(255, 255, 0),
        width=2,
    )
    draw.line((tx - outer_r - 8, ty, tx + outer_r + 8, ty), fill=(255, 0, 200), width=2)
    draw.line((tx, ty - outer_r - 8, tx, ty + outer_r + 8), fill=(255, 0, 200), width=2)
    draw.ellipse(
        (tx - dot_r, ty - dot_r, tx + dot_r, ty + dot_r),
        fill=(255, 255, 255),
        outline=(255, 0, 0),
    )

    badge_w = max(48, len(label) * 7 + 8)
    lx = tx + outer_r + 6 if tx + outer_r + 6 + badge_w < dw else max(2, tx - outer_r - 6 - badge_w)
    ly = max(2, min(dh - 18, ty - 8))
    draw.rectangle((lx, ly, lx + badge_w, ly + 15), fill=(200, 0, 140))
    draw.text((lx + 4, ly + 2), label, fill=(255, 255, 255))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=72)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", img.size


@dataclass(frozen=True)
class CalibrationSample:
    target_x: float
    target_y: float
    raw_x: float
    raw_y: float
    tool_name: str
    latency_ms: float


def _convert_mode(
    raw_x: float,
    raw_y: float,
    coord_mode: str,
    img_size: tuple[int, int],
    display_size: tuple[float, float],
) -> tuple[float, float]:
    if coord_mode == "image_px":
        return (
            raw_x * 1000.0 / max(1, img_size[0]),
            raw_y * 1000.0 / max(1, img_size[1]),
        )
    if coord_mode == "display_px":
        return (
            raw_x * 1000.0 / max(1.0, display_size[0]),
            raw_y * 1000.0 / max(1.0, display_size[1]),
        )
    return float(raw_x), float(raw_y)


def _clamp_norm(x: float, y: float) -> tuple[float, float]:
    return (
        max(0.0, min(1000.0, float(x))),
        max(0.0, min(1000.0, float(y))),
    )


def _fit_1d_affine(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var < 1e-3:
        return 1.0, my - mx
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    scale = cov / var
    offset = my - scale * mx
    return scale, offset


@dataclass
class MouseCalibration:
    coord_mode: str = "norm1000"
    img_size: tuple[int, int] = DEFAULT_IMG_SIZE
    display_size: tuple[float, float] = DEFAULT_DISPLAY_SIZE
    scale_x: float = 1.0
    offset_x: float = 0.0
    scale_y: float = 1.0
    offset_y: float = 0.0
    mean_err_before: float = 0.0
    mean_err_after: float = 0.0
    samples: list[CalibrationSample] = field(default_factory=list)
    ok: bool = False
    reason: str = ""
    elapsed_s: float = 0.0

    def to_norm(self, raw_x: float, raw_y: float) -> tuple[float, float]:
        if not self.ok:
            return _clamp_norm(raw_x, raw_y)
        bx, by = _convert_mode(
            raw_x, raw_y, self.coord_mode, self.img_size, self.display_size
        )
        nx = bx * self.scale_x + self.offset_x
        ny = by * self.scale_y + self.offset_y
        return _clamp_norm(nx, ny)

    def prompt_note(self) -> str:
        if not self.ok:
            return ""
        return (
            f"[Calibration] Startup handshake verified mode={self.coord_mode} "
            f"(err {self.mean_err_before:.1f}->{self.mean_err_after:.1f} in [0..1000]); "
            "continue outputting [x, y] on the cyan grid."
        )

    def summary_line(self) -> str:
        if self.ok:
            return (
                f"async_llm calibration: ok mode={self.coord_mode} "
                f"err={self.mean_err_before:.1f}->{self.mean_err_after:.1f} "
                f"scale=({self.scale_x:.2f},{self.scale_y:.2f}) "
                f"off=({self.offset_x:+.1f},{self.offset_y:+.1f}) "
                f"({len(self.samples)} probes, {self.elapsed_s:.1f}s)"
            )
        return f"async_llm calibration: fallback ({self.reason})"


def _mean_euclidean_error(
    pairs: list[tuple[float, float, float, float]],
) -> float:
    if not pairs:
        return 0.0
    return sum(math.hypot(px - tx, py - ty) for tx, ty, px, py in pairs) / len(pairs)


def fit_calibration(
    samples: list[CalibrationSample],
    img_size: tuple[int, int] = DEFAULT_IMG_SIZE,
    display_size: tuple[float, float] = DEFAULT_DISPLAY_SIZE,
    elapsed_s: float = 0.0,
) -> MouseCalibration:
    """Detect coordinate space and fit a bounded per-axis affine calibration."""
    if len(samples) < 2:
        return MouseCalibration(
            img_size=img_size,
            display_size=display_size,
            samples=list(samples),
            ok=False,
            reason=f"insufficient samples ({len(samples)})",
            elapsed_s=elapsed_s,
        )

    best_mode = "norm1000"
    best_err = float("inf")
    best_base: list[tuple[float, float]] = []

    for mode in ("norm1000", "image_px", "display_px"):
        base_pts = [
            _convert_mode(s.raw_x, s.raw_y, mode, img_size, display_size)
            for s in samples
        ]
        err = _mean_euclidean_error(
            [
                (s.target_x, s.target_y, *_clamp_norm(bx, by))
                for s, (bx, by) in zip(samples, base_pts)
            ]
        )
        if err < best_err:
            best_err = err
            best_mode = mode
            best_base = base_pts

    if best_err <= 15.0:
        return MouseCalibration(
            coord_mode=best_mode,
            img_size=img_size,
            display_size=display_size,
            scale_x=1.0,
            offset_x=0.0,
            scale_y=1.0,
            offset_y=0.0,
            mean_err_before=best_err,
            mean_err_after=best_err,
            samples=list(samples),
            ok=True,
            reason="aligned",
            elapsed_s=elapsed_s,
        )

    per_pt_errs = sorted(
        math.hypot(
            _clamp_norm(bx, by)[0] - s.target_x,
            _clamp_norm(bx, by)[1] - s.target_y,
        )
        for s, (bx, by) in zip(samples, best_base)
    )
    median_err_before = per_pt_errs[len(per_pt_errs) // 2]
    if median_err_before <= 25.0:
        return MouseCalibration(
            coord_mode=best_mode,
            img_size=img_size,
            display_size=display_size,
            scale_x=1.0,
            offset_x=0.0,
            scale_y=1.0,
            offset_y=0.0,
            mean_err_before=best_err,
            mean_err_after=best_err,
            samples=list(samples),
            ok=True,
            reason="aligned_median",
            elapsed_s=elapsed_s,
        )

    base_xs = [p[0] for p in best_base]
    base_ys = [p[1] for p in best_base]
    tgt_xs = [s.target_x for s in samples]
    tgt_ys = [s.target_y for s in samples]

    scale_x, offset_x = _fit_1d_affine(base_xs, tgt_xs)
    scale_y, offset_y = _fit_1d_affine(base_ys, tgt_ys)

    mapped = [
        (
            s.target_x,
            s.target_y,
            *_clamp_norm(bx * scale_x + offset_x, by * scale_y + offset_y),
        )
        for s, (bx, by) in zip(samples, best_base)
    ]
    err_after = _mean_euclidean_error(mapped)

    sane = (
        0.5 <= scale_x <= 2.0
        and 0.5 <= scale_y <= 2.0
        and abs(offset_x) <= 250.0
        and abs(offset_y) <= 250.0
        and err_after < 0.6 * best_err
        and err_after <= 120.0
    )
    if sane:
        return MouseCalibration(
            coord_mode=best_mode,
            img_size=img_size,
            display_size=display_size,
            scale_x=scale_x,
            offset_x=offset_x,
            scale_y=scale_y,
            offset_y=offset_y,
            mean_err_before=best_err,
            mean_err_after=err_after,
            samples=list(samples),
            ok=True,
            reason="calibrated",
            elapsed_s=elapsed_s,
        )

    if best_err <= 120.0:
        return MouseCalibration(
            coord_mode=best_mode,
            img_size=img_size,
            display_size=display_size,
            scale_x=1.0,
            offset_x=0.0,
            scale_y=1.0,
            offset_y=0.0,
            mean_err_before=best_err,
            mean_err_after=best_err,
            samples=list(samples),
            ok=True,
            reason="mode_only",
            elapsed_s=elapsed_s,
        )

    return MouseCalibration(
        coord_mode="norm1000",
        img_size=img_size,
        display_size=display_size,
        scale_x=1.0,
        offset_x=0.0,
        scale_y=1.0,
        offset_y=0.0,
        mean_err_before=best_err,
        mean_err_after=best_err,
        samples=list(samples),
        ok=False,
        reason=f"fit rejected (err={best_err:.1f}->{err_after:.1f})",
        elapsed_s=elapsed_s,
    )


def _extract_xy_from_args(args: dict[str, Any]) -> tuple[float, float] | None:
    coord = args.get("coordinate")
    if isinstance(coord, (list, tuple)) and len(coord) >= 2:
        try:
            return float(coord[0]), float(coord[1])
        except (TypeError, ValueError):
            return None
    if "x" in args and "y" in args:
        try:
            return float(args["x"]), float(args["y"])
        except (TypeError, ValueError):
            return None
    return None


async def _capture_base_image_and_display(
    gateway: Any,
) -> tuple[Image.Image, tuple[float, float]]:
    base_img: Image.Image | None = None
    disp_size: tuple[float, float] = DEFAULT_DISPLAY_SIZE
    tabs = getattr(gateway, "tabs", None)
    page = getattr(tabs, "page", None) if tabs is not None else None
    if page is not None:
        fg_fn = getattr(page, "foreground", None)
        if callable(fg_fn):
            try:
                target = fg_fn()
                left, top, right, bottom = target.display
                w = float(right - left)
                h = float(bottom - top)
                if w > 1.0 and h > 1.0:
                    disp_size = (w, h)
            except Exception:
                pass
        shot_fn = getattr(page, "screenshot", None)
        if callable(shot_fn):
            try:
                # DesktopPage.screenshot timeout is in MILLISECONDS (0 = default 2000ms + retries).
                raw = await shot_fn(type="jpeg", quality=60, timeout=0)
                if raw:
                    base_img = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception as exc:
                print(
                    f"[Calibration] desktop screenshot unavailable ({exc}); using synthetic canvas",
                    flush=True,
                )
    if base_img is None:
        aspect = disp_size[1] / max(1.0, disp_size[0])
        h = max(320, min(960, round(DEFAULT_IMG_SIZE[0] * aspect)))
        base_img = Image.new("RGB", (DEFAULT_IMG_SIZE[0], h), (28, 32, 40))
    return base_img, disp_size


def _default_ws_headers() -> dict[str, str]:
    env_name = settings.async_llm_api_key_env or "AGENT_BRIDGE_API_KEY"
    api_key = os.environ.get(env_name, "")
    if api_key:
        return {"Authorization": f"Bearer {api_key}"}
    return {}


async def run_startup_calibration(
    gateway: Any,
    *,
    ws_url: str = "",
    headers: dict[str, str] | None = None,
    targets: tuple[tuple[int, int], ...] = CALIBRATION_TARGETS,
    timeout_s: float = 15.0,
) -> MouseCalibration:
    """Run the startup mouse-coordinate calibration handshake against Qwen4."""
    endpoint = ws_url or settings.async_llm_ws
    if not endpoint:
        return MouseCalibration(ok=False, reason="missing async_llm_ws")
    ws_headers = headers if headers is not None else _default_ws_headers()
    t_start = time.perf_counter()
    samples: list[CalibrationSample] = []
    img_size = DEFAULT_IMG_SIZE
    disp_size = DEFAULT_DISPLAY_SIZE

    try:
        base_img, disp_size = await _capture_base_image_and_display(gateway)
        for idx, target_xy in enumerate(targets):
            data_url, img_size = render_calibration_image(
                base_img, target_xy, label="TARGET"
            )
            probe_t0 = time.perf_counter()
            got_call: tuple[str, str, dict[str, Any]] | None = None
            # Run each probe in its own clean session so multi-turn history
            # cannot bias coordinate calibration.
            async with websockets.connect(
                endpoint,
                additional_headers=ws_headers if ws_headers else None,
                max_size=16 * 1024 * 1024,
                open_timeout=5.0,
            ) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "type": "session.update",
                            "session": {
                                "type": "realtime",
                                "instructions": CALIBRATION_INSTRUCTIONS,
                                "tools": CALIBRATION_TOOLS,
                                "tool_choice": "auto",
                            },
                        }
                    )
                )
                prompt_text = (
                    "Locate the magenta TARGET bullseye on the cyan [0..1000] grid "
                    "and call move(coordinate=[x, y]) on its exact center."
                )
                await ws.send(
                    json.dumps(
                        {
                            "type": "conversation.item.create",
                            "item": {
                                "type": "message",
                                "role": "user",
                                "content": [
                                    {"type": "input_text", "text": prompt_text},
                                    {"type": "input_image", "image_url": data_url},
                                ],
                            },
                        }
                    )
                )
                # OpenAIRealtimeSessionHandler auto-starts a response for user messages.

                deadline = time.perf_counter() + timeout_s
                while True:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"probe {idx + 1} timed out after {timeout_s}s"
                        )
                    raw_msg = await asyncio.wait_for(ws.recv(), timeout=remaining)
                    event = json.loads(raw_msg)
                    etype = event.get("type", "")
                    if etype == "response.output_item.done":
                        item = event.get("item") or {}
                        if item.get("type") == "function_call":
                            fn_name = str(item.get("name") or "")
                            call_id = str(item.get("call_id") or "")
                            raw_args = item.get("arguments") or "{}"
                            try:
                                parsed = (
                                    json.loads(raw_args)
                                    if isinstance(raw_args, str)
                                    else dict(raw_args)
                                )
                            except json.JSONDecodeError:
                                parsed = {}
                            if isinstance(parsed, dict) and fn_name in ("move", "click"):
                                got_call = (call_id, fn_name, parsed)
                    elif etype == "response.done":
                        break
                    elif etype == "error":
                        err_msg = str(
                            (event.get("error") or {}).get("message") or event
                        )
                        raise RuntimeError(err_msg)

            latency_ms = (time.perf_counter() - probe_t0) * 1000.0
            if got_call is not None:
                _call_id, fn_name, parsed = got_call
                xy = _extract_xy_from_args(parsed)
                if xy is not None:
                    samples.append(
                        CalibrationSample(
                            target_x=float(target_xy[0]),
                            target_y=float(target_xy[1]),
                            raw_x=xy[0],
                            raw_y=xy[1],
                            tool_name=fn_name,
                            latency_ms=latency_ms,
                        )
                    )
                else:
                    print(
                        f"[Calibration] probe {idx + 1} missing coords in {parsed!r}",
                        flush=True,
                    )
            else:
                print(
                    f"[Calibration] probe {idx + 1} returned no move/click tool call",
                    flush=True,
                )
    except Exception as exc:
        elapsed_s = time.perf_counter() - t_start
        cal = MouseCalibration(
            img_size=img_size,
            display_size=disp_size,
            samples=samples,
            ok=False,
            reason=f"handshake failed: {exc}",
            elapsed_s=elapsed_s,
        )
        print(f"[Calibration] {cal.summary_line()}", flush=True)
        return cal

    elapsed_s = time.perf_counter() - t_start
    cal = fit_calibration(samples, img_size=img_size, display_size=disp_size, elapsed_s=elapsed_s)
    for i, s in enumerate(samples, start=1):
        cx, cy = cal.to_norm(s.raw_x, s.raw_y)
        print(
            f"[Calibration] probe {i}/{len(targets)}: "
            f"target=({s.target_x:.0f},{s.target_y:.0f}) "
            f"raw=({s.raw_x:.0f},{s.raw_y:.0f}) "
            f"mapped=({cx:.0f},{cy:.0f}) "
            f"tool={s.tool_name} ({s.latency_ms:.0f}ms)",
            flush=True,
        )
    print(f"[Calibration] {cal.summary_line()}", flush=True)
    return cal
