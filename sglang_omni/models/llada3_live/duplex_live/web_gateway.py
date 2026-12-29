"""Single-origin HTTPS UI and session-scoped websocket bridge to the native harness."""

import asyncio
import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import numpy as np
from fastapi import (
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from web import WEB, call_error
from web.audio_input import SILENCE_DB_RANGE, AdaptiveSilenceGate, silence_settings
from web.playback import PlaybackWindow
from .recordings import RecordingStore

ROOT = Path(__file__).resolve().parents[2]
PLAYBACK_LEAD_MS = int(os.environ.get("DUPLEX_PLAYBACK_LEAD_MS", "400"))
if not 200 <= PLAYBACK_LEAD_MS <= 2000:
    raise ValueError("DUPLEX_PLAYBACK_LEAD_MS must be between 200 and 2000")
PUBLIC_BASE = os.environ.get(
    "DUPLEX_UI_PUBLIC_BASE",
    "http://localhost:18884/",
)
PUBLIC = urlsplit(PUBLIC_BASE)
if PUBLIC.scheme not in {"http", "https"} or not re.fullmatch(
    r"(?:[A-Za-z0-9.-]+|\[[0-9A-Fa-f:]+\])(?::[0-9]+)?", PUBLIC.netloc
):
    raise ValueError("DUPLEX_UI_PUBLIC_BASE must specify an HTTP(S) origin")
# Some browsers require an explicit WebSocket origin even for a same-site proxy.
WS_ORIGIN = ("wss://" if PUBLIC.scheme == "https" else "ws://") + PUBLIC.netloc
PREFIX = PUBLIC.path.rstrip("/")
BACKEND_CONFIG = ROOT / "config/responses_backend.json"
if not BACKEND_CONFIG.exists():
    BACKEND_CONFIG = ROOT / "config/responses_backend.example.json"
BACKEND = json.loads(BACKEND_CONFIG.read_text())
# Failover targets may be enabled internally without being selectable in a call.
MODELS = BACKEND.get("selectable_models", BACKEND["allowed_models"])
if BACKEND["model"] not in MODELS or not set(MODELS) <= set(BACKEND["allowed_models"]):
    raise ValueError(
        "selectable_models must include the default and only allowed models"
    )


@asynccontextmanager
async def lifespan(app):
    mode = os.environ.get("DUPLEX_RECORDING_MODE", "off")
    if mode not in ("off", "local", "server"):
        raise ValueError("DUPLEX_RECORDING_MODE must be off, local or server")
    app.state.recording_mode = mode
    app.state.recordings = None
    if mode == "server":
        app.state.recordings = RecordingStore(
            os.environ.get(
                "DUPLEX_RECORDINGS_DIR", str(ROOT / "state_backup/call_recordings")
            )
        )
    app.state.native = httpx.AsyncClient(
        base_url=os.environ.get("DUPLEX_NATIVE_URL", "http://127.0.0.1:18892"),
        trust_env=False,
        timeout=30,
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=40),
    )
    yield
    await app.state.native.aclose()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)


@app.middleware("http")
async def headers(request, call_next):
    r = await call_next(request)
    r.headers["Cache-Control"] = "no-store"
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["Referrer-Policy"] = "no-referrer"
    r.headers["Permissions-Policy"] = "microphone=(self), camera=()"
    r.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        f"connect-src 'self' {WS_ORIGIN}; "
        "media-src 'self' blob: data:; img-src 'self' data:; frame-ancestors 'none'"
    )
    return r


@app.get("/api/status")
async def status():
    ready = False
    busy = 0
    h = {}
    try:
        r = await app.state.native.get("/health")
        r.raise_for_status()
        h = r.json()
        ready = h["ready"]
        busy = len(h["gateway_sessions"])
    except httpx.HTTPError:
        pass
    workers = 0
    pidfiles = [
        ROOT / "results/responses_backend.pid",
        *ROOT.glob("results/responses_backend_worker*.pid"),
    ]
    for p in pidfiles:
        try:
            workers += (
                b"duplex_live.worker"
                in Path("/proc/" + p.read_text().strip() + "/cmdline").read_bytes()
            )
        except OSError:
            pass
    return {
        "ready": ready,
        "recording_mode": app.state.recording_mode,
        "playback_lead_ms": PLAYBACK_LEAD_MS,
        "sample_available": bool(os.getenv("DUPLEX_SAMPLE_AUDIO"))
        and Path(os.environ["DUPLEX_SAMPLE_AUDIO"]).is_file(),
        "worker_ready": workers > 0,
        "backend_workers": workers,
        "sessions": busy,
        "backend_models": MODELS,
        "default_model": BACKEND["model"],
        "frontend": (h.get("frontend_model", "LLaDA-Live") if ready else "warming"),
        "tts": (
            h.get("tts", {}).get("model", "LLaDA-Live Talker (MTP)")
            + " · "
            + h.get("tts", {}).get("speaker", "llada_female")
            + " · "
            + {"torch": "PyTorch", "sglang": "SGLang"}.get(
                h.get("tts", {}).get("backend", "").rsplit("-", 1)[-1], "MTP"
            )
            + " · token 映射"
            if h.get("tts_token_transport") == "llada_live_ids"
            else "LLaDA-Live Talker (MTP)"
        ),
        "chunk_ms": [400],
        "automatic_delegation": bool(ready and h.get("automatic_delegation", False)),
        "silence_gate_default": True,
        "input_settings_default": AdaptiveSilenceGate(
            silence_settings(automatic=True)
        ).snapshot(),
        "silence_threshold_range_db": SILENCE_DB_RANGE,
        "supports_custom_system_prompt": (
            h.get("supports_custom_system_prompt", False) if ready else False
        ),
        "system_prompt_presets": h.get("system_prompt_presets", {}) if ready else {},
        "default_system_prompt": h.get("default_system_prompt") if ready else None,
    }


@app.get("/api/sample")
async def sample():
    p = os.environ.get("DUPLEX_SAMPLE_AUDIO")
    if not p or not Path(p).is_file():
        raise HTTPException(
            404, "Set DUPLEX_SAMPLE_AUDIO to enable the replay fixture."
        )
    return FileResponse(p, media_type="audio/wav", filename="sample.wav")


def recording_store():
    if app.state.recordings is None:
        raise HTTPException(404, "Server recordings disabled")
    return app.state.recordings


@app.get("/api/recordings")
async def list_recordings(
    offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100)
):
    return await asyncio.to_thread(recording_store().list, offset, limit)


@app.put("/api/recordings/{rid}")
async def save_recording(
    rid: str,
    request: Request,
    started_ms: int = Header(alias="X-Recording-Started-Ms", ge=0, le=4102444800000),
    duration_ms: int = Header(alias="X-Recording-Duration-Ms", ge=0, le=86400000),
):
    store = recording_store()
    store.metadata_path(rid)
    if not (ROOT / "results/web_ui_sessions" / (rid + ".json")).is_file():
        raise HTTPException(404, "通话会话不存在。")
    return await store.save(
        rid,
        request.headers.get("content-type", ""),
        request.stream(),
        started_ms,
        duration_ms,
    )


@app.get("/api/recordings/{rid}/audio")
async def recording_audio(rid: str, download: bool = False):
    store = recording_store()
    item = await asyncio.to_thread(store.get, rid)
    return FileResponse(
        store.audio_path(item),
        media_type=item["content_type"],
        filename=item["filename"],
        content_disposition_type="attachment" if download else "inline",
    )


def public_task(t, model):
    return {
        k: t[k]
        for k in [
            "task_id",
            "status",
            "revision",
            "goal",
            "message",
            "result",
            "foreground_summary",
            "artifacts",
            "backend_model",
            "backend_model_used",
            "updated_at",
        ]
        if k in t
    } | {"backend_model": t.get("backend_model", model)}


@app.websocket("/api/conversation")
async def conversation(ws: WebSocket):
    origin = urlsplit(ws.headers.get("origin", ""))
    if origin.netloc not in [
        ws.headers.get("host"),
        PUBLIC.netloc,
    ] or origin.scheme not in ["https", "http"]:
        await ws.close(code=1008)
        return
    await ws.accept()
    native = app.state.native
    sid = None
    tasks = []
    lock = asyncio.Lock()
    normal = False
    stats = None
    playback = PlaybackWindow(PLAYBACK_LEAD_MS / 1000)

    def save_stats():
        if stats is not None:
            folder = ROOT / "results/web_ui_sessions"
            folder.mkdir(exist_ok=True)
            (folder / (sid + ".json")).write_text(json.dumps(stats, indent=2))

    async def send(value):
        async with lock:
            await asyncio.wait_for(ws.send_json(value), 5)

    try:
        start = await asyncio.wait_for(ws.receive_json(), 15)
        ms = start.get("chunk_ms", 400)
        model = start.get("backend_model", BACKEND["model"])
        settings = silence_settings(
            start.get("silence_gate", True),
            start.get("silence_threshold_db", -60),
            start.get("silence_auto", False),
            start.get("silence_auto_min_db", -30),
        )
        input_filter = AdaptiveSilenceGate(settings)
        if start.get("type") != "start" or ms != 400 or model not in MODELS:
            raise ValueError("无效的会话参数。")
        catch_up = start.get("input_mode") == "mic" and start.get("catch_up") is True
        r = await native.post(
            "/sessions",
            json={
                "chunk_ms": ms,
                "backend_model": model,
                "tts": True,
                "catch_up": catch_up,
                "system_prompt": start.get("system_prompt"),
                "delegation_mode": start.get("delegation_mode", "preview"),
            },
        )
        if r.status_code == 422:
            raise ValueError(r.json().get("detail", "会话参数无效。"))
        r.raise_for_status()
        sid = r.json()["session_id"]
        prompt = r.json().get("system_prompt")
        stats = {
            "session_id": sid,
            "backend_model": model,
            "chunk_ms": ms,
            "input_mode": start.get("input_mode"),
            "capture_rate": start.get("capture_rate"),
            "device_rate": start.get("device_rate"),
            "input_processing": start.get("input_processing"),
            "frames": 0,
            "nonzero_frames": 0,
            "peak": 0,
            "max_rms": 0,
            "started_at": time.time(),
            "closed": False,
            "silence_gate": settings["silence_gate"],
            "input_settings": input_filter.snapshot(),
            "gated_frames": 0,
            "compact_frames": 0,
            "skipped_frames": 0,
            "system_prompt_source": prompt.get("source") if prompt else None,
            "delegation_mode": r.json().get("delegation_mode", "preview"),
        }
        save_stats()
        await send(
            {
                "type": "ready",
                "recording_mode": app.state.recording_mode,
                "playback_lead_ms": PLAYBACK_LEAD_MS,
                "session_id": sid,
                "chunk_ms": ms,
                "sample_rate": 16000,
                "backend_model": model,
                "catch_up": catch_up,
                "input_settings": input_filter.snapshot(),
                "system_prompt": prompt,
                "delegation_mode": r.json().get("delegation_mode", "preview"),
                "preview_only": r.json().get("preview_only", False),
                "system_prefill_ms": r.json().get("system_prefill_ms", 0),
            }
        )

        async def control():
            seq = 0
            while True:
                msg = await asyncio.wait_for(ws.receive(), 30)
                if msg["type"] == "websocket.disconnect":
                    return
                if msg.get("bytes") is not None:
                    raw = msg["bytes"]
                    if catch_up and raw == b"\x00":
                        # One silence marker still occupies one capture slot.
                        raw = bytes(ms * 16 * 4)
                        stats["compact_frames"] += 1
                    if len(raw) != ms * 16 * 4:
                        raise ValueError("音频块长度不正确。")
                    a = np.frombuffer(raw, dtype="<f4")
                    model_audio, audio_stats = input_filter.process(a)
                    stats["input_settings"] = audio_stats["input_settings"]
                    rms = audio_stats["input_rms"]
                    peak = audio_stats["input_peak"]
                    stats["gated_frames"] += int(audio_stats["silence_gated"])
                    stats["last_model_rms"] = audio_stats["model_input_rms"]
                    stats.update(
                        frames=seq + 1,
                        last_rms=rms,
                        peak=max(stats["peak"], peak),
                        max_rms=max(stats["max_rms"], rms),
                        nonzero_frames=stats["nonzero_frames"] + int(peak > 1e-6),
                        last_at=time.time(),
                    )
                    if seq % 10 == 0:
                        save_stats()
                    response = await native.post(
                        f"/sessions/{sid}/chunks",
                        params={"seq": seq},
                        content=model_audio.tobytes(),
                    )
                    response.raise_for_status()
                    await send({"type": "accepted", "seq": seq, **audio_stats})
                    seq += 1
                elif msg.get("text"):
                    cmd = json.loads(msg["text"])
                    kind = cmd.get("type")
                    if kind == "stop":
                        return
                    if kind == "ping":
                        await send({"type": "pong"})
                    elif kind == "interrupt":
                        response = await native.post(f"/sessions/{sid}/interrupt")
                        response.raise_for_status()
                        await send({"type": "cancel_audio", **response.json()})
                    elif kind == "input_settings":
                        updated = silence_settings(
                            cmd.get("silence_gate"),
                            cmd.get("silence_threshold_db"),
                            cmd.get("silence_auto", False),
                            cmd.get("silence_auto_min_db", -30),
                        )
                        settings.update(updated)
                        input_filter.configure(settings)
                        stats["silence_gate"] = settings["silence_gate"]
                        stats["input_settings"] = input_filter.snapshot()
                        await send(
                            {
                                "type": "input_settings",
                                "settings": input_filter.snapshot(),
                            }
                        )
                    elif kind == "playback":
                        await playback.acknowledge(
                            cmd.get("speech_id"),
                            cmd.get("epoch"),
                            cmd.get("played_samples"),
                        )
                    elif kind == "task_control":
                        if cmd.get("action") not in [
                            "pause",
                            "resume",
                            "cancel",
                        ] or not isinstance(cmd.get("task_id"), str):
                            raise ValueError("任务控制参数不正确。")
                        response = await native.post(
                            f"/sessions/{sid}/tasks/{cmd['task_id']}/control",
                            json={"action": cmd["action"]},
                        )
                        response.raise_for_status()
                    elif kind not in ["ping"]:
                        raise ValueError("不支持的客户端消息。")

        async def events():
            async with native.stream(
                "GET", f"/sessions/{sid}/events", timeout=None
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    e = json.loads(line)
                    kind = e["kind"]
                    if kind == "input_skipped":
                        stats["skipped_frames"] += 1
                        await send({"type": "input_skipped", "seq": e["audio_seq"]})
                    elif kind == "chunk_result":
                        await send(
                            {
                                "type": "chunk",
                                "seq": e["audio_seq"],
                                "state": e["state"],
                                "latency_ms": e["arrival_to_result_ms"],
                                "queue_ms": e["queue_ms"],
                                "raw": e.get("raw", ""),
                                "attributes": e.get("attributes", []),
                                "delegations": [
                                    item["content"]
                                    for item in e.get("delegations", [])
                                    if item.get("content")
                                ],
                                "turn_eos": e["turn_eos"],
                            }
                        )
                    elif kind == "spoken_text":
                        await send(
                            {
                                "type": "text",
                                **{
                                    k: e[k]
                                    for k in ["text", "turn_eos", "state", "audio_seq"]
                                },
                            }
                        )
                    elif kind in ["speech_started", "speech_finished"]:
                        await send(
                            {
                                "type": kind,
                                **{k: e[k] for k in ["speech_id", "epoch"] if k in e},
                            }
                        )
                    elif kind == "playback_cancel":
                        await playback.cancel(e["epoch"])
                        await send(
                            {
                                "type": "cancel_audio",
                                "epoch": e["epoch"],
                                "reason": e.get("reason"),
                            }
                        )
                    elif kind in ["task_event", "tool_response", "delegation_receipt"]:
                        task = e.get("content", e)
                        if task.get("task_id"):
                            if task.get("status") in [
                                "completed",
                                "failed",
                                "waiting_user",
                            ]:
                                r = await native.get(f"/sessions/{sid}/tasks")
                                r.raise_for_status()
                                task = next(
                                    (
                                        t
                                        for t in r.json()
                                        if t["task_id"] == task["task_id"]
                                    ),
                                    task,
                                )
                            await send(
                                {"type": "task", "task": public_task(task, model)}
                            )
                        elif task.get("error"):
                            await send({"type": "notice", "message": task["error"]})
                    elif kind in ["speech_error", "delegation_error"]:
                        await send({"type": "notice", "message": e.get("error", kind)})
                    elif kind == "session_error":
                        raise RuntimeError(e["error"])
            raise RuntimeError("前台事件流已断开。")

        async def audio():
            async with native.stream(
                "GET", f"/sessions/{sid}/audio", timeout=None
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line:
                        e = json.loads(line)
                        if e["type"] == "audio" and not await playback.admit(e):
                            continue
                        await send(
                            {
                                "type": "audio_packet",
                                "packet": {
                                    k: e[k]
                                    for k in [
                                        "type",
                                        "speech_id",
                                        "epoch",
                                        "sample_rate",
                                        "samples",
                                        "audio_samples_end",
                                        "source_audio_seq",
                                        "pcm_f32_base64",
                                        "source_text",
                                        "spoken_text",
                                        "event",
                                        "metrics",
                                        "reason",
                                    ]
                                    if k in e
                                },
                            }
                        )
            raise RuntimeError("语音流已断开。")

        tasks = [asyncio.create_task(fn()) for fn in [control, events, audio]]
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        normal = True
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        if isinstance(exc, httpx.HTTPStatusError):
            try:
                message = str(exc.response.json().get("detail", "服务暂时不可用。"))
            except ValueError:
                message = "服务暂时不可用。"
        elif isinstance(exc, httpx.HTTPError):
            message = "推理服务连接失败。"
        else:
            message = str(exc)
        try:
            await send({"type": "error", "message": call_error(message, message)})
        except Exception:
            pass
    finally:
        if stats is not None:
            stats["closed"] = True
            stats["ended_at"] = time.time()
            save_stats()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if sid:
            try:
                r = await native.delete(f"/sessions/{sid}")
                r.raise_for_status()
            except httpx.HTTPError as exc:
                print("UI session cleanup failed", sid, type(exc).__name__, flush=True)
        try:
            await ws.close(code=1000 if normal else 1011)
        except RuntimeError:
            pass


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")


class ProxyPrefix:
    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] in ["http", "websocket"]
            and PREFIX
            and (
                scope.get("path") == PREFIX
                or scope.get("path", "").startswith(PREFIX + "/")
            )
        ):
            scope = dict(scope)
            scope["path"] = scope["path"][len(PREFIX) :] or "/"
            scope["raw_path"] = scope["path"].encode()
            scope["root_path"] = ""
        await self.inner(scope, receive, send)


application = ProxyPrefix(app)
