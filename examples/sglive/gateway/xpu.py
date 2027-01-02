"""The Intel XPU client at /xpu/ and the requests only that page sends (client_xpu/README.md)."""

from __future__ import annotations

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from gateway.executor.requests import is_own_server
from gateway.front_voice import MAX_RECORDING_BYTES, VoiceFront
from gateway.session.gateway import Gateway
from gateway.session.options import (
    ASR_MODEL,
    EXECUTOR_MODEL,
    EXECUTOR_URL,
    FRONT_WS,
    ROOT,
    VISION_MODEL,
)
from gateway.xpu_screen import OwnPage, screen_handler

CAPTION_SAMPLE = "partial_caption_ms"
# The page sends at most the newest 30 s of 16 kHz PCM16.
MAX_CAPTION_BYTES = 30 * 2 * 16000
MAX_VOICE_NAME_CHARACTERS = 40


async def read_body(request: Request, limit_bytes: int) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit_bytes:
            raise HTTPException(413, f"the body is larger than {limit_bytes} bytes")
    return bytes(body)


async def router_backend(gateway: Gateway) -> dict[str, str | int] | None:
    """What the router's SGLang server says it runs on, or None when it does not say."""
    if not is_own_server(EXECUTOR_URL):
        return None
    try:
        reply = await gateway.http.get(
            f"{EXECUTOR_URL.removesuffix('/v1')}/server_info", timeout=5
        )
        server = reply.raise_for_status().json()
        return {
            "device": server["device"],
            "cards": server["tp_size"],
            "attention": server["attention_backend"] or "default",
        }
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None


def add_xpu_client(
    app: FastAPI, gateway: Gateway, own_page: OwnPage, home: str
) -> None:
    def voices() -> dict[str, str | list[str] | bool]:
        hooks = gateway.hooks
        if FRONT_WS and isinstance(hooks, VoiceFront):
            available = ["", *hooks.recordings]
            return {"selectable": True, "voice": hooks.voice, "voices": available}
        else:
            return {"selectable": False, "voice": "", "voices": [""]}

    def voice_hooks(request: Request) -> VoiceFront:
        check_page(request)
        if not voices()["selectable"]:
            raise HTTPException(409, "the gateway runs without a selectable voice")
        return gateway.hooks

    def check_page(request: Request) -> None:
        if not own_page(request):
            raise HTTPException(403, "only the gateway's own page may ask this")

    @app.get("/xpu/config")
    async def config(request: Request) -> dict:
        check_page(request)
        return {
            "models": {
                "router": EXECUTOR_MODEL,
                "vision": VISION_MODEL,
                "asr": ASR_MODEL,
            },
            "front": bool(FRONT_WS),
            "front_ready": gateway.front is not None,
            "backend": await router_backend(gateway),
            **voices(),
        }

    @app.post("/xpu/voice")
    async def select_voice(request: Request, voice: str = "") -> dict:
        hooks = voice_hooks(request)
        if voice and voice not in hooks.recordings:
            raise HTTPException(404, f"there is no voice {voice!r}")
        await hooks.select_voice(voice)
        return voices()

    @app.get("/xpu/sample")
    async def voice_sample(request: Request, voice: str) -> Response:
        recording = voice_hooks(request).recordings.get(voice)
        if recording is None:
            raise HTTPException(404, f"there is no voice {voice!r}")
        return Response(recording, media_type="audio/wav")

    @app.post("/xpu/clear")
    async def clear(request: Request) -> dict:
        """Stop, and forget what was said and done, also in the front's own session."""
        check_page(request)
        await gateway.stop("button")
        gateway.forget_conversations()
        await gateway.close_front()
        gateway.start_front()
        return {}

    @app.post("/xpu/recording")
    async def add_recording(request: Request, name: str) -> dict:
        hooks = voice_hooks(request)
        voice = f"{name.strip()[:MAX_VOICE_NAME_CHARACTERS] or 'recording'} (uploaded)"
        recording = await read_body(request, MAX_RECORDING_BYTES)
        try:
            hooks.add_recording(voice, recording)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        await hooks.select_voice(voice)
        return voices()

    @app.post("/xpu/caption")
    async def caption(request: Request) -> dict[str, str]:
        check_page(request)
        pcm = await read_body(request, MAX_CAPTION_BYTES)
        gateway.samples.setdefault(CAPTION_SAMPLE, [])
        try:
            # Display only: the gateway hears the microphone itself and acts on its own transcript.
            text = await gateway.transcribe(pcm, sample=CAPTION_SAMPLE)
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(502, "speech recognition did not answer") from exc
        return {"text": text}

    app.add_api_websocket_route("/xpu/screen", screen_handler(gateway, home, own_page))
    # Voxt ships the gateway without this folder.
    client = StaticFiles(directory=ROOT / "client_xpu", html=True, check_dir=False)
    app.mount("/xpu", client)
