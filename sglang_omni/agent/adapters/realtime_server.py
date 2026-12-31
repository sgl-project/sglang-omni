# SPDX-License-Identifier: Apache-2.0
"""FastAPI WebSocket server binding for OpenAIRealtimeSessionHandler."""

from __future__ import annotations

import asyncio
import json
from typing import Protocol
from uuid import uuid4

from fastapi import FastAPI, WebSocket

from sglang_omni.agent.adapters.audio_io import (
    EnergyVoiceActivityDetector,
    SpeechSynthesizer,
    Transcriber,
)
from sglang_omni.agent.adapters.openai_realtime import OpenAIRealtimeSessionHandler
from sglang_omni.agent.coordinator import AsyncAgentCoordinator


class VadFactory(Protocol):
    def __call__(self) -> EnergyVoiceActivityDetector: ...


class FastAPIWireSender:
    """Serializes JSON text frames onto one Starlette WebSocket under a lock."""

    def __init__(self, websocket: WebSocket) -> None:
        self.websocket = websocket
        self.lock = asyncio.Lock()

    async def send(self, event: dict[str, object]) -> None:
        text = json.dumps(event, ensure_ascii=False)
        async with self.lock:
            await self.websocket.send_text(text)


def default_vad_factory() -> EnergyVoiceActivityDetector:
    return EnergyVoiceActivityDetector()


def create_realtime_app(
    coordinator: AsyncAgentCoordinator,
    model_name: str,
    transcriber: Transcriber,
    synthesizer: SpeechSynthesizer,
    *,
    api_key: str | None = None,
    path: str = "/v1/realtime",
    default_voice: str = "default",
    vad_factory: VadFactory = default_vad_factory,
) -> FastAPI:
    """Build a standalone FastAPI app exposing only the agent GA Realtime bridge."""

    app = FastAPI(title="SGLang-Omni Async Agent Realtime Bridge")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "model": model_name}

    @app.websocket(path)
    async def realtime_socket(websocket: WebSocket) -> None:
        if api_key is not None:
            authorization = websocket.headers.get("authorization", "")
            scheme, _, token = authorization.partition(" ")
            if scheme.lower() != "bearer" or token != api_key:
                await websocket.close(code=1008, reason="unauthorized")
                return
            else:
                pass
        else:
            pass

        await websocket.accept()
        requested_model = websocket.query_params.get("model") or model_name
        session_id = f"rt_{uuid4().hex[:16]}"
        sender = FastAPIWireSender(websocket)
        handler = OpenAIRealtimeSessionHandler(
            session_id=session_id,
            model_name=requested_model,
            coordinator=coordinator,
            sender=sender,
            transcriber=transcriber,
            synthesizer=synthesizer,
            vad=vad_factory(),
            default_voice=default_voice,
        )
        try:
            await handler.start()
            while True:
                frame = await websocket.receive()
                if frame.get("type") == "websocket.disconnect":
                    break
                else:
                    pass
                text = frame.get("text")
                if isinstance(text, str):
                    await handler.handle_client_frame(text)
                else:
                    await handler.send_error(
                        "invalid_request_error", "Send JSON text frames", None
                    )
        finally:
            await handler.close()

    return app
