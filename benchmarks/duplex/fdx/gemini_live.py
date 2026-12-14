# SPDX-License-Identifier: Apache-2.0
"""Client for Gemini Live (BidiGenerateContent), with history as initial client content."""

from __future__ import annotations

import asyncio
import base64
import json
import os

from pydantic import JsonValue
from websockets.asyncio.client import connect

from benchmarks.duplex.fdx.endpoints import (
    DEFAULT_OUTPUT_RATE_HZ,
    MAX_MESSAGE_BYTES,
    EndpointAdapter,
    HistoryMode,
    OutputEvent,
    UnsupportedError,
    history_as_instructions,
)
from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ, HistoryTurn

GEMINI_LIVE_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
GEMINI_LIVE_MODEL = "gemini-3.8-live"
GEMINI_INPUT_MIME = "audio/pcm;rate=16000"
GEMINI_API_KEY_ENVS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


def mime_rate_hz(mime_type: str) -> int:
    for parameter in mime_type.split(";"):
        name, _, value = parameter.strip().partition("=")
        if name == "rate":
            return int(value)
        else:
            pass
    return DEFAULT_OUTPUT_RATE_HZ


class GeminiLive(EndpointAdapter):
    """Gemini Live BidiGenerateContent; the server keeps what it already sent of a cut turn."""

    def __init__(
        self, *, endpoint_url: str, model: str, voice: str | None, timeout_s: float
    ) -> None:
        super().__init__(endpoint_url=endpoint_url, timeout_s=timeout_s)
        self.model = model
        self.voice = voice
        self.ready = asyncio.Event()
        self.turn_number = 1
        self.has_spoken = False
        self.output_rate_hz = DEFAULT_OUTPUT_RATE_HZ

    def turn_response_id(self) -> str:
        return f"turn{self.turn_number}"

    async def receive(self) -> None:
        try:
            async for raw_message in self.websocket:
                message = json.loads(raw_message)
                self.record_received(message)
                if "setupComplete" in message:
                    self.ready.set()
                else:
                    pass
                if "mockReport" in message:
                    self.endpoint_report = message["mockReport"]
                else:
                    pass
                server_content = message.get("serverContent")
                if server_content:
                    await self.handle(server_content)
                else:
                    pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # note (Junnan Li): surfaced through outputs() and open().
            self.failure = exc
        finally:
            # note (Junnan Li): this also wakes open() when the server closes before setup.
            self.failed.set()
            await self.outputs_queue.put(None)

    async def handle(self, server_content: dict[str, JsonValue]) -> None:
        for part in (server_content.get("modelTurn") or {}).get("parts", []):
            blob = part.get("inlineData") or {}
            if blob.get("mimeType", "").startswith("audio/pcm"):
                self.has_spoken = True
                self.output_rate_hz = mime_rate_hz(blob["mimeType"])
                await self.outputs_queue.put(
                    OutputEvent(
                        kind="audio",
                        audio=base64.b64decode(blob["data"]),
                        sample_rate_hz=self.output_rate_hz,
                        response_id=self.turn_response_id(),
                    )
                )
            else:
                pass
        if "outputTranscription" in server_content:
            await self.outputs_queue.put(
                OutputEvent(
                    kind="text",
                    text=server_content["outputTranscription"].get("text", ""),
                    response_id=self.turn_response_id(),
                )
            )
        else:
            pass
        if server_content.get("interrupted"):
            # note (Junnan Li): a turnComplete may or may not follow; new audio is a new turn.
            await self.outputs_queue.put(
                OutputEvent(kind="cancel", response_id=self.turn_response_id())
            )
            self.turn_number, self.has_spoken = self.turn_number + 1, False
        elif server_content.get("turnComplete") and self.has_spoken:
            await self.outputs_queue.put(
                OutputEvent(kind="end", response_id=self.turn_response_id())
            )
            self.turn_number, self.has_spoken = self.turn_number + 1, False
        else:
            pass

    async def open(
        self,
        *,
        instructions: str | None,
        history: list[HistoryTurn],
        history_mode: HistoryMode,
    ) -> None:
        if history and history_mode == "none":
            raise UnsupportedError("item has history but history_mode is none")
        elif history_mode == "instructions":
            instructions = history_as_instructions(instructions, history)
        else:
            pass
        is_native = history_mode == "native" and bool(history)
        api_key = next(
            (os.environ[name] for name in GEMINI_API_KEY_ENVS if os.environ.get(name)),
            None,
        )
        if not api_key:
            raise RuntimeError(f"none of {', '.join(GEMINI_API_KEY_ENVS)} is set")
        else:
            pass
        # note (Junnan Li): a header, not the ?key= query parameter, keeps the key out of URLs.
        self.websocket = await connect(
            self.endpoint_url,
            max_size=MAX_MESSAGE_BYTES,
            compression=None,
            ping_interval=None,
            open_timeout=self.timeout_s,
            additional_headers={"x-goog-api-key": api_key},
        )
        self.receiver = asyncio.create_task(self.receive())
        generation_config: dict[str, JsonValue] = dict(responseModalities=["AUDIO"])
        setup: dict[str, JsonValue] = dict(
            model=f"models/{self.model}",
            generationConfig=generation_config,
            outputAudioTranscription={},
        )
        if self.voice:
            generation_config["speechConfig"] = {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": self.voice}}
            }
        else:
            pass
        if instructions:
            setup["systemInstruction"] = {"parts": [{"text": instructions}]}
        else:
            pass
        if is_native:
            setup["historyConfig"] = {"initialHistoryInClientContent": True}
        else:
            pass
        await self.send_message({"setup": setup})
        has_answered = await self.wait_until(self.ready)
        if not self.ready.is_set():
            if (
                is_native
                and self.failure is not None
                and "history" in str(self.failure).lower()
            ):
                raise UnsupportedError(
                    f"{self.model} rejected initial history: {self.failure}"
                ) from self.failure
            elif self.failure is None and not has_answered:
                raise TimeoutError(f"no setupComplete within {self.timeout_s}s")
            else:
                raise self.failure or RuntimeError(
                    "connection closed before setupComplete"
                )
        elif is_native:
            # note (Junnan Li): no live text turn follows, so the history closes with turnComplete.
            await self.send_message(
                {
                    "clientContent": {
                        "turns": [
                            {
                                "role": "user" if turn["role"] == "user" else "model",
                                "parts": [{"text": turn["text"]}],
                            }
                            for turn in history
                        ],
                        "turnComplete": True,
                    }
                }
            )
        else:
            pass

    async def send_audio(self, chunk: bytes, stream_offset_s: float) -> None:
        if self.failure is not None:
            raise self.failure
        else:
            await self.send_message(
                {
                    "realtimeInput": {
                        "audio": {
                            "data": base64.b64encode(chunk).decode("ascii"),
                            "mimeType": GEMINI_INPUT_MIME,
                        }
                    }
                }
            )

    async def finish(self) -> None:
        if self.failure is None:
            await self.send_message({"realtimeInput": {"audioStreamEnd": True}})
        else:
            pass

    async def close(self) -> None:
        if self.is_closed:
            pass
        else:
            # note (Junnan Li): the protocol has no close message; closing the socket ends it.
            self.is_closed = True
            try:
                if self.websocket is not None:
                    await self.websocket.close()
                else:
                    pass
            finally:
                if self.receiver is not None:
                    await asyncio.gather(self.receiver, return_exceptions=True)
                else:
                    pass

    def describe(self) -> dict[str, JsonValue]:
        return self.with_report(
            dict(
                endpoint=self.endpoint_url,
                system="gemini-live",
                model=self.model,
                input_rate=SAMPLE_RATE_HZ,
                output_rate=self.output_rate_hz,
                vad="provider default",
                heard="server keeps what it already sent",
            )
        )
