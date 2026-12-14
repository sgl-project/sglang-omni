# SPDX-License-Identifier: Apache-2.0
"""The mock over the OpenAI Live and Gemini Live wire protocols, and the mock server."""

from __future__ import annotations

import base64
import json
import time
from typing import Literal
from urllib.parse import urlparse

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue
from websockets.asyncio.server import Server, ServerConnection, serve

from benchmarks.duplex.fdx.endpoints import MAX_MESSAGE_BYTES
from benchmarks.duplex.fdx.gemini_live import GEMINI_INPUT_MIME, GEMINI_LIVE_URL
from benchmarks.duplex.fdx.mock_session import MockOptions, MockSession
from benchmarks.duplex.fdx.openai_live import OPENAI_LIVE_URL

MockProtocol = Literal["sglang", "openai-live", "gemini-live"]
MOCK_HOST = "127.0.0.1"
REALTIME_PATH = "/v1/realtime"
LIVE_INPUT_RATES_HZ = (16000, 24000)
LIVE_DEFAULT_FORMAT: dict[str, JsonValue] = {"type": "audio/pcm", "rate": 24000}
TIME_DECIMALS = 3
INVALID_FRAME_CLOSE_CODE = 1007


class LiveMockSession(MockSession):
    """OpenAI Live API subset: history in session.start, no response or interruption events.

    Tokens are counted as whitespace-separated words, a stand-in for the server's count.
    """

    def __init__(self, websocket: ServerConnection, options: MockOptions) -> None:
        super().__init__(websocket, options)
        self.history: list[dict[str, JsonValue]] = []
        self.session_started_at_s = time.perf_counter()
        self.is_transcribed = False

    async def send_audio(self, encoded: str) -> None:
        await self.emit("session.output_audio.delta", delta=encoded)
        if not self.is_transcribed:
            self.is_transcribed = True
            start_ms = round((time.perf_counter() - self.session_started_at_s) * 1000)
            await self.emit(
                "session.output_transcript.delta",
                delta="tone",
                start_ms=start_ms,
                end_ms=start_ms + round(self.options.reply_ms),
            )
        else:
            pass

    async def send_done(self) -> None:
        """A finished reply just ends its audio."""

    async def send_cancelled(self) -> None:
        """A stopped reply just ends its audio, as the full-duplex model does."""

    def report_fields(self) -> dict[str, JsonValue]:
        return dict(super().report_fields(), history=self.history)

    async def start_session(
        self, event: dict[str, JsonValue], received_s: float
    ) -> None:
        session = event["session"]
        history = session.get("input", [])
        tokens = sum(
            len(part["text"].split())
            for message in history
            for part in message["content"]
        )
        audio_format = session.get("audio", {}).get("format", LIVE_DEFAULT_FORMAT)
        if len(history) > self.options.max_messages:
            problem = (
                f"input has {len(history)} messages, limit {self.options.max_messages}"
            )
        elif tokens > self.options.max_tokens:
            problem = (
                f"input renders to {tokens} tokens, limit {self.options.max_tokens}"
            )
        elif (
            audio_format.get("type") != "audio/pcm"
            or audio_format.get("rate") not in LIVE_INPUT_RATES_HZ
        ):
            problem = f"unsupported audio format {audio_format}"
        else:
            problem = None
        if problem is not None:
            await self.emit(
                "error",
                error=dict(
                    type="invalid_request_error",
                    code="invalid_value",
                    message=problem,
                    param=(
                        "session.input"
                        if "input" in problem
                        else "session.audio.format"
                    ),
                    client_event_id=event.get("event_id"),
                ),
            )
        else:
            self.history = history
            self.input_rate_hz = self.output_rate_hz = audio_format["rate"]
            self.session_started_at_s = received_s
            await self.emit(
                "session.started",
                client_event_id=event.get("event_id"),
                session=dict(
                    id="sess_mock",
                    model=session["model"],
                    audio=dict(format=audio_format),
                    input=history,
                ),
            )

    async def run(self) -> None:
        async for message in self.websocket:
            received_s = time.perf_counter()
            event = json.loads(message)
            event_type = event.get("type")
            if event_type == "session.start":
                await self.start_session(event, received_s)
            elif event_type == "session.input_audio.append":
                pcm = np.frombuffer(base64.b64decode(event["audio"]), dtype="<i2")
                await self.on_audio(pcm, received_s)
            elif event_type == "session.close":
                await self.stop_speaking()
                await self.report()
                await self.emit(
                    "session.closed",
                    reason="close_requested",
                    session=dict(id="sess_mock"),
                    usage=dict(
                        seconds=round(
                            received_s - self.session_started_at_s, TIME_DECIMALS
                        )
                    ),
                )
                return
            else:
                pass


class GeminiMockSession(MockSession):
    """Gemini Live subset. Audio before the initial history ends, or in another format, closes
    the session (1007). With no close handshake, the report goes out whenever it changes.
    """

    def __init__(self, websocket: ServerConnection, options: MockOptions) -> None:
        super().__init__(websocket, options)
        self.setup: dict[str, JsonValue] = {}
        self.history: list[dict[str, JsonValue]] = []
        self.is_history_pending = False
        self.is_transcribed = False

    async def send_message(self, message: dict[str, JsonValue]) -> None:
        await self.websocket.send(json.dumps(message))

    async def send_audio(self, encoded: str) -> None:
        blob = {"mimeType": f"audio/pcm;rate={self.output_rate_hz}", "data": encoded}
        await self.send_message(
            {"serverContent": {"modelTurn": {"parts": [{"inlineData": blob}]}}}
        )
        if not self.is_transcribed:
            self.is_transcribed = True
            await self.send_message(
                {"serverContent": {"outputTranscription": {"text": "tone"}}}
            )
        else:
            pass

    async def send_done(self) -> None:
        await self.send_message({"serverContent": {"generationComplete": True}})
        await self.send_message({"serverContent": {"turnComplete": True}})

    async def send_cancelled(self) -> None:
        await self.send_message({"serverContent": {"interrupted": True}})

    async def on_audio(self, pcm: NDArray[np.int16], received_s: float) -> None:
        await super().on_audio(pcm, received_s)
        if self.user_after_onset_s is not None and not self.is_report_sent:
            self.is_report_sent = True
            await self.report()
        else:
            pass

    async def report(self) -> None:
        await self.send_message(
            {
                "mockReport": dict(
                    self.report_fields(), history=self.history, setup=self.setup
                )
            }
        )

    async def run(self) -> None:
        try:
            async for raw_message in self.websocket:
                received_s = time.perf_counter()
                message = json.loads(raw_message)
                realtime_input = message.get("realtimeInput", {})
                if "setup" in message:
                    self.setup = message["setup"]
                    self.is_history_pending = bool(
                        self.setup.get("historyConfig", {}).get(
                            "initialHistoryInClientContent"
                        )
                    )
                    await self.send_message({"setupComplete": {}})
                elif "clientContent" in message:
                    self.history += message["clientContent"].get("turns", [])
                    if message["clientContent"].get("turnComplete"):
                        self.is_history_pending = False
                        await self.report()
                    else:
                        pass
                elif "realtimeInput" not in message or realtime_input.get(
                    "audioStreamEnd"
                ):
                    pass
                elif self.is_history_pending:
                    await self.websocket.close(
                        INVALID_FRAME_CLOSE_CODE,
                        "realtimeInput before initial history ended with turnComplete",
                    )
                    return
                elif realtime_input["audio"].get("mimeType") != GEMINI_INPUT_MIME:
                    await self.websocket.close(
                        INVALID_FRAME_CLOSE_CODE,
                        f"unsupported mimeType {realtime_input['audio'].get('mimeType')}",
                    )
                    return
                else:
                    audio_data = base64.b64decode(realtime_input["audio"]["data"])
                    await self.on_audio(
                        np.frombuffer(audio_data, dtype="<i2"), received_s
                    )
        finally:
            await self.stop_speaking()


MOCK_SESSIONS: dict[MockProtocol, tuple[type[MockSession], str]] = {
    "sglang": (MockSession, REALTIME_PATH),
    "openai-live": (LiveMockSession, urlparse(OPENAI_LIVE_URL).path),
    "gemini-live": (GeminiMockSession, urlparse(GEMINI_LIVE_URL).path),
}


async def start_mock_server(
    protocol: MockProtocol, options: MockOptions, port: int
) -> tuple[Server, str]:
    """Start a mock server on MOCK_HOST (port 0 picks a free one); returns it and its URL."""
    session_class, path = MOCK_SESSIONS[protocol]

    async def handle_connection(websocket: ServerConnection) -> None:
        await session_class(websocket, options).run()

    server = await serve(
        handle_connection,
        MOCK_HOST,
        port,
        compression=None,
        max_size=MAX_MESSAGE_BYTES,
    )
    bound_port = server.sockets[0].getsockname()[1]
    return server, f"ws://{MOCK_HOST}:{bound_port}{path}"
