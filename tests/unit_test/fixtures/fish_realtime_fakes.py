# SPDX-License-Identifier: Apache-2.0
"""A fake Fish Thinker endpoint and a driver that runs the Fish dialog through its process loop."""

import asyncio
import base64
import io
import json
import wave
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from types import TracebackType

import httpx

from sglang_omni.models.streaming_cascade.base import control_chunk
from sglang_omni.models.streaming_cascade.fish_dialog import (
    FishDialog,
    FishDialogConfig,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    PCM16,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    TEXT_DELTA,
    control_type,
)

PROFILE = Path(__file__).resolve().parents[3] / "examples/fish_realtime/session.yaml"
PCM16_BYTES_PER_MS = 32
WAIT_S = 2


def pcm_chunk(start_ms: float, duration_ms: float) -> TimedChunk:
    return TimedChunk(
        "audio",
        start_ms,
        duration_ms,
        0,
        bytes(round(duration_ms * PCM16_BYTES_PER_MS)),
        format=PCM16,
    )


def atd_chunk(token: str, t_ms: float, *, playing: bool = False) -> TimedChunk:
    payload = {"token": f"<|{token}|>", "t_ms": t_ms, "playing": playing}
    return replace(
        control_chunk("fish.atd", t_ms, **payload), format=SESSION_CONTROL_INTERNAL
    )


def internal_chunk(event: str, t_ms: float = 0, **fields: object) -> TimedChunk:
    return replace(
        control_chunk(event, t_ms, **fields), format=SESSION_CONTROL_INTERNAL
    )


def audio_frames(message: dict[str, object]) -> int:
    content = message["content"]
    assert isinstance(content, list)
    encoded = content[0]["input_audio"]["data"]
    with wave.open(io.BytesIO(base64.b64decode(encoded))) as source:
        return source.getnframes()


def events(
    outputs: list[TimedChunk], event: str, chunk_format: str = SESSION_CONTROL
) -> list[TimedChunk]:
    return [c for c in outputs if c.format == chunk_format and control_type(c) == event]


def texts(outputs: list[TimedChunk]) -> list[str]:
    return [c.payload["text"] for c in outputs if c.format == TEXT_DELTA]


class FakeThinker:
    """A chat-completions endpoint that records every prompt it receives.

    With echo_frames the reply is the frame count of the newest user audio, so a test can tell which prompt a spoken reply answers. With hold_first the first request stays open until the dialog cancels it.
    """

    def __init__(
        self,
        content: str = "answer",
        finish_reason: str = "stop",
        *,
        echo_frames: bool = False,
        hold_first: bool = False,
    ) -> None:
        self.content = content
        self.finish_reason = finish_reason
        self.echo_frames = echo_frames
        self.hold_first = hold_first
        self.prompts: list[list[dict[str, object]]] = []
        self.arrival = asyncio.Event()
        self.cancelled = asyncio.Event()

    def frames(self) -> list[int]:
        return [audio_frames(prompt[-1]) for prompt in self.prompts]

    async def requests(self, count: int) -> None:
        while len(self.prompts) < count:
            self.arrival.clear()
            await asyncio.wait_for(self.arrival.wait(), WAIT_S)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        prompt = json.loads(request.content)["messages"]
        self.prompts.append(prompt)
        self.arrival.set()
        if self.hold_first and len(self.prompts) == 1:
            try:
                await asyncio.Future()
            finally:
                self.cancelled.set()
        else:
            pass
        content = str(audio_frames(prompt[-1])) if self.echo_frames else self.content
        choice = {
            "finish_reason": self.finish_reason,
            "message": {"role": "assistant", "content": content},
        }
        return httpx.Response(200, json={"choices": [choice]})


class DialogSession:
    """Drives a FishDialog through process(); send returns once the dialog has handled each chunk."""

    def __init__(
        self, thinker: FakeThinker, config: FishDialogConfig | None = None
    ) -> None:
        if config is None:
            config = FishDialogConfig(
                kind="fish_audio_dialog", base_url="http://fish/v1", model="fish"
            )
        else:
            pass
        self.dialog = FishDialog(config, transport=httpx.MockTransport(thinker.handle))
        self.queue: asyncio.Queue[TimedChunk | None] = asyncio.Queue()
        self.outputs: list[TimedChunk] = []
        self.emitted = asyncio.Event()
        self.task: asyncio.Task[None] | None = None

    def record(self, chunk: TimedChunk) -> None:
        self.outputs.append(chunk)
        self.emitted.set()

    async def stream(self) -> AsyncIterator[TimedChunk]:
        while (chunk := await self.queue.get()) is not None:
            yield chunk
            self.queue.task_done()
        self.queue.task_done()

    async def __aenter__(self) -> "DialogSession":
        self.task = asyncio.create_task(self.dialog.process(self.stream(), self.record))
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        assert self.task is not None
        try:
            if exc is None:
                await self.queue.put(None)
                await asyncio.wait_for(self.task, WAIT_S)
            else:
                self.task.cancel()
                await asyncio.wait({self.task})
        finally:
            await self.dialog.close()

    async def send(self, *chunks: TimedChunk) -> None:
        assert self.task is not None
        for chunk in chunks:
            await self.queue.put(chunk)
            handled = asyncio.ensure_future(self.queue.join())
            await asyncio.wait(
                {handled, self.task},
                timeout=WAIT_S,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if self.task.done():
                handled.cancel()
                self.task.result()
            else:
                pass
            assert handled.done(), "the dialog did not take the next chunk"

    async def control(self, chunk: TimedChunk) -> None:
        await self.dialog.control(chunk)

    async def until(
        self, event: str, count: int = 1, chunk_format: str = SESSION_CONTROL
    ) -> None:
        while len(events(self.outputs, event, chunk_format)) < count:
            self.emitted.clear()
            await asyncio.wait_for(self.emitted.wait(), WAIT_S)

    async def until_text(self, count: int = 1) -> None:
        while len(texts(self.outputs)) < count:
            self.emitted.clear()
            await asyncio.wait_for(self.emitted.wait(), WAIT_S)
