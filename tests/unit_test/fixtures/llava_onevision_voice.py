# SPDX-License-Identifier: Apache-2.0
"""The voice graph of LLaVA-OneVision-2.5 as its launch file declares it, in its stage processes. Scripts stand in for the language model and for the models that listen, and a loopback server for both speech services."""

from __future__ import annotations

import asyncio
import json
import threading
from collections import defaultdict
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from sglang_omni.audio.semantic_vad import SemanticEOUModel
from sglang_omni.audio.vad import VADConfig
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.schema import PipelineConfig
from sglang_omni.models.llava_onevision2_5.payloads import LiveStep
from sglang_omni.models.llava_onevision2_5.session_events import (
    SESSION_EVENT_FORMAT,
    AnswerEvent,
    ControlEvent,
    event_chunk,
)
from sglang_omni.models.streaming_cascade.base import control_chunk
from sglang_omni.models.turn_detection.session import TurnDetectionHooks
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    COMMIT,
    PCM16,
    PCM_F32,
    SESSION_CONTROL,
    SPEECH_ERROR,
    TEXT_DELTA,
    control_type,
)
from sglang_omni.scheduling.session import (
    ChunkEmitter,
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.utils.json import JsonValue
from tests.unit_test.fixtures.session_pipeline import LoudnessDetector

LAUNCH_FILE = Path(__file__).parents[3] / "examples/llava_onevision2_5/voice.yaml"
UNIT_MS = 200
WAIT_LIMIT_SECONDS = 20
# note (Yanchuan): the user says them by their place here, which is how loud the samples are.
UTTERANCES = (
    "Um.",
    "What is this?",
    "Say nothing.",
    "Tell me a story.",
    "Is it broken?",
    "Are you talking?",
)


class ScriptedModel(SessionHooks):
    """Speaks up about a bright picture and answers a question by what it asks for. A story has no end until it is cancelled."""

    def __init__(self) -> None:
        self.emitters: dict[SessionIdentity, ChunkEmitter] = {}
        self.answer_count = 0
        self.stories: set[int] = set()

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.stories.clear()

    def attach_output_stream(
        self, session_identity: SessionIdentity, emit: ChunkEmitter
    ) -> None:
        self.emitters[session_identity] = emit

    def close(self, session_identity: SessionIdentity) -> None:
        pass

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        answer = event.payload["answer"]
        if answer in self.stories:
            self.stories.remove(answer)
            end = AnswerEvent(event="end", step=0, text="", end_reason="cancelled")
            self.emitters[session_identity](event_chunk(end, 0, turn=answer))
        else:
            pass

    def answer_to(self, step: LiveStep) -> str:
        """An empty one is silence."""
        question = step.question
        if question is None:
            is_bright = any(visual.pixel_values.mean() > 0 for visual in step.visuals)
            return "The light is on." if is_bright else ""
        elif "nothing" in question:
            return ""
        elif "story" in question:
            return "And the story goes on."
        elif "broken" in question:
            return "This is broken."
        elif "talking" in question:
            return "Yes." if self.stories else "No."
        else:
            return f"At 3 seconds: You asked at {step.milliseconds}: {question}"

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        text = self.answer_to(LiveStep.from_dict(payload.data))
        answer = self.answer_count if text else None
        self.answer_count += 1
        events: list[ControlEvent | AnswerEvent] = [
            ControlEvent(
                event="control",
                step=chunk.seq,
                control="response" if text else "silence",
                answer=answer,
            ),
            *(
                AnswerEvent(event="text", step=0, text=f"{word} ", end_reason=None)
                for word in text.split()
            ),
        ]
        if "story" in text:
            self.stories.add(answer)
        elif text:
            events.append(
                AnswerEvent(event="end", step=0, text="", end_reason="finished")
            )
        else:
            pass
        for event in events:
            self.emitters[context.session_identity](event_chunk(event, 0, turn=answer))
        payload.data = None
        return payload


class PassingStage(ScriptedModel):
    """The vision stage; the script looks at the pixels themselves."""

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        return payload


class FinishedSentences(SemanticEOUModel):
    """Takes every pause for the end of what the user has to say."""

    def predict(self, audio: np.ndarray, sample_rate: int) -> float:
        return 1.0


def create_thinker(model_path: str, **settings: JsonValue) -> SessionScheduler:
    return SessionScheduler(ScriptedModel())


def create_vision_encoder(model_path: str, **settings: JsonValue) -> SessionScheduler:
    return SessionScheduler(PassingStage())


def create_turn_detection(
    model_path: str, eagerness: str, silence_duration_ms: int, **settings: JsonValue
) -> SessionScheduler:
    """The real stage; speech is any sound at all."""
    vad_config = VADConfig(silence_duration_ms=silence_duration_ms)
    return SessionScheduler(
        TurnDetectionHooks(FinishedSentences(), eagerness, vad_config, LoudnessDetector)
    )


@contextmanager
def serve_speech() -> Iterator[str]:
    """A recognizer that knows an utterance by its loudness, and a speaker that takes a tenth of a second for every text and fails at a broken one."""

    class Handler(BaseHTTPRequestHandler):
        def answer(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Sample-Rate", "24000")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self.answer(200, b'{"data": []}')

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path.endswith("/audio/transcriptions"):
                wav = body[body.index(b"RIFF") :]
                end = 8 + int.from_bytes(wav[4:8], "little")
                loudness = np.frombuffer(wav[44:end], "<i2").max()
                transcript = {"text": UTTERANCES[loudness - 1]}
                self.answer(200, json.dumps(transcript).encode())
            elif "broken" in json.loads(body)["input"]:
                self.answer(503, b"")
            else:
                self.answer(200, bytes(2 * 2400))

        def log_message(self, format: str, *arguments: str) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def launched_config(options: dict[str, str], model_path: str) -> PipelineConfig:
    """What serve makes of the launch file, a model path and these options."""
    manager = ConfigManager.from_file(str(LAUNCH_FILE), model_path_override=model_path)
    return manager.merge_config(options)


@asynccontextmanager
async def running_graph(checkpoint_directory: Path) -> AsyncIterator[Coordinator]:
    """The launch file itself, except for the services and the stages that need weights. The client also gets the events of the model."""
    factories = {
        "turn_detection": f"{__name__}.create_turn_detection",
        "vision_encoder": f"{__name__}.create_vision_encoder",
        "thinker": f"{__name__}.create_thinker",
    }
    with serve_speech() as url:
        options = {
            "session_nodes.asr.base_url": url,
            "session_nodes.tts.base_url": url,
            "vision_encoder.gpu": "null",
            "thinker.gpu": "null",
            "thinker.gpu_memory_fraction": "null",
        }
        config = launched_config(options, str(checkpoint_directory))
        stages = [
            stage.model_copy(
                update={"factory_path": factories.get(stage.name, stage.factory_path)}
            )
            for stage in config.stages
        ]
        publish = {**config.session_publish, "model": [SESSION_EVENT_FORMAT]}
        changes = {"stages": stages, "services": [], "session_publish": publish}
        runner = MultiProcessPipelineRunner(config.model_copy(update=changes))
        await runner.start()
        try:
            yield runner.coordinator
        finally:
            await runner.stop()


class Conversation:
    """Sends the microphone and the camera in units of 200 milliseconds, and keeps what comes back: the events, which are controls, formats and what the model samples, with their turn, and the text and the audio of every turn."""

    def __init__(self, coordinator: Coordinator, identity: SessionIdentity) -> None:
        self.coordinator = coordinator
        self.identity = identity
        self.events: list[tuple[str, int | None]] = []
        self.texts: defaultdict[int, str] = defaultdict(str)
        self.audio_ms: defaultdict[int, float] = defaultdict(float)
        self.has_changed = asyncio.Condition()
        self.input_count = 0
        self.milliseconds = 0.0
        self.reader = asyncio.create_task(self.read())

    async def read(self) -> None:
        async for output in self.coordinator.session_outputs(self.identity):
            event, turn = output.format, output.turn
            if output.kind == "input_done":
                event, turn = "input_done", output.input_seq
            elif event == TEXT_DELTA:
                self.texts[turn] += output.payload["text"]
            elif event == PCM_F32:
                self.audio_ms[turn] += output.duration_ms
            elif event == SESSION_EVENT_FORMAT:
                event, turn = output.payload.get("control", "answer"), None
            elif event == SESSION_CONTROL:
                has_failed = SPEECH_ERROR in output.payload
                event = "turn.failed" if has_failed else control_type(output)
            else:
                pass
            async with self.has_changed:
                self.events.append((event, turn))
                self.has_changed.notify_all()

    async def wait_for(self, event: str, turn: int | None, count: int = 1) -> None:
        async with asyncio.timeout(WAIT_LIMIT_SECONDS), self.has_changed:
            await self.has_changed.wait_for(
                lambda: self.events.count((event, turn)) >= count
            )

    async def send(self, chunk: TimedChunk) -> None:
        """Send one chunk and wait until the graph has taken it. It takes the end of the input when it has nothing more to say."""
        chunk = replace(chunk, seq=self.input_count)
        self.input_count += 1
        await self.coordinator.append_session(self.identity, chunk)
        await self.wait_for("input_done", chunk.seq)

    async def send_unit(self, utterance: str | None = None) -> None:
        loudness = 0 if utterance is None else UTTERANCES.index(utterance) + 1
        samples = np.full(16 * UNIT_MS, loudness, "<i2").tobytes()
        await self.send(
            TimedChunk(AUDIO, self.milliseconds, UNIT_MS, 0, samples, format=PCM16)
        )
        self.milliseconds += UNIT_MS

    async def say(self, utterance: str) -> None:
        """Two units of speech and two of silence, after which a finished sentence has ended."""
        for unit in (utterance, utterance, None, None):
            await self.send_unit(unit)

    async def ask_by_hand(self, utterance: str) -> None:
        """One unit of speech and a commit, for a conversation without detection."""
        transcript_count = self.events.count(("transcript", None))
        await self.send_unit(utterance)
        await self.send(control_chunk(COMMIT, self.milliseconds))
        await self.wait_for("transcript", None, transcript_count + 1)

    async def end_input(self) -> None:
        await self.send(
            TimedChunk(AUDIO, self.milliseconds, 0, 0, b"", format=PCM16, eos=True)
        )


@asynccontextmanager
async def open_conversation(
    coordinator: Coordinator, *, has_detection: bool = True
) -> AsyncIterator[Conversation]:
    params = {} if has_detection else {"turn_detection": None}
    identity = await coordinator.open_session(OmniRequest(None, params=params))
    conversation = Conversation(coordinator, identity)
    try:
        yield conversation
    finally:
        await coordinator.close_session(identity)
        await asyncio.wait({conversation.reader}, timeout=WAIT_LIMIT_SECONDS)
