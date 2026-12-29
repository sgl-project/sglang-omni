# SPDX-License-Identifier: Apache-2.0
"""Loopback OpenAI-compatible and realtime services for the cascade tests."""

import base64
import json
import threading
import time
from collections.abc import Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import NamedTuple

import numpy as np
import pytest
import yaml
from websockets.http11 import Request, Response
from websockets.sync.server import ServerConnection, serve

from sglang_omni.models.streaming_cascade.config import StreamingCascadePipelineConfig

SPEECH_SAMPLES = np.array([0, 16384, -16384], dtype="<i2")
CHAT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


class TentativeTtsEvents(NamedTuple):
    first_started: threading.Event
    first_release: threading.Event
    second_started: threading.Event


@pytest.fixture
def backend_requests():
    return []


@pytest.fixture
def tentative_tts_events():
    return TentativeTtsEvents(*(threading.Event() for _ in range(3)))


@pytest.fixture(params=["streaming"])
def backends(request, backend_requests, tentative_tts_events):
    """Loopback transcription, chat SSE, streaming speech and forced alignment on one HTTP server.

    In the streaming scenario the chat holds its reply until the
    speech service has sent audio, so a cascade that waits for the whole reply fails.
    """
    scenario = request.param
    audio_sent = threading.Event()
    received_audio, received_words, received_messages = [], [], []

    class Handler(BaseHTTPRequestHandler):
        def send(self, content_type: str, body: bytes = b"", **headers) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_GET(self):
            if self.path == "/health":
                self.send("application/json", b'{"status": "ready"}')
            else:
                assert self.path == "/v1/models"
                self.send("application/json", json.dumps({"data": []}).encode())

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/v1/audio/transcriptions":
                assert b'name="file"' in body and b"RIFF" in body
                received_audio.append(body)
                if scenario.startswith("tentative"):
                    text = (
                        "Earlier question"
                        if len(received_audio) == 1
                        else "Follow-up" if scenario == "tentative_confirmed" else ""
                    )
                    self.send("application/json", json.dumps({"text": text}).encode())
                else:
                    self.send("application/json", b'{"text": " test question "}')
            elif self.path == "/v1/chat/completions":
                self.chat(json.loads(body))
            elif self.path == "/v1/audio/speech":
                request = json.loads(body)
                assert request["response_format"] == "pcm" and request["stream"] is True
                reference = {"audio_path": "/tmp/ref.wav", "text": "ref"}
                assert request["references"] == [reference]
                received_words.append(request["input"])
                if scenario.startswith("tentative") and len(received_words) == 1:
                    tentative_tts_events.first_started.set()
                    if not tentative_tts_events.first_release.wait(60):
                        self.send_response(503)
                        self.end_headers()
                        return
                    else:
                        pass
                elif (
                    scenario in ("tentative_backlog", "tentative_confirmed")
                    and request["input"] == "Second."
                ):
                    tentative_tts_events.second_started.set()
                else:
                    pass
                if scenario == "speech_tool_failed_speech" and len(received_words) == 1:
                    self.send_response(500)
                    self.end_headers()
                    return
                else:
                    pass
                if scenario == "english_tts":
                    spoken_chinese = any(
                        "\u4e00" <= char <= "\u9fff" for char in request["input"]
                    )
                    assert request["language"] == (
                        "Chinese" if spoken_chinese else "English"
                    )
                else:
                    assert "language" not in request
                labeled = scenario != "unlabeled_rate"
                rate = {"X-Sample-Rate": "24000"} if labeled else {}
                pcm = SPEECH_SAMPLES.tobytes()
                if scenario == "long_audio":
                    pcm *= 8000
                else:
                    pass
                self.send("audio/pcm", pcm[:3], **rate)
                self.wfile.write(pcm[3:])
                self.wfile.flush()
                if scenario != "speech_tool" or request["input"] == "world":
                    audio_sent.set()
                else:
                    pass
            elif self.path == "/align" and scenario == "failed_align":
                self.send_response(500)
                self.end_headers()
            elif self.path == "/align":
                backend_requests.append(json.loads(body))
                self.send("application/json", b'{"boundaries": []}')
            else:
                self.send_response(404)
                self.end_headers()

        def chat(self, request: dict) -> None:
            assert request["model"] == CHAT_MODEL
            if request.get("min_tokens", 0) > request["max_tokens"]:
                self.send_response(400)
                self.end_headers()
                return
            else:
                pass
            backend_requests.append(request)
            self.send("text/event-stream")
            if request["max_tokens"] == 1 and request["messages"] == [
                {"role": "user", "content": "Hi"}
            ]:
                self.event({"delta": {"content": "Hi"}, "finish_reason": None})
                finish_reason = {
                    "failed_probe": "abort",
                    "length_chat": "length",
                }.get(scenario, "stop")
                self.event({"delta": {}, "finish_reason": finish_reason})
                self.wfile.write(b"data: [DONE]\n\n")
                return
            else:
                received_messages.append(request["messages"])
            if scenario.startswith("speech_tool"):
                self.call_speech_tool(request["messages"])
                return
            else:
                pass
            if scenario.startswith("tentative"):
                response = "First. Second. " if len(received_messages) == 1 else "Next."
                deltas = [{"content": response}]
            else:
                deltas = [{"content": text} for text in ("Hel", "lo ", "world.")]
            finish_reason = {"failed_chat": "abort", "length_chat": "length"}.get(
                scenario, "stop"
            )
            for delta in deltas:
                self.event({"delta": delta, "finish_reason": None})
                if (
                    delta.get("content") == "Hel"
                    and scenario == "slow_first"
                    and len(received_messages) == 1
                ):
                    time.sleep(0.5)
                elif delta.get("content") == "lo " and scenario == "streaming":
                    assert audio_sent.wait(3), "TTS must start before LLM finishes"
                else:
                    pass
            self.event({"delta": {}, "finish_reason": finish_reason})
            self.wfile.write(b"data: [DONE]\n\n")

        def call_speech_tool(self, messages: list[dict]) -> None:
            """Withhold screen details until this turn has spoken its unpunctuated tail."""
            audio_sent.clear()
            self.event({"delta": {"reasoning_content": "Private thought."}})
            self.event({"delta": {"content": "Not spoken."}})
            for fragment in (
                {
                    "index": 0,
                    "id": f"call_{len(received_messages)}",
                    "function": {
                        "name": "tts_start",
                        "arguments": '{"text": "Hel',
                    },
                },
                {
                    "index": 0,
                    "function": {
                        "arguments": (
                            'lo world."'
                            if scenario == "speech_tool_failed_speech"
                            else 'lo world"'
                        )
                    },
                },
            ):
                self.event({"delta": {"tool_calls": [fragment]}, "finish_reason": None})
            if scenario == "speech_tool":
                assert audio_sent.wait(3), "TTS waited for the display-only argument"
            elif scenario == "speech_tool_late_screen":
                assert tentative_tts_events.first_release.wait(
                    10
                ), "turn.done waited for the screen argument"
            else:
                pass
            screen = {"arguments": ', "screen": "Full details."}'}
            self.event({"delta": {"tool_calls": [{"index": 0, "function": screen}]}})
            self.event({"delta": {}, "finish_reason": "tool_calls"})
            self.wfile.write(b"data: [DONE]\n\n")

        def event(self, choice: dict) -> None:
            data = json.dumps({"choices": [choice]})
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()

        def log_message(self, *arguments):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"
    if scenario.startswith("speech_tool"):
        settings = loopback_speech_tool_graph(base_url)
    elif scenario.startswith("tentative"):
        settings = loopback_tentative_graph(base_url)
    else:
        settings = loopback_graph(base_url)
    try:
        yield settings, received_audio, received_words, received_messages
    finally:
        tentative_tts_events.first_release.set()
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.fixture
def failing_realtime_transcription_server() -> Iterator[tuple[str, threading.Event]]:
    """A real WebSocket backend whose error follows the acknowledged microphone frame."""
    release_failure = threading.Event()

    def probe(connection: ServerConnection, request: Request) -> Response | None:
        if request.path == "/v1/models":
            return connection.respond(HTTPStatus.OK, '{"data": []}')
        else:
            return None

    def transcribe(websocket: ServerConnection) -> None:
        websocket.send(json.dumps({"type": "session.created"}))
        for encoded in websocket:
            event = json.loads(encoded)
            if event["type"] == "session.update":
                websocket.send(json.dumps({"type": "session.updated"}))
            else:
                assert event["type"] == "input_audio_buffer.append"
                assert release_failure.wait(10)
                websocket.send(
                    json.dumps(
                        {"type": "error", "error": {"message": "backend failed"}}
                    )
                )
                return

    with serve(transcribe, "127.0.0.1", 0, process_request=probe) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            port = server.socket.getsockname()[1]
            yield f"ws://127.0.0.1:{port}", release_failure
        finally:
            release_failure.set()
            server.shutdown()
            thread.join(5)


@pytest.fixture
def realtime_transcription_server():
    """A realtime transcription service that says one word per two appended frames."""
    appended: list[tuple[int, bytes]] = []
    client_events: list[str] = []
    spoken = ["hello", "there", "general", "kenobi"]

    def transcribe(websocket):
        path = "/v1/realtime?model=nvidia%2Fnemotron-3.5-asr-streaming-0.6b"
        assert websocket.request.path == path

        def send(kind: str, **fields) -> None:
            websocket.send(json.dumps({"type": kind, **fields}))

        send("session.created", event_id="e0")
        for encoded in websocket:
            event = json.loads(encoded)
            assert event["event_id"]
            client_events.append(event["type"])
            if event["type"] == "session.update":
                assert event["session"] == {"output_modalities": ["text"]}
                send("session.updated")
            elif event["type"] == "input_audio_buffer.append":
                seq = event["sglang"]["seq"]
                appended.append((seq, base64.b64decode(event["audio"])))
                send("sglang.input_audio.accepted", seq=seq)
                if len(appended) % 2 == 0:
                    word = spoken[len(appended) // 2 - 1]
                    delta = word if len(appended) == 2 else " " + word
                    send("response.output_text.delta", delta=delta)
                else:
                    pass
            elif event["type"] == "sglang.input_audio.end":
                text = " ".join(spoken[: len(appended) // 2])
                send("response.output_text.done", text=text)
                for kind in ("response.done", "sglang.input_audio.ended"):
                    send(kind)
                send("sglang.input_audio.drained")
            elif event["type"] == "session.close":
                send("session.closed")
                return
            else:
                raise AssertionError(event)

    with serve(transcribe, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            port = server.socket.getsockname()[1]
            yield f"ws://127.0.0.1:{port}", appended, client_events
        finally:
            server.shutdown()
            thread.join(5)


@pytest.fixture
def transcription_session_server():
    """A transcription-intent session that refreshes its partial every two appended frames and names the language in its final transcript."""
    appended: list[bytes] = []
    client_events: list[dict[str, object]] = []
    spoken = ["hello", "there", "general", "kenobi"]

    def transcribe(websocket):
        path = "/v1/realtime?intent=transcription&model=Qwen%2FQwen3-ASR-1.7B"
        assert websocket.request.path == path

        def send(kind: str, **fields) -> None:
            websocket.send(json.dumps({"type": kind, **fields}))

        send("session.created", session={"id": "s0", "decode_interval_ms": 2000})
        for encoded in websocket:
            event = json.loads(encoded)
            assert event["event_id"]
            client_events.append(event)
            if event["type"] == "session.update":
                send("session.updated", session={"id": "s0", **event["session"]})
            elif event["type"] == "input_audio_buffer.append":
                appended.append(base64.b64decode(event["audio"]))
                if len(appended) % 2 == 0:
                    text = " ".join(spoken[: len(appended) // 2])
                    send(
                        "transcription.segment",
                        segment_id=0,
                        audio_start_ms=0,
                        audio_end_ms=len(appended) * 20,
                        text=text,
                        is_final=False,
                        language="English",
                    )
                else:
                    pass
            elif event["type"] == "transcription.done":
                text = " ".join(spoken[: len(appended) // 2])
                send("input_audio_buffer.committed", segment_id=0)
                send(
                    "transcription.segment",
                    segment_id=0,
                    audio_start_ms=0,
                    audio_end_ms=len(appended) * 20,
                    text=text,
                    is_final=True,
                    language="English",
                )
                send("transcription.completed", text=text, language="English")
            else:
                raise AssertionError(event)

    with serve(transcribe, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            port = server.socket.getsockname()[1]
            yield f"ws://127.0.0.1:{port}", appended, client_events
        finally:
            server.shutdown()
            thread.join(5)


LOOPBACK_GRAPH = """
session_nodes:
  asr:
    kind: openai_transcription
    inputs: [input]
    base_url: URL
    model: openai/whisper-large-v3
    timeout_s: 5
  dialog:
    kind: dialog
    inputs: ["input:session", {kind: control, source: input, event: interrupt}, asr, {source: "llm:text_delta", feedback: true, overflow: drop_oldest, capacity: 1024}, {source: "tts:session", feedback: true, overflow: drop_oldest, capacity: 1024}, {kind: control, source: tts, event: reply.progress}]
  llm:
    kind: openai_chat
    inputs: [dialog, "input:session", {kind: control, source: dialog, event: interrupt}]
    base_url: URL
    model: Qwen/Qwen3-4B-Instruct-2507
    timeout_s: 5
  tts:
    kind: openai_speech
    inputs: [llm, "input:session", {kind: control, source: dialog, event: interrupt}]
    base_url: URL
    model: Qwen/Qwen3-TTS-12Hz-0.6B-Base
    reference_audio_path: /tmp/ref.wav
    reference_text: ref
    max_sentence_words: 1
    timeout_s: 5
session_publish:
  {asr: [transcript], dialog: [session], llm: [text_delta], tts: [pcm_f32le, session]}
"""


def loopback_speech_tool_graph(base_url: str) -> StreamingCascadePipelineConfig:
    """The loopback cascade with the model speaking through tts_start."""
    declaration = yaml.safe_load(LOOPBACK_GRAPH.replace("URL", base_url))
    nodes = declaration["session_nodes"]
    nodes["dialog"]["speech_tool"] = "tts_start"
    nodes["dialog"]["inputs"] += [
        {
            "source": "llm:tool_call",
            "feedback": True,
            "overflow": "drop_oldest",
            "capacity": 1024,
        },
        {
            "source": "llm:session",
            "feedback": True,
            "overflow": "drop_oldest",
            "capacity": 1024,
        },
    ]
    nodes["llm"]["tools"] = [{"name": "tts_start"}]
    nodes["tts"]["inputs"][0] = "dialog:tool_call"
    declaration["session_publish"] = {
        "asr": ["transcript"],
        "dialog": ["session"],
        "tts": ["text_delta", "pcm_f32le", "session"],
    }
    return StreamingCascadePipelineConfig(
        model_path="loopback", timeout_s=5, **declaration
    )


def loopback_graph(base_url: str) -> StreamingCascadePipelineConfig:
    """A commit-driven cascade of the OpenAI-compatible kinds, every one served at base_url."""
    declaration = yaml.safe_load(LOOPBACK_GRAPH.replace("URL", base_url))
    return StreamingCascadePipelineConfig(
        model_path="loopback", timeout_s=5, **declaration
    )


def loopback_tentative_graph(base_url: str) -> StreamingCascadePipelineConfig:
    """Use the VAD-to-ASR-to-Dialog routes in recovery integration tests."""
    declaration = yaml.safe_load(LOOPBACK_GRAPH.replace("URL", base_url))
    nodes = declaration["session_nodes"]
    nodes["vad"] = {
        "stages": ["vad"],
        "inputs": ["input:pcm16", "input:session"],
    }
    nodes["asr"]["inputs"].append("vad:session")
    nodes["dialog"]["inputs"].append("vad:session")
    declaration["session_publish"]["vad"] = ["session"]
    return StreamingCascadePipelineConfig(
        model_path="loopback", timeout_s=5, **declaration
    )
