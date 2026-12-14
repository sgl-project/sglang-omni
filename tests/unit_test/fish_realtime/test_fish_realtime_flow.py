# SPDX-License-Identifier: Apache-2.0
"""Exercise the ATD, dialog and speech component contracts without GPU weights."""

import asyncio
import base64
import io
import json
import threading
import wave
from types import SimpleNamespace

import httpx
import pytest

from sglang_omni.audio import vad
from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.fish_realtime.atd import FishAtdHooks
from sglang_omni.models.streaming_cascade.base import control_chunk
from sglang_omni.models.streaming_cascade.components import COMPONENTS
from sglang_omni.proto import OmniRequest
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    COMMIT,
    CONFIGURE,
    INTERRUPT,
    PCM16,
    PCM_F32,
    SEGMENTATION_MODE,
    SERVER_VAD,
    TEXT_DELTA,
    TURN_DONE,
    TURN_INTERRUPTED,
    control_type,
    edge_event,
    is_interrupted_reply,
)
from sglang_omni.scheduling.session import SessionContext
from tests.unit_test.fixtures.fish_realtime_fakes import (
    PROFILE,
    DialogSession,
    FakeThinker,
    atd_chunk,
    audio_frames,
    events,
    internal_chunk,
    pcm_chunk,
    texts,
)

ATD_FIRST_FRAME_MS = 335
ATD_FRAME_MS = 320


@pytest.mark.parametrize("select_at", ["open", "configure"])
def test_server_vad_keeps_a_short_pause_and_ends_after_800_ms(monkeypatch, select_at):
    monkeypatch.setattr(vad, "load_silero_stream", lambda: None)
    monkeypatch.setattr(
        vad.StreamingVAD, "infer", lambda self, frame: float(frame.any())
    )
    detector = FishAtdHooks(SimpleNamespace(reset=lambda: None))
    identity = SessionIdentity("fish-vad", 0)
    settings = {"turn_detection": {"type": SERVER_VAD}}
    detector.open(
        identity,
        OmniRequest(inputs=None, params=settings if select_at == "open" else {}),
    )
    events = []
    context = SessionContext(
        session_identity=identity, cancelled=threading.Event(), emit=events.append
    )
    voice, silence = b"\x00\x40" * 640, bytes(1280)
    packets = [voice] * 8 + [silence] * 9 + [voice] * 7 + [silence] * 20
    try:
        if select_at == "configure":
            detector.append(
                control_chunk(CONFIGURE, **settings), SimpleNamespace(), context
            )
        for index, pcm in enumerate(packets):
            detector.append(
                TimedChunk("audio", index * 40, 40, index, pcm, format=PCM16),
                SimpleNamespace(),
                context,
            )
        assert b"".join(c.payload for c in events if c.format == PCM16) == b"".join(
            packets
        )
        assert [
            (c.payload["token"], c.payload["t_ms"])
            for c in events
            if control_type(c) == "fish.atd"
        ] == [("<|user_turn_taken|>", 32), ("<|user_turn_end|>", 1760)]
    finally:
        detector.close(identity)


@pytest.mark.asyncio
async def test_pcm_to_eager_draft_commit_and_speech():
    config = ConfigManager.from_file(str(PROFILE)).config.component_graph()
    dialog = COMPONENTS.build(config.node("dialog").component)
    speaker = COMPONENTS.build(config.node("tts").component)
    await dialog.client.aclose()
    await speaker.client.aclose()
    heard = []
    spoken = []
    drafted = asyncio.Event()
    delivered = asyncio.Event()
    tokens = iter(["user_turn_taken", "user_turn_end_eager", "user_turn_end"])

    def predict(samples, *, playing):
        return SimpleNamespace(decoded_token=f"<|{next(tokens)}|>")

    def completion(request):
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        content = body["messages"][-1]["content"][0]["input_audio"]
        with wave.open(io.BytesIO(base64.b64decode(content["data"]))) as wav:
            assert wav.getframerate() == 16000
            heard.append(wav.readframes(wav.getnframes()))
        drafted.set()
        assert body["max_tokens"] == 2048
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Hello. How can I help?"},
                    }
                ]
            },
        )

    def speech(request):
        assert request.url.path == "/v1/audio/speech"
        body = json.loads(request.content)
        assert body["response_format"] == "pcm" and body["stream"]
        spoken.append(body)
        return httpx.Response(
            200, headers={"X-Sample-Rate": "24000"}, content=b"\x00\x40" * 1000
        )

    dialog.client = httpx.AsyncClient(transport=httpx.MockTransport(completion))
    speaker.client = httpx.AsyncClient(transport=httpx.MockTransport(speech))
    queues = {name: asyncio.Queue() for name in ("dialog", "tts")}
    public = []

    async def inputs(name):
        while (chunk := await queues[name].get()) is not None:
            yield chunk

    graph = ConfigManager.from_file(str(PROFILE)).config.session_graph()
    detector = FishAtdHooks(SimpleNamespace(step=predict, reset=lambda: None))
    identity = SessionIdentity("fish-test", 0)
    detector.open(identity, OmniRequest(inputs=None))

    def route(name, chunk):
        event = control_type(chunk)
        if graph.control_targets(name, event):
            assert event == "fish.playback"
            detector.control(identity, chunk)
            return
        if graph.is_published(name, chunk.format):
            public.append(chunk)
            if name == "tts" and event == TURN_DONE:
                delivered.set()
        for reader in graph.reading_nodes(name, chunk.format):
            queues[reader].put_nowait(chunk)

    tasks = [
        asyncio.create_task(
            component.process(
                inputs(name), lambda chunk, source=name: route(source, chunk)
            )
        )
        for name, component in [("dialog", dialog), ("tts", speaker)]
    ]
    context = SessionContext(
        session_identity=identity,
        cancelled=threading.Event(),
        emit=lambda chunk: route("fish_atd", chunk),
    )
    pcm = b"\x01\x00" * (3 * 5120 + 240)
    try:
        split = 2 * (2 * 5120 + 240)
        for index, (start, part) in enumerate([(0, pcm[:split]), (split, pcm[split:])]):
            detector.append(
                TimedChunk(
                    "audio", start / 32, len(part) / 32, index, part, format=PCM16
                ),
                SimpleNamespace(),
                context,
            )
            if index == 0:
                await asyncio.wait_for(drafted.wait(), 2)
                assert not spoken and not any(
                    c.format in (PCM_F32, TEXT_DELTA) for c in public
                )
        await asyncio.wait_for(delivered.wait(), 3)
        assert heard == [pcm[: 2 * 2 * 5120]]
        assert [body["input"] for body in spoken] == ["Hello.", "How can I help?"]
        (reference,) = spoken[0]["references"]
        assert spoken[1]["references"] == [reference]
        assert (PROFILE.parents[2] / reference["audio_path"]).is_file()
        assert reference["text"].strip()
        assert [c.format for c in public].count(TEXT_DELTA) == 1
        assert any(c.format == PCM_F32 for c in public)
        assert sum(control_type(c) == TURN_DONE for c in public) == 1
    finally:
        for queue in queues.values():
            queue.put_nowait(None)
        try:
            await asyncio.wait_for(asyncio.gather(*tasks), 3)
        finally:
            detector.close(identity)
            await dialog.close()
            await speaker.close()


@pytest.mark.asyncio
async def test_resumed_speech_retracts_draft_and_barge_in_retires_one_reply():
    """Resumed speech cancels the eager draft and keeps it out of history; a backchannel leaves the reply alone and a new turn interrupts it once."""
    config = ConfigManager.from_file(str(PROFILE)).config.component_graph()
    thinker = FakeThinker("Second answer.", hold_first=True)
    async with DialogSession(thinker, config.node("dialog").component) as session:
        await session.send(
            pcm_chunk(0, 20),
            atd_chunk("user_turn_taken", 20),
            atd_chunk("user_turn_end_eager", 20),
        )
        await thinker.requests(1)
        await session.send(atd_chunk("user_turn_resumed", 20))
        assert thinker.cancelled.is_set()
        await session.send(pcm_chunk(20, 20), atd_chunk("user_turn_end", 40))
        await session.until_text()
        await session.send(atd_chunk("user_backchannel", 40))
        assert not events(session.outputs, TURN_INTERRUPTED)
        await session.send(atd_chunk("user_turn_taken", 40))
    assert len(events(session.outputs, TURN_INTERRUPTED)) == 1
    assert texts(session.outputs) == ["Second answer."]
    answered = thinker.prompts[1]
    assert [message["role"] for message in answered] == ["system", "user"]
    assert audio_frames(answered[-1]) == 640


class RecordingAtdEngine:
    """Stands in for the ATD model and records the playback state of each 320 ms decision."""

    def __init__(self) -> None:
        self.playing: list[bool] = []

    def reset(self) -> None:
        pass

    def step(self, samples: object, playing: bool = False) -> SimpleNamespace:
        self.playing.append(playing)
        return SimpleNamespace(decoded_token="<|background_user_silent|>")


@pytest.mark.asyncio
async def test_client_cancel_reaches_atd_when_playback_stop_is_fenced():
    """A client cancel fences the dialog's own playback stop, so ATD learns of the stop from the interrupt and ignores the cancelled turn's late events."""
    config = ConfigManager.from_file(str(PROFILE)).config
    graph = config.session_graph()
    engine = RecordingAtdEngine()
    detector = FishAtdHooks(engine)
    identity = SessionIdentity("fish-cancel", 0)
    detector.open(identity, OmniRequest(inputs=None))
    context = SessionContext(
        session_identity=identity, cancelled=threading.Event(), emit=lambda chunk: None
    )
    fenced_turns: list[int] = []
    delivered: list[TimedChunk] = []

    def atd_hears_playback() -> bool:
        if engine.playing:
            start_ms = ATD_FIRST_FRAME_MS + ATD_FRAME_MS * (len(engine.playing) - 1)
            duration_ms = ATD_FRAME_MS
        else:
            start_ms, duration_ms = 0, ATD_FIRST_FRAME_MS
        detector.append(pcm_chunk(start_ms, duration_ms), SimpleNamespace(), context)
        return engine.playing[-1]

    class RoutedSession(DialogSession):
        def record(self, chunk: TimedChunk) -> None:
            super().record(chunk)
            if fenced_turns and is_interrupted_reply(chunk, fenced_turns[0]):
                return
            else:
                pass
            for target, _ in graph.control_targets("dialog", edge_event(chunk)):
                if target == "fish_atd":
                    detector.control(identity, chunk)
                    delivered.append(chunk)
                else:
                    pass

    dialog_config = config.component_graph().node("dialog").component
    try:
        async with RoutedSession(FakeThinker(), dialog_config) as session:
            await session.send(
                internal_chunk(SEGMENTATION_MODE, enabled=False),
                pcm_chunk(0, 20),
                control_chunk(COMMIT, 20),
            )
            assert atd_hears_playback()
            first_start = delivered[-1]
            fenced_turns.append(first_start.turn)
            cancel = control_chunk(INTERRUPT, 20, turn=first_start.turn)
            await session.control(cancel)
            assert [control_type(event) for event in delivered] == [
                "fish.playback",
                INTERRUPT,
            ]
            assert not atd_hears_playback()
            detector.control(identity, first_start)
            assert not atd_hears_playback()
            await session.send(pcm_chunk(20, 20), control_chunk(COMMIT, 40))
            detector.control(identity, cancel)
            assert atd_hears_playback()
    finally:
        detector.close(identity)
