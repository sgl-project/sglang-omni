# SPDX-License-Identifier: Apache-2.0
"""The Talker stage's speech rules, over a stand-in for the Talker's service."""

import asyncio
import base64
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from sglang_omni.models.llada3_live.config import DECISION_FORMAT
from sglang_omni.models.llada3_live.speech import (
    TRUNCATED_REPLY_ERROR,
    SpeechHooks,
    SpeechSession,
)
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    CONTROL,
    INTERRUPT,
    PCM16,
    SESSION_CONTROL,
    SPEECH_ERROR,
    TEXT_DELTA,
    TOOL_CALL,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_STARTED,
    control_type,
)
from sglang_omni.scheduling.session import SessionContext

FRAME_SAMPLES = 1920
SPEECH_LEAD_MS = 800


class FakeInput:
    def __init__(self, is_truncated: bool) -> None:
        self.is_truncated = is_truncated
        self.token_ids: list[int] = []
        self.is_finished = False

    async def push(self, token_ids: list[int]) -> None:
        self.token_ids.extend(token_ids)

    async def finish(self) -> None:
        if self.is_truncated:
            raise UnicodeDecodeError("utf-8", b"\xe4", 0, 1, "unexpected end of data")
        else:
            self.is_finished = True


class FakeService:
    """Records the streams a session opens; the test plays the Talker's events."""

    def __init__(self, *, is_truncated: bool = False) -> None:
        self.is_truncated = is_truncated
        self.streams: list[SimpleNamespace] = []
        self.cancelled: list[str] = []

    async def create(self, language: str, attributes: list[str]) -> SimpleNamespace:
        stream = SimpleNamespace(
            id=f"speech-{len(self.streams)}",
            language=language,
            attributes=attributes,
            events=asyncio.Queue(),
            mapped=FakeInput(self.is_truncated),
            input_done=False,
        )
        self.streams.append(stream)
        return stream

    async def cancel(self, speech_id: str) -> None:
        if speech_id not in self.cancelled:
            self.cancelled.append(speech_id)
            stream = next(s for s in self.streams if s.id == speech_id)
            stream.events.put_nowait({"type": "cancelled"})
        else:
            pass

    def frame(self, index: int, value: float = 0.5) -> None:
        pcm = np.full(FRAME_SAMPLES, value, dtype="<f4").tobytes()
        self.streams[index].events.put_nowait(
            {"type": "audio", "pcm_f32_base64": base64.b64encode(pcm).decode()}
        )

    def done(self, index: int) -> None:
        self.streams[index].events.put_nowait({"type": "done"})


def decision(
    state: str = "silence",
    tokens: tuple[int, ...] = (),
    text: str = "",
    *,
    attributes: tuple[str, ...] = (),
    turn_eos: bool = False,
    delegation_started: bool = False,
    delegations: tuple[str, ...] = (),
) -> dict[str, object]:
    return {
        "state": state,
        "text_token_ids": list(tokens),
        "spoken_text": text,
        "attributes": list(attributes),
        "turn_eos": turn_eos,
        "delegation_started": delegation_started,
        "delegations": [
            {"id": f"call-{index}", "content": goal}
            for index, goal in enumerate(delegations)
        ],
    }


class Call:
    def __init__(
        self,
        service: FakeService | None = None,
        speech_lead_ms: float = SPEECH_LEAD_MS,
    ) -> None:
        self.service = service or FakeService()
        self.chunks: list[TimedChunk] = []
        self.errors: list[BaseException] = []
        self.session = SpeechSession(self.service, speech_lead_ms)
        self.session.emit = self.chunks.append
        self.session.fail = self.errors.append
        self.session.start()
        self.seq = 0

    async def step(self, is_voiced: bool = False, **fields: object) -> None:
        await self.session.step(decision(**fields), self.seq, is_voiced)
        self.seq += 1
        await settle()

    def kinds(self) -> list[tuple[str, int | None]]:
        return [
            (control_type(chunk) or chunk.format, chunk.turn) for chunk in self.chunks
        ]


async def settle() -> None:
    for _ in range(50):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_reply_is_spoken_and_ends_after_its_audio() -> None:
    call = Call()
    await call.step(state="response", tokens=(1, 2), text="你好", attributes=("喜悦",))
    await call.step(state="response", tokens=(3,), text="。", turn_eos=True)
    stream = call.service.streams[0]
    assert (stream.language, stream.attributes) == ("chinese", ["喜悦"])
    assert stream.mapped.token_ids == [1, 2, 3]
    assert stream.mapped.is_finished and stream.input_done
    assert call.kinds() == [(TURN_STARTED, 1), (TEXT_DELTA, 1), (TEXT_DELTA, 1)]
    call.service.frame(0)
    call.service.frame(0)
    call.service.done(0)
    await settle()
    audio = [chunk for chunk in call.chunks if chunk.modality == AUDIO]
    assert [(c.t_start_ms, c.duration_ms, c.format, c.turn) for c in audio] == [
        (0.0, 80.0, PCM16, 1),
        (80.0, 80.0, PCM16, 1),
    ]
    assert np.frombuffer(audio[0].payload, dtype="<i2").tolist() == [16384] * 1920
    assert call.kinds()[-1] == (TURN_DONE, 1)
    assert not call.service.cancelled and not call.errors
    await call.session.close()


@pytest.mark.asyncio
async def test_english_reply_and_audio_before_the_turn_ends() -> None:
    call = Call()
    await call.step(state="response", tokens=(1,), text="Hello")
    call.service.frame(0)
    call.service.done(0)
    await settle()
    assert call.service.streams[0].language == "english"
    assert TURN_DONE not in [kind for kind, _ in call.kinds()]
    await call.step(state="response", turn_eos=True)
    assert call.kinds()[-1] == (TURN_DONE, 1)
    await call.session.close()


@pytest.mark.asyncio
async def test_listen_drops_the_reply_and_keeps_later_audio_out() -> None:
    call = Call()
    await call.step(state="response", tokens=(1,), text="好的", turn_eos=True)
    call.service.frame(0)
    await settle()
    await call.step(is_voiced=True, state="listen")
    assert call.kinds()[-1] == (TURN_INTERRUPTED, 1)
    assert call.service.cancelled == ["speech-0"]
    call.service.frame(0)
    await call.step(is_voiced=True, state="listen")
    assert call.kinds()[-1] == (TURN_INTERRUPTED, 1)
    await call.step(state="response", tokens=(2,), text="短一点")
    assert call.kinds()[-2:] == [(TURN_STARTED, 2), (TEXT_DELTA, 2)]
    assert len(call.service.streams) == 2
    await call.session.close()


@pytest.mark.asyncio
async def test_new_reply_replaces_one_the_client_still_hears() -> None:
    call = Call()
    await call.step(state="response", tokens=(1,), text="一", turn_eos=True)
    call.service.done(0)
    await settle()
    assert call.kinds()[-1] == (TURN_DONE, 1)
    await call.step(state="response", tokens=(2,), text="二", turn_eos=True)
    assert call.kinds()[-3:] == [
        (TURN_INTERRUPTED, 1),
        (TURN_STARTED, 2),
        (TEXT_DELTA, 2),
    ]
    call.service.done(1)
    await settle()
    await call.session.delivered(2)
    await call.step(state="response", tokens=(3,), text="三")
    assert call.kinds()[-3:] == [(TURN_DONE, 2), (TURN_STARTED, 3), (TEXT_DELTA, 3)]
    await call.session.close()


@pytest.mark.asyncio
async def test_client_stop_mutes_the_rest_of_the_turn() -> None:
    call = Call()
    await call.step(state="response", tokens=(1,), text="一")
    await call.session.stop()
    assert call.kinds()[-1] == (TURN_INTERRUPTED, 1)
    await call.step(state="response", tokens=(2,), text="二")
    await call.step(state="response", tokens=(3,), text="三", turn_eos=True)
    assert call.kinds()[-1] == (TURN_INTERRUPTED, 1)
    await call.step(state="response", tokens=(4,), text="四")
    assert call.kinds()[-2:] == [(TURN_STARTED, 2), (TEXT_DELTA, 2)]
    assert call.service.streams[1].mapped.token_ids == [4]
    await call.session.close()


@pytest.mark.asyncio
async def test_second_client_stop_keeps_the_turn_muted() -> None:
    """A repeated stop unmuted the turn the first one stopped, and the rest of that turn came back as a new reply."""
    call = Call()
    await call.step(state="response", tokens=(1,), text="一")
    await call.session.stop()
    await call.session.stop()
    await call.step(state="response", tokens=(2,), text="二")
    assert call.kinds()[-1] == (TURN_INTERRUPTED, 1)
    assert len(call.service.streams) == 1
    await call.session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_split_across_chunks", [False, True])
async def test_stopped_turn_delivers_its_delegation_once(
    is_split_across_chunks: bool,
) -> None:
    call = Call()
    await call.step(state="response", tokens=(1,), text="我来查")
    await call.session.stop()
    if is_split_across_chunks:
        await call.step(state="response", delegation_started=True)
        await call.step(state="response", turn_eos=True, delegations=("查天气",))
    else:
        await call.step(
            state="response",
            delegation_started=True,
            turn_eos=True,
            delegations=("查天气",),
        )
    assert call.kinds()[2:] == [
        (TURN_INTERRUPTED, 1),
        (TURN_STARTED, 2),
        (TOOL_CALL, 2),
        (TURN_DONE, 2),
    ]
    assert len(call.service.streams) == 1
    await call.session.close()


@pytest.mark.asyncio
async def test_frames_wait_until_the_reply_has_played_to_within_the_lead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every synthesized frame left at once, so a reply longer than about two minutes overran the session's output budget."""
    waits: list[float] = []
    sleep = asyncio.sleep

    async def record(delay: float) -> None:
        if delay > 0:
            waits.append(delay)
        await sleep(0)

    monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: 100.0)
    monkeypatch.setattr(asyncio, "sleep", record)
    call = Call(speech_lead_ms=160)
    await call.step(state="response", tokens=(1,), text="好", turn_eos=True)
    for _ in range(5):
        call.service.frame(0)
    call.service.done(0)
    await settle()
    assert waits == pytest.approx([0.08, 0.16])
    assert len([chunk for chunk in call.chunks if chunk.modality == AUDIO]) == 5
    await call.session.close()


@pytest.mark.asyncio
async def test_delegation_closes_the_speech_and_calls_on_the_same_reply() -> None:
    call = Call()
    await call.step(
        state="response", tokens=(1,), text="我来查", delegation_started=True
    )
    assert call.service.streams[0].mapped.is_finished
    await call.step(state="response", turn_eos=True, delegations=("查天气",))
    tool_call = call.chunks[-1]
    assert (tool_call.format, tool_call.turn) == (TOOL_CALL, 1)
    assert tool_call.payload["calls"] == [
        {"id": "call-0", "name": "start_task", "arguments": {"goal": "查天气"}}
    ]
    # The user has not spoken since: the acknowledgement plays on through a listen.
    await call.step(state="listen")
    assert TURN_INTERRUPTED not in [kind for kind, _ in call.kinds()]
    call.service.done(0)
    await settle()
    assert call.kinds()[-1] == (TURN_DONE, 1)
    await call.step(is_voiced=True, state="listen")
    assert call.kinds()[-1] == (TURN_INTERRUPTED, 1)
    await call.session.close()


@pytest.mark.asyncio
async def test_reply_that_ends_inside_a_character_releases_its_stream() -> None:
    call = Call(FakeService(is_truncated=True))
    await call.step(state="response", tokens=(1,), text="", turn_eos=True)
    assert call.service.cancelled == ["speech-0"]
    done = call.chunks[-1]
    assert control_type(done) == TURN_DONE
    assert done.payload[SPEECH_ERROR] == TRUNCATED_REPLY_ERROR
    assert not call.errors
    await call.session.close()


def test_hooks_publish_each_decision_on_its_append() -> None:
    hooks = SpeechHooks(FakeService(), SPEECH_LEAD_MS)
    identity = SessionIdentity("call", 1)
    read: list[TimedChunk] = []
    appended: list[TimedChunk] = []
    hooks.open(identity, None)
    hooks.attach_output_error_handler(identity, read.append)
    hooks.attach_output_stream(identity, read.append)
    context = SessionContext(
        session_identity=identity, cancelled=threading.Event(), emit=appended.append
    )
    chunk = TimedChunk(AUDIO, 800, 400, 2, b"\1\0" * 6400, format=PCM16)
    payload = SimpleNamespace(
        data=decision(state="response", tokens=(1,), text="好", turn_eos=True)
    )
    assert hooks.append(chunk, payload, context).data == {"accepted": True}
    (published,) = appended
    assert (published.format, published.seq, published.t_start_ms) == (
        DECISION_FORMAT,
        2,
        800,
    )
    assert published.payload == {
        "state": "response",
        "text": "好",
        "attributes": [],
        "turn_eos": True,
        "delegation_started": False,
        "delegations": [],
    }
    assert [control_type(c) or c.format for c in read] == [TURN_STARTED, TEXT_DELTA]
    hooks.control(
        identity,
        TimedChunk(CONTROL, 0, 0, 0, {"type": INTERRUPT}, format=SESSION_CONTROL),
    )
    assert control_type(read[-1]) == TURN_INTERRUPTED
    hooks.append(
        TimedChunk(AUDIO, 1200, 0, 3, b"", format=PCM16, eos=True), payload, context
    )
    assert len(appended) == 1
    # The last chunk of the caller's audio carries a decision like any other.
    last = TimedChunk(AUDIO, 1200, 400, 3, b"\1\0" * 6400, format=PCM16, eos=True)
    hooks.append(
        last, SimpleNamespace(data=decision(state="response", turn_eos=True)), context
    )
    assert len(appended) == 2
    hooks.close(identity)
    assert not hooks.sessions
