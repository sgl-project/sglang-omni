# SPDX-License-Identifier: Apache-2.0
"""Native full-duplex Sophon-Realtime sessions without a server: the model's per-unit turn judgement, replies, barge-in, cancel and truncate."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator

import numpy as np
import pytest

from sglang_omni.models.sophon_realtime.duplex import SophonDuplexAdapter
from sglang_omni.models.sophon_realtime.duplex_backend import ReplyPiece, ReplyRequest
from sglang_omni.models.sophon_realtime.duplex_config import (
    SophonDuplexOptions,
    TurnEvidence,
)
from sglang_omni.models.sophon_realtime.history import CUT_MARK
from sglang_omni.models.sophon_realtime.session_audio import SPEECH_SAMPLE_RATE_HZ
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    PlaybackControl,
    ResponseFinished,
    ResponseStarted,
    SpeechStarted,
    TextDelta,
)
from sglang_omni.serve.realtime.types import Unit

UNIT_SAMPLES = 3200
# Action question answers in option order: idle (take the turn, keep waiting), speaking (keep talking, stop and listen)
WAITING = [0.05, 0.95]
FINISHED = [0.95, 0.05]
KEEP_TALKING = [0.99, 0.01]
STOP = [0.05, 0.95]
REPLY_TEXT = "Hello there, how are you doing today?"
REPLY_SECONDS = 2.0


class FakeBackend:
    """Scripted turn-question answers; each reply streams its text, then 2 s of audio in 0.2 s pieces."""

    def __init__(
        self,
        answers: list[list[float]],
        hold: asyncio.Event | None = None,
        hold_at: int = 2,
        reply_seconds: float = REPLY_SECONDS,
    ) -> None:
        self.answers = deque(answers)
        self.hold = hold
        self.hold_at = hold_at
        self.reply_seconds = reply_seconds
        self.requests: list[ReplyRequest] = []
        self.aborted: list[str] = []
        self.asked_seconds: list[float] = []
        self.speaking: deque[list[float]] = deque()
        self.speaking_asked = 0

    async def turn_probabilities(
        self, samples: np.ndarray, language: str, assistant_said: str, state: str
    ) -> list[float]:
        if state == "speaking":
            self.speaking_asked += 1
            return self.speaking.popleft() if self.speaking else KEEP_TALKING
        else:
            self.asked_seconds.append(samples.size / 16000)
            return self.answers.popleft() if self.answers else WAITING

    async def speak(
        self, request: ReplyRequest, request_id: str
    ) -> AsyncIterator[ReplyPiece]:
        self.requests.append(request)
        yield ReplyPiece(text=REPLY_TEXT)
        piece = int(0.2 * SPEECH_SAMPLE_RATE_HZ)
        for index in range(round(self.reply_seconds / 0.2)):
            if self.hold is not None and index == self.hold_at:
                await self.hold.wait()
            else:
                pass
            yield ReplyPiece(audio=np.full(piece, 0.1, np.float32))

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class Session:
    def __init__(self, backend: FakeBackend, **options: object) -> None:
        # The scripts answer three units of a finished turn before a reply starts.
        options = {"evidence_decay": 0.8, "evidence_bound": 2.0, **options}
        self.adapter = SophonDuplexAdapter(backend, SophonDuplexOptions(**options))
        self.events: list[object] = []
        self.index = 0

        async def emit(event: object, unit: Unit | None = None) -> None:
            self.events.append(event)

        self.emit = emit

    async def open(self, **config: object) -> None:
        await self.adapter.open("s1", config, self.emit)

    async def feed(self, seconds: float, voiced: bool) -> None:
        for _ in range(round(seconds / 0.2)):
            level = 0.2 if voiced else 0.0
            t = np.arange(UNIT_SAMPLES) / 16000
            pcm = (level * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2")
            unit = Unit(
                self.index, self.index * UNIT_SAMPLES, pcm.tobytes(), UNIT_SAMPLES
            )
            self.index += 1
            assert await self.adapter.process(unit) == UNIT_SAMPLES
            for _ in range(5):
                await asyncio.sleep(0)

    def of(self, kind: type) -> list:
        return [event for event in self.events if isinstance(event, kind)]


def test_evidence_accumulates_over_units() -> None:
    evidence = TurnEvidence(decay=0.8, bound=2.0)
    assert [evidence.update(0.9) for _ in range(3)] == [False, False, True]
    evidence.reset()
    assert not any(evidence.update(0.3) for _ in range(50))


def test_the_model_decides_when_to_speak() -> None:
    async def scenario() -> None:
        backend = FakeBackend([WAITING] * 8 + [FINISHED] * 3)
        session = Session(backend, language="en")
        await session.open()
        await session.feed(1.6, voiced=True)
        assert session.of(ResponseStarted) == []
        await session.feed(0.6, voiced=False)
        assert len(session.of(ResponseStarted)) == 1
        assert backend.asked_seconds[-1] == 2.0
        request = backend.requests[0]
        assert request.messages[-1]["role"] == "user"
        assert request.language == "en"
        assert "".join(event.text for event in session.of(TextDelta)) == REPLY_TEXT
        audio_bytes = sum(len(event.pcm) for event in session.of(AudioDelta))
        assert audio_bytes == int(REPLY_SECONDS * SPEECH_SAMPLE_RATE_HZ) * 2
        assert session.of(ResponseFinished)[0].status == "completed"
        # The model does not judge again until the reply has played out.
        asked = len(backend.asked_seconds)
        await session.feed(1.6, voiced=False)
        assert len(backend.asked_seconds) == asked
        await session.feed(0.6, voiced=True)
        assert len(backend.asked_seconds) > asked
        assert session.adapter.history.exchanges[-1].text == REPLY_TEXT
        assert session.adapter.history.exchanges[-1].audio is not None

    asyncio.run(scenario())


def test_speech_over_a_reply_stops_it_and_keeps_what_was_played() -> None:
    async def scenario() -> None:
        hold = asyncio.Event()
        backend = FakeBackend(
            [WAITING] + [FINISHED] * 3, hold=hold, hold_at=15, reply_seconds=6.0
        )
        session = Session(backend, language="en", barge_in="energy")
        await session.open()
        await session.feed(0.2, voiced=True)
        await session.feed(0.6, voiced=False)
        assert len(session.of(ResponseStarted)) == 1
        # Past the merge window, the user talks over the reply.
        await session.feed(2.0, voiced=False)
        await session.feed(0.4, voiced=True)
        finished = session.of(ResponseFinished)
        assert [(event.status, event.reason) for event in finished] == [
            ("cancelled", "turn_detected")
        ]
        assert len(backend.aborted) == 1
        kept = session.adapter.history.exchanges[-1]
        assert kept.text == "Hello there, how are you" + CUT_MARK
        # The voice that stopped the reply opens the next utterance.
        assert session.adapter.listened.size > 0

    asyncio.run(scenario())


def test_the_model_stops_the_reply_when_the_user_talks_over_it() -> None:
    async def scenario() -> None:
        hold = asyncio.Event()
        backend = FakeBackend(
            [WAITING] + [FINISHED] * 3, hold=hold, hold_at=15, reply_seconds=6.0
        )
        session = Session(backend, language="en")
        await session.open()
        await session.feed(0.2, voiced=True)
        await session.feed(0.6, voiced=False)
        # Voice over the reply that the model judges a back-channel or noise does not stop it.
        await session.feed(2.0, voiced=True)
        assert session.of(ResponseFinished) == []
        assert backend.speaking_asked >= 8
        backend.speaking.extend([STOP] * 2)
        await session.feed(0.4, voiced=True)
        finished = session.of(ResponseFinished)
        assert [(event.status, event.reason) for event in finished] == [
            ("cancelled", "turn_detected")
        ]
        assert session.adapter.history.exchanges[-1].text.endswith(CUT_MARK)

    asyncio.run(scenario())


def test_speech_right_after_a_reply_starts_merges_the_utterances() -> None:
    async def scenario() -> None:
        hold = asyncio.Event()
        backend = FakeBackend([WAITING] * 5 + [FINISHED] * 6, hold=hold)
        session = Session(backend, language="en", barge_in="energy")
        await session.open()
        await session.feed(1.0, voiced=True)
        await session.feed(0.6, voiced=False)
        first_user = backend.requests[0].messages[-1]
        await session.feed(0.4, voiced=True)
        assert session.of(ResponseFinished)[-1].reason == "turn_detected"
        assert session.adapter.history.exchanges == []
        backend.hold = None
        await session.feed(0.6, voiced=False)
        assert len(backend.requests) == 2
        merged_user = backend.requests[1].messages[-1]
        assert len(merged_user["content"][0]["input_audio"]["data"]) > len(
            first_user["content"][0]["input_audio"]["data"]
        )
        assert [message["role"] for message in backend.requests[1].messages] == [
            "system",
            "user",
        ]

    asyncio.run(scenario())


def test_client_cancel_and_truncate() -> None:
    async def scenario() -> None:
        hold = asyncio.Event()
        backend = FakeBackend([WAITING] + [FINISHED] * 3, hold=hold)
        session = Session(backend, language="en")
        await session.open()
        await session.feed(0.2, voiced=True)
        await session.feed(0.6, voiced=False)
        await session.adapter.cancel()
        assert session.of(ResponseFinished)[-1].reason == "client_cancelled"

        backend.hold = None
        backend.answers.extend([WAITING] + [FINISHED] * 3)
        await session.feed(0.2, voiced=True)
        await session.feed(0.6, voiced=False)
        await session.feed(2.4, voiced=False)
        finished = session.of(ResponseFinished)[-1]
        assert finished.status == "completed"
        assert session.adapter.history.exchanges[-1].text == REPLY_TEXT
        await session.adapter.truncate(finished.item_id, REPLY_SECONDS * 1000 / 4)
        assert session.adapter.history.exchanges[-1].text == "Hello" + CUT_MARK
        assert session.adapter.history.exchanges[-1].audio is None
        assert session.adapter.history.last_said == "Hello"

    asyncio.run(scenario())


@pytest.mark.parametrize(("heard_ms", "said"), [(0, ""), (500, "Hello")])
def test_truncate_before_cancel_limits_the_next_reply(heard_ms: int, said: str) -> None:
    async def scenario() -> None:
        backend = FakeBackend(
            [WAITING] + [FINISHED] * 3,
            hold=asyncio.Event(),
            hold_at=10,
            reply_seconds=4.0,
        )
        session = Session(backend, language="en")
        await session.open()
        await session.feed(0.2, voiced=True)
        await session.feed(0.6, voiced=False)
        await session.feed(1.2, voiced=False)
        item_id = session.of(AudioDelta)[0].item_id
        await session.adapter.truncate(item_id, heard_ms)
        await session.adapter.cancel()
        assert session.of(ResponseFinished)[-1].reason == "client_cancelled"
        history = session.adapter.history
        assert history.last_said == said
        assert history.exchanges[-1].audio is None

        backend.hold = None
        backend.answers.extend([WAITING] + [FINISHED] * 3)
        await session.feed(0.2, voiced=True)
        await session.feed(0.6, voiced=False)
        assert backend.requests[1].messages[-2] == {
            "role": "assistant",
            "content": said + CUT_MARK,
        }

    asyncio.run(scenario())


def test_session_instructions_and_sampling() -> None:
    async def scenario() -> None:
        backend = FakeBackend([WAITING] + [FINISHED] * 3)
        session = Session(backend, language="zh")
        await session.open(
            instructions="Be brief.",
            sglang={"sampling": {"temperature": 0.3}, "voice": "brand"},
        )
        await session.feed(0.2, voiced=True)
        await session.feed(0.6, voiced=False)
        request = backend.requests[0]
        assert request.messages[0] == {"role": "system", "content": "Be brief."}
        assert request.temperature == 0.3
        assert request.voice == "brand"
        assert request.language == "zh"

    asyncio.run(scenario())


def test_a_failed_reply_ends_its_response_and_the_session_listens_on() -> None:
    class FailingBackend(FakeBackend):
        async def speak(
            self, request: ReplyRequest, request_id: str
        ) -> AsyncIterator[ReplyPiece]:
            self.requests.append(request)
            raise RuntimeError("Request requires more tokens than the KV cache")
            yield ReplyPiece()

    async def scenario() -> None:
        backend = FailingBackend([WAITING] + [FINISHED] * 3)
        session = Session(backend, language="en")
        await session.open()
        await session.feed(0.2, voiced=True)
        await session.feed(0.6, voiced=False)
        await session.feed(0.4, voiced=True)
        finished = session.of(ResponseFinished)
        assert [(event.status, event.reason) for event in finished] == [
            ("failed", "error")
        ]
        assert session.adapter.reply is None
        assert len(backend.asked_seconds) == 6

    asyncio.run(scenario())


def test_silence_and_noise_alone_never_make_the_model_speak() -> None:
    async def scenario() -> None:
        backend = FakeBackend([FINISHED] * 40)
        session = Session(backend, language="en", listen_s=1.0, fallback_s=0.0)
        await session.open()
        # No voice yet: the model is not asked.
        await session.feed(2.0, voiced=False)
        assert backend.asked_seconds == []
        assert session.of(ResponseStarted) == []
        # Once the user has spoken, the model judges until listen_s after the voice.
        backend.answers = deque([WAITING] * 40)
        await session.feed(0.4, voiced=True)
        await session.feed(2.0, voiced=False)
        assert len(backend.asked_seconds) == 7
        assert session.of(ResponseStarted) == []

    asyncio.run(scenario())


def test_a_quiet_user_gets_a_fallback_reply() -> None:
    async def scenario() -> None:
        backend = FakeBackend([WAITING] * 40)
        session = Session(backend, language="en", fallback_s=1.0)
        await session.open()
        # A short blip of noise is not an utterance.
        await session.feed(0.2, voiced=True)
        await session.feed(1.6, voiced=False)
        assert session.of(ResponseStarted) == []
        # After an utterance, the model answers once the user has been quiet for fallback_s.
        await session.feed(0.6, voiced=True)
        await session.feed(0.8, voiced=False)
        assert session.of(ResponseStarted) == []
        await session.feed(0.4, voiced=False)
        assert len(session.of(ResponseStarted)) == 1

    asyncio.run(scenario())


def test_a_cancel_while_the_model_judges_talk_over_ends_the_reply_once() -> None:
    """A response.cancel that arrives while the model judges voice over the reply, or a second stop, must not end the session."""

    class SlowJudge(FakeBackend):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            self.judging = asyncio.Event()
            self.answer = asyncio.Event()

        async def turn_probabilities(
            self, samples: np.ndarray, language: str, assistant_said: str, state: str
        ) -> list[float]:
            if state == "speaking":
                self.judging.set()
                await self.answer.wait()
                return STOP
            else:
                return await super().turn_probabilities(
                    samples, language, assistant_said, state
                )

    async def scenario() -> None:
        hold = asyncio.Event()
        backend = SlowJudge([WAITING] + [FINISHED] * 3, hold=hold)
        session = Session(backend, language="en", stop_bound=0.5)
        await session.open()
        await session.feed(0.2, voiced=True)
        await session.feed(0.6, voiced=False)
        assert session.adapter.reply is not None
        feeding = asyncio.create_task(session.feed(0.6, voiced=True))
        await backend.judging.wait()
        cancelling = asyncio.create_task(session.adapter.cancel())
        await asyncio.sleep(0)
        backend.answer.set()
        await asyncio.gather(feeding, cancelling)
        finished = session.of(ResponseFinished)
        assert len(finished) == 1 and finished[0].status == "cancelled"
        assert session.adapter.reply is None
        # The session goes on.
        await session.feed(0.4, voiced=False)

    asyncio.run(scenario())


def test_speech_over_a_reply_whose_audio_was_all_sent_stops_the_client() -> None:
    """Audio goes out faster than it plays: after the response ended, speech over the rest of it still tells the client to stop playing."""

    async def scenario() -> None:
        backend = FakeBackend([WAITING] + [FINISHED] * 3, reply_seconds=6.0)
        session = Session(backend, language="en", barge_in="energy")
        controls: list[PlaybackControl] = []
        session.adapter.set_playback_control_sink(controls.append)
        await session.open()
        await session.feed(0.2, voiced=True)
        await session.feed(0.6, voiced=False)
        assert session.of(ResponseFinished)[-1].status == "completed"
        # Past the merge window, while the client still plays the reply, the user talks over it.
        await session.feed(2.4, voiced=False)
        await session.feed(0.4, voiced=True)
        assert len(session.of(SpeechStarted)) == 1
        assert [control.command for control in controls] == ["interrupt"]
        assert len(session.of(ResponseFinished)) == 1
        assert session.adapter.history.exchanges[-1].text.endswith(CUT_MARK)

    asyncio.run(scenario())


def test_a_failed_action_question_is_a_wait() -> None:
    """A full queue or an answer without probabilities leaves the turn undecided, as in the cascade policy; the fallback still answers."""

    class Failing(FakeBackend):
        async def turn_probabilities(
            self, samples: np.ndarray, language: str, assistant_said: str, state: str
        ) -> list[float]:
            self.asked_seconds.append(samples.size / 16000)
            if len(self.asked_seconds) % 2:
                raise RuntimeError("the request queue is full")
            else:
                raise ValueError("the action question gave no probabilities")

    async def scenario() -> None:
        backend = Failing([])
        session = Session(backend, language="en", fallback_s=1.0)
        await session.open()
        await session.feed(0.6, voiced=True)
        await session.feed(0.8, voiced=False)
        assert len(backend.asked_seconds) >= 4
        assert session.of(ResponseStarted) == []
        await session.feed(0.4, voiced=False)
        assert len(session.of(ResponseStarted)) == 1

    asyncio.run(scenario())


def test_blips_far_apart_do_not_add_up_to_a_fallback() -> None:
    async def scenario() -> None:
        backend = FakeBackend([WAITING] * 200)
        session = Session(backend, language="en")
        assert session.adapter.options.fallback_s > 0
        await session.open()
        for _ in range(5):
            await session.feed(0.2, voiced=True)
            await session.feed(6.0, voiced=False)
        assert session.of(ResponseStarted) == []

    asyncio.run(scenario())


def test_a_turn_question_in_flight_at_close_starts_no_reply() -> None:
    """close does not wait for a hanging turn question; its answer, coming after the close, must not start a reply nobody would abort."""

    class SlowIdle(FakeBackend):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            self.asking = asyncio.Event()
            self.answer = asyncio.Event()

        async def turn_probabilities(
            self, samples: np.ndarray, language: str, assistant_said: str, state: str
        ) -> list[float]:
            if state == "idle":
                self.asking.set()
                await self.answer.wait()
                return FINISHED
            else:
                return await super().turn_probabilities(
                    samples, language, assistant_said, state
                )

    async def scenario() -> None:
        backend = SlowIdle([])
        session = Session(backend, language="en", evidence_bound=0.5)
        await session.open()
        feeding = asyncio.create_task(session.feed(0.6, voiced=True))
        await backend.asking.wait()
        await session.adapter.close()
        backend.answer.set()
        await feeding
        assert backend.requests == []
        assert session.of(ResponseStarted) == []
        assert session.adapter.reply_task is None
        # Units after the close are taken and ignored.
        await session.feed(0.4, voiced=True)
        assert backend.requests == []

    asyncio.run(scenario())
