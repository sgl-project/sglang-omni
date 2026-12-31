# SPDX-License-Identifier: Apache-2.0
"""A Sophon-Realtime v2 session on /v1/realtime: the model takes the turn and the reply's events go out in order; speech over a reply stops it; the history keeps what was said."""

import asyncio
import time

import numpy as np

from sglang_omni.models.sophon_realtime_v2.backend import Piece
from sglang_omni.models.sophon_realtime_v2.config import SophonV2Options
from sglang_omni.models.sophon_realtime_v2.prompts import SophonV2Prompts
from sglang_omni.models.sophon_realtime_v2.session import (
    SophonV2Session,
    question_language,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    ResponseFinished,
    ResponseStarted,
    SpeechStarted,
    TextDelta,
)
from sglang_omni.serve.realtime.types import Unit

UNIT_SAMPLES = 320


class FakeBrain:
    def __init__(self, reply: str, said_seconds: float = 0.0) -> None:
        self.reply = reply
        self.said_seconds = said_seconds
        self.questions: list[tuple[str, str, int]] = []
        self.conversations = []

    async def turn_probabilities(self, samples, language, assistant_said, version):
        self.questions.append((language, assistant_said, version))
        return [0.95, 0.03, 0.01, 0.01]

    async def think(self, conversation, max_tokens):
        self.conversations.append(conversation)
        yield Piece(text="Easy.</think>")

    async def close_thought(self, conversation, thought):
        return ""

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(0.05)
        yield Piece(text=self.reply[len(said) :])
        yield Piece(is_end=True)

    async def say(self, text, voice, language):
        for _ in range(max(1, int(self.said_seconds / 0.1))):
            await asyncio.sleep(0.1 if self.said_seconds else 0)
            yield np.full(2400, 0.1, np.float32)


def units(samples: np.ndarray):
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    for index in range(0, len(pcm), UNIT_SAMPLES):
        chunk = pcm[index : index + UNIT_SAMPLES]
        yield Unit(
            index=index // UNIT_SAMPLES,
            start_sample=index,
            pcm=chunk.tobytes(),
            real_samples=len(chunk),
        )


def voice(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * 16000)) / 16000
    return (0.1 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


def quiet(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * 16000), np.float32)


async def stream(session: SophonV2Session, samples: np.ndarray) -> None:
    """Units in real time, as a client sends them."""
    for unit in units(samples):
        await session.process(unit)
        await asyncio.sleep(0.02)


async def converse(
    brain: FakeBrain, audio: list[np.ndarray]
) -> tuple[list, SophonV2Session]:
    events = []

    async def emit(event) -> None:
        events.append(event)

    session = SophonV2Session(brain, SophonV2Options(), SophonV2Prompts())
    await session.open("s", {"instructions": "You are Ada."}, emit)
    for samples in audio:
        await stream(session, samples)
    await asyncio.sleep(0.3)
    await session.close()
    return events, session


def test_the_model_takes_the_turn_and_the_reply_goes_out_in_order() -> None:
    brain = FakeBrain("Hello there, nice to meet you.")
    events, session = asyncio.run(converse(brain, [quiet(0.3), voice(1.0), quiet(0.8)]))
    kinds = [type(event) for event in events]
    assert kinds[0] is SpeechStarted
    started = kinds.index(ResponseStarted)
    assert kinds.index(TextDelta) > started and kinds.index(AudioDelta) > started
    finished = [event for event in events if isinstance(event, ResponseFinished)]
    assert len(finished) == 1 and finished[0].status == "completed"
    assert finished[0].text == "Hello there, nice to meet you."
    assert [exchange.assistant for exchange in session.history] == [finished[0].text]
    # The session's instructions are the speaker's.
    assert brain.conversations[0].instructions.startswith("You are Ada.")
    # The turn question is asked in Chinese by default, whatever the conversation's language.
    assert brain.questions[0] == ("zh", "", 1)


def test_speech_over_a_playing_reply_stops_it() -> None:
    brain = FakeBrain("Let me tell you a long story about the sea.", said_seconds=6.0)
    events, session = asyncio.run(
        converse(brain, [quiet(0.3), voice(1.0), quiet(3.0), voice(0.8), quiet(0.2)])
    )
    finished = [event for event in events if isinstance(event, ResponseFinished)]
    assert finished[0].status == "cancelled" and finished[0].reason == "barge_in"
    assert sum(isinstance(event, SpeechStarted) for event in events) == 2
    # What was said before the stop stays in the history.
    assert session.history[0].assistant == "Let me tell you a long story about the sea."


def test_the_turn_question_follows_the_conversation_language() -> None:
    assert question_language("en", "") == "en"
    assert question_language("en", "今天天气不错。") == "zh"
    assert question_language("zh", "Sure, here it is.") == "en"
    assert question_language("ja", "") == "en"
    assert question_language("en", "Sure, here it is.", "zh") == "zh"
    assert question_language("zh", "今天天气不错。", "en") == "en"


def test_prompts_give_the_thinker_the_character_and_the_reference_facts() -> None:
    prompts = SophonV2Prompts(
        speaker="Default.", speaker_extra="Rules.", about="Facts."
    )
    assert prompts.speaker_with("") == "Default.\n\nRules."
    assert prompts.speaker_with("You are Ada.") == "You are Ada.\n\nRules."
    assert prompts.thinker_with("") == "Facts."
    thinker = prompts.thinker_with("You are Ada.")
    assert thinker.startswith("You are Ada.\n\nReference facts") and thinker.endswith(
        "Facts."
    )


def test_an_instructions_update_reaches_the_next_reply() -> None:
    brain = FakeBrain("Done.")

    async def run():
        async def emit(event) -> None:
            pass

        session = SophonV2Session(brain, SophonV2Options(), SophonV2Prompts())
        await session.open("s", {"instructions": "You are Ada."}, emit)
        await session.update(
            {"instructions": "You are Ada.\nThe executor clicked Submit."}
        )
        await stream(session, np.concatenate([quiet(0.3), voice(1.0), quiet(0.8)]))
        await asyncio.sleep(0.3)
        await session.close()

    asyncio.run(run())
    assert "The executor clicked Submit." in brain.conversations[0].instructions


def test_a_given_text_is_said_verbatim_and_the_user_stops_it() -> None:
    brain = FakeBrain("Hello.", said_seconds=3.0)

    async def run():
        events = []

        async def emit(event) -> None:
            events.append(event)

        session = SophonV2Session(brain, SophonV2Options(), SophonV2Prompts())
        await session.open("s", {"instructions": ""}, emit)
        await session.say("Submit the form now? Please confirm or cancel.")
        await stream(session, quiet(0.5))
        await stream(session, voice(0.8))
        await asyncio.sleep(0.2)
        await session.close()
        return events

    events = asyncio.run(run())
    deltas = [event.text for event in events if isinstance(event, TextDelta)]
    assert deltas[0] == "Submit the form now? Please confirm or cancel."
    finished = [event for event in events if isinstance(event, ResponseFinished)]
    # The user's voice stopped it.
    assert finished[0].status == "cancelled"


def test_a_say_after_response_cancel_does_not_wait_for_the_cancelled_audio() -> None:
    class AheadBrain(FakeBrain):
        async def say(self, text, voice, language):
            # Three seconds of speech, sent at once: far ahead of playback.
            yield np.full(72000, 0.1, np.float32)

    async def run():
        events = []

        async def emit(event) -> None:
            events.append((time.monotonic(), event))

        session = SophonV2Session(
            AheadBrain("Stopping now."), SophonV2Options(), SophonV2Prompts()
        )
        await session.open("s", {"instructions": ""}, emit)
        await stream(session, np.concatenate([quiet(0.3), voice(1.0), quiet(0.8)]))
        await asyncio.sleep(0.2)
        cancelled_at = time.monotonic()
        await session.cancel()
        await session.say("OK, I've stopped.")
        await asyncio.sleep(0.6)
        await session.close()
        return cancelled_at, events

    cancelled_at, events = asyncio.run(run())
    said = [
        at
        for at, event in events
        if isinstance(event, TextDelta) and event.text == "OK, I've stopped."
    ]
    # The cancelled reply had three seconds of audio out: the client dropped them, so the say starts at once.
    assert said and said[0] - cancelled_at < 0.5


def test_a_short_sound_does_not_stop_a_say_and_its_reply_waits_for_it() -> None:
    brain = FakeBrain("Hello.", said_seconds=0.6)
    text = "Submit the form now? Please confirm or cancel."

    async def run():
        events = []

        async def emit(event) -> None:
            events.append(event)

        session = SophonV2Session(brain, SophonV2Options(), SophonV2Prompts())
        await session.open("s", {"instructions": ""}, emit)
        await session.say(text)
        await stream(session, np.concatenate([quiet(0.3), voice(0.15), quiet(2.5)]))
        await session.close()
        return events

    events = asyncio.run(run())
    ends = [event for event in events if isinstance(event, ResponseFinished)]
    # A cough is shorter than barge_ms: the say goes on to its end.
    assert ends[0].status == "completed" and ends[0].text == text
    # The turn the cough took is answered only after it: two responses are never open at once.
    open_now = 0
    for event in events:
        if isinstance(event, ResponseStarted):
            open_now += 1
            assert open_now == 1
        elif isinstance(event, ResponseFinished):
            open_now -= 1
        else:
            pass
    assert len(ends) == 2 and ends[1].text == "Hello."
