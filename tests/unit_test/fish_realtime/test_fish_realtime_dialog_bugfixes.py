# SPDX-License-Identifier: Apache-2.0
"""Turn boundaries and reply delivery for Fish Realtime, seen from the dialog's inputs, outputs and Thinker requests."""

import pytest

from sglang_omni.models.streaming_cascade.base import control_chunk
from sglang_omni.models.streaming_cascade.fish_dialog import FishDialogConfig
from sglang_omni.proto.streams import (
    COMMIT,
    REPLY_TRUNCATED,
    SESSION_CONTROL_INTERNAL,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_STARTED,
)
from tests.unit_test.fixtures.fish_realtime_fakes import (
    DialogSession,
    FakeThinker,
    atd_chunk,
    audio_frames,
    events,
    pcm_chunk,
    texts,
)


def dialog_config(**settings: object) -> FishDialogConfig:
    return FishDialogConfig(
        kind="fish_audio_dialog", base_url="http://fish/v1", model="fish", **settings
    )


def event_times_ms(outputs: list, event: str) -> list[float]:
    return [chunk.payload["t_ms"] for chunk in events(outputs, event)]


@pytest.mark.asyncio
async def test_reply_cut_at_token_budget_is_spoken_and_flagged():
    """A reply the Thinker cut at max_tokens is still spoken, and its turn.done says it was truncated."""
    thinker = FakeThinker("answer", finish_reason="length")
    async with DialogSession(thinker) as session:
        await session.send(
            atd_chunk("user_turn_taken", 0),
            pcm_chunk(0, 20),
            atd_chunk("user_turn_end", 20),
        )
        await session.until(TURN_DONE, chunk_format=SESSION_CONTROL_INTERNAL)
    done = events(session.outputs, TURN_DONE, SESSION_CONTROL_INTERNAL)
    assert [chunk.payload.get(REPLY_TRUNCATED) for chunk in done] == [True]
    assert texts(session.outputs) == ["answer"]


@pytest.mark.asyncio
async def test_confirmed_end_without_taken_answers_the_heard_speech():
    """ATD can confirm an end without reporting the turn start; the speech it heard is still answered."""
    thinker = FakeThinker("hi")
    async with DialogSession(thinker) as session:
        await session.send(pcm_chunk(0, 20), atd_chunk("background_user_speak", 20))
        assert not events(session.outputs, SPEECH_STARTED)
        await session.send(atd_chunk("user_turn_end", 20))
        await session.until_text()
    assert event_times_ms(session.outputs, SPEECH_STARTED) == [0]
    assert thinker.frames() == [320]
    assert texts(session.outputs) == ["hi"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("end", "turn_frames"), [("commit", [320, 640]), ("user_turn_end", [320])]
)
async def test_forced_end_reissues_full_audio_while_confirmed_end_reuses_draft(
    end: str, turn_frames: list[int]
) -> None:
    """An eager draft heard 20 of 40 ms. A forced commit asks again with all of it, a confirmed end keeps the draft's answer, and history keeps all 40 ms either way."""
    thinker = FakeThinker()
    async with DialogSession(thinker) as session:
        await session.send(
            atd_chunk("user_turn_taken", 0),
            pcm_chunk(0, 20),
            atd_chunk("user_turn_end_eager", 20),
        )
        await thinker.requests(1)
        ending = (
            control_chunk(COMMIT, 40)
            if end == "commit"
            else atd_chunk("user_turn_end", 40)
        )
        await session.send(pcm_chunk(20, 20), ending)
        await session.until_text()
        assert thinker.frames() == turn_frames
        await session.send(
            atd_chunk("user_turn_taken", 40),
            pcm_chunk(40, 20),
            atd_chunk("user_turn_end", 60),
        )
        await thinker.requests(len(turn_frames) + 1)
    history = thinker.prompts[-1][1:-1]
    assert [message["role"] for message in history] == ["user"]
    assert audio_frames(history[0]) == 640


@pytest.mark.asyncio
async def test_client_commit_after_a_reply_ignores_residual_lookback():
    """In ATD mode a client commit must not turn the unclaimed lookback audio after a reply into a second question."""
    thinker = FakeThinker()
    async with DialogSession(thinker) as session:
        await session.send(
            atd_chunk("user_turn_taken", 0),
            pcm_chunk(0, 20),
            atd_chunk("user_turn_end", 20),
        )
        await session.until_text()
        await session.send(pcm_chunk(20, 40), control_chunk(COMMIT, 60))
    assert len(thinker.prompts) == 1
    assert len(events(session.outputs, TURN_STARTED)) == 1
    assert not events(session.outputs, TURN_INTERRUPTED)


@pytest.mark.asyncio
async def test_playback_backchannel_is_ignored_even_after_playback_finished():
    """TTS can finish a reply before ATD reports a backchannel heard during playback; that backchannel and the silence after it start no second reply."""
    thinker = FakeThinker()
    async with DialogSession(thinker) as session:
        await session.send(
            atd_chunk("user_turn_taken", 0),
            pcm_chunk(0, 20),
            atd_chunk("user_turn_end", 20),
        )
        await session.until_text()
        await session.send(
            control_chunk(TURN_DONE, 20, turn=1),
            pcm_chunk(20, 20),
            atd_chunk("user_backchannel", 40, playing=True),
        )
        for start_ms, token in [(40, "background_user_silent"), (60, "user_turn_end")]:
            await session.send(pcm_chunk(start_ms, 20), atd_chunk(token, start_ms + 20))
    assert len(thinker.prompts) == 1
    assert len(events(session.outputs, SPEECH_STARTED)) == 1


@pytest.mark.asyncio
async def test_idle_backchannel_turn_ends_on_silence_timeout():
    """ATD starts no silence timeout after a backchannel heard while idle, so the dialog ends that turn after backchannel_silence_chunks silent decisions."""
    thinker = FakeThinker()
    config = dialog_config(backchannel_silence_chunks=3)
    async with DialogSession(thinker, config) as session:
        await session.send(atd_chunk("user_backchannel", 0), pcm_chunk(0, 20))
        for t_ms in (20, 21, 22):
            await session.send(atd_chunk("background_user_silent", t_ms))
        await session.until_text()
    assert event_times_ms(session.outputs, SPEECH_STARTED) == [0]
    assert event_times_ms(session.outputs, SPEECH_STOPPED) == [22]
    assert thinker.frames() == [320]


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_ms", [40, 320])
async def test_utterance_limit_forces_full_reply(tail_ms: int) -> None:
    """Speech reaching the limit retires an eager draft, answers exactly the limit, and keeps the session open."""
    thinker = FakeThinker(echo_frames=True)
    config = dialog_config(max_utterance_seconds=1)
    async with DialogSession(thinker, config) as session:
        await session.send(
            atd_chunk("user_turn_taken", 0),
            pcm_chunk(0, 960),
            atd_chunk("user_turn_end_eager", 960),
            pcm_chunk(960, tail_ms),
        )
        await session.until_text()
        frame_end_ms = 960 + tail_ms
        await session.send(
            atd_chunk("background_user_speak", frame_end_ms),
            pcm_chunk(frame_end_ms, 320),
            atd_chunk("user_turn_end", frame_end_ms + 320),
        )
    assert texts(session.outputs) == ["16000"]
    assert event_times_ms(session.outputs, SPEECH_STOPPED) == [1000]
    assert len(events(session.outputs, TURN_STARTED)) == 1
