# SPDX-License-Identifier: Apache-2.0
"""Turn boundaries and reply delivery for Fish Realtime."""

import base64
import io
import wave

import pytest

from sglang_omni.models.streaming_cascade.fish_dialog import (
    FishDialog,
    FishDialogConfig,
    spoken_reply,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    COMMIT,
    PCM16,
    REPLY_TRUNCATED,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    SPEECH_STOPPED,
    TURN_DONE,
    control_type,
)


def make_dialog() -> FishDialog:
    config = FishDialogConfig(
        kind="fish_audio_dialog", base_url="http://fish/v1", model="fish"
    )
    return FishDialog(config)


def pcm_chunk(start_ms: float, duration_ms: float, payload: bytes) -> TimedChunk:
    return TimedChunk("audio", start_ms, duration_ms, 0, payload, format=PCM16)


async def atd(dialog: FishDialog, token: str, t_ms: float = 0.0, playing: bool = False):
    await dialog.handle(
        TimedChunk(
            "control",
            t_ms,
            0,
            0,
            {
                "type": "fish.atd",
                "token": f"<|{token}|>",
                "t_ms": t_ms,
                "playing": playing,
            },
            format=SESSION_CONTROL_INTERNAL,
        )
    )


def nframes(wav_b64: str) -> int:
    with wave.open(io.BytesIO(base64.b64decode(wav_b64))) as source:
        return source.getnframes()


def sent_nframes(messages: list) -> int:
    return nframes(messages[-1]["content"][0]["input_audio"]["data"])


def test_spoken_reply_keeps_answer_cut_at_token_budget():
    assert (
        spoken_reply({"finish_reason": "length", "message": {"content": "answer"}})
        == "answer"
    )
    assert spoken_reply({"finish_reason": "length", "message": {"content": ""}}) == ""


@pytest.mark.asyncio
async def test_truncated_reply_flags_turn_done():
    dialog = make_dialog()
    output: list[TimedChunk] = []
    dialog.emit = output.append

    async def chat(messages):
        return "answer", True

    dialog.complete = chat
    try:
        await atd(dialog, "user_turn_taken", 0)
        await dialog.handle(pcm_chunk(0, 20, bytes(640)))
        await atd(dialog, "user_turn_end", 20)
        await dialog.publication
        done = [
            c
            for c in output
            if control_type(c) == TURN_DONE and c.format == SESSION_CONTROL_INTERNAL
        ]
        assert len(done) == 1 and done[0].payload.get(REPLY_TRUNCATED) is True
    finally:
        await dialog.close()


@pytest.mark.asyncio
async def test_confirmed_end_without_taken_commits_candidate_speech():
    dialog = make_dialog()
    prompts: list[list] = []

    async def chat(messages):
        prompts.append(messages)
        return "hi", False

    dialog.emit = lambda chunk: None
    dialog.complete = chat
    try:
        await dialog.handle(pcm_chunk(0, 20, bytes(640)))
        await atd(dialog, "background_user_speak", 20)
        assert not dialog.speaking
        await atd(dialog, "user_turn_end", 20)
        await dialog.publication
        assert len(prompts) == 1 and dialog.active
    finally:
        await dialog.close()


@pytest.mark.asyncio
async def test_forced_end_reissues_full_audio_while_confirmed_end_reuses_draft():
    async def run(end_token: str | None) -> tuple[list[int], int]:
        dialog = make_dialog()
        sent: list[int] = []

        async def chat(messages):
            sent.append(sent_nframes(messages))
            return "ok", False

        dialog.emit = lambda chunk: None
        dialog.complete = chat
        try:
            await atd(dialog, "user_turn_taken", 0)
            await dialog.handle(pcm_chunk(0, 20, bytes(640)))
            await atd(dialog, "user_turn_end_eager", 20)
            await dialog.request
            await dialog.handle(pcm_chunk(20, 20, bytes(640)))
            if end_token is None:
                await dialog.handle(
                    TimedChunk(
                        "control", 40, 0, 0, {"type": COMMIT}, format=SESSION_CONTROL
                    )
                )
            else:
                await atd(dialog, end_token, 40)
            await dialog.publication
            return sent, nframes(dialog.history[-1].audio)
        finally:
            await dialog.close()

    forced_sent, forced_history = await run(None)
    assert forced_sent[-1] == 640 and forced_history == 640
    confirmed_sent, confirmed_history = await run("user_turn_end")
    assert confirmed_sent == [320] and confirmed_history == 640


@pytest.mark.asyncio
async def test_automatic_commit_ignores_residual_lookback():
    dialog = make_dialog()

    async def chat(messages):
        return "x", False

    dialog.emit = lambda chunk: None
    dialog.complete = chat
    try:
        await atd(dialog, "user_turn_taken")
        await dialog.handle(pcm_chunk(0, 20, bytes(640)))
        await atd(dialog, "user_turn_end", 20)
        await dialog.publication
        await dialog.handle(pcm_chunk(20, 40, bytes(1280)))
        await dialog.handle(
            TimedChunk("control", 60, 0, 0, {"type": COMMIT}, format=SESSION_CONTROL)
        )
        assert dialog.turn == 1 and dialog.active and dialog.reply == "x"
    finally:
        await dialog.close()


@pytest.mark.asyncio
async def test_playback_backchannel_is_ignored_even_when_active_was_cleared():
    """A late playback backchannel and silent end must not start a second reply."""
    dialog = make_dialog()

    async def chat(messages):
        return "r", False

    dialog.emit = lambda chunk: None
    dialog.complete = chat
    try:
        await atd(dialog, "user_turn_taken", 0)
        await dialog.handle(pcm_chunk(0, 20, bytes(640)))
        await atd(dialog, "user_turn_end", 20)
        await dialog.publication
        assert dialog.active
        await dialog.handle(
            TimedChunk(
                "control", 20, 0, 0, {"type": TURN_DONE}, format=SESSION_CONTROL, turn=1
            )
        )
        await dialog.handle(pcm_chunk(20, 20, bytes(640)))
        await atd(dialog, "user_backchannel", 40, playing=True)
        assert not dialog.speaking
        for start_ms, token in [(40, "background_user_silent"), (60, "user_turn_end")]:
            await dialog.handle(pcm_chunk(start_ms, 20, bytes(640)))
            await atd(dialog, token, start_ms + 20)
        assert dialog.turn == 1 and not dialog.active
    finally:
        await dialog.close()


@pytest.mark.asyncio
async def test_idle_backchannel_turn_ends_on_silence_timeout():
    dialog = make_dialog()
    prompts: list[list] = []

    async def chat(messages):
        prompts.append(messages)
        return "y", False

    dialog.emit = lambda chunk: None
    dialog.complete = chat
    try:
        await atd(dialog, "user_backchannel", 0, playing=False)
        assert dialog.speaking and dialog.backchannel_turn
        await dialog.handle(pcm_chunk(0, 20, bytes(640)))
        for frame in range(dialog.config.backchannel_silence_chunks):
            assert dialog.request is None
            await atd(dialog, "background_user_silent", 20 + frame)
        await dialog.publication
        assert len(prompts) == 1 and not dialog.backchannel_turn and dialog.active
    finally:
        await dialog.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_ms", [40, 320])
async def test_utterance_limit_forces_full_reply(tail_ms: int) -> None:
    """Speech reaching the limit must retire an eager draft and keep the session open."""
    dialog = make_dialog()
    dialog.config.max_utterance_seconds = 1
    events: list[TimedChunk] = []
    dialog.emit = events.append

    async def chat(messages):
        return str(sent_nframes(messages)), False

    dialog.complete = chat
    try:
        await atd(dialog, "user_turn_taken")
        await dialog.handle(pcm_chunk(0, 960, bytes(30720)))
        await atd(dialog, "user_turn_end_eager", 960)
        await dialog.handle(pcm_chunk(960, tail_ms, bytes(32 * tail_ms)))
        await dialog.publication
        assert dialog.reply == "16000"
        assert [c.t_start_ms for c in events if control_type(c) == SPEECH_STOPPED] == [
            1000
        ]
        frame_end_ms = 960 + tail_ms
        await atd(dialog, "background_user_speak", frame_end_ms)
        await dialog.handle(pcm_chunk(frame_end_ms, 320, bytes(10240)))
        await atd(dialog, "user_turn_end", frame_end_ms + 320)
        assert dialog.turn == 1 and dialog.active
    finally:
        await dialog.close()
