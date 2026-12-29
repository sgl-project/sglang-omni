# SPDX-License-Identifier: Apache-2.0
"""The Sophon-Realtime Session nodes without a server: turn-taking, barge-in, merge, back-channel resume and truncate."""

import asyncio
import base64
import json
from collections import deque
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml

from sglang_omni.models.sophon_realtime.cascade import (
    SOPHON_CASCADE_FACTORY,
    SophonRealtimeCascadePipelineConfig,
)
from sglang_omni.models.sophon_realtime.history import CUT_MARK
from sglang_omni.models.sophon_realtime.policy import SophonPolicy
from sglang_omni.models.sophon_realtime.policy_config import SophonPolicyConfig
from sglang_omni.models.sophon_realtime.session_audio import (
    INPUT_SAMPLE_RATE_HZ,
    SPEECH_SAMPLE_RATE_HZ,
)
from sglang_omni.models.sophon_realtime.speaker import (
    RELEASE,
    REPLY_LINKS,
    ReplyLink,
    SophonReply,
    SophonReplyConfig,
)
from sglang_omni.models.streaming_cascade.base import control_chunk, text_chunk
from sglang_omni.models.streaming_cascade.session import ComponentSession
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    CONFIGURE,
    INTERRUPT,
    MESSAGES,
    PCM16,
    REPLY_DELIVERED,
    REPLY_PROGRESS,
    SPEECH_ERROR,
    TEXT,
    TRUNCATE,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_STARTED,
    control_type,
)

BASE_URL = "http://sophon.test/v1"
CHUNK_SECONDS = 0.1
FINISHED_ANSWER = [0.99, 0.01, 0.0, 0.0]
WAITING_ANSWER = [0.05, 0.9, 0.05, 0.0]
BACKCHANNEL_ANSWER = [0.1, 0.1, 0.8, 0.0]
REPLY_TEXT = "Hello there, how are you doing today?"
REPLY_AUDIO_MS = 2000.0


class Session:
    """A policy fed 100 ms PCM16 chunks in input time, with scripted turn-question answers."""

    def __init__(self, answers: list[list[float]], **options: object) -> None:
        self.policy = SophonPolicy(SophonPolicyConfig(base_url=BASE_URL, **options))
        self.out: list[TimedChunk] = []
        self.policy.emit = self.out.append
        self.policy.link = ReplyLink()
        self.answers = deque(answers)
        self.asked_seconds: list[float] = []

        async def turn_probabilities(samples: np.ndarray) -> list[float]:
            self.asked_seconds.append(samples.size / INPUT_SAMPLE_RATE_HZ)
            return self.answers.popleft() if self.answers else WAITING_ANSWER

        self.policy.turn_probabilities = turn_probabilities

    async def feed(self, seconds: float, voiced: bool) -> None:
        samples_per_chunk = int(CHUNK_SECONDS * INPUT_SAMPLE_RATE_HZ)
        for _ in range(round(seconds / CHUNK_SECONDS)):
            if voiced:
                t = np.arange(samples_per_chunk) / INPUT_SAMPLE_RATE_HZ
                samples = 0.2 * np.sin(2 * np.pi * 220 * t)
            else:
                samples = np.zeros(samples_per_chunk)
            pcm = (samples * 32767).astype("<i2").tobytes()
            self.policy.handle(
                TimedChunk(
                    AUDIO,
                    self.policy.input_ms,
                    CHUNK_SECONDS * 1000,
                    0,
                    pcm,
                    format=PCM16,
                )
            )
            for _ in range(3):
                await asyncio.sleep(0)

    def controls(self, kind: str) -> list[int | None]:
        return [chunk.turn for chunk in self.out if control_type(chunk) == kind]

    def requests(self) -> list[TimedChunk]:
        return [chunk for chunk in self.out if chunk.format == MESSAGES]

    async def speak_reply(self, turn: int, text: str = REPLY_TEXT) -> None:
        """What the speaker reports of a whole reply: its raw and shown text, 16 kHz audio and progress."""
        link = self.policy.link
        assert link is not None
        link.raw_text[turn] = text
        audio_samples = int(REPLY_AUDIO_MS * INPUT_SAMPLE_RATE_HZ / 1000)
        link.audio[turn] = [np.full(audio_samples, 0.1, np.float32)]
        link.generated.add(turn)
        self.policy.handle(text_chunk(text, turn, "en"))
        await self.policy.control(
            control_chunk(
                REPLY_PROGRESS,
                turn=turn,
                text_end=len(text),
                audio_ms=REPLY_AUDIO_MS,
            )
        )

    async def answered_turn(self) -> int:
        """The user says one sentence and pauses; the model judges it finished."""
        await self.feed(0.4, voiced=False)
        await self.feed(0.6, voiced=True)
        await self.feed(0.3, voiced=False)
        assert self.policy.reply is not None
        return self.policy.reply.turn


PROFILE = Path(__file__).parents[3] / "examples/sophon_realtime/realtime_4b_flash.yaml"


def test_finished_turn_releases_the_draft() -> None:
    async def scenario() -> None:
        session = Session([FINISHED_ANSWER])
        turn = await session.answered_turn()
        requests = session.requests()
        assert len(requests) == 1
        assert requests[0].payload["draft"] is True
        assert session.controls(RELEASE) == [turn]
        assert session.controls(TURN_STARTED) == [turn]
        assert session.asked_seconds[0] >= 0.6
        user = requests[0].payload["messages"][-1]
        assert user["role"] == "user"
        assert user["content"][0]["type"] == "input_audio"

    asyncio.run(scenario())


def test_speech_that_resumes_drops_the_draft() -> None:
    async def scenario() -> None:
        session = Session([])
        await session.feed(0.4, voiced=False)
        await session.feed(0.6, voiced=True)
        await session.feed(0.1, voiced=False)
        assert session.policy.draft is not None
        draft_turn = session.policy.draft.turn
        await session.feed(0.3, voiced=True)
        assert session.policy.draft is None
        assert session.controls(INTERRUPT) == [draft_turn]
        assert session.controls(RELEASE) == []

    asyncio.run(scenario())


def test_waiting_answers_reply_at_the_fallback() -> None:
    async def scenario() -> None:
        session = Session([WAITING_ANSWER] * 6, fallback_s=1.0)
        await session.feed(0.4, voiced=False)
        await session.feed(0.6, voiced=True)
        await session.feed(0.9, voiced=False)
        assert session.policy.reply is None
        await session.feed(0.2, voiced=False)
        assert session.policy.reply is not None

    asyncio.run(scenario())


async def barged_in_session() -> tuple[Session, int]:
    session = Session([FINISHED_ANSWER, BACKCHANNEL_ANSWER])
    turn = await session.answered_turn()
    await session.speak_reply(turn)
    # Past the merge window, the user talks over the reply.
    await session.feed(2.5, voiced=False)
    await session.feed(0.3, voiced=True)
    assert session.controls(TURN_INTERRUPTED) == [turn]
    session.policy.handle(
        control_chunk(REPLY_DELIVERED, turn=turn, audio_ms=REPLY_AUDIO_MS / 2)
    )
    return session, turn


def test_barge_in_keeps_what_was_heard() -> None:
    async def scenario() -> None:
        session, turn = await barged_in_session()
        policy = session.policy
        assert turn in session.controls(INTERRUPT)
        assert policy.reply is None and policy.cut_reply is None
        kept = policy.history.exchanges[-1]
        assert kept.text == "Hello there, how" + CUT_MARK
        assert kept.audio is not None
        assert kept.audio.size == INPUT_SAMPLE_RATE_HZ
        assert policy.cut is not None and policy.cut.said == "Hello there, how"

    asyncio.run(scenario())


def test_truncate_after_barge_in_keeps_the_played_audio_prefix() -> None:
    """A late playback report discarded even the audio the listener heard."""

    async def scenario() -> None:
        session, turn = await barged_in_session()
        exchange = session.policy.history.exchanges[-1]
        delivered = exchange.audio
        assert delivered is not None
        session.policy.handle(control_chunk(TRUNCATE, turn=turn, t_ms=800))
        session.policy.handle(control_chunk(TRUNCATE, turn=turn, t_ms=900))
        assert np.array_equal(
            exchange.audio, delivered[: 800 * INPUT_SAMPLE_RATE_HZ // 1000]
        )
        session.policy.handle(control_chunk(TRUNCATE, turn=turn, t_ms=500))
        assert exchange.audio is None
        assert exchange.text == "Hello" + CUT_MARK

    asyncio.run(scenario())


def test_backchannel_after_a_cut_resumes_the_reply() -> None:
    async def scenario() -> None:
        session, turn = await barged_in_session()
        await session.feed(0.3, voiced=False)
        resume = session.requests()[-1]
        assert resume.turn != turn
        assert resume.payload["draft"] is False
        assert resume.payload["thinker"]["assistant_prefix"] == "Hello there, how"
        # The resume hears the history before the cut exchange, then the cut exchange's user speech.
        assert [message["role"] for message in resume.payload["messages"]] == [
            "system",
            "user",
        ]
        # Cut again: what was heard follows the words of the first cut once.
        await session.speak_reply(resume.turn, " are you doing today?")
        await session.feed(0.3, voiced=True)
        session.policy.handle(
            control_chunk(
                REPLY_DELIVERED, turn=resume.turn, audio_ms=REPLY_AUDIO_MS / 2
            )
        )
        assert session.policy.cut is not None
        assert session.policy.cut.said == "Hello there, how are you"
        assert (
            session.policy.history.exchanges[-1].text
            == "Hello there, how are you" + CUT_MARK
        )

    asyncio.run(scenario())


def test_speech_right_after_a_reply_merges_both_utterances() -> None:
    async def scenario() -> None:
        session = Session([FINISHED_ANSWER, FINISHED_ANSWER])
        turn = await session.answered_turn()
        first_user = session.policy.reply.user
        await session.feed(0.5, voiced=True)
        assert session.controls(TURN_INTERRUPTED) == [turn]
        assert session.policy.cut_reply is None
        assert session.policy.history.exchanges == []
        await session.feed(0.3, voiced=False)
        merged = session.policy.reply
        assert merged is not None and merged.turn != turn
        assert merged.user.size > first_user.size + 0.4 * INPUT_SAMPLE_RATE_HZ

    asyncio.run(scenario())


def test_client_truncate_shortens_the_last_reply() -> None:
    async def scenario() -> None:
        session = Session([FINISHED_ANSWER])
        turn = await session.answered_turn()
        await session.speak_reply(turn)
        session.policy.handle(control_chunk(TURN_DONE, turn=turn))
        whole = session.policy.history.exchanges[-1]
        assert whole.text == REPLY_TEXT and whole.audio is not None
        session.policy.handle(control_chunk(TRUNCATE, t_ms=REPLY_AUDIO_MS / 4))
        assert whole.text == "Hello" + CUT_MARK
        assert whole.audio is None
        assert session.policy.history.last_said == "Hello"

    asyncio.run(scenario())


def sse_stream(text: str, audio: np.ndarray) -> bytes:
    pcm = (audio * 32767).astype("<i2").tobytes()
    events = [
        {"choices": [{"delta": {"content": text}}]},
        {"choices": [{"delta": {"audio": {"data": base64.b64encode(pcm).decode()}}}]},
    ]
    lines = [f"data: {json.dumps(event)}\n\n" for event in events]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def test_speaker_holds_a_draft_until_released() -> None:
    async def scenario() -> None:
        silence = np.zeros(int(0.1 * SPEECH_SAMPLE_RATE_HZ))
        tone = np.full(int(0.2 * SPEECH_SAMPLE_RATE_HZ), 0.1)
        bodies: list[dict[str, object]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(
                200,
                content=sse_stream(
                    "Sure [laughter] thing.", np.concatenate([silence, tone])
                ),
                headers={"content-type": "text/event-stream"},
            )

        speaker = SophonReply(SophonReplyConfig(base_url=BASE_URL))
        await speaker.client.aclose()
        speaker.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        out: list[TimedChunk] = []
        speaker.emit = out.append
        REPLY_LINKS["link"] = link = ReplyLink()
        request = TimedChunk(
            TEXT,
            0,
            0,
            0,
            {
                "messages": [{"role": "user", "content": "hi"}],
                "thinker": {"temperature": 0.7},
                "language": "en",
                "voice": "chelsie",
                "draft": True,
                "link": "link",
            },
            format=MESSAGES,
            turn=1,
        )
        speaker.held[1] = []
        try:
            await speaker.speak(request, speaker.out)
            assert out == []
            await speaker.control(control_chunk(RELEASE, turn=1))
        finally:
            REPLY_LINKS.pop("link")
            await speaker.close()
        assert bodies[0]["stage_params"] == {
            "thinker": {"temperature": 0.7},
            "talker": {"language": "en", "voice": "chelsie"},
        }
        audio = [chunk for chunk in out if chunk.modality == AUDIO]
        audio_samples = sum(len(chunk.payload) // 4 for chunk in audio)
        margin = int(0.02 * SPEECH_SAMPLE_RATE_HZ)
        assert tone.size <= audio_samples <= tone.size + margin
        assert control_type(out[-1]) == TURN_DONE
        assert link.raw_text[1] == "Sure [laughter] thing."
        assert 1 in link.generated

    asyncio.run(scenario())


def test_a_session_sets_only_the_tuning_options_of_the_sophon_nodes() -> None:
    profile = yaml.safe_load(PROFILE.read_text())
    settings = SophonRealtimeCascadePipelineConfig(
        model_path="m",
        session_nodes=profile["session_nodes"],
        session_publish=profile["session_publish"],
    ).component_graph()
    tuned = settings.apply_session(
        {
            "nodes": {
                "policy": {"language": "zh", "fallback_s": 1.5},
                "speaker": {"lead_trim_s": 0.5},
            }
        }
    )
    assert (
        tuned.node("policy").component.language,
        tuned.node("policy").component.fallback_s,
    ) == ("zh", 1.5)
    for node, options in [
        ("policy", {"base_url": "http://attacker.example/v1"}),
        ("policy", {"api_key_env": "AWS_SECRET_ACCESS_KEY"}),
        ("speaker", {"base_url": "http://attacker.example/v1"}),
        ("speaker", {"kind": "openai_speech"}),
    ]:
        with pytest.raises(ValueError, match="a session cannot set"):
            settings.apply_session({"nodes": {node: options}})


def profile_settings():
    profile = yaml.safe_load(PROFILE.read_text())
    return SophonRealtimeCascadePipelineConfig(
        model_path="m",
        session_nodes=profile["session_nodes"],
        session_publish=profile["session_publish"],
    ).component_graph()


def test_a_draft_that_arrives_after_its_release_is_not_held() -> None:
    """A long request goes to the speaker in pieces and can arrive after the release that was sent at once."""

    async def scenario() -> None:
        speaker = SophonReply(SophonReplyConfig(base_url=BASE_URL))
        out: list[TimedChunk] = []
        speaker.emit = out.append

        def draft(turn: int) -> TimedChunk:
            return TimedChunk(
                TEXT,
                0,
                0,
                0,
                {"messages": [], "draft": True},
                format=MESSAGES,
                turn=turn,
            )

        try:
            await speaker.control(control_chunk(RELEASE, turn=1))
            speaker.hold(draft(1))
            assert speaker.held == {}
            said = control_chunk(TURN_DONE, turn=1)
            speaker.out(said)
            assert out == [said]
            # The draft of the next turn is held as before, until its own release.
            speaker.hold(draft(2))
            speaker.out(control_chunk(TURN_DONE, turn=2))
            assert len(out) == 1
            await speaker.control(control_chunk(RELEASE, turn=2))
            assert len(out) == 2
        finally:
            await speaker.close()

    asyncio.run(scenario())


def test_the_session_settings_check_refuses_what_a_node_would() -> None:
    check = profile_settings().ports(40).settings_check
    assert check is not None
    check({"nodes": {"policy": {"fallback_s": 1.5}}})
    for options in ({"fallbacks": 1.5}, {"fallback_s": -1}):
        with pytest.raises(ValueError):
            check({"nodes": {"policy": options}})


def test_a_session_update_reaches_the_policy_while_the_user_speaks() -> None:
    """The policy reads the user's audio, so the user is always speaking to it; an update of its options lands in place instead of failing the session."""

    async def scenario() -> None:
        session = ComponentSession("policy", profile_settings())
        out: list[TimedChunk] = []
        session.emit = out.append
        session.start()
        policy = session.component
        assert isinstance(policy, SophonPolicy)
        pcm = (np.full(1600, 0.2) * 32767).astype("<i2").tobytes()
        try:
            await session.append(TimedChunk(AUDIO, 0, 100, 0, pcm, format=PCM16))
            assert session.is_speaking
            await session.configure(
                control_chunk(
                    CONFIGURE,
                    instructions="Be brief.",
                    nodes={"policy": {"fallback_s": 1.5}},
                )
            )
            assert session.component is policy
            assert (policy.config.system_prompt, policy.config.fallback_s) == (
                "Be brief.",
                1.5,
            )
            assert policy.input_ms > 0
            assert REPLY_LINKS[policy.link_id] is policy.link
        finally:
            await session.close()
        assert policy.link_id not in REPLY_LINKS

    asyncio.run(scenario())


def test_a_replaced_policy_keeps_the_speaker_link() -> None:
    async def scenario() -> None:
        config = SophonPolicyConfig(base_url=BASE_URL)
        previous = SophonPolicy(config)
        previous.link = ReplyLink()
        REPLY_LINKS[previous.link_id] = previous.link
        replacement = SophonPolicy(config.model_copy(update={"fallback_s": 1.5}))
        replacement.adopt(previous)
        await previous.close()
        try:
            assert REPLY_LINKS[replacement.link_id] is replacement.link
        finally:
            await replacement.close()
        assert replacement.link_id not in REPLY_LINKS

    asyncio.run(scenario())


def test_a_truncate_for_an_earlier_reply_leaves_the_latest_whole() -> None:
    async def scenario() -> None:
        session = Session([FINISHED_ANSWER, FINISHED_ANSWER])
        first = await session.answered_turn()
        await session.speak_reply(first)
        session.policy.handle(control_chunk(TURN_DONE, turn=first))
        # Past the merge window: the next utterance is a turn of its own.
        await session.feed(3.0, voiced=False)
        second = await session.answered_turn()
        # Late for the first reply while the second plays: the first is shortened.
        session.policy.handle(
            control_chunk(TRUNCATE, t_ms=REPLY_AUDIO_MS / 4, turn=first)
        )
        assert session.policy.history.exchanges[-1].text == "Hello" + CUT_MARK
        await session.speak_reply(second)
        session.policy.handle(control_chunk(TURN_DONE, turn=second))
        # Late for the first reply again, after the second ended: nothing changes.
        session.policy.handle(
            control_chunk(TRUNCATE, t_ms=REPLY_AUDIO_MS / 8, turn=first)
        )
        assert session.policy.history.exchanges[-1].text == REPLY_TEXT
        assert session.policy.history.exchanges[-2].text == "Hello" + CUT_MARK

    asyncio.run(scenario())


def speaker_with(respond) -> SophonReply:
    speaker = SophonReply(SophonReplyConfig(base_url=BASE_URL))
    speaker.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    return speaker


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(503, content=b"busy"),
        httpx.Response(
            200,
            content=b'data: {"error": {"message": "talker failed"}}\n\n',
            headers={"content-type": "text/event-stream"},
        ),
    ],
    ids=["status", "error-event"],
)
def test_a_failed_speech_request_ends_the_turn_with_speech_error(
    response: httpx.Response,
) -> None:
    async def scenario() -> None:
        speaker = speaker_with(lambda request: response)
        out: list[TimedChunk] = []
        request = TimedChunk(
            TEXT,
            0,
            0,
            0,
            {"messages": [{"role": "user", "content": "hi"}], "language": "en"},
            format=MESSAGES,
            turn=1,
        )
        try:
            await speaker.speak(request, out.append)
        finally:
            await speaker.close()
        done = out[-1]
        assert control_type(done) == TURN_DONE and done.turn == 1
        assert done.payload.get(SPEECH_ERROR)

    asyncio.run(scenario())


def test_the_profile_starts_its_cascade_stages_from_the_sophon_module() -> None:
    """A spawned cascade stage imports the Sophon module, which registers the Sophon kinds, before it parses the graph."""
    profile = yaml.safe_load(PROFILE.read_text())
    assert profile["config_cls"] == "SophonRealtimeCascadePipelineConfig"
    config = SophonRealtimeCascadePipelineConfig(
        model_path="m",
        session_nodes=profile["session_nodes"],
        session_publish=profile["session_publish"],
    )
    cascade_stages = [
        stage for stage in config.stages if "cascade" in str(stage.factory_path)
    ]
    assert cascade_stages
    assert all(stage.factory_path == SOPHON_CASCADE_FACTORY for stage in cascade_stages)
