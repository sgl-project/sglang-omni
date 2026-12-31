"""Someone else in the room does not touch the task of the person who asked for it."""

from __future__ import annotations

import asyncio
from array import array
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import pytest
from gateway.config import Settings
from gateway.executor.checks import SpeechCheck
from gateway.executor.executor import ActionPermission, Executor
from gateway.executor.task_speech import TaskSpeech
from gateway.session import first_words, routing, speaker
from gateway.session.gateway import Gateway
from gateway.session.speaker import Speakers, load_speaker_model
from patching import patch_all

USER = array("h", [2000] * 2048).tobytes()
BYSTANDER = array("h", [3000] * 2048).tobytes()
QUIET = bytes(4096)
# At least a second, and more than the two seconds from which the ends are looked at too.
LONG_CHUNKS = 10
EDGE_CHUNKS = 16
SHORT_CHUNKS = 3


def embed(speech: np.ndarray) -> np.ndarray:
    return np.eye(2, dtype=np.float32)[int(speech.max() == 3000)]


@asynccontextmanager
async def room(
    monkeypatch: pytest.MonkeyPatch, words: dict[bytes, str], verdict: str = "stop"
) -> AsyncIterator[Gateway]:
    """A session in which the loudness of a sound stands for the voice, and the router takes everything for an order."""
    for name in ("DESKTOP", "MACOS", "LISTEN_AHEAD", "SPECULATE"):
        patch_all(monkeypatch, "session", name, False)
    for module in (routing, first_words):
        monkeypatch.setattr(module, "judge_for_task", AsyncMock(return_value=verdict))
    monkeypatch.setattr(
        routing, "route_request", AsyncMock(return_value={"action": "look"})
    )
    gateway = Gateway()
    gateway.speakers.model = Mock()
    gateway.speakers.embed = embed
    gateway.broadcast = AsyncMock()
    gateway.clients.add(AsyncMock())
    gateway.tabs = AsyncMock(pages=[])
    gateway.tabs.describe.return_value = "Open page: Keyboards"

    async def transcribe(pcm: bytes, sample: str = "asr_ms") -> str:
        return " ".join(text for sound, text in words.items() if sound in pcm)

    gateway.transcribe = transcribe
    try:
        yield gateway
    finally:
        await gateway.stop("shutdown")
        await gateway.http.aclose()


async def run_task(gateway: Gateway) -> asyncio.Task[None]:
    """A task that the user asked for by voice."""
    gateway.speakers.begin_task(
        await gateway.speakers.voice_in(USER * LONG_CHUNKS), is_change=False
    )
    gateway.task = task = asyncio.create_task(asyncio.sleep(5))
    gateway.task_text, gateway.task_words = "买键盘", ["买键盘"]
    gateway.executor = AsyncMock(may_act=ActionPermission(), stopped=asyncio.Event())
    gateway.executor.may_act.set()
    return task


async def say(gateway: Gateway, *sound: bytes) -> None:
    for chunk in [*sound, *[QUIET] * 7]:
        await gateway.on_mic(chunk)
        await asyncio.sleep(0)


async def settle(gateway: Gateway) -> None:
    while gateway.heard or (gateway.pending and not gateway.pending.done()):
        await asyncio.sleep(0.01)


def ignored_reasons(gateway: Gateway) -> list[str | None]:
    return [
        call.args[0].get("reason")
        for call in gateway.broadcast.await_args_list
        if call.args[0]["type"] == "ignored"
    ]


@pytest.mark.parametrize(
    ("sound", "words", "is_stopped"),
    [
        ([BYSTANDER] * LONG_CHUNKS, "先别买这个", False),
        ([BYSTANDER] * LONG_CHUNKS, "小助手，先别买这个", True),
        # The voice of the user can be taken for someone else's, and then a clear stop must not be lost.
        ([BYSTANDER] * LONG_CHUNKS, "停下来，别发了", True),
        ([BYSTANDER] * SHORT_CHUNKS, "先别买这个", False),
        ([BYSTANDER] * SHORT_CHUNKS, "停", True),
        ([BYSTANDER] * SHORT_CHUNKS, "小助手，先别买这个", True),
        ([USER] * LONG_CHUNKS, "先别买这个", True),
        ([USER] * EDGE_CHUNKS + [BYSTANDER] * EDGE_CHUNKS, "先别买这个", True),
        ([BYSTANDER] * EDGE_CHUNKS + [USER] * EDGE_CHUNKS, "先别买这个", True),
    ],
)
def test_only_the_person_who_asked_for_a_task_stops_it(
    monkeypatch: pytest.MonkeyPatch, sound: list[bytes], words: str, is_stopped: bool
) -> None:
    """An order that someone gave to another person beside the microphone stopped the task."""

    async def run() -> None:
        async with asyncio.timeout(5), room(monkeypatch, {sound[0]: words}) as gateway:
            task = await run_task(gateway)
            await say(gateway, *sound)
            await settle(gateway)
            await asyncio.wait([task], timeout=1 if is_stopped else 0)
            assert task.cancelled() is is_stopped
            assert ignored_reasons(gateway) == ([] if is_stopped else ["other_voice"])
            if not is_stopped:
                # Its first words were read as a stop, which must neither hold the task nor keep a send back.
                assert gateway.executor.may_act.is_set()
                await gateway.hear_out(SpeechCheck(limit_s=None))
                assert not gateway.paused_change
            else:
                pass

    asyncio.run(run())


def test_only_the_task_speaker_can_correct_a_screen_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unverified partial must not change the next click before the speaker check."""

    async def run() -> None:
        patch_all(monkeypatch, "session", "settings", Settings(speech_in_steps=True))
        other, mine = "把日期改成周六", "把日期改成周日"
        async with (
            asyncio.timeout(5),
            room(monkeypatch, {BYSTANDER: other, USER: mine}) as gateway,
        ):
            await run_task(gateway)
            speech = gateway.executor.may_act.speech = TaskSpeech()
            for _ in range(LONG_CHUNKS):
                await gateway.on_mic(BYSTANDER)
            assert gateway.first_words.job is not None
            await gateway.first_words.job
            assert other not in speech.observe()
            await say(gateway)
            await settle(gateway)
            assert ignored_reasons(gateway) == ["other_voice"]
            assert not speech.pending
            await say(gateway, *[USER] * SHORT_CHUNKS)
            await settle(gateway)
            assert mine in speech.observe()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("words", "correction", "refused"),
    [
        ("小王，改成只点赞第一条。", "", False),
        (
            "小周, 改成只点赞第一条。小助手，改成只点赞前两条。",
            "小助手，改成只点赞前两条。",
            False,
        ),
        ("小王，晚饭吃什么？先别发。", "先别发。", True),
        ("小王，帮我写“确认”。不要提交。", "不要提交。", True),
        ("小王，帮我写“确认。改成只点赞第一条", "", False),
        (
            "Actually, only like the first two posts.",
            "Actually, only like the first two posts.",
            False,
        ),
        ("小心，改成只点赞第一条。", "小心，改成只点赞第一条。", False),
    ],
)
def test_a_correction_for_a_colleague_leaves_the_screen_plan_alone(
    monkeypatch: pytest.MonkeyPatch, words: str, correction: str, refused: bool
) -> None:
    """The task speaker could change a click by asking a colleague to do something else."""

    async def run() -> None:
        patch_all(monkeypatch, "session", "settings", Settings(speech_in_steps=True))
        async with asyncio.timeout(5), room(monkeypatch, {USER: words}) as gateway:
            await run_task(gateway)
            gateway.speakers.task_voices.clear()
            permission = gateway.executor.may_act
            speech = permission.speech = TaskSpeech()
            permission.be_careful()
            gateway.first_words.longest_s = gateway.first_words.every_s
            for _ in range(LONG_CHUNKS):
                await gateway.on_mic(USER)
            assert gateway.first_words.job is not None
            await gateway.first_words.job
            assert not permission.is_set()
            assert speech.needs_update(True) == bool(correction)
            assert speech.preview == correction
            await say(gateway)
            await settle(gateway)
            assert permission.is_set()
            assert speech.needs_update(False) == bool(correction)
            assert speech.pending == ([correction] if correction else [])
            assert speech.refused is refused
            first_words.judge_for_task.assert_not_awaited()
            routing.judge_for_task.assert_not_awaited()

    asyncio.run(run())


def test_a_stop_before_a_delegated_task_is_heard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The front delegates while the stop is still in the buffer, and no part of the speech comes with it."""

    async def run() -> None:
        async with asyncio.timeout(5), room(monkeypatch, {USER: "停下来"}) as gateway:
            gateway.send_delegate_output = AsyncMock()
            task = await run_task(gateway)
            for _ in range(LONG_CHUNKS):
                await gateway.on_mic(USER)
            gateway.start_delegated_task("call", "买鼠标", 0)
            await gateway.deferred_delegate
            assert task.cancelled()
            gateway.send_delegate_output.assert_awaited_once_with(
                "call", "Task stopped (voice)."
            )

    asyncio.run(run())


def test_an_order_of_someone_else_is_not_read_ahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While earlier words still wait for their verdict, words after them that the router takes for a stop end the task before their own turn comes."""

    async def run() -> None:
        async with (
            asyncio.timeout(5),
            room(monkeypatch, {USER: "晚饭吃什么", BYSTANDER: "先别买这个"}) as gateway,
        ):
            decided = asyncio.Event()

            async def judge(http, url, model, text, *context, **options) -> str:
                if text == "先别买这个":
                    return "stop"
                else:
                    await decided.wait()
                    return "ignore"

            for module in (routing, first_words):
                monkeypatch.setattr(module, "judge_for_task", judge)
            task = await run_task(gateway)
            await say(gateway, *[USER] * LONG_CHUNKS)
            await say(gateway, *[BYSTANDER] * LONG_CHUNKS)
            (waiting,) = gateway.heard
            await waiting.ahead_check
            assert not task.done()
            decided.set()
            await settle(gateway)
            assert not task.done()

    asyncio.run(run())


def test_the_voice_is_not_awaited_after_the_recognizer_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with asyncio.timeout(5), room(monkeypatch, {}) as gateway:
            await run_task(gateway)
            ended = asyncio.Event()

            async def voice_in(pcm: bytes) -> list[np.ndarray]:
                try:
                    await asyncio.Event().wait()
                finally:
                    ended.set()

            gateway.speakers.voice_in = voice_in
            gateway.transcribe = AsyncMock(side_effect=httpx.ReadTimeout("no answer"))
            await say(gateway, *[USER] * LONG_CHUNKS)
            await settle(gateway)
            await asyncio.wait_for(ended.wait(), 1)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("chunks", "words"), [(LONG_CHUNKS, "好的，确认。"), (SHORT_CHUNKS, "好的")]
)
def test_someone_else_cannot_confirm(
    monkeypatch: pytest.MonkeyPatch, chunks: int, words: str
) -> None:
    """A bystander's short yes used to approve a send before the user could answer."""

    async def run() -> None:
        async with (
            asyncio.timeout(5),
            room(monkeypatch, {BYSTANDER: words, USER: "好的"}) as gateway,
        ):
            await run_task(gateway)
            confirmation = asyncio.create_task(
                gateway.ask_confirm({"action": "click", "target": "Send"})
            )
            await asyncio.sleep(0)
            await say(gateway, *[BYSTANDER] * chunks)
            await settle(gateway)
            assert ignored_reasons(gateway) == ["other_voice"]
            assert not confirmation.done()
            await say(gateway, *[USER] * SHORT_CHUNKS)
            await settle(gateway)
            assert await confirmation

    asyncio.run(run())


@pytest.mark.parametrize("similarity, rejected", [(0.18, True), (0.19, False)])
def test_short_replies_use_the_same_threshold_with_or_without_quiet_audio(
    similarity: float, rejected: bool
) -> None:
    """Even a learned voice uses 0.19 for short replies, including when the mic sends zeros."""

    async def run() -> None:
        speakers = Speakers()
        speakers.model = Mock()
        for _ in range(3):
            speakers.begin_task([np.array([1.0, 0.0])], is_change=False)
        speakers.embed = Mock(
            return_value=np.array([similarity, np.sqrt(1 - similarity**2)])
        )
        for quiet in (b"", QUIET * 2, array("h", [100] * 4096).tobytes()):
            reply = await speakers.voice_in(quiet + USER * SHORT_CHUNKS + quiet)
            assert reply and speakers.is_someone_else(reply) is rejected
        assert speakers.is_someone_else(await speakers.voice_in(USER * LONG_CHUNKS))

    asyncio.run(run())


def test_short_answers_do_not_teach_or_replace_a_voice() -> None:
    """A short answer may be compared but cannot give someone access to the task."""

    async def run() -> None:
        speakers = Speakers()
        speakers.model = Mock()
        speakers.embed = embed
        speakers.begin_task(
            await speakers.voice_in(USER * LONG_CHUNKS), is_change=False
        )
        (user,) = speakers.task_voices
        other = await speakers.voice_in(BYSTANDER * SHORT_CHUNKS)
        mine = await speakers.voice_in(USER * SHORT_CHUNKS)
        speakers.begin_task(other, is_change=True)
        speakers.begin_task(mine, is_change=True)
        assert speakers.is_someone_else(other)
        assert not speakers.is_someone_else(mine)
        assert user.sentence_count == 1
        assert speakers.known_voices == [user]
        assert not await speakers.voice_in(QUIET * LONG_CHUNKS + BYSTANDER[:2560])
        speakers.begin_task(mine, is_change=False)
        assert not speakers.task_voices
        assert not speakers.is_someone_else(other)

    asyncio.run(run())


def test_who_asks_for_a_task_and_who_changes_it_may_touch_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next task belongs to the one who asks for it, and a typed one to everybody."""

    async def run() -> None:
        words = {USER: "买键盘", BYSTANDER: "小助手，换个牌子"}
        async with (
            asyncio.timeout(5),
            room(monkeypatch, words, "change") as gateway,
        ):

            async def execute(self: Executor, task: str) -> None:
                if self.accept_request is not None:
                    await self.accept_request()
                else:
                    pass
                await asyncio.Event().wait()

            monkeypatch.setattr(Executor, "run", execute)
            voices = {
                sound: await gateway.speakers.voice_in(sound * LONG_CHUNKS)
                for sound in words
            }

            async def begin(sound: bytes) -> None:
                replaced = gateway.task
                await say(gateway, *[sound] * LONG_CHUNKS)
                while gateway.task in (None, replaced) or not gateway.locked_task():
                    await asyncio.sleep(0.01)

            def shut_out() -> list[bytes]:
                return [
                    sound
                    for sound, voice in voices.items()
                    if gateway.speakers.is_someone_else(voice)
                ]

            await begin(USER)
            assert shut_out() == [BYSTANDER]
            await begin(BYSTANDER)
            assert shut_out() == []
            await gateway.stop("button")
            await begin(BYSTANDER)
            assert shut_out() == [USER]
            await gateway.stop("button")
            gateway.start_text("买键盘", 0)
            while not gateway.locked_task():
                await asyncio.sleep(0.01)
            assert shut_out() == []

    asyncio.run(run())


def test_a_voice_is_learned_from_the_first_requests_only_when_it_is_one() -> None:
    speakers = Speakers()
    # The second request of the user sounds a little different from the first.
    first, later = np.array([1.0, 0.0]), np.array([0.8, 0.6])
    user_again, stranger = np.array([0.0, 1.0]), np.array([0.633, -0.774])
    talker = np.array([0.0, -1.0])

    speakers.begin_task([first, first, talker], is_change=False)
    assert not speakers.is_someone_else([talker]) and not speakers.known_voices
    speakers.begin_task([first], is_change=False)
    assert speakers.is_someone_else([user_again])
    assert not speakers.is_someone_else([stranger])
    speakers.begin_task([later], is_change=False)
    # Someone else talked on after the third request.
    speakers.begin_task([talker, later, talker], is_change=False)
    assert not speakers.is_someone_else([user_again])
    assert speakers.is_someone_else([stranger]) and speakers.is_someone_else([talker])
    # Someone who asked for an earlier task talks on after a request of the user, louder.
    speakers.begin_task([talker], is_change=False)
    speakers.begin_task([first], is_change=False)
    speakers.begin_task([talker, later, talker], is_change=True)
    assert speakers.is_someone_else([talker])
    speakers.begin_task([talker, later, talker], is_change=False)
    assert not speakers.is_someone_else([first])


@pytest.mark.parametrize(
    "error", [httpx.ConnectTimeout("no answer"), FileNotFoundError("not in the cache")]
)
def test_without_a_connection_nobody_is_told_apart(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    monkeypatch.setattr(speaker, "hf_hub_download", Mock(side_effect=error))
    assert load_speaker_model() is None
