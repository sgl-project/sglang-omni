"""Regression tests for opt-in DuplexGuard anti-interruption and anti-hijack gating."""

from __future__ import annotations

import asyncio
import math
from array import array
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import numpy as np
import pytest
from gateway import config
from gateway.executor.executor import ActionPermission
from gateway.executor.task_speech import TaskSpeech
from gateway.session import duplex_guard, first_words, routing
from gateway.session.duplex_guard import (
    CausalEchoFilter,
    DuplexGuard,
    GuardMode,
    campp_duration_threshold,
)
from gateway.session.gateway import Gateway
from numpy.typing import NDArray
from patching import patch_all

USER_CHUNK = array("h", [2000] * 2048).tobytes()
BYSTANDER_CHUNK = array("h", [3000] * 2048).tobytes()
QUIET_CHUNK = bytes(4096)
SHORT_CHUNKS = 4
LONG_CHUNKS = 10


def voice_vector_for_amplitude(
    pcm_bytes: bytes,
) -> tuple[list[NDArray[np.float32]], float]:
    samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
    voiced_seconds = float(np.sum(np.abs(samples) >= 400.0)) / 16000.0
    if voiced_seconds < 0.18:
        return [], voiced_seconds
    else:
        index = 1 if float(np.max(np.abs(samples))) >= 2500.0 else 0
        vector = np.zeros(2, dtype=np.float32)
        vector[index] = 1.0
        return [vector], voiced_seconds


@asynccontextmanager
async def guarded_room(
    monkeypatch: pytest.MonkeyPatch,
    transcripts: dict[bytes, str],
    gate_scores: dict[tuple[GuardMode, str], float],
    *,
    enable_guard: bool = True,
    in_steps: bool = True,
) -> AsyncIterator[tuple[Gateway, list[tuple[GuardMode, str]]]]:
    """Run a real Gateway session with deterministic speaker embeddings and L2 gate verdicts."""
    for name in ("DESKTOP", "MACOS", "LISTEN_AHEAD", "SPECULATE"):
        patch_all(monkeypatch, "session", name, False)
    monkeypatch.setattr(
        config,
        "settings",
        config.settings.model_copy(
            update={"speech_in_steps": in_steps, "duplex_guard": enable_guard}
        ),
    )
    patch_all(monkeypatch, "session", "settings", config.settings)
    monkeypatch.setattr(
        routing, "route_request", AsyncMock(return_value={"action": "look"})
    )
    for module in (routing, first_words):
        monkeypatch.setattr(module, "judge_for_task", AsyncMock(return_value="stop"))

    def fake_extract(
        session: object, audio_pcm: bytes, *, use_edge_windows: bool = True
    ) -> tuple[list[NDArray[np.float32]], float]:
        return voice_vector_for_amplitude(audio_pcm)

    monkeypatch.setattr(duplex_guard, "extract_speaker_embeddings", fake_extract)

    gate_calls: list[tuple[GuardMode, str]] = []
    gateway = Gateway()
    gateway.duplex_guard.speaker_session = object()  # Sentinel for fake_extract.
    gateway.broadcast = AsyncMock()
    gateway.clients.add(AsyncMock())
    gateway.tabs = AsyncMock(pages=[])
    gateway.tabs.describe.return_value = "Open page: Checkout"

    async def fake_transcribe(pcm: bytes, sample: str = "asr_ms") -> str:
        return " ".join(text for sound, text in transcripts.items() if sound in pcm)

    async def fake_query_gate(
        http_client: object,
        task_context: str,
        transcript: str,
        *,
        mode: GuardMode,
        executor_base_url: str | None = None,
        executor_model: str | None = None,
    ) -> tuple[float, float]:
        gate_calls.append((mode, transcript))
        return gate_scores.get((mode, transcript), -6.0), 10.0

    gateway.transcribe = fake_transcribe
    gateway.duplex_guard.query_addressee_gate = fake_query_gate
    try:
        yield gateway, gate_calls
    finally:
        await gateway.stop("shutdown")
        await gateway.http.aclose()


async def start_running_task(gateway: Gateway) -> asyncio.Task[None]:
    """Enroll the user's voiceprint and launch a live locked task with TaskSpeech."""
    await gateway.duplex_guard.enroll_pcm(USER_CHUNK * LONG_CHUNKS)
    gateway.task = task = asyncio.create_task(asyncio.sleep(5))
    gateway.task_text = "Check all 10 boxes"
    gateway.task_words = ["Check all 10 boxes"]
    permission = ActionPermission()
    permission.speech = TaskSpeech()
    permission.set()
    gateway.executor = AsyncMock(may_act=permission, stopped=asyncio.Event())
    return task


async def speak_chunks(gateway: Gateway, chunks: list[bytes]) -> None:
    for chunk in [*chunks, *[QUIET_CHUNK] * 7]:
        await gateway.on_mic(chunk)
        await asyncio.sleep(0)


async def wait_settled(gateway: Gateway) -> None:
    while gateway.heard or (gateway.pending and not gateway.pending.done()):
        await asyncio.sleep(0.01)


def ignored_reasons(gateway: Gateway) -> list[str | None]:
    return [
        call.args[0].get("reason")
        for call in gateway.broadcast.await_args_list
        if call.args[0].get("type") == "ignored"
    ]


def test_causal_echo_filter_suppresses_delayed_playback_before_vad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delayed speaker playback echo must be attenuated before SGLive VAD triggers."""
    rng = np.random.default_rng(7)
    sample_count = 16000 * 2
    reference = (0.35 * rng.standard_normal(sample_count)).astype(np.float32)
    delay_samples = int(0.06 * 16000)
    microphone = np.zeros(sample_count, dtype=np.float32)
    microphone[delay_samples:] = 0.5 * reference[: sample_count - delay_samples]

    echo_filter = CausalEchoFilter()
    cleaned_blocks: list[NDArray[np.float32]] = []
    step = 2048
    for offset in range(0, sample_count - step, step):
        ref_chunk = (
            np.clip(reference[offset : offset + step] * 32767.0, -32768.0, 32767.0)
            .astype("<i2")
            .tobytes()
        )
        mic_chunk = (
            np.clip(microphone[offset : offset + step] * 32767.0, -32768.0, 32767.0)
            .astype("<i2")
            .tobytes()
        )
        cleaned = echo_filter.process_pcm(mic_chunk, ref_chunk)
        cleaned_blocks.append(
            np.frombuffer(cleaned, dtype="<i2").astype(np.float32) / 32768.0
        )

    assert echo_filter.is_delay_locked
    assert abs(echo_filter.delay_samples - delay_samples) <= 16
    tail_in = microphone[16000 : sample_count - step]
    tail_out = np.concatenate(cleaned_blocks)[16000:]
    erle_decibels = 10.0 * math.log10(
        (float(np.mean(tail_in**2)) + 1e-9) / (float(np.mean(tail_out**2)) + 1e-9)
    )
    assert erle_decibels > 15.0


def test_campp_duration_threshold_and_centroid_warmup() -> None:
    """Short bursts below 1.0 s use a 0.21 floor and warm up from 0.25 to 0.30 after three sentences."""
    assert campp_duration_threshold(0.20, base_threshold=0.25) == pytest.approx(0.21)
    assert campp_duration_threshold(0.25, base_threshold=0.25) == pytest.approx(0.21)
    assert campp_duration_threshold(0.625, base_threshold=0.25) == pytest.approx(0.23)
    assert campp_duration_threshold(1.0, base_threshold=0.25) == pytest.approx(0.25)
    assert campp_duration_threshold(1.0, base_threshold=0.30) == pytest.approx(0.30)

    guard = DuplexGuard(executor_base_url="http://127.0.0.1:1/v1", executor_model="m")
    for vector in (
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([0.9, 0.1], dtype=np.float32),
        np.array([0.95, -0.05], dtype=np.float32),
    ):
        guard.add_voiceprint(vector)
    assert guard.voiceprint_count == 3
    assert guard.voiceprint_vector is not None
    assert float(np.linalg.norm(guard.voiceprint_vector)) == pytest.approx(
        1.0, abs=1e-5
    )


def test_short_bystander_cannot_approve_open_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bystander saying a sub-second Yes must not submit an open confirmation when duplex_guard is enabled."""

    async def run() -> None:
        # Without duplex_guard, a bystander's Yes resolves and approves the confirmation.
        async with (
            asyncio.timeout(5),
            guarded_room(
                monkeypatch,
                {BYSTANDER_CHUNK: "Yes."},
                {},
                enable_guard=False,
            ) as (baseline, _),
        ):
            await start_running_task(baseline)
            baseline_confirm = asyncio.create_task(
                baseline.ask_confirm({"action": "click", "target": "Submit order"})
            )
            await asyncio.sleep(0)
            await speak_chunks(baseline, [BYSTANDER_CHUNK] * SHORT_CHUNKS)
            await wait_settled(baseline)
            assert baseline_confirm.done()
            assert await baseline_confirm is True

        # With duplex_guard, the same sub-second bystander Yes is rejected at L1 with zero L2 calls.
        async with (
            asyncio.timeout(5),
            guarded_room(
                monkeypatch,
                {BYSTANDER_CHUNK: "Yes."},
                {},
                enable_guard=True,
            ) as (gateway, gate_calls),
        ):
            await start_running_task(gateway)
            confirmation = asyncio.create_task(
                gateway.ask_confirm({"action": "click", "target": "Submit order"})
            )
            await asyncio.sleep(0)
            await speak_chunks(gateway, [BYSTANDER_CHUNK] * SHORT_CHUNKS)
            await wait_settled(gateway)
            assert not confirmation.done()
            assert gate_calls == []
            assert ignored_reasons(gateway) == ["other_voice"]
            gateway.pending_confirm.set_result(False)
            assert await confirmation is False

    asyncio.run(run())


def test_confirmation_blocks_user_sidetalk_and_approves_genuine_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """During an open confirmation, enrolled-user side-talk leaves the dialog open while genuine Yes approves."""

    async def run() -> None:
        async with (
            asyncio.timeout(5),
            guarded_room(
                monkeypatch,
                {USER_CHUNK: "Hey Alex, okay, let's meet at three."},
                {
                    ("confirm", "Hey Alex, okay, let's meet at three."): -6.0,
                    ("confirm", "Yes."): 6.0,
                },
                enable_guard=True,
            ) as (gateway, gate_calls),
        ):
            await start_running_task(gateway)
            confirmation = asyncio.create_task(
                gateway.ask_confirm({"action": "click", "target": "Submit order"})
            )
            await asyncio.sleep(0)
            await speak_chunks(gateway, [USER_CHUNK] * LONG_CHUNKS)
            await wait_settled(gateway)
            assert not confirmation.done()
            assert gate_calls == [("confirm", "Hey Alex, okay, let's meet at three.")]
            assert ignored_reasons(gateway) == ["side_talk_confirm"]

            async def yes_transcribe(pcm: bytes, sample: str = "asr_ms") -> str:
                return "Yes."

            gateway.transcribe = yes_transcribe
            await speak_chunks(gateway, [USER_CHUNK] * SHORT_CHUNKS)
            await wait_settled(gateway)
            assert confirmation.done()
            assert await confirmation is True
            assert gate_calls[-1] == ("confirm", "Yes.")

    asyncio.run(run())


def test_question_blocks_bystander_and_passes_enrolled_user_without_l2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Open clarification questions reject bystanders at L1 and accept the enrolled user with zero L2 calls."""

    async def run() -> None:
        async with (
            asyncio.timeout(5),
            guarded_room(
                monkeypatch,
                {
                    BYSTANDER_CHUNK: "Their company moved east.",
                    USER_CHUNK: "Change the meeting time to 7 PM.",
                },
                {},
                enable_guard=True,
            ) as (gateway, gate_calls),
        ):
            monkeypatch.setattr(
                routing, "judge_for_task", AsyncMock(return_value="change")
            )
            await start_running_task(gateway)
            question = asyncio.create_task(
                gateway.ask_user("What meeting time should I write?", gateway.executor)
            )
            await asyncio.sleep(0)
            await speak_chunks(gateway, [BYSTANDER_CHUNK] * LONG_CHUNKS)
            await wait_settled(gateway)
            assert not question.done()
            assert ignored_reasons(gateway) == ["other_voice"]

            await speak_chunks(gateway, [USER_CHUNK] * LONG_CHUNKS)
            await wait_settled(gateway)
            assert question.done()
            assert await question == "Change the meeting time to 7 PM."
            assert gate_calls == []

    asyncio.run(run())


def test_running_task_blocks_sidetalk_stop_and_passes_genuine_user_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop words inside enrolled-user side-talk keep the task alive and clear TaskSpeech preview; genuine stop cancels."""

    async def run() -> None:
        async with (
            asyncio.timeout(5),
            guarded_room(
                monkeypatch,
                {USER_CHUNK: "Tommy, put that down! Stop it!"},
                {
                    ("task", "Tommy, put that down! Stop it!"): -12.0,
                    ("task", "Stop now!"): 12.0,
                },
                enable_guard=True,
                in_steps=False,
            ) as (gateway, gate_calls),
        ):
            task = await start_running_task(gateway)
            gateway.executor.may_act.speech.preview = "stale partial"
            gateway.executor.may_act.speech.waiting_for_words = True

            # L3 defers unverified partials while a task is locked.
            await gateway.first_words.hear("Stop", False)
            assert gateway.first_words.holding == set()

            await speak_chunks(gateway, [USER_CHUNK] * LONG_CHUNKS)
            await wait_settled(gateway)
            assert not task.cancelled()
            assert gateway.executor.may_act.is_set()
            assert gateway.executor.may_act.speech.preview == ""
            assert not gateway.executor.may_act.speech.waiting_for_words
            assert ignored_reasons(gateway) == ["side_talk_task"]

            async def stop_transcribe(pcm: bytes, sample: str = "asr_ms") -> str:
                return "Stop now!"

            gateway.transcribe = stop_transcribe
            await speak_chunks(gateway, [USER_CHUNK] * SHORT_CHUNKS)
            await wait_settled(gateway)
            await asyncio.wait([task], timeout=1)
            assert task.cancelled()
            assert gate_calls[-1] == ("task", "Stop now!")

    asyncio.run(run())


def test_idle_spoken_request_auto_enrolls_voiceprint_only_when_long_enough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Idle spoken commands of at least 1.0 s enroll the speaker centroid while short noises do not."""

    async def run() -> None:
        async with (
            asyncio.timeout(5),
            guarded_room(
                monkeypatch,
                {USER_CHUNK: "Check all ten boxes."},
                {},
                enable_guard=True,
            ) as (gateway, _),
        ):
            # Isolate enrollment from the screen task that would follow an idle request.
            monkeypatch.setattr(
                routing, "route_request", AsyncMock(return_value={"action": "ignore"})
            )
            assert gateway.duplex_guard.voiceprint_count == 0
            await speak_chunks(gateway, [USER_CHUNK] * SHORT_CHUNKS)
            await wait_settled(gateway)
            assert gateway.duplex_guard.voiceprint_count == 0

            await speak_chunks(gateway, [USER_CHUNK] * LONG_CHUNKS)
            await wait_settled(gateway)
            assert gateway.duplex_guard.voiceprint_count == 1

    asyncio.run(run())


def test_stale_guard_verdict_is_dropped_after_newer_utterance_supersedes_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An L2 verdict that returns after a newer turn replaced pending must not broadcast or clear TaskSpeech."""

    async def run() -> None:
        async with (
            asyncio.timeout(5),
            guarded_room(
                monkeypatch,
                {USER_CHUNK: "Wait a second."},
                {},
                enable_guard=True,
                in_steps=False,
            ) as (gateway, _),
        ):
            await start_running_task(gateway)
            gate_started = asyncio.Event()
            release_gate = asyncio.Event()

            async def slow_gate(
                http_client: object,
                task_context: str,
                transcript: str,
                *,
                mode: GuardMode,
                executor_base_url: str | None = None,
                executor_model: str | None = None,
            ) -> tuple[float, float]:
                gate_started.set()
                await release_gate.wait()
                return -10.0, 20.0

            gateway.duplex_guard.query_addressee_gate = slow_gate
            gateway.executor.may_act.speech.preview = "newer preview"
            final = asyncio.Event()
            final.set()
            gateway.pending_audio = USER_CHUNK * LONG_CHUNKS
            stale_task = asyncio.create_task(
                gateway.route_utterance("Wait a second.", 0.0, final)
            )
            gateway.pending = stale_task
            await gate_started.wait()
            gateway.pending = asyncio.create_task(asyncio.sleep(0))
            release_gate.set()
            await stale_task
            assert ignored_reasons(gateway) == []
            assert gateway.executor.may_act.speech.preview == "newer preview"
            await gateway.pending

    asyncio.run(run())


def test_conversation_releases_guard_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """A different conversation inherited the previous speaker, echo history and side-talk penalty."""

    async def run() -> None:
        async with guarded_room(monkeypatch, {}, {}) as (gateway, _):
            guard = gateway.duplex_guard
            assert await gateway.open_conversation("first")
            assert await guard.enroll_pcm(USER_CHUNK * LONG_CHUNKS)
            decision = await guard.evaluate_utterance(
                gateway.http,
                task_context="Send a message",
                transcript="Go ahead",
                audio_pcm=BYSTANDER_CHUNK * SHORT_CHUNKS,
                mode="confirm",
            )
            assert not decision.allow_interrupt
            guard.echo_filter.process_pcm(USER_CHUNK, BYSTANDER_CHUNK)
            gateway.playback_reference_queue.append(BYSTANDER_CHUNK)
            assert await gateway.open_conversation("first")
            assert guard.voiceprint_count == 1
            assert guard.last_decision is decision
            assert guard.inertia_until > 0
            assert guard.echo_filter.microphone_history.size

            assert await gateway.open_conversation("second")
            assert guard.voiceprint_count == 0
            assert guard.last_decision is None
            assert guard.inertia_until == 0
            assert not guard.echo_filter.microphone_history.size
            assert not guard.echo_filter.reference_history.size
            assert not gateway.playback_reference_queue
            assert await guard.enroll_pcm(BYSTANDER_CHUNK * LONG_CHUNKS)
            similarity, _ = await guard.speaker_similarity(USER_CHUNK * SHORT_CHUNKS)
            assert similarity == 0
            gateway.forget_conversations()
            similarity, _ = await guard.speaker_similarity(
                BYSTANDER_CHUNK * LONG_CHUNKS
            )
            assert similarity is None

    asyncio.run(run())


def test_speaker_work_cannot_follow_a_conversation_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queued enrollment and speaker checks cannot update the new speaker or reject the new user's reply."""

    async def run() -> None:
        async with guarded_room(monkeypatch, {}, {}) as (gateway, calls):
            guard = gateway.duplex_guard
            assert await guard.enroll_pcm(USER_CHUNK * LONG_CHUNKS)
            async with guard.speaker_lock:
                enrollment = asyncio.create_task(
                    guard.enroll_pcm(USER_CHUNK * LONG_CHUNKS)
                )
                judging = asyncio.create_task(
                    guard.evaluate_utterance(
                        gateway.http,
                        task_context="Send a message",
                        transcript="Go ahead",
                        audio_pcm=BYSTANDER_CHUNK * SHORT_CHUNKS,
                        mode="confirm",
                    )
                )
                await asyncio.sleep(0)
                assert await gateway.open_conversation("second")
            assert not await enrollment
            assert not (await judging).allow_interrupt
            assert calls == []
            assert guard.last_decision is None
            assert guard.voiceprint_count == 0
            assert guard.inertia_until == 0

    asyncio.run(run())


def test_forget_during_confirmation_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """A late gate reply cannot approve a confirmation after a memory reset."""

    async def run() -> None:
        async with (
            asyncio.timeout(5),
            guarded_room(monkeypatch, {}, {}) as (gateway, _),
        ):
            started = asyncio.Event()
            release = asyncio.Event()

            async def gate(
                http_client: object,
                task_context: str,
                transcript: str,
                *,
                mode: GuardMode,
                executor_base_url: str | None = None,
                executor_model: str | None = None,
            ) -> tuple[float, float]:
                started.set()
                await release.wait()
                return 6.0, 20.0

            guard = gateway.duplex_guard
            guard.query_addressee_gate = gate
            judging = asyncio.create_task(
                guard.evaluate_utterance(
                    gateway.http,
                    task_context="Send a message",
                    transcript="Yes",
                    audio_pcm=USER_CHUNK * SHORT_CHUNKS,
                    mode="confirm",
                )
            )
            await started.wait()
            gateway.forget_conversations()
            release.set()
            assert not (await judging).allow_interrupt
            assert guard.last_decision is None

    asyncio.run(run())


def test_step_filters_speaker_then_keeps_only_the_users_correction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        correction = "改成周六。"
        aside = "小王，别动那个。停一下！"
        transcripts = {BYSTANDER_CHUNK: "Stop!", USER_CHUNK: correction}
        async with (
            asyncio.timeout(5),
            guarded_room(monkeypatch, transcripts, {}) as (gateway, gate_calls),
        ):
            task = await start_running_task(gateway)
            permission = gateway.executor.may_act
            speech = permission.speech
            await speak_chunks(gateway, [BYSTANDER_CHUNK] * SHORT_CHUNKS)
            await wait_settled(gateway)
            assert not task.done() and permission.is_set()
            assert ignored_reasons(gateway) == ["other_voice"]
            assert not speech.pending

            await speak_chunks(gateway, [USER_CHUNK] * SHORT_CHUNKS)
            await wait_settled(gateway)
            transcripts[USER_CHUNK] = aside
            await speak_chunks(gateway, [USER_CHUNK] * LONG_CHUNKS)
            await wait_settled(gateway)
            assert not task.done() and not gate_calls
            assert speech.pending == [correction, aside]
            assert "retain stop" in speech.observe()
            assert speech.shown == [correction, aside]
            speech.remember('retain ["改成周六"]\nclick 300 200 Saturday')
            assert not speech.stop_shown
            assert speech.corrections == [correction]
            following = speech.observe()
            assert correction in following and aside not in following

    asyncio.run(run())


def test_step_cannot_dismiss_a_stop_received_during_the_reply() -> None:
    stop = "先查收件人。停一下！"
    speech = TaskSpeech(pending=[stop], possible_stops={stop})
    speech.observe()
    speech.pending.append(stop)
    speech.remember("retain none")
    assert not speech.stop_shown
    assert "retain stop" in speech.observe()
    for invalid in (
        'retain ["停一下"]',
        'retain ["unknown"]',
        "retain []",
        "retain stop",
    ):
        speech.remember(invalid + "\nclick 300 200 Send")
        assert speech.stop_shown and not speech.corrections
