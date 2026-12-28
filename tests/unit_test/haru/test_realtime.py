# SPDX-License-Identifier: Apache-2.0
"""Test Haru admission, first-frame output and audio input through realtime."""

import asyncio
import wave
from contextlib import aclosing
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from sglang_omni.admission import SessionCapacityExhaustedError
from sglang_omni.client.client import Client
from sglang_omni.models.haru.config import (
    INPUT_FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    HaruPipelineConfig,
)
from sglang_omni.models.haru.realtime import (
    QUIET_FRAME_RMS,
    TURN_END_QUIET_FRAMES,
    HaruOutput,
    HaruPoolAdapter,
    HaruWarmSessionPool,
    build_session_request,
    create_realtime_deployment,
)
from sglang_omni.pipeline.types import SessionIdleTimeoutError
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
from sglang_omni.serve.realtime.control import Accepted, Drained, Updated
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    ResponseFinished,
    ResponseStarted,
    TextDelta,
)
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.types import ProtocolError, RuntimeLimits, Unit
from tests.unit_test.fixtures.session_client import FakeSessionClient

FRAME_PCM = bytes(2 * INPUT_FRAME_SAMPLES)


class HaruSessionClient(FakeSessionClient):
    def __init__(
        self, delayed_sequence: int | None = None, first_frame_text: str = "hello"
    ) -> None:
        super().__init__(auto_done=False)
        self.delayed_sequence = delayed_sequence
        self.first_frame_text = first_frame_text
        self.delayed_output = asyncio.Event()

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        assert chunk.seq == len(self.appended)
        sequence = await super().append_session(session_identity, chunk)
        if sequence == self.delayed_sequence:
            self.delayed_output.set()
        else:
            self.done(sequence)
        return sequence

    def answer(self, chunk: TimedChunk) -> None:
        if chunk.payload or not chunk.eos:
            self.emit(
                "audio",
                "haru",
                {
                    "pcm": FRAME_PCM,
                    "text": self.first_frame_text if chunk.seq == 0 else "",
                },
                input_seq=chunk.seq,
            )
        else:
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize("speak_first", [False, True])
async def test_prompt_is_prefilled_before_session_updated(speak_first: bool) -> None:
    coordinator = HaruSessionClient()
    deployment = create_realtime_deployment(
        Client(coordinator), HaruPipelineConfig(model_path="Haru-4B")
    )
    runtime = SessionRuntime(
        "Haru-4B",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    try:
        async with aclosing(runtime.outputs()) as outputs:
            await runtime.update(
                {"sglang": {"sampling": {"speak_first": speak_first}}},
                "initial_update",
            )
            assert isinstance((await anext(outputs)).event, Updated)
            assert coordinator.appended == [
                TimedChunk("audio", 0, 0, 0, b"", format="pcm16")
            ]
            if not speak_first:
                await runtime.append(FRAME_PCM, 0, None, "first_audio")
                assert isinstance((await anext(outputs)).event, Accepted)
            else:
                pass
            async with asyncio.timeout(5):
                assert isinstance((await anext(outputs)).event, ResponseStarted)
                assert isinstance((await anext(outputs)).event, AudioDelta)
                transcript = (await anext(outputs)).event
            assert isinstance(transcript, TextDelta) and transcript.text == "hello"
            if speak_first:
                assert len(coordinator.appended) == 1
            else:
                assert coordinator.appended[1].seq == 1
                assert coordinator.appended[1].payload == FRAME_PCM
    finally:
        await runtime.close("test_finished")


@pytest.mark.asyncio
async def test_cancelling_an_in_flight_frame_only_ends_the_current_reply() -> None:
    coordinator = HaruSessionClient(delayed_sequence=1)
    deployment = create_realtime_deployment(
        Client(coordinator), HaruPipelineConfig(model_path="Haru-4B")
    )
    runtime = SessionRuntime(
        "Haru-4B",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    try:
        async with asyncio.timeout(5), aclosing(runtime.outputs()) as outputs:
            await runtime.update(
                {"sglang": {"sampling": {"speak_first": True}}}, "initial_update"
            )
            assert isinstance((await anext(outputs)).event, Updated)
            first_response = (await anext(outputs)).event
            assert isinstance(first_response, ResponseStarted)
            assert isinstance((await anext(outputs)).event, AudioDelta)
            assert isinstance((await anext(outputs)).event, TextDelta)

            await runtime.append(FRAME_PCM, 0, None, "first_input")
            await coordinator.delayed_output.wait()
            cancel_started = asyncio.Event()

            async def cancel() -> None:
                cancel_started.set()
                await runtime.cancel()

            cancel_task = asyncio.create_task(cancel())
            await cancel_started.wait()
            assert not cancel_task.done()
            coordinator.done(1)
            await cancel_task
            while not isinstance(
                (envelope := await anext(outputs)).event, ResponseFinished
            ):
                assert not isinstance(envelope.event, AudioDelta)
            cancelled = envelope.event
            assert cancelled.response_id == first_response.response_id
            assert cancelled.status == "cancelled"

            await runtime.append(FRAME_PCM, 1, None, "second_input")
            assert isinstance((await anext(outputs)).event, Accepted)
            second_response = (await anext(outputs)).event
            assert isinstance(second_response, ResponseStarted)
            assert second_response.response_id != first_response.response_id
            assert isinstance((await anext(outputs)).event, AudioDelta)

            await runtime.end("input_end")
            completed = None
            while not isinstance((envelope := await anext(outputs)).event, Drained):
                if isinstance(envelope.event, ResponseFinished):
                    completed = envelope.event
                else:
                    pass
            assert completed is not None
            assert completed.response_id == second_response.response_id
            assert (completed.status, completed.reason) == ("completed", "stop")
            assert len(coordinator.opened) == 1
            assert [chunk.seq for chunk in coordinator.appended] == [0, 1, 2, 3]
    finally:
        await runtime.close("test_finished")


@pytest.mark.asyncio
async def test_a_response_past_the_default_text_limit_keeps_the_session_open() -> None:
    """Haru-122B can write text on every frame without going quiet, so the default limit closed the call."""
    text = "x" * (RuntimeLimits().max_history_chars + 1)
    coordinator = HaruSessionClient(first_frame_text=text)
    deployment = create_realtime_deployment(
        Client(coordinator), HaruPipelineConfig(model_path="Haru-4B")
    )
    runtime = SessionRuntime(
        "Haru-4B",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    try:
        async with asyncio.timeout(5), aclosing(runtime.outputs()) as outputs:
            await runtime.update(
                {"sglang": {"sampling": {"speak_first": True}}}, "initial_update"
            )
            assert isinstance((await anext(outputs)).event, Updated)
            assert isinstance((await anext(outputs)).event, ResponseStarted)
            assert isinstance((await anext(outputs)).event, AudioDelta)
            transcript = (await anext(outputs)).event
            assert isinstance(transcript, TextDelta) and transcript.text == text

            await runtime.append(FRAME_PCM, 0, None, "next_input")
            assert isinstance((await anext(outputs)).event, Accepted)
            assert isinstance((await anext(outputs)).event, AudioDelta)
    finally:
        await runtime.close("test_finished")


def test_a_session_request_always_carries_its_seed() -> None:
    pipeline_config = HaruPipelineConfig(model_path="Haru-4B")
    drawn = [
        build_session_request(pipeline_config, {}).params["seed"] for _ in range(2)
    ]
    chosen = build_session_request(
        pipeline_config, {"sglang": {"sampling": {"seed": 7}}}
    ).params["seed"]

    assert all(type(seed) is int and 0 <= seed < 2**63 for seed in drawn)
    assert drawn[0] != drawn[1]
    assert chosen == 7


def test_a_response_ends_once_haru_has_been_quiet_for_2_s_after_speaking() -> None:
    """A call kept one response, so nothing marked where one of Haru's turns ended."""
    haru_output = HaruOutput()
    speech_pcm = (10 * QUIET_FRAME_RMS).to_bytes(2, "little") * INPUT_FRAME_SAMPLES
    quiet_pcm = (QUIET_FRAME_RMS - 1).to_bytes(2, "little") * INPUT_FRAME_SAMPLES
    finished: list[ResponseFinished] = []

    def frame(pcm: bytes, text: str = "") -> list[str]:
        events = haru_output(
            OutputChunk(
                session_identity=SessionIdentity("call"),
                seq=0,
                input_seq=0,
                modality="audio",
                t_start_ms=0.0,
                duration_ms=0.0,
                payload={"pcm": pcm, "text": text},
            )
        )
        finished.extend(
            event for event in events if isinstance(event, ResponseFinished)
        )
        return [type(event).__name__ for event in events]

    # Quiet audio before Haru first speaks does not end the response it opened.
    assert frame(quiet_pcm) == ["ResponseStarted", "AudioDelta"]
    for _ in range(2 * TURN_END_QUIET_FRAMES):
        assert frame(quiet_pcm) == ["AudioDelta"]
    assert frame(speech_pcm, "Hi, how are you?") == ["AudioDelta", "TextDelta"]
    # Speech that outlasts its text, and a pause under 2 s, stay in the turn.
    for _ in range(2 * TURN_END_QUIET_FRAMES):
        assert frame(speech_pcm) == ["AudioDelta"]
    for _ in range(TURN_END_QUIET_FRAMES - 1):
        assert frame(quiet_pcm) == ["AudioDelta"]
    assert frame(speech_pcm) == ["AudioDelta"]
    for _ in range(TURN_END_QUIET_FRAMES - 1):
        assert frame(quiet_pcm) == ["AudioDelta"]
    assert frame(quiet_pcm) == [
        "AudioDelta",
        "TextFinished",
        "AudioFinished",
        "ResponseFinished",
    ]
    assert [(event.status, event.reason, event.text) for event in finished] == [
        ("completed", "pause", "Hi, how are you?")
    ]
    # The next response stays open through quiet audio until Haru speaks again.
    assert frame(quiet_pcm) == ["ResponseStarted", "AudioDelta"]
    for _ in range(2 * TURN_END_QUIET_FRAMES):
        assert frame(quiet_pcm) == ["AudioDelta"]
    assert frame(speech_pcm, "Again.") == ["AudioDelta", "TextDelta"]

    events = haru_output.finish("completed", "stop")
    assert isinstance(events[-1], ResponseFinished)
    assert events[-1].response_id == "call-o1-r1"
    assert events[-1].text == "Again."


@pytest.fixture
def reference_path(tmp_path: Path) -> Path:
    reference_path = tmp_path / "voice.wav"
    with wave.open(str(reference_path), "wb") as reference:
        reference.setparams((1, 2, SAMPLE_RATE_HZ, 0, "NONE", "not compressed"))
        reference.writeframes(FRAME_PCM)
    return reference_path


@pytest.mark.asyncio
async def test_warm_session_moves_the_prefilled_frame_to_the_real_client(
    reference_path: Path,
) -> None:
    config = HaruPipelineConfig(
        model_path="Haru-4B",
        warm_session_reference_wav=str(reference_path),
        warm_session_voice="test-voice",
        sampling={"seed": 91, "speak_first": True},
    )
    coordinator = HaruSessionClient()
    pool = HaruWarmSessionPool(Client(coordinator), config)
    limits = RuntimeLimits()
    await pool.prepare(limits)
    adapter = HaruPoolAdapter(pool)
    adapter.set_limits(limits)
    events = []

    async def emit(event, unit=None):
        events.append(event)

    try:
        await adapter.open(
            "real-call",
            {
                "audio": {
                    "input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ}}
                },
                "sglang": {"voice": "test-voice"},
            },
            emit,
        )
        started, audio, text = adapter.startup_output()
        assert started.response_id.startswith("real-call-")
        assert audio.response_id == text.response_id == started.response_id
        assert audio.item_id == text.item_id == started.response_id + "-message"
        assert not adapter.startup_output()
        assert pool.prepared is None
        assert len(coordinator.opened) == 1
        assert (
            coordinator.opened[0][0].params["reference_audio"]
            == reference_path.read_bytes()
        )
        assert len(coordinator.appended) == 1
        await adapter.process(Unit(0, 0, FRAME_PCM, INPUT_FRAME_SAMPLES))
        assert coordinator.appended[-1].seq == 1
        assert events[-1].response_id == started.response_id
    finally:
        await adapter.close()
    assert pool.active == 0
    with pytest.raises(ProtocolError, match="choose a voice"):
        pool.resolve_reference(
            {"sglang": {"voice": "test-voice", "reference_audio": pool.reference}}
        )


@pytest.mark.asyncio
async def test_cold_admission_evicts_the_warm_slot_only_when_at_capacity() -> None:
    config = HaruPipelineConfig(model_path="Haru-4B", max_sessions=2)
    pool = HaruWarmSessionPool(Client(HaruSessionClient()), config)
    prepared = pool.new_adapter()
    prepared.close = AsyncMock()
    pool.prepared = prepared
    pool.params = {"instructions": "warm preset"}

    first, second = pool.new_adapter(), pool.new_adapter()
    assert await pool.acquire({}, first) is first
    assert pool.prepared is prepared
    prepared.close.assert_not_awaited()
    assert await pool.acquire({}, second) is second
    prepared.close.assert_awaited_once()
    assert pool.prepared is None


@pytest.mark.asyncio
async def test_refill_waits_until_the_last_active_session_closes(
    reference_path: Path,
) -> None:
    config = HaruPipelineConfig(
        model_path="Haru-4B",
        warm_session_reference_wav=str(reference_path),
        warm_session_refill_idle_s=0.01,
    )
    pool = HaruWarmSessionPool(Client(HaruSessionClient()), config)
    pool.prepare = AsyncMock()
    pool.active = 2
    limits = RuntimeLimits()

    pool.release(limits)
    assert pool.refill_task is None
    pool.release(limits)
    assert pool.refill_task is not None
    try:
        await pool.refill_task
        pool.prepare.assert_awaited_once_with(limits)
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_new_call_cancels_a_pending_refill(reference_path: Path) -> None:
    config = HaruPipelineConfig(
        model_path="Haru-4B",
        warm_session_reference_wav=str(reference_path),
        warm_session_refill_idle_s=60,
    )
    pool = HaruWarmSessionPool(Client(HaruSessionClient()), config)
    pool.prepare = AsyncMock()
    pool.active = 1
    pool.release(RuntimeLimits())
    task = pool.refill_task
    assert task is not None
    try:
        fallback = pool.new_adapter()
        assert await pool.acquire({}, fallback) is fallback
        await asyncio.gather(task, return_exceptions=True)
        assert task.cancelled()
        assert pool.refill_task is None
        pool.prepare.assert_not_awaited()
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_simultaneous_matches_claim_the_slot_once(reference_path: Path) -> None:
    config = HaruPipelineConfig(
        model_path="Haru-4B",
        max_sessions=2,
        warm_session_reference_wav=str(reference_path),
        warm_session_voice="test-voice",
        sampling={"seed": 91, "speak_first": True},
    )
    coordinator = HaruSessionClient()
    pool = HaruWarmSessionPool(Client(coordinator), config)
    limits = RuntimeLimits()
    await pool.prepare(limits)
    prepared = pool.prepared
    assert prepared is not None
    first, second = pool.new_adapter(), pool.new_adapter()
    first.set_limits(limits)
    second.set_limits(limits)
    preset = pool.resolve_reference({"sglang": {"voice": "test-voice"}})

    try:
        admitted = await asyncio.gather(
            pool.acquire(preset, first), pool.acquire(preset, second)
        )
        assert admitted.count(prepared) == 1
        assert admitted in ([prepared, second], [first, prepared])
        assert pool.active == 2
        assert pool.prepared is None
        with pytest.raises(SessionCapacityExhaustedError):
            await pool.acquire(preset, pool.new_adapter())
    finally:
        await prepared.close()
        await pool.shutdown()


@pytest.mark.asyncio
async def test_close_releases_admission_even_if_backend_close_fails() -> None:
    config = HaruPipelineConfig(model_path="Haru-4B")
    pool = HaruWarmSessionPool(Client(HaruSessionClient()), config)
    adapter = HaruPoolAdapter(pool)
    adapter.adapter.open = AsyncMock()
    adapter.adapter.close = AsyncMock(side_effect=RuntimeError("backend close failed"))
    await adapter.open("first-call", {}, AsyncMock())

    with pytest.raises(RuntimeError, match="backend close failed"):
        await adapter.close()
    await adapter.close()
    adapter.adapter.close.assert_awaited_once()
    assert pool.active == 0

    fallback = pool.new_adapter()
    assert await pool.acquire({}, fallback) is fallback


@pytest.mark.asyncio
async def test_shutdown_closes_an_unclaimed_session(reference_path: Path) -> None:
    config = HaruPipelineConfig(
        model_path="Haru-4B",
        warm_session_reference_wav=str(reference_path),
        warm_session_refill_idle_s=60,
    )
    pool = HaruWarmSessionPool(Client(HaruSessionClient()), config)
    limits = RuntimeLimits()
    pool.active = 1
    pool.release(limits)
    refill_task = pool.refill_task
    assert refill_task is not None
    await pool.prepare(limits)
    prepared = pool.prepared
    assert prepared is not None
    prepared.close = AsyncMock(wraps=prepared.close)

    await pool.shutdown()
    await pool.shutdown()
    assert refill_task.cancelled()
    assert pool.refill_task is None
    assert pool.prepared is None
    prepared.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_expired_warm_session_invalidates_and_replenishes(
    reference_path: Path,
) -> None:
    class MultiSessionHaruClient(HaruSessionClient):
        def __init__(self) -> None:
            super().__init__()
            self.queues: dict[SessionIdentity, asyncio.Queue] = {}
            self.closed_sessions: list[SessionIdentity] = []
            self.open_index = 0

        async def open_session(
            self,
            request,
            *,
            limits=None,
            session_id=None,
            tentative_barge_in=False,
        ) -> SessionIdentity:
            self.loop = asyncio.get_running_loop()
            self.open_index += 1
            identity = SessionIdentity(session_id or "session", self.open_index)
            self.identity = identity
            self.queues[identity] = asyncio.Queue()
            self.opened.append((request, limits, session_id))
            return identity

        async def append_session(
            self,
            session_identity: SessionIdentity,
            chunk: TimedChunk,
            *,
            ready_timestamp_ns: int | None = None,
            ready_run_id: str | None = None,
        ) -> int:
            self.appended.append(chunk)
            queue = self.queues[session_identity]
            queue.put_nowait(
                OutputChunk(
                    session_identity,
                    0,
                    chunk.seq,
                    "audio",
                    0,
                    0,
                    {"pcm": FRAME_PCM, "text": "hello" if chunk.seq == 0 else ""},
                    "haru",
                )
            )
            queue.put_nowait(
                OutputChunk(
                    session_identity,
                    0,
                    chunk.seq,
                    "audio",
                    0,
                    0,
                    None,
                    kind="input_done",
                )
            )
            return chunk.seq

        async def session_outputs(self, session_identity: SessionIdentity):
            queue = self.queues[session_identity]
            while (output := await queue.get()) is not None:
                if isinstance(output, Exception):
                    raise output
                yield output

        async def close_session(self, session_identity: SessionIdentity) -> None:
            self.closed_sessions.append(session_identity)
            self.queues[session_identity].put_nowait(None)

    config = HaruPipelineConfig(
        model_path="Haru-4B",
        warm_session_reference_wav=str(reference_path),
        warm_session_voice="test-voice",
    )
    coordinator = MultiSessionHaruClient()
    pool = HaruWarmSessionPool(Client(coordinator), config)
    limits = RuntimeLimits()
    try:
        await pool.prepare(limits)
        first = pool.prepared
        assert first is not None and first.session_identity is not None
        first_identity = first.session_identity

        # Expire the idle warm session as the pipeline idle watchdog does.
        coordinator.queues[first_identity].put_nowait(SessionIdleTimeoutError(300.0))

        async with asyncio.timeout(2.0):
            while pool.prepared is None or pool.prepared is first:
                await asyncio.sleep(0.01)

        replenished = pool.prepared
        assert replenished is not None and replenished is not first
        assert first_identity in coordinator.closed_sessions

        preset = pool.resolve_reference({"sglang": {"voice": "test-voice"}})
        fallback = pool.new_adapter()
        fallback.set_limits(limits)
        claimed = await pool.acquire(preset, fallback)
        assert claimed is replenished
        await claimed.close()
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_cold_request_is_not_blocked_by_in_flight_refill(
    reference_path: Path,
) -> None:
    config = HaruPipelineConfig(
        model_path="Haru-4B",
        max_sessions=2,
        warm_session_reference_wav=str(reference_path),
        warm_session_refill_idle_s=0.001,
    )
    pool = HaruWarmSessionPool(Client(HaruSessionClient()), config)
    limits = RuntimeLimits()
    refill_started = asyncio.Event()
    refill_cancelled = asyncio.Event()

    async def slow_open_prepared(
        open_limits: RuntimeLimits,
    ) -> tuple[object, dict[str, object]]:
        refill_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            refill_cancelled.set()
            raise

    pool.open_prepared = slow_open_prepared  # type: ignore[method-assign]
    pool.active = 1
    pool.release(limits)
    refill_task = pool.refill_task
    assert refill_task is not None

    try:
        await asyncio.wait_for(refill_started.wait(), timeout=2.0)
        assert pool.refilling is True

        fallback = pool.new_adapter()
        fallback.set_limits(limits)
        admitted = await asyncio.wait_for(pool.acquire({}, fallback), timeout=0.5)
        assert admitted is fallback
        assert pool.active == 1
        assert pool.refill_task is None
        await asyncio.wait_for(refill_cancelled.wait(), timeout=2.0)
        await asyncio.gather(refill_task, return_exceptions=True)
        assert refill_task.cancelled()
        assert pool.prepared is None
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_cold_request_cancels_in_flight_refill_at_capacity(
    reference_path: Path,
) -> None:
    config = HaruPipelineConfig(
        model_path="Haru-4B",
        max_sessions=1,
        warm_session_reference_wav=str(reference_path),
        warm_session_refill_idle_s=0.001,
    )
    pool = HaruWarmSessionPool(Client(HaruSessionClient()), config)
    limits = RuntimeLimits()
    refill_started = asyncio.Event()
    cleanup_finished = asyncio.Event()

    async def slow_open_prepared(
        open_limits: RuntimeLimits,
    ) -> tuple[object, dict[str, object]]:
        refill_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await asyncio.sleep(0.01)
            cleanup_finished.set()
            raise

    pool.open_prepared = slow_open_prepared  # type: ignore[method-assign]
    pool.active = 1
    pool.release(limits)
    refill_task = pool.refill_task
    assert refill_task is not None

    try:
        await asyncio.wait_for(refill_started.wait(), timeout=2.0)
        fallback = pool.new_adapter()
        fallback.set_limits(limits)
        admitted = await asyncio.wait_for(pool.acquire({}, fallback), timeout=1.0)
        assert admitted is fallback
        assert cleanup_finished.is_set()
        assert refill_task.cancelled()
        assert pool.active == 1
        assert pool.prepared is None
    finally:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_two_concurrent_joins_during_refill_never_exceed_max_sessions(
    reference_path: Path,
) -> None:
    """Reproduces the max_sessions=2 race where two joins arrive during refill."""
    config = HaruPipelineConfig(
        model_path="Haru-4B",
        max_sessions=2,
        warm_session_reference_wav=str(reference_path),
        warm_session_refill_idle_s=0.001,
    )
    pool = HaruWarmSessionPool(Client(HaruSessionClient()), config)
    limits = RuntimeLimits()
    refill_started = asyncio.Event()
    allow_refill_close = asyncio.Event()
    codec_streams = [object(), object()]
    peak_in_use = 0

    def pop_stream() -> object:
        nonlocal peak_in_use
        stream = codec_streams.pop()
        peak_in_use = max(peak_in_use, 2 - len(codec_streams))
        return stream

    async def slow_open_prepared(
        open_limits: RuntimeLimits,
    ) -> tuple[object, dict[str, object]]:
        stream = pop_stream()
        refill_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await allow_refill_close.wait()
            codec_streams.append(stream)
            raise

    pool.open_prepared = slow_open_prepared  # type: ignore[method-assign]
    pool.active = 1
    pool.release(limits)
    refill_task = pool.refill_task
    assert refill_task is not None

    try:
        await asyncio.wait_for(refill_started.wait(), timeout=2.0)
        assert len(codec_streams) == 1

        first = pool.new_adapter()
        second = pool.new_adapter()
        first.set_limits(limits)
        second.set_limits(limits)

        async def join(adapter):
            claimed = await pool.acquire({}, adapter)
            stream = pop_stream()
            return claimed, stream

        first_task = asyncio.create_task(join(first))
        second_task = asyncio.create_task(join(second))

        # First join proceeds immediately using the remaining free slot,
        # while the second join waits for the cancelled refill to return its slot.
        claimed_first, stream_first = await asyncio.wait_for(first_task, timeout=1.0)
        assert claimed_first is first
        assert len(codec_streams) == 0
        await asyncio.sleep(0.02)
        assert not second_task.done()

        allow_refill_close.set()
        claimed_second, stream_second = await asyncio.wait_for(second_task, timeout=1.0)
        assert claimed_second is second
        assert peak_in_use == 2
        assert pool.active == 2
        assert refill_task.cancelled()

        codec_streams.extend((stream_first, stream_second))
    finally:
        await pool.shutdown()
