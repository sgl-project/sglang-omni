# SPDX-License-Identifier: Apache-2.0
"""The /v1/realtime deployment: what it grants, what it opens, the events it sends."""

import asyncio
import base64
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sglang_omni.client.client import Client
from sglang_omni.models.personaplex import config as personaplex_config
from sglang_omni.models.personaplex import realtime
from sglang_omni.models.personaplex.architecture import SAMPLE_RATE, SAMPLES_PER_FRAME
from sglang_omni.models.personaplex.config import (
    LM_STAGE,
    PersonaPlexPipelineConfig,
    PersonaPlexSessionPipelineConfig,
    PersonaPlexSessionSampling,
    Variants,
)
from sglang_omni.models.personaplex.payload_types import PersonaPlexState
from sglang_omni.models.personaplex.realtime import (
    PersonaPlexOutputConverter,
    PersonaPlexRealtimeAdapter,
    build_session_request,
    create_realtime_deployment,
)
from sglang_omni.models.personaplex.session_hooks import SILENCES_AGENT
from sglang_omni.models.personaplex.stages import (
    VOICE_PROMPT_CACHE_MAX_BYTES,
    prompt_preparer,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    GRAPH_INPUT,
    ChunkPayload,
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.proto.streams import INTERRUPT, SAY, control_type
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.overlapped import OverlappedFramesAdapter
from sglang_omni.serve.realtime.types import Unit
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.personaplex_checkpoint import (
    MOSHI_DEPFORMER_STEPS,
    PERSONAPLEX_DEPFORMER_STEPS,
    write_lm_weights,
)

CALL = SessionIdentity("call")
UNIT_BYTES = SAMPLES_PER_FRAME * 2


def output(
    text: str = "", pcm: bytes = b"", *, eos: bool = False, open_index: int = 1
) -> OutputChunk:
    return OutputChunk(
        SessionIdentity("call", open_index),
        0,
        0,
        "audio",
        0.0,
        80.0,
        {"text": text, "pcm": pcm},
        eos=eos,
    )


def test_the_call_is_one_response_until_the_caller_stops():
    converter = PersonaPlexOutputConverter()
    first = converter(output(pcm=b"\x01\x00"))
    assert [type(event) for event in first] == [ResponseStarted, AudioDelta]
    assert [type(event) for event in converter(output("hi"))] == [TextDelta]
    last = converter(output("!", eos=True))
    assert [type(event) for event in last] == [
        TextDelta,
        TextFinished,
        AudioFinished,
        ResponseFinished,
    ]
    assert last[1].text == last[3].text == "hi!"
    assert last[3].has_audio
    assert len({event.response_id for event in first + last}) == 1

    reopened = converter(output("again", open_index=2, eos=True))
    assert [type(event) for event in reopened] == [
        ResponseStarted,
        TextDelta,
        TextFinished,
        ResponseFinished,
    ]
    assert reopened[0].response_id != first[0].response_id
    assert not reopened[-1].has_audio


def test_a_call_that_ends_before_any_output_opens_no_response():
    assert PersonaPlexOutputConverter()(output(eos=True)) == []


@pytest.fixture
def model_dir(tmp_path):
    write_lm_weights(tmp_path, PERSONAPLEX_DEPFORMER_STEPS)
    (tmp_path / "voices").mkdir()
    for voice in ("NATF2", "NATM1"):
        (tmp_path / "voices" / f"{voice}.pt").write_bytes(b"")
    return str(tmp_path)


def test_the_deployment_takes_24khz_audio_in_80ms_units_up_to_max_sessions_calls(
    model_dir, monkeypatch
):
    monkeypatch.setattr(personaplex_config.current_platform, "is_cpu", lambda: False)
    client = Client(None)
    config = PersonaPlexSessionPipelineConfig(model_path=model_dir, max_sessions=2)
    # Note (wilsonzheng0327): Called the way the launcher calls it.
    deployment = import_string(config.realtime_deployment_factory)(client, config)
    capabilities = deployment.capabilities
    assert capabilities.input_sample_rate_hz == SAMPLE_RATE
    assert capabilities.output_sample_rate_hz == SAMPLE_RATE
    assert capabilities.native_unit_ms == 80
    assert capabilities.native_unit_bytes == UNIT_BYTES
    assert capabilities.tail_policy == "pad"
    assert capabilities.voices == ("NATF2", "NATM1")
    assert set(capabilities.sampling_parameters) >= {"temperature", "audio_top_k"}
    assert capabilities.supports_cancel is True
    assert capabilities.reports_unit_lateness is True
    assert deployment.max_connections == 2

    first, second = deployment.adapter_factory(), deployment.adapter_factory()
    assert isinstance(first, CoordinatorAdapter)
    assert first.client.client is client
    assert first.output_converter is not second.output_converter


def test_a_moshi_deployment_starts_and_opens_sessions_without_a_prompt(
    tmp_path: Path,
) -> None:
    """Moshi ships no voices, drops client instructions, and rejects deployment prompts."""
    write_lm_weights(tmp_path, MOSHI_DEPFORMER_STEPS)
    config = PersonaPlexSessionPipelineConfig(model_path=str(tmp_path))

    deployment = create_realtime_deployment(Client(None), config)
    request = deployment.adapter_factory().request_builder(
        {"instructions": "Be brief.", "sglang": {"sampling": {"seed": 7}}}
    )
    prepare_prompt = prompt_preparer(
        tmp_path, Mock(), voice_prompt_cache_bytes=VOICE_PROMPT_CACHE_MAX_BYTES
    )

    assert deployment.capabilities.voices == ()
    assert request.params == {"seed": 7}
    assert prepare_prompt(request) == PersonaPlexState(moshi=True)
    for bad_config in (
        PersonaPlexSessionPipelineConfig(model_path=str(tmp_path), voice="NATF2"),
        PersonaPlexSessionPipelineConfig(
            model_path=str(tmp_path), instructions="Be kind."
        ),
    ):
        with pytest.raises(ValueError, match="Moshi takes no voice or instructions"):
            create_realtime_deployment(Client(None), bad_config)


def test_only_the_session_variant_serves_and_needs_realtime():
    assert Variants["session"] is PersonaPlexSessionPipelineConfig
    assert Variants["offline"] is PersonaPlexPipelineConfig
    assert PersonaPlexPipelineConfig.realtime_deployment_factory is None
    assert PersonaPlexSessionPipelineConfig.is_realtime_only
    assert not PersonaPlexPipelineConfig.is_realtime_only


def test_session_settings_override_the_deployment_for_that_session_only(model_dir):
    config = PersonaPlexSessionPipelineConfig(
        model_path=model_dir,
        voice="NATM1",
        instructions="Be kind.",
        sampling=PersonaPlexSessionSampling(temperature=0.5, seed=3),
    )
    session = {
        "instructions": "Be brief.",
        "sglang": {"voice": "NATF2", "sampling": {"temperature": 0.9}},
    }
    assert build_session_request(config, session).params == {
        "temperature": 0.9,
        "seed": 3,
        "voice": "NATF2",
        "instructions": "Be brief.",
    }
    assert build_session_request(config, {}).params == {
        "temperature": 0.5,
        "seed": 3,
        "voice": "NATM1",
        "instructions": "Be kind.",
    }
    default = PersonaPlexSessionPipelineConfig(model_path=model_dir)
    assert build_session_request(default, {}).params == {}


class ScriptedPipeline:
    """Stands in for the coordinator: each unit comes back as code2wav emits it, or
    with confirms_input_first after its input is confirmed, as overlapped units do."""

    def __init__(self, *, confirms_input_first: bool = False) -> None:
        self.confirms_input_first = confirms_input_first
        self.opened: list[OmniRequest] = []
        self.appended: list[TimedChunk] = []
        self.controls: list[tuple[TimedChunk, list[str] | None]] = []
        self.outputs: asyncio.Queue[OutputChunk | None] = asyncio.Queue()

    def health(self) -> dict[str, bool]:
        return {"running": True}

    async def open_session(
        self,
        request: OmniRequest,
        *,
        limits: SessionLimits | None,
        session_id: str | None,
        tentative_barge_in: bool = False,
    ) -> SessionIdentity:
        self.opened.append(request)
        return SessionIdentity(session_id or "call")

    def put(
        self,
        chunk: TimedChunk,
        modality: str,
        payload: ChunkPayload,
        *,
        eos: bool = False,
        kind: Literal["data", "input_done"] = "data",
    ) -> None:
        self.outputs.put_nowait(
            OutputChunk(
                CALL,
                0,
                chunk.seq,
                modality,
                chunk.t_start_ms,
                80.0,
                payload,
                eos=eos,
                kind=kind,
            )
        )

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        self.appended.append(chunk)
        if chunk.payload:
            unit = {"text": f"w{chunk.seq} ", "pcm": b"\1\0" * SAMPLES_PER_FRAME}
        else:
            unit = {"text": "", "pcm": b""}
        if self.confirms_input_first:
            self.put(chunk, "audio", None, kind="input_done")
            self.reply(chunk, unit)
        else:
            self.reply(chunk, unit)
            self.put(chunk, "audio", None, kind="input_done")
        return chunk.seq

    def reply(self, chunk: TimedChunk, unit: ChunkPayload) -> None:
        self.put(chunk, "audio", unit, eos=chunk.eos)

    async def control_session(
        self,
        session_identity: SessionIdentity,
        event: TimedChunk,
        *,
        stages: list[str] | None = None,
        should_preempt: bool = False,
    ) -> None:
        self.controls.append((event, stages))

    async def session_outputs(
        self, session_identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        while (chunk := await self.outputs.get()) is not None:
            yield chunk

    async def close_session(self, session_identity: SessionIdentity) -> None:
        self.outputs.put_nowait(None)


def is_silencing(chunk: TimedChunk) -> bool:
    return isinstance(chunk.payload, dict) and chunk.payload[SILENCES_AGENT]


@pytest.fixture(params=[False, True], ids=["one_node", "two_nodes"])
def is_split(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> bool:
    monkeypatch.setattr(realtime.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(realtime.current_platform, "is_xpu", lambda: request.param)
    monkeypatch.setattr(realtime, "shorten_scheduler_slice", Mock())
    return request.param


async def open_scripted_call(
    model_dir: str,
    pipeline: ScriptedPipeline,
    *,
    silence_frames: int = 1,
    max_silence_frames: int = 125,
) -> tuple[PersonaPlexRealtimeAdapter, list[OutputEvent]]:
    config = PersonaPlexSessionPipelineConfig(
        model_path=model_dir,
        cancel_silence_frames=silence_frames,
        max_cancel_silence_frames=max_silence_frames,
    )
    adapter = create_realtime_deployment(Client(pipeline), config).adapter_factory()
    events: list[OutputEvent] = []

    async def record(event: OutputEvent, unit: Unit | None = None) -> None:
        events.append(event)

    await adapter.open(
        "call",
        {"audio": {"input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}}}},
        record,
    )
    return adapter, events


def caller_unit(index: int, *, speaks: bool = True) -> Unit:
    level = 1000 + index if speaks else index
    return Unit(
        index=index,
        start_sample=index * SAMPLES_PER_FRAME,
        pcm=np.full(SAMPLES_PER_FRAME, level, dtype="<i2").tobytes(),
        real_samples=SAMPLES_PER_FRAME,
    )


def test_cancelling_ends_the_response_and_the_model_still_hears_every_frame(
    model_dir: str, is_split: bool
) -> None:
    async def run() -> tuple[list[TimedChunk], list[list[OutputEvent]]]:
        pipeline = ScriptedPipeline(confirms_input_first=is_split)
        adapter, events = await open_scripted_call(model_dir, pipeline)
        per_step: list[list[OutputEvent]] = []
        for index in range(10):
            await adapter.process(caller_unit(index))
            await adapter.wait_for_answers(max_unanswered=0)
            if index in (1, 6):
                per_step.append(events.copy())
                events.clear()
                for _ in range(2):
                    await adapter.cancel_at_input((index + 1) * SAMPLES_PER_FRAME)
                per_step.append(events.copy())
                events.clear()
            else:
                pass
        per_step.append(events.copy())
        await adapter.close()
        return pipeline.appended, per_step

    appended, (first, cancelled, second, cancelled_again, last) = asyncio.run(run())

    assert [is_silencing(chunk) for chunk in appended] == [
        index in (2, 3, 4, 7, 8, 9) for index in range(10)
    ]
    assert [
        chunk.payload["pcm"] if is_silencing(chunk) else chunk.payload
        for chunk in appended
    ] == [caller_unit(index).pcm for index in range(10)]
    for events, text in ((cancelled, "w0 w1 "), (cancelled_again, "w5 w6 ")):
        assert [type(event) for event in events] == [
            TextFinished,
            AudioFinished,
            ResponseFinished,
        ]
        assert (events[-1].status, events[-1].reason) == (
            "cancelled",
            "client_cancelled",
        )
        assert events[-1].text == text
    assert [event.response_id for event in (first[0], second[0])] == [
        cancelled[-1].response_id,
        cancelled_again[-1].response_id,
    ]
    assert first[0].response_id != second[0].response_id
    assert sum(isinstance(event, AudioDelta) for event in second) == 2
    assert last == []


@pytest.mark.parametrize(
    ("spoken_units", "silence_frames", "first_heard"),
    [
        ((4, 5, 6), 2, 7),
        ((4, 5, 6), 5, 9),
        ((6, 7, 8), 2, 9),
        ((0, 1, 2, 3), 2, 10),
        ((4, 5), 2, 10),
        ((), 2, 10),
    ],
)
def test_the_agent_stays_silent_until_the_caller_has_spoken_after_the_cancel(
    model_dir: str,
    is_split: bool,
    spoken_units: tuple[int, ...],
    silence_frames: int,
    first_heard: int,
) -> None:
    """The cancel comes with units 1 to 3 accepted but still waiting: they are silent and count for nothing. Six silent units after them are the maximum."""

    async def run() -> list[TimedChunk]:
        pipeline = ScriptedPipeline(confirms_input_first=is_split)
        adapter, _ = await open_scripted_call(
            model_dir,
            pipeline,
            silence_frames=silence_frames,
            max_silence_frames=6,
        )
        await adapter.process(caller_unit(0))
        await adapter.wait_for_answers(max_unanswered=0)
        await adapter.cancel_at_input(4 * SAMPLES_PER_FRAME)
        for index in range(1, 12):
            await adapter.process(caller_unit(index, speaks=index in spoken_units))
        await adapter.close()
        return pipeline.appended

    assert [is_silencing(chunk) for chunk in asyncio.run(run())] == [
        1 <= index < first_heard for index in range(12)
    ]


@pytest.mark.parametrize("is_split", [False], indirect=True)
def test_cancelling_during_a_unit_withholds_that_units_output(
    model_dir: str, is_split: bool
) -> None:
    class HeldPipeline(ScriptedPipeline):
        def __init__(self) -> None:
            super().__init__()
            self.reached = asyncio.Event()
            self.release = asyncio.Event()

        async def append_session(
            self,
            session_identity: SessionIdentity,
            chunk: TimedChunk,
            *,
            ready_timestamp_ns: int | None = None,
            ready_run_id: str | None = None,
        ) -> int:
            if chunk.seq == 1:
                self.reached.set()
                await self.release.wait()
            else:
                pass
            return await super().append_session(session_identity, chunk)

    async def run() -> list[OutputEvent]:
        pipeline = HeldPipeline()
        adapter, events = await open_scripted_call(model_dir, pipeline)
        await adapter.process(caller_unit(0))
        in_flight = asyncio.create_task(adapter.process(caller_unit(1)))
        await pipeline.reached.wait()
        await adapter.cancel_at_input(2 * SAMPLES_PER_FRAME)
        assert isinstance(events[-1], ResponseFinished)
        events.clear()
        pipeline.release.set()
        await in_flight
        for index in range(2, 5):
            await adapter.process(caller_unit(index))
        assert events == []
        await adapter.process(caller_unit(5))
        await adapter.close()
        return events

    resumed = asyncio.run(run())

    assert [type(event) for event in resumed] == [
        ResponseStarted,
        TextDelta,
        AudioDelta,
    ]
    assert resumed[1].text == "w5 "


class HeldReplies(ScriptedPipeline):
    """Confirms each unit at once and keeps its reply until released."""

    def __init__(self) -> None:
        super().__init__(confirms_input_first=True)
        self.held: list[tuple[TimedChunk, ChunkPayload]] = []

    def reply(self, chunk: TimedChunk, unit: ChunkPayload) -> None:
        self.held.append((chunk, unit))

    def release(self) -> None:
        super().reply(*self.held.pop(0))


async def settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


@pytest.mark.parametrize("is_split", [True], indirect=True)
def test_a_third_unit_waits_for_the_first_reply(model_dir: str, is_split: bool) -> None:
    async def run() -> None:
        pipeline = HeldReplies()
        adapter, events = await open_scripted_call(model_dir, pipeline)
        answers = Mock()
        adapter.unit_answered = answers
        assert adapter.max_unanswered_units == 2
        await asyncio.wait_for(adapter.process(caller_unit(0)), 5)
        second = asyncio.create_task(adapter.process(caller_unit(1)))
        await settle()
        assert len(pipeline.appended) == 2
        assert not second.done()
        assert events == [] and not answers.called
        pipeline.release()
        await asyncio.wait_for(second, 5)
        assert answers.call_count == 1
        assert [event.text for event in events if isinstance(event, TextDelta)] == [
            "w0 "
        ]
        await adapter.close()

    asyncio.run(run())


@pytest.mark.parametrize("is_split", [True], indirect=True)
def test_a_cancel_withholds_the_replies_still_in_the_pipeline(
    model_dir: str, is_split: bool
) -> None:
    async def run() -> list[OutputEvent]:
        pipeline = HeldReplies()
        adapter, events = await open_scripted_call(model_dir, pipeline)
        await adapter.process(caller_unit(0))
        in_flight = asyncio.create_task(adapter.process(caller_unit(1)))
        await settle()
        pipeline.release()
        await in_flight
        await adapter.cancel_at_input(2 * SAMPLES_PER_FRAME)
        assert isinstance(events[-1], ResponseFinished)
        events.clear()
        for index in range(2, 6):
            in_flight = asyncio.create_task(adapter.process(caller_unit(index)))
            await settle()
            pipeline.release()
            await in_flight
        assert events == []
        pipeline.release()
        await adapter.wait_for_answers(max_unanswered=0)
        await adapter.close()
        return events

    resumed = asyncio.run(run())

    assert [type(event) for event in resumed] == [
        ResponseStarted,
        TextDelta,
        AudioDelta,
    ]
    assert resumed[1].text == "w5 "


@pytest.mark.parametrize("is_split", [True], indirect=True)
def test_a_unit_waiting_for_a_reply_fails_with_the_output_stream(
    model_dir: str, is_split: bool
) -> None:
    class BrokenOutputs(HeldReplies):
        async def session_outputs(
            self, session_identity: SessionIdentity
        ) -> AsyncIterator[OutputChunk]:
            async for chunk in super().session_outputs(session_identity):
                yield chunk
                if chunk.input_seq == 1:
                    raise RuntimeError("the card is gone")
                else:
                    pass

    async def run() -> None:
        adapter, _ = await open_scripted_call(model_dir, BrokenOutputs())
        await adapter.process(caller_unit(0))
        try:
            with pytest.raises(RuntimeError, match="the card is gone"):
                await asyncio.wait_for(adapter.process(caller_unit(1)), 5)
        finally:
            await adapter.close()

    asyncio.run(run())


@pytest.mark.parametrize("is_split", [True], indirect=True)
def test_the_last_unit_waits_for_its_own_reply(model_dir: str, is_split: bool) -> None:
    async def run() -> None:
        pipeline = HeldReplies()
        adapter, events = await open_scripted_call(model_dir, pipeline)
        last = asyncio.create_task(adapter.process(replace(caller_unit(0), eos=True)))
        await settle()
        assert len(pipeline.held) == 1
        assert not last.done()
        pipeline.release()
        await asyncio.wait_for(last, 5)
        assert isinstance(events[-1], ResponseFinished)
        assert events[-1].status == "completed"
        await adapter.close()

    asyncio.run(run())


@pytest.mark.parametrize("is_split", [True], indirect=True)
def test_a_hang_up_cancels_the_unit_waiting_for_a_reply(
    model_dir: str, is_split: bool
) -> None:
    async def run() -> None:
        adapter, _ = await open_scripted_call(model_dir, HeldReplies())
        await adapter.process(caller_unit(0))
        waiting = asyncio.create_task(adapter.process(caller_unit(1)))
        await settle()
        assert not waiting.done()
        await adapter.close()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiting, 5)

    asyncio.run(run())


def test_cancelling_before_any_reply_leaves_the_call_alone(
    model_dir: str, is_split: bool
) -> None:
    async def run() -> tuple[list[TimedChunk], list[OutputEvent]]:
        pipeline = ScriptedPipeline(confirms_input_first=is_split)
        adapter, events = await open_scripted_call(model_dir, pipeline)
        await adapter.cancel_at_input(0)
        assert events == []
        await adapter.process(caller_unit(0))
        await adapter.wait_for_answers(max_unanswered=0)
        await adapter.close()
        return pipeline.appended, events

    appended, events = asyncio.run(run())

    assert not is_silencing(appended[0])
    assert isinstance(events[0], ResponseStarted)


@pytest.mark.parametrize(("is_xpu", "warmup_units"), [(True, 3), (True, 0), (False, 3)])
def test_only_an_xpu_deployment_warms_up_and_with_a_closed_silent_call(
    monkeypatch: pytest.MonkeyPatch, model_dir: str, is_xpu: bool, warmup_units: int
) -> None:
    class ClosingPipeline(ScriptedPipeline):
        closed = 0

        async def close_session(self, session_identity: SessionIdentity) -> None:
            self.closed += 1
            await super().close_session(session_identity)

    shorten = Mock()
    monkeypatch.setattr(realtime.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(realtime.current_platform, "is_xpu", lambda: is_xpu)
    monkeypatch.setattr(realtime, "shorten_scheduler_slice", shorten)
    pipeline = ClosingPipeline(confirms_input_first=is_xpu)
    deployment = create_realtime_deployment(
        Client(pipeline),
        PersonaPlexSessionPipelineConfig(
            model_path=model_dir, warmup_units=warmup_units
        ),
    )

    assert shorten.called is is_xpu
    if is_xpu and warmup_units:
        asyncio.run(deployment.warmup(30.0))
        assert [chunk.payload for chunk in pipeline.appended] == [
            bytes(UNIT_BYTES)
        ] * warmup_units
        assert (len(pipeline.opened), pipeline.closed) == (1, 1)
    else:
        assert deployment.warmup is None


def test_a_warmup_that_fails_closes_its_call_and_reports(
    monkeypatch: pytest.MonkeyPatch, model_dir: str
) -> None:
    class BrokenPipeline(ScriptedPipeline):
        closed = 0

        async def append_session(
            self,
            session_identity: SessionIdentity,
            chunk: TimedChunk,
            *,
            ready_timestamp_ns: int | None = None,
            ready_run_id: str | None = None,
        ) -> int:
            raise RuntimeError("the card is gone")

        async def close_session(self, session_identity: SessionIdentity) -> None:
            self.closed += 1
            await super().close_session(session_identity)

    monkeypatch.setattr(realtime.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(realtime.current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(realtime, "shorten_scheduler_slice", Mock())
    pipeline = BrokenPipeline()
    deployment = create_realtime_deployment(
        Client(pipeline), PersonaPlexSessionPipelineConfig(model_path=model_dir)
    )

    with pytest.raises(RuntimeError, match="the card is gone"):
        asyncio.run(deployment.warmup(30.0))
    assert pipeline.closed == 1


@pytest.mark.parametrize("max_sessions", [1, 2])
def test_an_xpu_deployment_warns_above_the_measured_capacity(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    model_dir: str,
    max_sessions: int,
) -> None:
    monkeypatch.setattr(realtime.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(realtime.current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(realtime, "shorten_scheduler_slice", Mock())

    deployment = create_realtime_deployment(
        Client(None),
        PersonaPlexSessionPipelineConfig(
            model_path=model_dir, max_sessions=max_sessions
        ),
    )

    assert deployment.max_connections == max_sessions
    assert ("fall behind real time" in caplog.text) is (max_sessions > 1)


@pytest.mark.parametrize(
    ("is_cpu", "is_xpu"), [(False, False), (False, True), (True, False)]
)
def test_a_call_over_the_websocket_streams_speech_and_its_transcript(
    model_dir, monkeypatch, is_cpu: bool, is_xpu: bool
):
    monkeypatch.setattr(personaplex_config.current_platform, "is_cpu", lambda: is_cpu)
    monkeypatch.setattr(realtime.current_platform, "is_xpu", lambda: is_xpu)
    monkeypatch.setattr(realtime, "shorten_scheduler_slice", Mock())
    pipeline = ScriptedPipeline(confirms_input_first=is_cpu or is_xpu)
    client = Client(pipeline)
    deployment = create_realtime_deployment(
        client, PersonaPlexSessionPipelineConfig(model_path=model_dir)
    )
    app = create_app(client, model_name="personaplex", realtime_deployment=deployment)
    with TestClient(app).websocket_connect("/v1/realtime") as websocket:
        assert websocket.receive_json()["type"] == "session.created"
        websocket.send_json(
            {
                "event_id": "update",
                "type": "session.update",
                "session": {
                    "instructions": "Be brief.",
                    "sglang": {"voice": "NATM1", "sampling": {"seed": 7}},
                },
            }
        )
        events = [websocket.receive_json()]
        while events[-1]["type"] != "session.updated":
            events.append(websocket.receive_json())
        granted = events[-1]["session"]["sglang"]["granted"]
        for seq in range(2):
            websocket.send_json(
                {
                    "event_id": f"audio-{seq}",
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(b"\0" * UNIT_BYTES).decode("ascii"),
                    "sglang": {"seq": seq},
                }
            )
        websocket.send_json({"event_id": "end", "type": "sglang.input_audio.end"})
        events = [websocket.receive_json()]
        while events[-1]["type"] != "response.done":
            events.append(websocket.receive_json())

    assert granted["native_unit_ms"] == 80
    assert granted["supports_cancel"] is not is_cpu
    assert deployment.capabilities.reports_unit_lateness is not is_cpu
    assert isinstance(deployment.adapter_factory(), OverlappedFramesAdapter) is is_cpu
    assert granted["output_modalities"] == ["audio"]
    assert pipeline.opened[0].params == {
        "seed": 7,
        "voice": "NATM1",
        "instructions": "Be brief.",
    }
    # Note (wilsonzheng0327): Input ending on a unit boundary is closed by an
    # empty end-of-input unit.
    assert [chunk.eos for chunk in pipeline.appended] == [False, False, True]
    assert pipeline.appended[-1].payload == b""
    types = [event["type"] for event in events]
    assert types.count("response.created") == 1
    assert types.count("response.output_audio.delta") == 2
    transcript = [
        event["delta"]
        for event in events
        if event["type"] == "response.output_audio_transcript.delta"
    ]
    assert "".join(transcript) == "w0 w1 "
    assert events[-1]["response"]["status"] == "completed"


@pytest.mark.parametrize("platform", ["cuda", "cpu", "xpu"])
def test_text_to_say_and_its_cancel_reach_the_lm_and_blank_text_is_refused(
    model_dir: Path, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    for name in ("cpu", "xpu"):
        monkeypatch.setattr(
            personaplex_config.current_platform,
            f"is_{name}",
            lambda name=name: name == platform,
        )
    monkeypatch.setattr(realtime, "shorten_scheduler_slice", Mock())
    can_cancel = platform != "cpu"
    pipeline = ScriptedPipeline(confirms_input_first=not can_cancel)
    client = Client(pipeline)
    config = PersonaPlexSessionPipelineConfig(model_path=model_dir)
    app = create_app(
        client,
        model_name="personaplex",
        realtime_deployment=create_realtime_deployment(client, config),
    )
    with TestClient(app).websocket_connect("/v1/realtime") as websocket:
        websocket.send_json(
            {"event_id": "update", "type": "session.update", "session": {}}
        )
        while websocket.receive_json()["type"] != "session.updated":
            pass
        websocket.send_json(
            {"event_id": "say", "type": "sglang.say", "text": "It is raining."}
        )
        if can_cancel:
            websocket.send_json({"event_id": "cancel", "type": "response.cancel"})
        else:
            pass
        websocket.send_json({"event_id": "blank", "type": "sglang.say", "text": "  "})
        error = websocket.receive_json()

    assert error["type"] == "error"
    assert error["error"]["code"] == "invalid_request"
    expected = [{"type": SAY, "text": "It is raining."}, {"type": INTERRUPT}]
    events = [event for event, _ in pipeline.controls]
    assert [event.payload for event in events] == expected[: 1 + can_cancel]
    assert all(stages is None for _, stages in pipeline.controls)
    graph = config.session_graph()
    if platform == "cuda":
        assert graph is None
    else:
        for event in events:
            ((target, _),) = graph.control_targets(GRAPH_INPUT, control_type(event))
            assert LM_STAGE in graph.nodes[target].stages
