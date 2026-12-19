# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import socket
import threading
import time
import wave
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import yaml
from websockets.asyncio.client import connect

from examples.streaming_cascade.run import run
from sglang_omni.audio.vad import VADConfig
from sglang_omni.client.client import Client
from sglang_omni.models.streaming_cascade.base import control_chunk
from sglang_omni.models.streaming_cascade.config import StreamingCascadePipelineConfig
from sglang_omni.models.streaming_cascade.session import create_scheduler
from sglang_omni.models.vad.session import VADHooks
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
from sglang_omni.pipeline.sessions import Session, SessionGraphRuntime
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionLimits, SessionOperationKind, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    COMMIT,
    CONFIGURE,
    IMAGE,
    IMAGE_FRAME,
    INTERRUPT,
    PCM16,
    PCM_F32,
    REPLY_PROGRESS,
    REPLY_SCREEN,
    REPLY_SENTENCE,
    RESUME_OUTPUT,
    SPEECH_ERROR,
    SPEECH_ID,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TENTATIVE_BARGE_IN_SPEECH_IDS,
    TEXT_DELTA,
    TRANSCRIPT_FORMAT,
    TRUNCATE,
    TURN_DONE,
    TURN_EMPTY,
    TURN_INTERRUPTED,
    TURN_QUEUED,
    TURN_STARTED,
    YIELD_OUTPUT,
    control_type,
)
from sglang_omni.scheduling.session import (
    DEFAULT_MAX_CONCURRENCY,
    NODE_STAGE_MAX_OPEN_SESSIONS,
    SessionContext,
    SessionScheduler,
)
from tests.unit_test.fixtures.cascade_backends import task_tls
from tests.unit_test.fixtures.session_pipeline import LoudnessDetector, wait_until


def make_loudness_vad_scheduler(
    threshold: float = VADConfig.threshold,
    prefix_padding_ms: int = VADConfig.prefix_padding_ms,
    silence_duration_ms: int = VADConfig.silence_duration_ms,
    background_margin_db: float | None = VADConfig.background_margin_db,
    max_open_sessions: int = NODE_STAGE_MAX_OPEN_SESSIONS,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
) -> SessionScheduler:
    config = VADConfig(
        threshold=threshold,
        prefix_padding_ms=prefix_padding_ms,
        silence_duration_ms=silence_duration_ms,
        background_margin_db=background_margin_db,
    )
    return SessionScheduler(
        VADHooks(config, LoudnessDetector),
        max_open_sessions=max_open_sessions,
        max_concurrency=max_concurrency,
    )


def make_blocked_tts_scheduler(
    name: str,
    settings: dict[str, object],
    timeout_s: float,
    max_open_sessions: int,
    append_started_path: str,
    append_release_path: str,
) -> SessionScheduler:
    scheduler = create_scheduler(name, settings, timeout_s, max_open_sessions)
    append = scheduler.session_hooks.append
    append_started_marker_path = Path(append_started_path)
    append_release_marker_path = Path(append_release_path)

    def hold_first_reply_append(
        chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        result = append(chunk, payload, context)
        if (
            chunk.turn == 1
            and chunk.format == TEXT_DELTA
            and not append_started_marker_path.exists()
        ):
            append_started_marker_path.touch()
            deadline = time.monotonic() + 60
            while (
                not append_release_marker_path.exists() and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            if not append_release_marker_path.exists():
                raise TimeoutError("test TTS append was not released")
            else:
                pass
        else:
            pass
        return result

    scheduler.session_hooks.append = hold_first_reply_append
    return scheduler


def admission_test_config(
    config: StreamingCascadePipelineConfig,
    *,
    blocked_append_paths: tuple[Path, Path] | None = None,
) -> StreamingCascadePipelineConfig:
    stages = []

    for stage in config.stages:
        if stage.name == "vad":
            stage = stage.model_copy(
                update={"factory_path": f"{__name__}.make_loudness_vad_scheduler"}
            )
        elif stage.name == "tts" and blocked_append_paths is not None:
            started, released = blocked_append_paths
            stage = stage.model_copy(
                update={
                    "factory_path": f"{__name__}.make_blocked_tts_scheduler",
                    "factory": stage.factory.model_copy(
                        update={
                            "append_started_path": str(started),
                            "append_release_path": str(released),
                        }
                    ),
                }
            )
        else:
            pass

        stages.append(stage)

    return config.model_copy(update={"stages": stages})


@pytest.mark.asyncio
async def test_configured_runner_streams_two_utterances_and_shuts_down(
    backends, tmp_path
):
    config, _, words, _ = backends
    declaration = config.model_dump(mode="json")
    fields = ("model_path", "session_nodes", "session_publish", "timeout_s")
    launch = {key: declaration[key] for key in fields}
    config_path = tmp_path / "launch.yaml"
    config_path.write_text(
        yaml.safe_dump({"config_cls": "StreamingCascadePipelineConfig", **launch})
    )
    audio_path = tmp_path / "input.wav"
    with wave.open(str(audio_path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(640))
    output_path = tmp_path / "output.wav"
    await run(config_path, [audio_path, audio_path], output_path, commit=True)
    assert words == ["Hello", "world."] * 2
    with wave.open(str(output_path), "rb") as audio:
        assert audio.getnframes() == 12
        assert audio.getframerate() == 24000


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["failed_chat"], indirect=True)
async def test_run_raises_the_session_failure(backends, tmp_path):
    declaration = backends[0].model_dump(mode="json")
    fields = ("model_path", "session_nodes", "session_publish", "timeout_s")
    config_path = tmp_path / "launch.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "config_cls": "StreamingCascadePipelineConfig",
                **{key: declaration[key] for key in fields},
            }
        )
    )
    audio_path = tmp_path / "input.wav"
    with wave.open(str(audio_path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(640 * 50))
    with pytest.raises(RuntimeError, match="abort"):
        await asyncio.wait_for(
            run(config_path, [audio_path], tmp_path / "output.wav", commit=True), 30
        )


class Conversation:
    """Drive the actual coordinator and stage processes, with bounded waits."""

    def __init__(self, coordinator, identity):
        self.coordinator, self.identity = coordinator, identity
        self.outputs = []
        self.changed = asyncio.Event()
        self.sequence = 0
        self.clock = 0.0
        self.error = None
        self.reader = asyncio.create_task(self.receive())

    async def receive(self):
        try:
            async for output in self.coordinator.session_outputs(self.identity):
                self.outputs.append(output)
                self.changed.set()
        except Exception as error:
            self.error = error
            self.changed.set()

    async def until(self, predicate):
        await asyncio.wait_for(self.settle(predicate), 15)

    async def settle(self, predicate):
        while not predicate():
            if self.error is not None:
                raise self.error
            else:
                self.changed.clear()
                await self.changed.wait()

    async def append(self, *chunks):
        """Append the chunks back to back, then wait until each is confirmed."""
        first = self.sequence
        for chunk in chunks:
            await self.coordinator.append_session(
                self.identity, replace(chunk, seq=self.sequence)
            )
            self.sequence += 1
        await self.until(
            lambda: set(range(first, self.sequence))
            <= {o.input_seq for o in self.outputs if o.kind == "input_done"}
        )

    async def audio(self, eos: bool = False, payload: bytes | None = None) -> None:
        await self.append(
            TimedChunk(
                AUDIO,
                self.clock,
                20,
                0,
                bytes(640) if payload is None else payload,
                format=PCM16,
                eos=eos,
            )
        )
        self.clock += 20

    async def command(self, event, **fields):
        await self.append(control_chunk(event, self.clock, **fields))

    async def close(self):
        await self.coordinator.close_session(self.identity)
        await asyncio.wait_for(self.reader, 5)


@asynccontextmanager
async def conversation(
    config,
    *,
    tentative_barge_in: bool = False,
    operation_timeout_s: float = 10,
    release_events: tuple[threading.Event, ...] = (),
    release_paths: tuple[Path, ...] = (),
):
    runner = MultiProcessPipelineRunner(config)
    await runner.start()
    session = None
    try:
        client = Client(runner.coordinator)
        identity = await client.open_session(
            OmniRequest(None),
            limits=SessionLimits(operation_timeout_s=operation_timeout_s),
            tentative_barge_in=tentative_barge_in,
        )
        session = Conversation(runner.coordinator, identity)
        yield session
    finally:
        for event in release_events:
            event.set()
        for release_path in release_paths:
            release_path.touch()
        if session is not None:
            await session.close()
        else:
            pass
        await runner.stop()


def observe_tts_admission(
    session: Conversation,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[
    asyncio.Queue[TimedChunk],
    asyncio.Queue[None],
    asyncio.Queue[TimedChunk],
    asyncio.Event,
]:
    coordinator = session.coordinator
    graph = coordinator.graphs[session.identity.id]
    target = graph.reply_admission_target
    assert target is not None
    target_identity = graph.nodes[target]
    output_controls: asyncio.Queue[TimedChunk] = asyncio.Queue()
    coordinator.set_output_control_sink(session.identity, output_controls.put_nowait)
    admission_acknowledgements: asyncio.Queue[None] = asyncio.Queue()
    sentence_events: asyncio.Queue[TimedChunk] = asyncio.Queue()
    first_sentence_finished = asyncio.Event()
    original_finish_operation = coordinator.finish_session_operation
    original_emit_output = coordinator.emit_session_output

    async def finish_operation(
        session_owner: Session,
        operation: SessionOperationKind,
        request_id: str,
        *,
        deadline: float | None = None,
    ) -> None:
        await original_finish_operation(
            session_owner, operation, request_id, deadline=deadline
        )
        if (
            session_owner.session_identity == target_identity
            and operation == "reply_admission"
        ):
            admission_acknowledgements.put_nowait(None)
        else:
            pass

    def emit_output(
        session_owner: Session,
        request_id: str,
        input_seq: int,
        chunk: TimedChunk,
        *,
        kind: Literal["data", "input_done"] = "data",
    ) -> None:
        output_count = len(session_owner.outputs)
        original_emit_output(session_owner, request_id, input_seq, chunk, kind=kind)
        if (
            session_owner.session_identity == target_identity
            and kind == "data"
            and len(session_owner.outputs) > output_count
        ):
            emitted = session_owner.outputs[-1][0]
            if control_type(emitted) == REPLY_SENTENCE and emitted.turn == 1:
                sentence_events.put_nowait(chunk)
            elif (
                control_type(emitted) == REPLY_PROGRESS
                and emitted.turn == 1
                and emitted.payload["text_end"] >= len("First.")
            ):
                first_sentence_finished.set()
            else:
                pass
        else:
            pass

    monkeypatch.setattr(coordinator, "finish_session_operation", finish_operation)
    monkeypatch.setattr(coordinator, "emit_session_output", emit_output)
    return (
        output_controls,
        admission_acknowledgements,
        sentence_events,
        first_sentence_finished,
    )


async def wait_for_turn_output(session: Conversation, kind: str, turn: int) -> None:
    await session.until(
        lambda: any(
            control_type(output) == kind and output.turn == turn
            for output in session.outputs
        )
    )


def reply_pcm(session: Conversation, turn: int) -> list[float]:
    return np.concatenate(
        [
            np.frombuffer(output.payload, dtype="<f4")
            for output in session.outputs
            if output.kind == "data"
            and output.turn == turn
            and output.format == PCM_F32
        ]
    ).tolist()


async def release_first_request_and_wait_for_deferred_second(
    released: threading.Event,
    sentence_events: asyncio.Queue[TimedChunk],
    first_sentence_finished: asyncio.Event,
    received_words: list[str],
    second_started: threading.Event,
) -> None:
    released.set()
    await asyncio.wait_for(sentence_events.get(), 10)
    await asyncio.wait_for(first_sentence_finished.wait(), 10)
    await asyncio.wait_for(sentence_events.get(), 10)
    assert not second_started.is_set()
    assert received_words == ["First."]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backends", "confirmed"),
    [
        pytest.param("tentative_empty", False, id="empty-final-resumes"),
        pytest.param("tentative_confirmed", True, id="nonempty-final-cancels"),
    ],
    indirect=["backends"],
)
async def test_tentative_ingress_holds_then_resumes_or_cancels_in_dialog(
    backends, confirmed: bool, tentative_tts_events
) -> None:
    config, _, _, messages = backends
    if not confirmed:
        declaration = config.model_dump(mode="json")
        declaration["session_nodes"]["asr"]["inputs"].append("input:image_frame")
        config = StreamingCascadePipelineConfig.model_validate(declaration)
    else:
        pass
    config = config.model_copy(
        update={
            "stages": [
                (
                    stage.model_copy(
                        update={
                            "factory_path": f"{__name__}.make_loudness_vad_scheduler"
                        }
                    )
                    if stage.name == "vad"
                    else stage
                )
                for stage in config.stages
            ]
        }
    )
    started = tentative_tts_events.first_started
    released = tentative_tts_events.first_release
    async with conversation(
        config,
        tentative_barge_in=True,
        release_events=(released,),
    ) as session:
        coordinator = session.coordinator
        graph = coordinator.graphs[session.identity.id]
        sources = graph.graph.tentative_barge_in_sources
        assert sources is not None
        if not confirmed:
            assert graph.graph.reading_nodes("input", IMAGE_FRAME) == (
                sources.transcript_source,
            )
        else:
            pass
        output_controls: asyncio.Queue[TimedChunk] = asyncio.Queue()
        coordinator.set_output_control_sink(
            session.identity, output_controls.put_nowait
        )

        async def wait_for_output(kind: str, turn: int) -> None:
            await session.until(
                lambda: any(
                    control_type(output) == kind and output.turn == turn
                    for output in session.outputs
                )
            )

        original_put_graph_inbox = coordinator.put_graph_inbox
        held_dialog_inputs: list[tuple[str, TimedChunk]] = []
        hold_dialog_inputs = False

        async def put_graph_inbox(
            graph_runtime: SessionGraphRuntime,
            target: str,
            source: str,
            chunk: TimedChunk,
        ) -> None:
            if (
                hold_dialog_inputs
                and graph_runtime.session_identity == session.identity
                and target == "dialog"
                and source
                in {sources.speech_boundary_source, sources.transcript_source}
            ):
                held_dialog_inputs.append((source, chunk))
            else:
                await original_put_graph_inbox(graph_runtime, target, source, chunk)

        coordinator.put_graph_inbox = put_graph_inbox

        await session.audio(payload=b"\x01" * 640)
        await session.audio()
        await wait_for_output(TURN_STARTED, 1)
        assert await asyncio.to_thread(started.wait, 10)

        hold_dialog_inputs = True
        await session.audio(payload=b"\x01" * 640)
        yield_event = await asyncio.wait_for(output_controls.get(), 10)
        assert control_type(yield_event) == YIELD_OUTPUT
        assert yield_event.turn == 1
        assert graph.held_turn == 1
        await wait_until(
            lambda: any(
                source == sources.speech_boundary_source
                and control_type(chunk) == SPEECH_STARTED
                for source, chunk in held_dialog_inputs
            ),
            timeout=10,
        )
        boundary_start = next(
            chunk
            for source, chunk in held_dialog_inputs
            if source == sources.speech_boundary_source
            and control_type(chunk) == SPEECH_STARTED
        )

        camera = b"\xff\xd8 false barge frame"
        if not confirmed:
            await session.append(
                TimedChunk(
                    IMAGE,
                    session.clock,
                    0,
                    0,
                    camera,
                    format=IMAGE_FRAME,
                )
            )
        else:
            pass
        await session.audio()
        presentation_control = await asyncio.wait_for(output_controls.get(), 10)
        await wait_until(
            lambda: any(
                source == sources.transcript_source
                and chunk.format == TRANSCRIPT_FORMAT
                and chunk.payload["is_final"]
                for source, chunk in held_dialog_inputs
            ),
            timeout=10,
        )
        final = next(
            chunk
            for source, chunk in held_dialog_inputs
            if source == sources.transcript_source
            and chunk.format == TRANSCRIPT_FORMAT
            and chunk.payload["is_final"]
        )
        assert final.payload[TENTATIVE_BARGE_IN_SPEECH_IDS] == [
            boundary_start.payload[SPEECH_ID]
        ]
        assert SPEECH_ID not in final.payload

        if confirmed:
            assert control_type(presentation_control) == INTERRUPT
            assert 1 in graph.interrupted_output
            assert not any(
                control_type(output) == TURN_INTERRUPTED and output.turn == 1
                for output in session.outputs
            )
        else:
            assert final.payload["text"] == ""
            assert final.payload["image"] == camera
            assert control_type(presentation_control) == RESUME_OUTPUT
            assert presentation_control.turn == 1
            assert graph.held_turn is None
            audio_before_resume = sum(
                output.modality == AUDIO and output.turn == 1
                for output in session.outputs
            )

        hold_dialog_inputs = False
        for source, chunk in held_dialog_inputs:
            await original_put_graph_inbox(graph, "dialog", source, chunk)
        else:
            pass
        released.set()

        if confirmed:
            await wait_for_output(TURN_INTERRUPTED, 1)
            await wait_until(
                lambda: all(
                    1 in graph.interrupted_turns.get(node, set())
                    for node in ("llm", "tts")
                ),
                timeout=10,
            )
            await wait_for_output(TURN_DONE, 2)
            assert len(messages) == 2
            assert messages[-1][-1] == {
                "role": "user",
                "content": "Earlier question Follow-up",
            }
        else:
            await wait_for_output(TURN_DONE, 1)
            assert len(messages) == 1
            assert messages[0][-1] == {
                "role": "user",
                "content": "Earlier question",
            }
            assert not any(
                control_type(output) == INTERRUPT for output in session.outputs
            )
            assert all(
                1 not in graph.interrupted_turns.get(node, set())
                for node in ("llm", "tts")
            )
            assert (
                sum(
                    output.modality == AUDIO and output.turn == 1
                    for output in session.outputs
                )
                > audio_before_resume
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backends", "confirmed"),
    [
        pytest.param(
            "tentative_backlog",
            False,
            id="false-bypasses-blocked-append",
        ),
        pytest.param(
            "tentative_confirmed",
            True,
            id="true-cancels-deferred-sentence",
        ),
    ],
    indirect=["backends"],
)
async def test_tentative_tts_admission_recovers_or_cancels_deferred_sentence(
    backends,
    confirmed: bool,
    tentative_tts_events,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, _, received_words, messages = backends
    append_started_path = tmp_path / "append-started"
    append_release_path = tmp_path / "append-release"
    if not confirmed:
        config = admission_test_config(
            config,
            blocked_append_paths=(append_started_path, append_release_path),
        )
    else:
        config = admission_test_config(config)
    started = tentative_tts_events.first_started
    released = tentative_tts_events.first_release
    second_started = tentative_tts_events.second_started
    blocked_append_release_paths: tuple[Path, ...] = (
        (append_release_path,) if not confirmed else ()
    )
    async with conversation(
        config,
        tentative_barge_in=True,
        operation_timeout_s=60,
        release_events=(released,),
        release_paths=blocked_append_release_paths,
    ) as session:
        graph = session.coordinator.graphs[session.identity.id]
        assert graph.graph.tentative_barge_in_sources is not None
        target = graph.reply_admission_target
        assert target is not None
        (
            output_controls,
            admission_acknowledgements,
            sentence_events,
            first_sentence_finished,
        ) = observe_tts_admission(session, monkeypatch)

        await session.audio(payload=b"\x01" * 640)
        await session.audio()
        await wait_for_turn_output(session, TURN_STARTED, 1)
        assert await asyncio.to_thread(started.wait, 10)

        if not confirmed:

            async def wait_for_append_started() -> None:
                while not append_started_path.exists():
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(wait_for_append_started(), 10)
            assert not append_release_path.exists()
        else:
            pass
        await session.audio(payload=b"\x01" * 640)
        assert (
            control_type(await asyncio.wait_for(output_controls.get(), 10))
            == YIELD_OUTPUT
        )
        await asyncio.wait_for(admission_acknowledgements.get(), 10)
        assert graph.held_turn == 1
        await release_first_request_and_wait_for_deferred_second(
            released,
            sentence_events,
            first_sentence_finished,
            received_words,
            second_started,
        )
        assert not any(
            output.modality == AUDIO and output.turn == 1 for output in session.outputs
        )

        if confirmed:
            await session.audio()
            presentation_control = await asyncio.wait_for(output_controls.get(), 10)
            assert control_type(presentation_control) == INTERRUPT
            assert 1 in graph.interrupted_output
            await asyncio.wait_for(admission_acknowledgements.get(), 10)
            await wait_for_turn_output(session, TURN_INTERRUPTED, 1)
            await session.until(
                lambda: all(
                    1 in graph.interrupted_turns.get(node, set())
                    for node in ("llm", target)
                )
            )
            await wait_for_turn_output(session, TURN_DONE, 2)
            assert len(messages) == 2
            assert messages[-1][-1] == {
                "role": "user",
                "content": "Earlier question Follow-up",
            }
            assert received_words == ["First.", "Next."]
            assert not second_started.is_set()
            assert reply_pcm(session, 2) == [0.0, 0.5, -0.5]
        else:
            await session.audio()
            presentation_control = await asyncio.wait_for(output_controls.get(), 10)
            assert control_type(presentation_control) == RESUME_OUTPUT
            assert graph.held_turn is None
            await asyncio.wait_for(admission_acknowledgements.get(), 10)
            assert await asyncio.to_thread(second_started.wait, 10)
            assert not append_release_path.exists()
            append_release_path.touch()
            await wait_for_turn_output(session, TURN_DONE, 1)
            assert len(messages) == 1
            assert received_words == ["First.", "Second."]
            assert reply_pcm(session, 1) == [0.0, 0.5, -0.5] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["tentative_backlog"], indirect=True)
async def test_accepted_eos_resumes_held_tts_admission_and_drains(
    backends,
    tentative_tts_events,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, _, received_words, messages = backends
    config = admission_test_config(config)
    async with conversation(
        config,
        tentative_barge_in=True,
        release_events=(tentative_tts_events.first_release,),
    ) as session:
        coordinator = session.coordinator
        graph = coordinator.graphs[session.identity.id]
        (
            output_controls,
            admission_acknowledgements,
            sentence_events,
            first_sentence_finished,
        ) = observe_tts_admission(session, monkeypatch)

        await session.audio(payload=b"\x01" * 640)
        await session.audio()
        await wait_for_turn_output(session, TURN_STARTED, 1)
        assert await asyncio.to_thread(tentative_tts_events.first_started.wait, 10)

        client = Client(coordinator)
        assert client.apply_runtime_output_control(
            session.identity, control_chunk(YIELD_OUTPUT, turn=1)
        )
        yield_control = await asyncio.wait_for(output_controls.get(), 10)
        assert control_type(yield_control) == YIELD_OUTPUT
        assert await asyncio.wait_for(admission_acknowledgements.get(), 10) is None

        await release_first_request_and_wait_for_deferred_second(
            tentative_tts_events.first_release,
            sentence_events,
            first_sentence_finished,
            received_words,
            tentative_tts_events.second_started,
        )

        eos_task = asyncio.create_task(session.audio(eos=True))
        resume_control = await asyncio.wait_for(output_controls.get(), 10)
        assert control_type(resume_control) == RESUME_OUTPUT
        assert resume_control.turn == 1
        assert await asyncio.wait_for(admission_acknowledgements.get(), 10) is None
        assert await asyncio.to_thread(tentative_tts_events.second_started.wait, 10)
        await asyncio.wait_for(eos_task, 20)
        await wait_for_turn_output(session, TURN_DONE, 1)

        assert reply_pcm(session, 1) == [0.0, 0.5, -0.5] * 2
        assert received_words == ["First.", "Second."]
        assert len(messages) == 1
        assert session.outputs[-1].kind == "input_done" and session.outputs[-1].eos
        assert graph.error is None
        assert session.error is None


@pytest.mark.asyncio
async def test_eos_flushes_uncommitted_audio_and_history(backends):
    config, audio, words, messages = backends
    async with conversation(config) as session:
        await session.audio()
        await session.command(COMMIT)
        await session.command(COMMIT)
        await session.audio(eos=True)
        assert len(audio) == 2
        assert words == ["Hello", "world."] * 2
        assert messages[1][-2:] == [
            {"role": "assistant", "content": "Hello world."},
            {"role": "user", "content": "test question"},
        ]
        events = [
            (control_type(o), o.turn) for o in session.outputs if o.kind == "data"
        ]
        assert (TURN_EMPTY, 2) in events
        assert (TURN_DONE, 3) in events
        assert session.outputs[-1].eos and session.outputs[-1].kind == "input_done"


async def prompts_reach(messages: list[list[dict]], count: int) -> None:
    while len(messages) < count:
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backends", ["speech_tool", "speech_tool_late_screen"], indirect=True
)
async def test_a_model_speaking_through_a_tool_reaches_the_client_as_one_reply_per_utterance(
    backends, backend_requests, tentative_tts_events
):
    config, _, words, messages = backends
    async with conversation(config) as session:
        for turn in (1, 2):
            await session.audio()
            await session.command(COMMIT)
            await session.until(
                lambda: any(
                    control_type(o) == TURN_DONE and o.turn == turn
                    for o in session.outputs
                )
            )
            tentative_tts_events.first_release.set()
        await session.until(
            lambda: any(
                control_type(o) == REPLY_SCREEN and o.turn == 2 for o in session.outputs
            )
        )
        # A completed speech prompts nothing, so each utterance took one prompt, and the second read the first call's answer.
        assert len(messages) == 2
        assert words == ["Hello", "world"] * 2
        assert [message["role"] for message in messages[1]] == [
            "system",
            "user",
            "assistant",
            "tool",
            "user",
        ]
        assert messages[1][3]["content"] == '{"status": "completed"}'
        arguments = messages[1][2]["tool_calls"][0]["function"]["arguments"]
        assert yaml.safe_load(arguments) == {
            "text": "Hello world",
            "screen": "Full details.",
        }
        assert [
            (o.turn, o.payload["text"])
            for o in session.outputs
            if control_type(o) == REPLY_SCREEN
        ] == [(1, "Full details."), (2, "Full details.")]
        replies = [
            (control_type(o), o.turn)
            for o in session.outputs
            if control_type(o) in (TURN_STARTED, TURN_DONE, TURN_EMPTY)
        ]
        assert replies == [
            (TURN_STARTED, 1),
            (TURN_DONE, 1),
            (TURN_STARTED, 2),
            (TURN_DONE, 2),
        ]
        # A speech is spoken as the model writes it, so its caption comes in pieces.
        captions: dict[int, str] = {}
        for o in session.outputs:
            if o.format == TEXT_DELTA:
                captions[o.turn] = captions.get(o.turn, "") + o.payload["text"]
            else:
                pass
        assert captions == {1: "Hello world", 2: "Hello world"}
        assert [
            request.get("tool_choice")
            for request in backend_requests
            if request.get("max_tokens") != 1
        ] == ["required", "required"]


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["speech_tool_failed_speech"], indirect=True)
async def test_a_speech_the_service_failed_is_said_again_in_a_turn_of_its_own(backends):
    """Through the Session graph, the speech service fails the first speech: the model reads the failure and its second speech reaches the client as the next turn."""
    config, _, words, messages = backends
    async with conversation(config) as session:
        await session.audio()
        await session.command(COMMIT)
        await session.until(
            lambda: any(
                control_type(o) == TURN_DONE and o.turn == 2 for o in session.outputs
            )
        )
        assert words == ["Hello", "Hello", "world."]
        assert [message["role"] for message in messages[1]] == [
            "system",
            "user",
            "assistant",
            "tool",
        ]
        assert yaml.safe_load(messages[1][3]["content"])["status"] == "failed"
        ends = {
            o.turn: SPEECH_ERROR in o.payload
            for o in session.outputs
            if control_type(o) == TURN_DONE
        }
        assert ends == {1: True, 2: False}
        replies = [
            (control_type(o), o.turn)
            for o in session.outputs
            if control_type(o) in (TURN_STARTED, TURN_DONE, TURN_EMPTY)
        ]
        assert replies == [
            (TURN_STARTED, 1),
            (TURN_DONE, 1),
            (TURN_STARTED, 2),
            (TURN_DONE, 2),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["speech_tool"], indirect=True)
async def test_new_instructions_reach_the_prompt_for_the_next_utterance(backends):
    config, _, _, messages = backends
    async with conversation(config) as session:
        await session.audio()
        await session.command(COMMIT)
        await session.until(
            lambda: any(
                control_type(o) == TURN_DONE and o.turn == 1 for o in session.outputs
            )
        )
        await session.command(CONFIGURE, instructions="Say banana.")
        await session.audio()
        await session.command(COMMIT)
        await asyncio.wait_for(prompts_reach(messages, 2), 15)
        assert messages[-1][0] == {"role": "system", "content": "Say banana."}
        assert messages[-1][-1]["content"].endswith("[Say banana.]")
        assert [message["role"] for message in messages[-1]] == [
            "system",
            "user",
            "assistant",
            "tool",
            "user",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["slow_first"], indirect=True)
async def test_interrupt_cancels_old_reply_and_next_turn_completes(backends):
    config, _, _, messages = backends
    async with conversation(config) as session:
        await session.audio()
        await session.command(COMMIT)
        await session.until(
            lambda: any(o.format == TEXT_DELTA for o in session.outputs)
        )
        await session.coordinator.control_session(
            session.identity, control_chunk(INTERRUPT, session.clock)
        )
        await session.until(
            lambda: any(control_type(o) == TURN_INTERRUPTED for o in session.outputs)
        )
        interrupted_at = len(session.outputs)
        await session.audio(eos=True)
        assert any(
            control_type(o) == TURN_DONE and o.turn == 2 for o in session.outputs
        )
        assert not any(
            o.turn == 1 and o.format in (TEXT_DELTA, PCM_F32)
            for o in session.outputs[interrupted_at:]
        )
        assert len(messages) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["slow_first"], indirect=True)
@pytest.mark.parametrize(
    "is_reply_open", [False, True], ids=["before_the_reply_opens", "before_its_audio"]
)
async def test_speech_that_resumes_before_the_reply_is_heard_interrupts_it(
    backends, is_reply_open
):
    config, _, _, messages = backends
    async with conversation(config) as session:
        await session.command(SPEECH_STARTED, t_ms=session.clock)
        await session.audio()
        stopped = control_chunk(SPEECH_STOPPED, session.clock, t_ms=session.clock)
        resumed = control_chunk(SPEECH_STARTED, session.clock, t_ms=session.clock)
        if is_reply_open:
            await session.append(stopped)
            await session.until(
                lambda: any(control_type(o) == TURN_STARTED for o in session.outputs)
            )
            await session.append(resumed)
        else:
            await session.append(stopped, resumed)
        await session.audio()
        await session.command(SPEECH_STOPPED, t_ms=session.clock)
        await session.audio(eos=True)
        assert [
            control_type(o)
            for o in session.outputs
            if o.turn == 1 and o.kind == "data" and o.format != TEXT_DELTA
        ] == [TURN_QUEUED, TURN_STARTED, TURN_INTERRUPTED]
        assert any(o.turn == 2 and o.format == PCM_F32 for o in session.outputs)
        assert any(
            control_type(o) == TURN_DONE and o.turn == 2 for o in session.outputs
        )
        assert messages[-1][-1] == {
            "role": "user",
            "content": "test question test question",
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["slow_first"], indirect=True)
async def test_control_eos_during_reply_drains_its_feedback(backends):
    async with conversation(backends[0]) as session:
        await session.audio()
        await session.command(COMMIT)
        await session.until(
            lambda: any(o.format == TEXT_DELTA for o in session.outputs)
        )
        await session.audio()
        await session.append(replace(control_chunk(COMMIT, session.clock), eos=True))
        events = [
            (control_type(o), o.turn) for o in session.outputs if o.kind == "data"
        ]
        assert (TURN_DONE, 1) in events and (TURN_DONE, 2) in events
        assert session.error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["slow_first"], indirect=True)
async def test_configure_preserves_running_reply_and_updates_next_prompt(
    backends, backend_requests
):
    config, _, _, messages = backends
    async with conversation(config) as session:
        await session.audio()
        await session.command(COMMIT)
        await session.until(
            lambda: any(o.format == TEXT_DELTA for o in session.outputs)
        )
        await session.command(CONFIGURE, sampling={"temperature": 0.1})
        await session.command(
            CONFIGURE,
            instructions="Answer with one word.",
            sampling={"max_new_tokens_per_unit": 64},
        )
        await session.until(
            lambda: any(control_type(o) == TURN_DONE for o in session.outputs)
        )
        await session.audio(eos=True)
        assert messages[0][0]["content"] != "Answer with one word."
        assert messages[1][0]["content"] == "Answer with one word."
        assert messages[1][-2]["content"] == "Hello world."
        assert backend_requests[-1]["temperature"] == 0.1
        assert backend_requests[-1]["max_tokens"] == 64


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["slow_first"], indirect=True)
async def test_configure_during_a_reply_reaches_the_queued_turn(backends):
    config, _, _, messages = backends
    async with conversation(config) as session:
        await session.audio()
        await session.command(COMMIT)
        await session.until(
            lambda: any(o.format == TEXT_DELTA for o in session.outputs)
        )
        await session.audio()
        await session.command(COMMIT)
        await session.command(CONFIGURE, instructions="Answer with one word.")
        await session.until(
            lambda: any(
                control_type(o) == TURN_DONE and o.turn == 2 for o in session.outputs
            )
        )
        assert messages[0][0]["content"] != "Answer with one word."
        assert messages[1][0]["content"] == "Answer with one word."


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["failed_chat"], indirect=True)
async def test_background_http_failure_reaches_reader_without_another_append(backends):
    async with conversation(backends[0]) as session:
        await session.audio()
        await session.command(COMMIT)
        await session.until(lambda: session.error is not None)
        assert "abort" in str(session.error)


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["length_chat"], indirect=True)
async def test_reply_cut_at_max_tokens_ends_its_turn(backends):
    async with conversation(backends[0]) as session:
        await session.audio()
        await session.command(COMMIT)
        await session.until(
            lambda: any(control_type(o) == TURN_DONE for o in session.outputs)
        )
        await session.audio(eos=True)
        assert session.error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["long_audio"], indirect=True)
async def test_a_reply_still_playing_after_its_audio_left_is_interruptible(backends):
    """A reply whose audio had all left the server ended while the client still played it, so speaking over its tail interrupted nothing."""
    config = backends[0].model_copy(update={"max_output_lead_ms": 5000})
    async with conversation(config) as session:
        await session.audio()
        await session.command(COMMIT)
        await session.until(
            lambda: sum(o.duration_ms for o in session.outputs if o.format == PCM_F32)
            == 2000
        )
        await session.coordinator.control_session(
            session.identity,
            control_chunk(INTERRUPT, session.clock),
            should_preempt=True,
        )
        await session.until(
            lambda: any(control_type(o) == TURN_INTERRUPTED for o in session.outputs)
        )
        assert not any(
            control_type(o) == TURN_DONE and o.turn == 1 for o in session.outputs
        )
        await session.audio(eos=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["long_audio"], indirect=True)
async def test_audio_stays_paced_and_held_turn_is_interruptible(backends):
    config = backends[0].model_copy(update={"max_output_lead_ms": 100})
    async with conversation(config) as session:
        await session.audio()
        await session.command(COMMIT)
        await session.until(lambda: any(o.format == PCM_F32 for o in session.outputs))
        audio_ms = sum(o.duration_ms for o in session.outputs if o.format == PCM_F32)
        assert audio_ms < 500
        assert not any(control_type(o) == TURN_DONE for o in session.outputs)
        await session.coordinator.control_session(
            session.identity,
            control_chunk(INTERRUPT, session.clock),
            should_preempt=True,
        )
        await session.until(
            lambda: any(control_type(o) == TURN_INTERRUPTED for o in session.outputs)
        )
        last = len(session.outputs)
        await session.command(TRUNCATE, t_ms=0)
        await session.audio(eos=True)
        assert backends[3][1][1:] == [
            {"role": "user", "content": "test question test question"}
        ]
        assert not any(
            o.turn == 1 and o.format == PCM_F32 for o in session.outputs[last:]
        )
        reply = [o for o in session.outputs if o.turn == 2 and o.kind == "data"]
        started = next(o for o in reply if control_type(o) == TURN_STARTED)
        done = next(o for o in reply if control_type(o) == TURN_DONE)
        audio = [o for o in reply if o.format == PCM_F32]
        assert audio[0].t_start_ms == started.t_start_ms
        for previous, current in zip(audio, audio[1:]):
            assert current.t_start_ms == pytest.approx(
                previous.t_start_ms + previous.duration_ms
            )
        assert done.t_start_ms == pytest.approx(
            audio[-1].t_start_ms + audio[-1].duration_ms
        )


def with_tasks(config, port: int):
    """The speech tool cascade with tasks on a computer that connects to port."""
    declaration = config.model_dump(exclude_unset=True)
    del declaration["stages"]
    nodes = declaration["session_nodes"]
    nodes["dialog"] |= {"start_task_tool": "start_task", "stop_task_tool": "stop_task"}
    nodes["dialog"]["inputs"].append(
        {
            "source": "tasks:task_news",
            "feedback": True,
            "overflow": "drop_oldest",
            "capacity": 1024,
        }
    )
    nodes["llm"]["tools"].append({"name": "start_task"})
    nodes["tasks"] = {
        "kind": "task_link",
        "port": port,
        "inputs": ["dialog:task_call"],
    }
    return type(config).model_validate(declaration)


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["speech_tool"], indirect=True)
async def test_a_task_the_last_session_left_neither_ends_the_next_one_nor_blocks_it(
    backends,
    monkeypatch,
    task_identity,
):
    monkeypatch.setenv("SGLANG_TASK_PEM", task_identity)
    config, _, _, messages = backends
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    runner = MultiProcessPipelineRunner(with_tasks(config, port))
    await runner.start()

    async def open_session() -> Conversation:
        identity = await runner.coordinator.open_session(
            OmniRequest(None), limits=SessionLimits(operation_timeout_s=10)
        )
        return Conversation(runner.coordinator, identity)

    async def started(session: Conversation) -> str:
        await session.audio()
        await session.command(COMMIT)
        async with asyncio.timeout(10):
            order = json.loads(await computer.recv())
        assert order["type"] == "start"
        return order["id"]

    try:
        async with connect(f"wss://127.0.0.1:{port}/tasks", ssl=task_tls()) as computer:
            first = await open_session()
            task = await started(first)
            await first.close()
            second = await open_session()
            end = {"type": "end", "id": task, "state": "waiting", "text": "notes made"}
            await computer.send(json.dumps(end))
            assert json.loads(await computer.recv())["type"] == "ack"
            # The second Session tells how the task of the first one ended, and starts its own.
            await second.until(
                lambda: any(control_type(o) == TURN_DONE for o in second.outputs)
            )
            assert "notes made" in messages[-1][-1]["content"]
            assert await started(second) != task
            await second.close()
    finally:
        await runner.stop()
