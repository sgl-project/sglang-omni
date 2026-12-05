# SPDX-License-Identifier: Apache-2.0
import asyncio
import wave
from contextlib import asynccontextmanager
from dataclasses import replace

import numpy as np
import pytest
import yaml

from examples.streaming_cascade.run import run
from sglang_omni.audio.vad import VADConfig
from sglang_omni.client.client import Client
from sglang_omni.models.streaming_cascade.base import control_chunk, text_chunk
from sglang_omni.models.vad.session import VADHooks
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
from sglang_omni.pipeline.sessions import SessionGraphRuntime
from sglang_omni.proto import OmniRequest
from sglang_omni.proto.session import GRAPH_INPUT, SessionLimits, TimedChunk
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
    SessionScheduler,
)
from tests.unit_test.fixtures.session_pipeline import LoudnessDetector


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
async def conversation(config, *, tentative_barge_in: bool = False):
    runner = MultiProcessPipelineRunner(config)
    await runner.start()
    session = None
    try:
        client = Client(runner.coordinator)
        identity = await client.open_session(
            OmniRequest(None),
            limits=SessionLimits(operation_timeout_s=10),
            tentative_barge_in=tentative_barge_in,
        )
        session = Conversation(runner.coordinator, identity)
        yield session
    finally:
        if session is not None:
            await session.close()
        else:
            pass
        await runner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backends", "confirmed"),
    [
        pytest.param("tentative_backlog", False, id="empty-final-resumes"),
        pytest.param("tentative_confirmed", True, id="nonempty-final-cancels"),
    ],
    indirect=["backends"],
)
async def test_tentative_ingress_holds_then_resumes_or_cancels_in_dialog(
    backends,
    confirmed: bool,
    tentative_tts_gate,
    tentative_tts_second_gate,
) -> None:
    config, _, received_words, messages = backends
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
    started, released = tentative_tts_gate
    second_started, second_released = tentative_tts_second_gate
    async with conversation(config, tentative_barge_in=True) as session:
        coordinator = session.coordinator
        graph = coordinator.graphs[session.identity.id]
        sources = graph.graph.tentative_barge_in_sources
        assert sources is not None
        target = graph.reply_admission_target
        assert target is not None
        target_identity = graph.nodes[target]
        text_sources = [
            source
            for source, formats in graph.graph.nodes[target].edges().items()
            if source != GRAPH_INPUT and (formats is None or TEXT_DELTA in formats)
        ]
        assert len(text_sources) == 1
        output_controls: asyncio.Queue[TimedChunk] = asyncio.Queue()
        coordinator.set_output_control_sink(
            session.identity, output_controls.put_nowait
        )
        admission_acknowledgements = {
            command: asyncio.Event()
            for command in (YIELD_OUTPUT, RESUME_OUTPUT, INTERRUPT)
        }
        blocked_append_started = asyncio.Event()
        blocked_append_finished = asyncio.Event()
        first_sentence_finished = asyncio.Event()
        operation_chunks: dict[str, TimedChunk | None] = {}
        original_submit_operation = coordinator.submit_session_operation
        original_finish_operation = coordinator.finish_session_operation
        original_observe_output = coordinator.observe_graph_output

        async def submit_operation(session_owner, operation, **kwargs):
            original_limit = coordinator.max_in_flight
            if operation == "reply_admission":
                coordinator.max_in_flight = sum(
                    info.counts_toward_admission
                    for info in coordinator.requests.values()
                )
            else:
                pass
            try:
                request_id = await original_submit_operation(
                    session_owner, operation, **kwargs
                )
            finally:
                coordinator.max_in_flight = original_limit
            if session_owner.session_identity == target_identity:
                operation_chunks[request_id] = kwargs.get("chunk")
            else:
                pass
            if operation == "reply_admission":
                assert not coordinator.requests[request_id].counts_toward_admission
            else:
                pass
            return request_id

        async def finish_operation(session_owner, operation, request_id):
            chunk = operation_chunks.get(request_id)
            if (
                session_owner.session_identity == target_identity
                and operation == "append"
                and chunk is not None
                and chunk.turn == 2
                and chunk.format == TEXT_DELTA
            ):
                blocked_append_started.set()
            else:
                pass
            await original_finish_operation(session_owner, operation, request_id)
            if session_owner.session_identity == target_identity:
                if operation == "reply_admission" and chunk is not None:
                    admission_acknowledgements[control_type(chunk)].set()
                elif operation == "append" and chunk is not None and chunk.turn == 2:
                    blocked_append_finished.set()
                else:
                    pass
            else:
                pass

        def observe_output(graph_runtime, node_name, output):
            result = original_observe_output(graph_runtime, node_name, output)
            if (
                graph_runtime.session_identity == session.identity
                and node_name == target
                and result is not None
                and control_type(result) == REPLY_PROGRESS
                and result.turn == 1
                and result.payload["text_end"] >= len("First.")
            ):
                first_sentence_finished.set()
            else:
                pass
            return result

        coordinator.submit_session_operation = submit_operation
        coordinator.finish_session_operation = finish_operation
        coordinator.observe_graph_output = observe_output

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
        assert (
            control_type(await asyncio.wait_for(output_controls.get(), 10))
            == YIELD_OUTPUT
        )
        await asyncio.wait_for(admission_acknowledgements[YIELD_OUTPUT].wait(), 10)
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

        if confirmed:
            await session.audio()
            presentation_control = await asyncio.wait_for(output_controls.get(), 10)
            assert control_type(presentation_control) == INTERRUPT
            assert 1 in graph.interrupted_output
            await asyncio.wait_for(admission_acknowledgements[INTERRUPT].wait(), 10)
            assert not any(
                control_type(output) == TURN_INTERRUPTED and output.turn == 1
                for output in session.outputs
            )
            released.set()
            hold_dialog_inputs = False
            for source, chunk in held_dialog_inputs:
                await original_put_graph_inbox(graph, "dialog", source, chunk)
            else:
                pass
            await wait_for_output(TURN_INTERRUPTED, 1)
            assert all(
                1 in graph.interrupted_turns.get(node, set())
                for node in ("llm", target)
            )
            await wait_for_output(TURN_DONE, 2)
            assert len(messages) == 2
            assert messages[-1][-1] == {
                "role": "user",
                "content": "Earlier question Follow-up",
            }
            assert received_words == ["First.", "Next."]
            turn_two_audio = [
                np.frombuffer(output.payload, dtype="<f4")
                for output in session.outputs
                if output.kind == "data"
                and output.turn == 2
                and output.format == PCM_F32
            ]
            assert np.concatenate(turn_two_audio).tolist() == [0.0, 0.5, -0.5]
        else:
            released.set()
            await asyncio.wait_for(first_sentence_finished.wait(), 10)
            assert received_words == ["First."]
            await coordinator.put_graph_inbox(
                graph,
                target,
                text_sources[0],
                text_chunk("", 2),
            )
            await asyncio.wait_for(blocked_append_started.wait(), 10)
            assert not blocked_append_finished.is_set()
            await session.audio()
            presentation_control = await asyncio.wait_for(output_controls.get(), 10)
            assert control_type(presentation_control) == RESUME_OUTPUT
            assert graph.held_turn is None
            await asyncio.wait_for(admission_acknowledgements[RESUME_OUTPUT].wait(), 10)
            assert await asyncio.to_thread(second_started.wait, 10)
            assert not blocked_append_finished.is_set()
            second_released.set()
            hold_dialog_inputs = False
            for source, chunk in held_dialog_inputs:
                await original_put_graph_inbox(graph, "dialog", source, chunk)
            else:
                pass
            await wait_for_output(TURN_DONE, 1)
            await asyncio.wait_for(blocked_append_finished.wait(), 10)
            assert len(messages) == 1
            assert received_words == ["First.", "Second."]
            turn_one_audio = [
                np.frombuffer(output.payload, dtype="<f4")
                for output in session.outputs
                if output.kind == "data"
                and output.turn == 1
                and output.format == PCM_F32
            ]
            assert np.concatenate(turn_one_audio).tolist() == [0.0, 0.5, -0.5] * 2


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
@pytest.mark.parametrize("backends", ["speech_tool"], indirect=True)
async def test_a_model_speaking_through_a_tool_reaches_the_client_as_one_reply_per_utterance(
    backends, backend_requests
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
        # A completed speech prompts nothing, so each utterance took one prompt, and the second read the first call's answer.
        assert len(messages) == 2
        assert words == ["Hello", "world."] * 2
        assert [message["role"] for message in messages[1]] == [
            "system",
            "user",
            "assistant",
            "tool",
            "user",
        ]
        assert messages[1][3]["content"] == '{"status": "completed"}'
        arguments = messages[1][2]["tool_calls"][0]["function"]["arguments"]
        assert yaml.safe_load(arguments) == {"text": "Hello world."}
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
        assert captions == {1: "Hello world.", 2: "Hello world."}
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
