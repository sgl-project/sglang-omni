# SPDX-License-Identifier: Apache-2.0
"""SessionBridge: units become appends and Session outputs become realtime events."""

import asyncio
import logging
import math
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import pytest

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.qwen3_omni.session_node import SESSION_PORTS as QWEN3_OMNI_PORTS
from sglang_omni.models.streaming_cascade.config import StreamingCascadePipelineConfig
from sglang_omni.pipeline.types import SessionIdleTimeoutError, SessionOutputBudgetError
from sglang_omni.proto.session import SessionLimits
from sglang_omni.proto.streams import (
    AUDIO,
    COMMIT,
    CONFIGURE,
    CONFIGURED,
    CONTROL,
    IMAGE,
    IMAGE_FRAME,
    INTERRUPT,
    PCM16,
    PCM_F32,
    REPLY_HEARD,
    REPLY_PROGRESS,
    REPLY_SCREEN,
    RESUME_OUTPUT,
    SESSION_CONTROL,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TEXT,
    TEXT_DELTA,
    TRANSCRIPT,
    TRANSCRIPT_FORMAT,
    TRUNCATE,
    TURN_DONE,
    TURN_EMPTY,
    TURN_INTERRUPTED,
    TURN_QUEUED,
    TURN_STARTED,
    YIELD_OUTPUT,
    AudioPort,
    ImagePort,
    SessionPorts,
)
from sglang_omni.serve.realtime import runtime as runtime_module
from sglang_omni.serve.realtime.control import Drained, Updated
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    InputTranscription,
    PlaybackControl,
    ResponseFinished,
    ResponseHeard,
    ResponseProgress,
    ResponseScreen,
    ResponseStarted,
    SpeechStarted,
    SpeechStopped,
    TextDelta,
    TextFinished,
    TurnFailure,
)
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.session_bridge import SessionBridge, capabilities_of
from sglang_omni.serve.realtime.session_deployment import build_realtime_deployment
from sglang_omni.serve.realtime.types import (
    PCM16_BYTES_PER_SAMPLE,
    ProtocolError,
    RuntimeLimits,
    Unit,
)
from tests.unit_test.fixtures.session_client import PORTS, FakeSessionClient

BRIDGE_LOGGER_NAME = "sglang_omni.serve.realtime.session_bridge"
RATE = 16000
UNIT_SAMPLES = 3200
CONFIG = {"audio": {"input": {"format": {"type": "audio/pcm", "rate": RATE}}}}


class Harness:
    def __init__(self, ports=PORTS, *, auto_done=True, limits=None) -> None:
        self.client = FakeSessionClient(auto_done=auto_done)
        self.events = []
        self.bridge = SessionBridge(self.client, ports, limits=limits)

    async def sink(self, event, unit=None):
        self.events.append((event, unit))

    @property
    def published(self):
        return [event for event, _ in self.events]

    async def update(self, config: SessionConfiguration) -> None:
        await self.bridge.configure(self.bridge.changed_settings(CONFIG, config))

    async def open(self, config=CONFIG):
        await self.bridge.open("rt", config, self.sink)


def unit(index, *, eos=False, samples=UNIT_SAMPLES):
    pcm = np.full(samples, index + 1, dtype="<i2").tobytes()
    return Unit(index, index * UNIT_SAMPLES, pcm, samples, eos)


async def settle():
    await asyncio.sleep(0.01)


async def wait_for_appends(client: FakeSessionClient, count: int) -> None:
    """Until the session has got count chunks; a chunk too many fails."""

    async def poll() -> None:
        while len(client.appended) < count:
            await asyncio.sleep(0)

    await asyncio.wait_for(poll(), 5)
    assert len(client.appended) == count


@pytest.mark.asyncio
async def test_runtime_limits_raise_pipeline_idle_backup_before_open() -> None:
    """A long runtime idle window must not expire at the shorter pipeline timeout."""
    harness = Harness(limits=SessionLimits(idle_timeout_s=1, max_output_chunks=7))
    harness.bridge.set_limits(RuntimeLimits(idle_timeout_s=300, cleanup_timeout_s=10))
    try:
        await harness.open()
        session_limits = harness.client.opened[0][1]
        assert isinstance(session_limits, SessionLimits)
        assert session_limits.idle_timeout_s == 640
        assert session_limits.operation_timeout_s == 30
        assert session_limits.max_output_chunks == 7
    finally:
        await harness.bridge.close()


@pytest.mark.parametrize(
    ("configured_idle_seconds", "runtime_idle_seconds", "pipeline_idle_seconds"),
    [(7200, 20, 21600), (10, 300, 21600), (30, 30, 21600)],
)
@pytest.mark.asyncio
async def test_realtime_idle_limit_preserves_pipeline_session_timeout(
    configured_idle_seconds: float,
    runtime_idle_seconds: float,
    pipeline_idle_seconds: float,
) -> None:
    """Realtime idle overrides must preserve the independent backend idle policy."""
    pipeline_config = StreamingCascadePipelineConfig(
        model_path="unused",
        session_nodes={"vad": {"stages": ["vad"], "inputs": ["input:pcm16"]}},
        session_publish={"vad": ["session"]},
        realtime_idle_timeout_s=configured_idle_seconds,
    )
    assert pipeline_config.session_limits().idle_timeout_s == 6 * 3600
    client = FakeSessionClient()
    deployment = build_realtime_deployment(client, pipeline_config)
    assert deployment.session_limits.idle_timeout_s == 6 * 3600
    assert deployment.limits.idle_timeout_s == configured_idle_seconds
    runtime = SessionRuntime(
        "configured-graph",
        deployment.capabilities,
        deployment.adapter_factory,
        replace(deployment.limits, idle_timeout_s=runtime_idle_seconds),
    )
    runtime.start()
    try:
        await runtime.update({}, "open")
        session_limits = client.opened[0][1]
        assert isinstance(session_limits, SessionLimits)
        assert session_limits.idle_timeout_s == pipeline_idle_seconds
        assert session_limits.idle_timeout_s > runtime_idle_seconds
    finally:
        await runtime.close("client_closed")


def cascade_profile(profile_name: str) -> StreamingCascadePipelineConfig:
    config = ConfigManager.from_file(
        f"examples/streaming_cascade/profiles/{profile_name}/launch.yaml"
    ).config
    assert isinstance(config, StreamingCascadePipelineConfig)
    return config


def test_deployment_capability_requires_an_audio_reply_without_plugin_streams() -> None:
    supported = cascade_profile("qwen3-asr-qwen3-tts-vivian")
    camera = cascade_profile("qwen3-asr-inkling-2-mini-vivian-tts-tool")
    priority_only = cascade_profile("nemotron-qwen3-tts")
    avatar = cascade_profile("qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk")
    generic = StreamingCascadePipelineConfig(
        model_path="unused",
        session_nodes={"vad": {"stages": ["vad"], "inputs": ["input:pcm16"]}},
        session_publish={"vad": ["session"]},
    )
    cases = [
        (supported, True, True),
        (camera, True, True),
        (priority_only, True, False),
        (avatar, False, False),
        (generic, False, False),
    ]
    for config, expected_priority, expected_recovery in cases:
        capabilities = build_realtime_deployment(
            FakeSessionClient(), config
        ).capabilities
        assert capabilities.supports_priority_output_control is expected_priority
        assert capabilities.supports_tentative_barge_in is expected_recovery


@pytest.mark.asyncio
async def test_priority_output_control_works_without_tentative_recovery() -> None:
    client = FakeSessionClient()
    bridge = SessionBridge(client, PORTS)
    capabilities = replace(
        capabilities_of(PORTS), supports_priority_output_control=True
    )
    runtime = SessionRuntime(
        "control-test", capabilities, lambda: bridge, RuntimeLimits()
    )
    runtime.start()
    try:
        await runtime.update(
            {
                "output_modalities": ["audio"],
                "sglang": {"priority_output_control": True},
            },
            "open",
        )
        assert bridge.playback_control_sink == runtime.enqueue_playback_control
        assert client.output_control_sink == bridge.on_output_control
        assert runtime.granted["tentative_barge_in"] is False

        client.control(TURN_STARTED, turn=9)
        client.emit(AUDIO, PCM_F32, np.array([0.25], dtype="<f4").tobytes(), turn=9)
        await settle()

        client.notify_output_control(YIELD_OUTPUT, turn=9)
        assert [
            envelope.event for envelope in runtime.output_buffer.priority_envelopes
        ] == [PlaybackControl("resp_0", "yield_output")]
        assert runtime.output_buffer.held_response_id == "resp_0"
        assert set(runtime.output_buffer.responses) == {"resp_0"}

        client.notify_output_control(RESUME_OUTPUT, turn=9)
        client.control(TURN_DONE, turn=9)
        client.control(TURN_STARTED, turn=10)
        client.emit(AUDIO, PCM_F32, np.array([-0.25], dtype="<f4").tobytes(), turn=10)
        await settle()
        client.notify_output_control(INTERRUPT, turn=9)
        assert runtime.output_buffer.responses["resp_0"].is_terminal
        assert runtime.output_buffer.responses["resp_0"].is_presentation_interrupted
        assert not runtime.output_buffer.responses["resp_1"].is_presentation_interrupted
        assert not any(
            isinstance(envelope.event, AudioDelta)
            and envelope.event.response_id == "resp_0"
            for envelope, _ in runtime.output_buffer.queued_envelopes
        )
        assert any(
            isinstance(envelope.event, AudioDelta)
            and envelope.event.response_id == "resp_1"
            for envelope, _ in runtime.output_buffer.queued_envelopes
        )
        old_terminal = next(
            envelope.event
            for envelope, _ in runtime.output_buffer.queued_envelopes
            if isinstance(envelope.event, ResponseFinished)
            and envelope.event.response_id == "resp_0"
        )
        assert old_terminal.status == "completed"
        assert (
            sum(
                isinstance(envelope.event, ResponseFinished)
                and envelope.event.response_id == "resp_0"
                for envelope, _ in runtime.output_buffer.queued_envelopes
            )
            == 1
        )
        assert [
            envelope.event for envelope in runtime.output_buffer.priority_envelopes
        ] == [
            PlaybackControl("resp_0", "yield_output"),
            PlaybackControl("resp_0", "resume_output"),
            PlaybackControl("resp_0", "interrupt"),
        ]
    finally:
        await runtime.close("client_closed")

    assert client.output_control_sink is None
    assert bridge.playback_control_sink is None


@pytest.mark.parametrize("effective", [False, True])
@pytest.mark.asyncio
async def test_runtime_publishes_actual_tentative_admission_across_hot_updates(
    effective: bool,
) -> None:
    client = FakeSessionClient()
    client.tentative_barge_in_effective = effective
    bridge = SessionBridge(client, PORTS)
    capabilities = replace(
        capabilities_of(PORTS),
        supports_priority_output_control=True,
        supports_tentative_barge_in=True,
    )
    runtime = SessionRuntime(
        "effective-admission", capabilities, lambda: bridge, RuntimeLimits()
    )
    runtime.start()
    try:
        await runtime.update(
            {
                "output_modalities": ["audio"],
                "sglang": {
                    "priority_output_control": True,
                    "tentative_barge_in": True,
                },
            },
            "open",
        )
        assert client.tentative_barge_in_requested is True
        assert runtime.config["sglang"]["tentative_barge_in"] is effective
        assert runtime.granted["tentative_barge_in"] is effective

        await runtime.update({"instructions": "updated instruction"}, "hot-update")
        await wait_for_appends(client, 1)
        assert [chunk.payload for chunk in client.appended] == [
            {"type": CONFIGURE, "instructions": "updated instruction"}
        ]
        assert runtime.config["sglang"]["tentative_barge_in"] is effective
        assert runtime.granted["tentative_barge_in"] is effective

        await runtime.update(
            {"sglang": {"nodes": {"llm": {"temperature": 0.5}}}}, "node-update"
        )
        await wait_for_appends(client, 2)
        assert [chunk.payload for chunk in client.appended] == [
            {"type": CONFIGURE, "instructions": "updated instruction"},
            {"type": CONFIGURE, "nodes": {"llm": {"temperature": 0.5}}},
        ]
        assert runtime.config["instructions"] == "updated instruction"
        assert runtime.config["sglang"]["tentative_barge_in"] is effective
        assert runtime.granted["tentative_barge_in"] is effective
    finally:
        await runtime.close("client_closed")


@pytest.mark.asyncio
async def test_non_opted_session_does_not_register_output_control_sink() -> None:
    client = FakeSessionClient()
    bridge = SessionBridge(client, PORTS)
    runtime = SessionRuntime(
        "control-test",
        replace(capabilities_of(PORTS), supports_priority_output_control=True),
        lambda: bridge,
        RuntimeLimits(),
    )
    runtime.start()
    try:
        await runtime.update({}, "open")
        assert bridge.playback_control_sink is None
        assert client.output_control_sink is None
        client.notify_output_control(YIELD_OUTPUT, turn=9)
        assert not runtime.output_buffer.priority_envelopes
    finally:
        await runtime.close("client_closed")


@pytest.mark.asyncio
async def test_backend_close_before_bridge_close_keeps_sink_cleanup_idempotent() -> (
    None
):
    harness = Harness()
    harness.bridge.set_playback_control_sink(lambda event: None)
    await harness.open()
    session_identity = harness.bridge.session_identity
    assert session_identity is not None
    assert harness.client.output_control_sink == harness.bridge.on_output_control

    await harness.client.close_session(session_identity)
    with pytest.raises(ValueError, match="stale session reference"):
        harness.client.set_output_control_sink(session_identity, None)
    await harness.bridge.close()

    assert harness.bridge.playback_control_sink is None
    assert harness.client.output_control_sink is None


@pytest.mark.asyncio
async def test_units_are_appended_one_per_unit_with_contiguous_seq_and_timing():
    h = Harness()
    await h.open(
        {
            "instructions": "Be brief.",
            "audio": {
                "input": {
                    **CONFIG["audio"]["input"],
                    "turn_detection": {"silence_duration_ms": 500},
                }
            },
            "sglang": {"sampling": {"temperature": 0.2}},
        }
    )
    request, _, session_id = h.client.opened[0]
    assert request.params == {
        "instructions": "Be brief.",
        "sampling": {"temperature": 0.2},
        "turn_detection": {"silence_duration_ms": 500},
    }
    assert session_id == "rt"
    for index in range(2):
        assert await h.bridge.process(unit(index)) == UNIT_SAMPLES
    assert await h.bridge.process(unit(2, eos=True, samples=800)) == 800
    assert [
        (c.modality, c.t_start_ms, c.duration_ms, c.seq, len(c.payload), c.format)
        for c in h.client.appended
    ] == [
        (AUDIO, 0.0, 200.0, 0, 6400, PCM16),
        (AUDIO, 200.0, 200.0, 1, 6400, PCM16),
        (AUDIO, 400.0, 50.0, 2, 1600, PCM16),
    ]
    assert [c.eos for c in h.client.appended] == [False, False, True]
    await h.bridge.close()
    assert h.client.closed.is_set()


@pytest.mark.asyncio
async def test_outputs_stream_before_input_done():
    h = Harness(auto_done=False)
    await h.open()
    processing = asyncio.create_task(h.bridge.process(unit(0)))
    await settle()
    h.client.control(SPEECH_STARTED, t_ms=40.0)
    h.client.emit(TEXT, TEXT_DELTA, {"text": "Hi"})
    await settle()
    assert not processing.done()
    assert h.events == [
        (SpeechStarted("item_user_0", 40.0), None),
        (ResponseStarted("resp_0"), None),
        (TextDelta("resp_0", "item_0", "Hi"), None),
    ]
    h.client.done(0)
    assert await processing == UNIT_SAMPLES
    await h.bridge.close()


@pytest.mark.asyncio
async def test_every_vocabulary_item_projects_through_the_table():
    h = Harness()
    await h.open()
    pcm_f32 = np.array([0.5, -1.5], dtype="<f4").tobytes()
    h.client.control(SPEECH_STARTED, t_ms=10.0)
    h.client.emit(TRANSCRIPT, TRANSCRIPT_FORMAT, {"text": "hi", "is_final": False})
    h.client.control(SPEECH_STOPPED, t_ms=900.0)
    h.client.emit(TRANSCRIPT, TRANSCRIPT_FORMAT, {"text": "hi you", "is_final": True})
    h.client.control(TURN_QUEUED, turn=0)
    h.client.control(TURN_STARTED, turn=0)
    h.client.emit(TEXT, TEXT_DELTA, {"text": "Hello "})
    h.client.emit(AUDIO, PCM_F32, pcm_f32)
    h.client.emit(TEXT, TEXT_DELTA, {"text": "there."})
    h.client.control(TURN_DONE)
    h.client.control(CONFIGURED, stages={"llm": "openai_chat"})
    h.client.emit(TRANSCRIPT, TRANSCRIPT_FORMAT, {"text": "", "is_final": True})
    h.client.control(TURN_EMPTY)
    await settle()
    assert h.published == [
        SpeechStarted("item_user_0", 10.0),
        InputTranscription("item_user_0", "hi", False),
        SpeechStopped("item_user_0", 900.0),
        InputTranscription("item_user_0", "hi you", True),
        ResponseStarted("resp_0"),
        TextDelta("resp_0", "item_0", "Hello "),
        AudioDelta(
            "resp_0", "item_0", np.array([16383, -32767], dtype="<i2").tobytes()
        ),
        TextDelta("resp_0", "item_0", "there."),
        TextFinished("resp_0", "item_0", "Hello there."),
        AudioFinished("resp_0", "item_0"),
        ResponseFinished("resp_0", "item_0", "Hello there.", True, "completed", "stop"),
        InputTranscription("item_user_1", "", True),
        ResponseStarted("resp_1"),
        ResponseFinished("resp_1", "item_1", "", False, "completed", "empty_turn"),
    ]
    h.client.emit(TEXT, "text", {"text": "whole"})
    await settle()
    assert isinstance(h.published[-1], TurnFailure)
    assert "unsupported session output" in h.published[-1].message
    await h.bridge.close()


@pytest.mark.asyncio
async def test_a_reply_the_talker_cut_at_its_token_budget_ends_incomplete():
    """Reaching the talker's token budget ends the response as incomplete instead of reporting a completed one."""
    h = Harness()
    await h.open()
    h.client.control(TURN_STARTED, turn=0)
    h.client.emit(TEXT, TEXT_DELTA, {"text": "Half a sen"})
    h.client.control(TURN_DONE, reply_truncated=True)
    await settle()
    assert [event for event in h.published if isinstance(event, ResponseFinished)] == [
        ResponseFinished(
            "resp_0", "item_0", "Half a sen", False, "incomplete", "max_output_tokens"
        )
    ]
    await h.bridge.close()


@pytest.mark.asyncio
async def test_a_speech_the_speech_service_failed_ends_failed():
    """A speech the speech service failed ended as a completed response, so the client could not tell it from one that was spoken."""
    h = Harness()
    await h.open()
    h.client.control(TURN_STARTED, turn=0)
    h.client.emit(TEXT, TEXT_DELTA, {"text": "Hello."})
    h.client.control(TURN_DONE, speech_error="ReadTimeout('')")
    await settle()
    assert [event for event in h.published if isinstance(event, ResponseFinished)] == [
        ResponseFinished("resp_0", "item_0", "Hello.", False, "failed", "speech_error")
    ]
    await h.bridge.close()


@pytest.mark.asyncio
async def test_reply_progress_maps_to_the_open_response_of_its_turn():
    h = Harness()
    await h.open()
    h.client.control(TURN_STARTED, turn=3)
    h.client.emit(TEXT, TEXT_DELTA, {"text": "One, two."}, turn=3)
    h.client.control(REPLY_PROGRESS, turn=3, text_end=4, audio_ms=500.0, aligned=True)
    h.client.control(REPLY_PROGRESS, turn=2, text_end=9, audio_ms=900.0)
    h.client.control(TURN_DONE, turn=3)
    h.client.control(REPLY_PROGRESS, turn=3, text_end=9, audio_ms=1000.0)
    await settle()
    assert [event for event in h.published if isinstance(event, ResponseProgress)] == [
        ResponseProgress("resp_0", "item_0", 4, 500.0, aligned=True)
    ]
    await h.bridge.close()


@pytest.mark.asyncio
async def test_reply_screen_maps_to_the_open_response_of_its_turn():
    h = Harness()
    await h.open()
    h.client.control(TURN_STARTED, turn=3)
    h.client.control(REPLY_SCREEN, turn=3, text="Written details.")
    h.client.control(REPLY_SCREEN, turn=2, text="Another turn.")
    await settle()
    assert [event for event in h.published if isinstance(event, ResponseScreen)] == [
        ResponseScreen("resp_0", "item_0", "Written details.")
    ]
    await h.bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_terminal_sent", [False, True])
async def test_screen_and_word_timing_can_follow_completed_audio(
    is_terminal_sent: bool,
) -> None:
    """The last word's timestamp and the screen card were lost if the audio finished first."""
    client = FakeSessionClient()
    bridge = SessionBridge(client, PORTS)
    runtime = SessionRuntime(
        "m", capabilities_of(PORTS), lambda: bridge, RuntimeLimits()
    )
    runtime.start()
    try:
        await runtime.update({"output_modalities": ["audio"]}, "open")
        client.control(TURN_STARTED, turn=3)
        client.emit(TEXT, TEXT_DELTA, {"text": "One."}, turn=3)
        client.emit(AUDIO, PCM_F32, bytes(4), turn=3)
        client.control(TURN_DONE, turn=3)
        await bridge.process(unit(0))
        buffer = runtime.output_buffer
        if is_terminal_sent:
            while (envelope := buffer.dequeue()) is not None:
                buffer.before_send(envelope)
                buffer.sent(envelope)
        else:
            pass
        client.control(REPLY_PROGRESS, turn=3, text_end=4, audio_ms=500.0, aligned=True)
        client.control(REPLY_SCREEN, turn=3, text="Details")
        client.control(TURN_STARTED, turn=4)
        client.control(REPLY_SCREEN, turn=3, text="Stale")
        client.control(TURN_INTERRUPTED, turn=4)
        client.control(REPLY_PROGRESS, turn=4, text_end=1, audio_ms=10.0, aligned=True)
        client.control(TURN_STARTED, turn=5)
        client.control(TURN_DONE, turn=5, speech_error="timeout")
        client.control(REPLY_SCREEN, turn=5, text="Failed")
        await bridge.process(unit(1))
        assert [
            envelope.event
            for envelope, _ in buffer.queued_envelopes
            if isinstance(envelope.event, (ResponseProgress, ResponseScreen))
        ] == [
            ResponseProgress("resp_0", "item_0", 4, 500.0, aligned=True),
            ResponseScreen("resp_0", "item_0", "Details"),
        ]
    finally:
        await runtime.close("client_closed")


@pytest.mark.asyncio
async def test_a_late_terminal_cannot_duplicate_or_finish_a_newer_response():
    h = Harness()
    await h.open()
    h.client.control(TURN_STARTED, turn=1)
    h.client.emit(TEXT, TEXT_DELTA, {"text": "First."}, turn=1)
    h.client.control(TURN_DONE, turn=1)
    h.client.control(TURN_INTERRUPTED, turn=1)
    h.client.control(TURN_STARTED, turn=2)
    h.client.emit(TEXT, TEXT_DELTA, {"text": "Second."}, turn=2)
    h.client.control(TURN_INTERRUPTED, turn=1)
    h.client.control(TURN_DONE, turn=2)
    await settle()

    assert [event for event in h.published if isinstance(event, ResponseFinished)] == [
        ResponseFinished("resp_0", "item_0", "First.", False, "completed", "stop"),
        ResponseFinished("resp_1", "item_1", "Second.", False, "completed", "stop"),
    ]
    assert [event for event in h.published if isinstance(event, ResponseStarted)] == [
        ResponseStarted("resp_0"),
        ResponseStarted("resp_1"),
    ]
    await h.bridge.close()


@pytest.mark.asyncio
async def test_reply_heard_maps_to_the_ended_response_of_its_turn():
    h = Harness()
    await h.open()
    h.client.control(TURN_STARTED, turn=3)
    h.client.emit(TEXT, TEXT_DELTA, {"text": "One, two."}, turn=3)
    h.client.control(REPLY_HEARD, turn=3, text_end=4)
    h.client.control(TURN_INTERRUPTED, turn=3)
    h.client.control(REPLY_HEARD, turn=3, text_end=5)
    h.client.control(REPLY_HEARD, turn=2, text_end=9)
    h.client.control(TURN_EMPTY, turn=4)
    h.client.control(REPLY_HEARD, turn=3, text_end=6)
    h.client.control(TURN_STARTED, turn=5)
    h.client.control(REPLY_HEARD, turn=3, text_end=9)
    await settle()
    assert [event for event in h.published if isinstance(event, ResponseHeard)] == [
        ResponseHeard("resp_0", "item_0", 5),
        ResponseHeard("resp_0", "item_0", 6),
    ]
    await h.bridge.close()


@pytest.mark.asyncio
async def test_a_truncate_names_the_turn_of_its_item():
    """A truncate reached the session without its item, so the dialog cut the reply it guessed; an item the bridge never sent is an error and appends nothing."""
    h = Harness()
    await h.open()
    h.client.control(TURN_STARTED, turn=3)
    h.client.control(TURN_INTERRUPTED, turn=3)
    h.client.control(TURN_STARTED, turn=5)
    await settle()
    await h.bridge.truncate("item_0", 400.0)
    await h.bridge.truncate("item_1", 200.0)
    with pytest.raises(ProtocolError, match="not found") as error:
        await h.bridge.truncate("item_7", 100.0)
    assert error.value.code == "item_not_found"
    assert [(chunk.payload, chunk.turn) for chunk in h.client.appended] == [
        ({"type": TRUNCATE, "t_ms": 400.0}, 3),
        ({"type": TRUNCATE, "t_ms": 200.0}, 5),
    ]
    await h.bridge.close()


@pytest.mark.asyncio
async def test_runtime_updates_cancel_and_truncate_reach_the_session_client():
    ports = replace(PORTS, controls=frozenset({COMMIT, CONFIGURE, INTERRUPT, TRUNCATE}))
    assert capabilities_of(ports).supports_truncate
    assert capabilities_of(ports).supports_cancel
    assert not capabilities_of(PORTS).supports_truncate
    assert not capabilities_of(PORTS).supports_cancel
    h = Harness(ports)
    runtime = SessionRuntime(
        "m", capabilities_of(ports), lambda: h.bridge, RuntimeLimits()
    )
    try:
        initial = {**CONFIG, "instructions": "Be brief."}
        await runtime.update(initial, "open")
        assert h.client.opened[0][0].params["instructions"] == "Be brief."
        assert h.client.appended == []
        await h.bridge.process(unit(0))
        await runtime.update(initial, "unchanged")
        assert len(h.client.appended) == 1
        updated = {
            "instructions": "Be verbose.",
            "audio": {"input": {"turn_detection": {"silence_duration_ms": 800}}},
        }
        await runtime.update(updated, "changed")
        await runtime.update(updated, "repeated")
        await wait_for_appends(h.client, 2)
        configure = h.client.appended[1:]
        assert len(configure) == 1
        assert (configure[0].modality, configure[0].format) == (
            CONTROL,
            SESSION_CONTROL,
        )
        assert (configure[0].t_start_ms, configure[0].seq) == (200.0, 1)
        assert configure[0].payload == {
            "type": CONFIGURE,
            "instructions": "Be verbose.",
            "turn_detection": {"silence_duration_ms": 800},
        }
        sampling = {"sglang": {"sampling": {"temperature": 0.7}}}
        await runtime.update(sampling, "sampling")
        await runtime.update(sampling, "sampling repeated")
        await wait_for_appends(h.client, 3)
        assert h.client.appended[-1].payload == {
            "type": CONFIGURE,
            "sampling": {"temperature": 0.7},
        }
        await runtime.cancel()
        assert len(h.client.appended) == 3
        event, stages, should_preempt = h.client.controlled[-1]
        assert event.format == SESSION_CONTROL and event.payload == {"type": INTERRUPT}
        assert event.t_start_ms == 200.0
        assert stages is None and should_preempt
        h.client.control(TURN_STARTED, turn=1)
        await settle()
        await runtime.truncate("item_0", 1234.5)
        truncate = h.client.appended[-1]
        assert (truncate.payload, truncate.turn) == (
            {"type": TRUNCATE, "t_ms": 1234.5},
            1,
        )
        assert await h.bridge.clear() == 0
    finally:
        await runtime.close("client_closed")
    assert h.client.closed.is_set()


@pytest.mark.asyncio
async def test_reader_failure_reports_turn_failure_and_fails_the_next_unit():
    h = Harness()
    await h.open()
    h.client.outputs.put_nowait(None)
    await settle()
    assert isinstance(h.published[-1], TurnFailure)
    assert "output stream closed" in h.published[-1].message
    with pytest.raises(RuntimeError, match="output stream closed"):
        await h.bridge.process(unit(0))
    await h.bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "code", "is_logged"),
    [
        (RuntimeError("talker step failed"), "internal", True),
        (SessionIdleTimeoutError(300), "session_idle_timeout", False),
        (SessionOutputBudgetError(), "output_budget_exhausted", False),
        (
            RuntimeError("context_exhausted: the session is full"),
            "context_exhausted",
            False,
        ),
        (
            RuntimeError("session_capacity_exhausted: session KV capacity exhausted"),
            "session_capacity_exhausted",
            False,
        ),
    ],
)
async def test_reader_failure_reaches_the_client_with_its_own_code(
    error: Exception,
    code: str,
    is_logged: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A reader failure must reach the client under its own code, not internal, and only an unclassified one is logged with a traceback."""
    h = Harness()
    await h.open()
    with caplog.at_level(logging.ERROR, logger=BRIDGE_LOGGER_NAME):
        h.client.outputs.put_nowait(error)
        await settle()
    await h.bridge.close()

    assert h.published[-1] == TurnFailure("server_error", code, str(error))
    assert any(record.name == BRIDGE_LOGGER_NAME for record in caplog.records) == (
        is_logged
    )


@pytest.mark.asyncio
async def test_rate_mismatch_and_unsupported_audio_format_are_rejected():
    h = Harness()
    with pytest.raises(ValueError, match="sample rate"):
        await h.open(
            {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}}}}
        )
    with pytest.raises(ValueError, match="pcm16 or pcm_f32le"):
        SessionBridge(
            FakeSessionClient(), replace(PORTS, input=(AudioPort("opus", RATE),))
        )


@pytest.mark.asyncio
async def test_settings_the_nodes_would_refuse_are_answered_and_not_sent_on():
    """A CONFIGURE a node refuses ends its Session, so the endpoint refuses it first and the call goes on."""

    def check(settings):
        if "fallbacks" in settings.get("nodes", {}).get("policy", {}):
            raise ValueError("node 'policy' has no option 'fallbacks'")
        else:
            pass

    h = Harness(replace(PORTS, settings_check=check))
    await h.open()
    typo = {**CONFIG, "sglang": {"nodes": {"policy": {"fallbacks": 1.5}}}}
    with pytest.raises(ProtocolError) as refused:
        await h.update(typo)
    assert (refused.value.code, refused.value.param) == ("invalid_value", "session")
    assert "fallbacks" in str(refused.value)
    assert h.client.appended == []
    # The next update is compared with the settings the Session still has.
    good = {**CONFIG, "sglang": {"nodes": {"policy": {"fallback_s": 1.5}}}}
    await h.update(good)
    assert [chunk.payload for chunk in h.client.appended] == [
        {"type": CONFIGURE, "nodes": {"policy": {"fallback_s": 1.5}}}
    ]
    await h.bridge.close()


@pytest.mark.asyncio
async def test_a_client_commit_ends_the_utterance_on_the_session():
    ports = replace(PORTS, controls=frozenset({COMMIT}))
    assert capabilities_of(ports).supports_client_commit is True
    assert (
        capabilities_of(replace(PORTS, controls=frozenset())).supports_client_commit
        is False
    )
    h = Harness(ports)
    await h.open()
    await h.bridge.process(unit(0))
    await h.bridge.commit()
    assert [
        chunk.payload for chunk in h.client.appended if chunk.format == SESSION_CONTROL
    ] == [{"type": COMMIT}]
    await h.bridge.close()


@pytest.mark.asyncio
async def test_a_null_turn_detection_reaches_the_session_as_manual_turns():
    assert capabilities_of(PORTS).turn_control == ("server_vad", None)
    manual = {"audio": {"input": {**CONFIG["audio"]["input"], "turn_detection": None}}}
    server_vad = {"audio": {"input": {"turn_detection": {"type": "server_vad"}}}}
    h = Harness()
    runtime = SessionRuntime(
        "m", capabilities_of(PORTS), lambda: h.bridge, RuntimeLimits()
    )
    try:
        await runtime.update(manual, "open")
        assert h.client.opened[0][0].params == {"turn_detection": None}
        await runtime.update(server_vad, "vad")
        await runtime.update(manual, "manual")
        await wait_for_appends(h.client, 2)
        assert [chunk.payload for chunk in h.client.appended] == [
            {"type": CONFIGURE, "turn_detection": {"type": "server_vad"}},
            {"type": CONFIGURE, "turn_detection": None},
        ]
    finally:
        await runtime.close("client_closed")
    h = Harness()
    await h.open()
    assert "turn_detection" not in h.client.opened[0][0].params
    await h.update(manual)
    assert [chunk.payload for chunk in h.client.appended] == [
        {"type": CONFIGURE, "turn_detection": None}
    ]
    await h.bridge.close()


@pytest.mark.asyncio
async def test_commits_and_updates_keep_their_place_in_the_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under a backlog an update used to pass the audio and the commits before it, and a commit came after the audio behind it or was lost with the end of the input."""

    def refuse(settings: Mapping[str, object]) -> None:
        if settings.get("instructions") == "refused":
            raise ValueError("no such instructions")
        else:
            pass

    monkeypatch.setattr(runtime_module, "MAX_PENDING_COMMANDS", 4)
    ports = replace(
        PORTS,
        input=(*PORTS.input, ImagePort(IMAGE_FRAME)),
        controls=frozenset({COMMIT, INTERRUPT}),
        settings_check=refuse,
    )
    harness = Harness(ports, auto_done=False)
    client = harness.client
    runtime = SessionRuntime(
        "m", capabilities_of(ports), lambda: harness.bridge, RuntimeLimits()
    )
    manual, server_vad = (
        {"audio": {"input": {"turn_detection": detection}}}
        for detection in (None, {"type": "server_vad"})
    )

    async def append(sequence: int, milliseconds: int) -> None:
        pcm = bytes(milliseconds * RATE // 1000 * PCM16_BYTES_PER_SAMPLE)
        await runtime.append(pcm, sequence, None, "audio")

    async def updates_until_drained() -> int:
        updates = 0
        async for envelope in runtime.outputs():
            if isinstance(envelope.event, Drained):
                break
            else:
                updates += isinstance(envelope.event, Updated)
        return updates

    runtime.start()
    try:
        await runtime.update(manual, "open")
        await append(0, 200)
        await wait_for_appends(client, 1)
        await append(1, 100)
        await runtime.commit()
        await runtime.update(server_vad, "vad")
        await append(2, 250)
        await runtime.append_image(b"\xff\xd8", 340, "image")
        await runtime.update(manual, "manual")
        # note (Yanchuan): The client gets its answers and can cancel while the session still takes the first unit.
        with pytest.raises(ProtocolError, match="no such instructions"):
            await runtime.update({"instructions": "refused"}, "refused")
        await append(3, 100)
        # note (Yanchuan): A client can compute the time of a boundary a rounding error too early.
        await runtime.append_image(b"\xff\xd8", math.nextafter(550, 0), "image")
        await runtime.commit()
        await runtime.append_image(b"\xff\xd8", math.nextafter(650, 0), "image")
        with pytest.raises(ProtocolError, match="too many commits and updates"):
            await runtime.commit()
        await runtime.end("end")
        with pytest.raises(ProtocolError, match="input has ended"):
            await runtime.update(server_vad, "late")
        await runtime.cancel()
        assert len(client.appended) == len(client.controlled) == 1

        # note (Yanchuan): Commands come one at a time like audio, because a row of them would fill the session's input.
        for count in (2, 3, 4, 6, 7, 8, 10, 11, 13):
            client.done(client.appended[-1].seq)
            await wait_for_appends(client, count)
        client.done(client.appended[-1].seq)
        assert await asyncio.wait_for(updates_until_drained(), 5) == 3
        assert [
            (chunk.t_start_ms, chunk.duration_ms or chunk.payload)
            for chunk in client.appended
        ] == [
            (0, 200),
            (200, 100),
            (300, {"type": COMMIT}),
            (300, {"type": CONFIGURE, "turn_detection": {"type": "server_vad"}}),
            (300, b"\xff\xd8"),
            (300, 200),
            (500, 50),
            (550, {"type": CONFIGURE, "turn_detection": None}),
            (550, b"\xff\xd8"),
            (550, 100),
            (650, {"type": COMMIT}),
            (650, b"\xff\xd8"),
            (650, b""),
        ]
    finally:
        await runtime.close("client_closed")


def test_an_image_port_grants_image_input_and_audio_only_ports_do_not():
    assert PORTS.input_modalities == ("audio",)
    assert capabilities_of(PORTS).input_modalities == ("audio",)
    assert "input_image_format" not in capabilities_of(PORTS).to_granted_capabilities()
    seeing = replace(PORTS, input=(*PORTS.input, ImagePort(IMAGE_FRAME)))
    assert capabilities_of(seeing).input_modalities == ("audio", "image")
    granted = capabilities_of(seeing).to_granted_capabilities()
    assert granted["input_modalities"] == ["audio", "image"]
    assert granted["input_image_format"]["max_frames_per_unit"] == 1
    assert QWEN3_OMNI_PORTS.input_modalities == ("audio", "image")
    with pytest.raises(ValueError, match="one audio input port"):
        replace(PORTS, input=(ImagePort(IMAGE_FRAME),))
    with pytest.raises(ValueError, match="bridged images must be image_frame"):
        SessionBridge(
            FakeSessionClient(), replace(PORTS, input=(*PORTS.input, ImagePort("x")))
        )


@pytest.mark.asyncio
async def test_a_unit_s_camera_frames_are_appended_before_its_audio_at_its_time():
    h = Harness(replace(PORTS, input=(*PORTS.input, ImagePort(IMAGE_FRAME))))
    await h.open()
    await h.bridge.process(unit(0))
    frames = (b"\xff\xd8one", b"\x89PNGtwo")
    await h.bridge.process(replace(unit(1), images=frames))
    assert [
        (c.modality, c.format, c.t_start_ms, c.duration_ms, c.seq)
        for c in h.client.appended
    ] == [
        (AUDIO, PCM16, 0.0, 200.0, 0),
        (IMAGE, IMAGE_FRAME, 200.0, 0, 1),
        (IMAGE, IMAGE_FRAME, 200.0, 0, 2),
        (AUDIO, PCM16, 200.0, 200.0, 3),
    ]
    assert tuple(c.payload for c in h.client.appended[1:3]) == frames
    await h.bridge.close()


@pytest.mark.asyncio
async def test_qwen3_omni_node_outputs_project_without_a_model_adapter():
    vad_only = SessionPorts(
        input=(AudioPort(PCM16, RATE),),
        output=None,
        unit_ms=200,
        controls=frozenset({COMMIT, CONFIGURE, INTERRUPT, TRUNCATE}),
        hot_settings=frozenset({"turn_detection"}),
        turn_detection_types=("server_vad",),
    )
    ports = vad_only.with_node(QWEN3_OMNI_PORTS)
    assert ports.output == AudioPort(PCM_F32, 24000)
    assert ports.hot_settings == {"sampling", "turn_detection"}
    assert ports.unit_ms == 200
    with pytest.raises(ValueError, match="share its audio input port"):
        vad_only.with_node(replace(QWEN3_OMNI_PORTS, input=(AudioPort(PCM16, 24000),)))
    assert capabilities_of(ports).output_sample_rate_hz == 24000
    assert capabilities_of(ports).supports_truncate
    h = Harness(ports)
    await h.open()
    samples = np.array([0.5, -0.5], dtype="<f4")
    pcm = (samples * 32767).astype("<i2").tobytes()
    h.client.control(TURN_STARTED, turn=1)
    h.client.emit(TEXT, TEXT_DELTA, {"text": "Hi"}, turn=1)
    h.client.emit(AUDIO, PCM_F32, samples.tobytes())
    h.client.control(TURN_DONE, turn=1)
    h.client.control(TURN_STARTED, turn=2)
    h.client.emit(TEXT, TEXT_DELTA, {"text": "Well"}, turn=2)
    h.client.control(TURN_INTERRUPTED, turn=2)
    await settle()
    assert h.published == [
        ResponseStarted("resp_0"),
        TextDelta("resp_0", "item_0", "Hi"),
        AudioDelta("resp_0", "item_0", pcm),
        TextFinished("resp_0", "item_0", "Hi"),
        AudioFinished("resp_0", "item_0"),
        ResponseFinished("resp_0", "item_0", "Hi", True, "completed", "stop"),
        ResponseStarted("resp_1"),
        TextDelta("resp_1", "item_1", "Well"),
        TextFinished("resp_1", "item_1", "Well"),
        ResponseFinished("resp_1", "item_1", "Well", False, "cancelled", "interrupted"),
    ]
    await h.bridge.close()
