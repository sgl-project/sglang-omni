# SPDX-License-Identifier: Apache-2.0
"""Optional interleaved channel counts in realtime audio formats."""

from __future__ import annotations

import asyncio
from contextlib import aclosing

import numpy as np
import pytest

from sglang_omni.client.client import Client
from sglang_omni.pipeline.session_delivery import split_audio
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import PCM16, PCM16_STEREO
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.control import Drained
from sglang_omni.serve.realtime.negotiation import SessionNegotiation
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.types import (
    Capabilities,
    Envelope,
    ProtocolError,
    RuntimeLimits,
    Unit,
)
from tests.unit_test.fixtures.realtime_fakes import ScriptedAdapter
from tests.unit_test.fixtures.session_client import FakeSessionClient

SAMPLE_RATE = 16000
NATIVE_UNIT_MS = 20
UNIT_SAMPLES = SAMPLE_RATE * NATIVE_UNIT_MS // 1000
TEST_WAIT_TIMEOUT_SECONDS = 5.0
MONO_FORMAT = {"type": "audio/pcm", "rate": SAMPLE_RATE}
STEREO_FORMAT = {**MONO_FORMAT, "channels": 2}
STEREO_CAPABILITIES = Capabilities(
    output_modalities=("audio",), input_channels=(1, 2), output_channels=(1, 2)
)


class RecordingCoordinator(FakeSessionClient):
    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        return await super().append_session(session_identity, chunk)


def negotiation(capabilities: Capabilities) -> SessionNegotiation:
    return SessionNegotiation(
        model="test", capabilities=capabilities, limits=RuntimeLimits()
    )


def audio_patch(input_format: dict, output_format: dict) -> dict:
    return {
        "audio": {
            "input": {"format": input_format},
            "output": {"format": output_format},
        }
    }


def test_a_format_without_channels_negotiates_as_before():
    for capabilities in (Capabilities(), STEREO_CAPABILITIES):
        config, granted = negotiation(capabilities).negotiate({}, "CREATED", {})
        assert config["audio"]["input"]["format"] == MONO_FORMAT
        assert config["audio"]["output"]["format"] == MONO_FORMAT
        assert granted["input_audio_format"] == MONO_FORMAT
        assert granted["output_audio_format"] == MONO_FORMAT
    assert "input_audio_channels" not in Capabilities().to_granted_capabilities()
    assert "output_audio_channels" not in Capabilities().to_granted_capabilities()


def test_one_channel_is_granted_to_every_model():
    mono_format = {**MONO_FORMAT, "channels": 1}
    config, granted = negotiation(Capabilities()).negotiate(
        {}, "CREATED", audio_patch(mono_format, mono_format)
    )
    assert config["audio"]["input"]["format"] == mono_format
    assert granted["input_audio_format"] == granted["output_audio_format"]
    assert granted["output_audio_format"] == mono_format


def test_two_channels_are_granted_only_to_a_model_that_declares_them():
    config, granted = negotiation(STEREO_CAPABILITIES).negotiate(
        {}, "CREATED", audio_patch(STEREO_FORMAT, MONO_FORMAT)
    )
    assert config["audio"]["input"]["format"] == STEREO_FORMAT
    assert granted["input_audio_format"] == STEREO_FORMAT
    assert granted["output_audio_format"] == MONO_FORMAT
    assert granted["input_audio_channels"] == granted["output_audio_channels"]
    assert granted["output_audio_channels"] == [1, 2]
    for direction, patch in (
        ("input", audio_patch(STEREO_FORMAT, MONO_FORMAT)),
        ("output", audio_patch(MONO_FORMAT, STEREO_FORMAT)),
    ):
        with pytest.raises(ProtocolError) as rejected:
            negotiation(Capabilities()).negotiate({}, "CREATED", patch)
        assert rejected.value.code == "not_applicable"
        assert rejected.value.param == f"session.audio.{direction}.format.channels"


def test_unsupported_channel_counts_are_rejected():
    with pytest.raises(ProtocolError) as rejected:
        negotiation(STEREO_CAPABILITIES).negotiate(
            {}, "CREATED", audio_patch({**MONO_FORMAT, "channels": 3}, MONO_FORMAT)
        )
    assert rejected.value.param == "session.audio.input.format.channels"
    with pytest.raises(ProtocolError) as rejected:
        negotiation(STEREO_CAPABILITIES).negotiate(
            {}, "CREATED", audio_patch({**MONO_FORMAT, "channels": 0}, MONO_FORMAT)
        )
    assert rejected.value.param == "session.audio.input.format.channels"
    for input_channels, output_channels in (((2,), (1,)), ((1,), (1, 3))):
        with pytest.raises(ValueError):
            Capabilities(input_channels=input_channels, output_channels=output_channels)


def test_the_channel_count_is_frozen_once_open():
    session_negotiation = negotiation(STEREO_CAPABILITIES)
    config, _ = session_negotiation.negotiate(
        {}, "CREATED", audio_patch(STEREO_FORMAT, STEREO_FORMAT)
    )
    with pytest.raises(ProtocolError) as rejected:
        session_negotiation.negotiate(
            config, "OPEN", {"audio": {"input": {"format": {"channels": 1}}}}
        )
    assert rejected.value.code == "invalid_state"


async def drain(runtime: SessionRuntime) -> list[Envelope]:
    envelopes: list[Envelope] = []
    async with aclosing(runtime.outputs()) as outputs:
        while True:
            envelope = await asyncio.wait_for(anext(outputs), TEST_WAIT_TIMEOUT_SECONDS)
            envelopes.append(envelope)
            if isinstance(envelope.event, Drained):
                return envelopes
            else:
                pass


@pytest.mark.asyncio
@pytest.mark.parametrize("channels", [1, 2])
async def test_units_hold_one_native_unit_of_every_channel(channels: int):
    adapter = ScriptedAdapter()
    runtime = SessionRuntime(
        "test", STEREO_CAPABILITIES, lambda: adapter, RuntimeLimits()
    )
    runtime.start()
    try:
        input_format = STEREO_FORMAT if channels == 2 else MONO_FORMAT
        await runtime.update(audio_patch(input_format, input_format), "open")
        frame_bytes = 2 * channels
        interleaved = np.arange(
            int(UNIT_SAMPLES * 2.5) * channels, dtype="<i2"
        ).tobytes()
        await runtime.append(interleaved, 0, None, "append")
        await runtime.end("end")
        drained = (await drain(runtime))[-1].event
    finally:
        await asyncio.wait_for(runtime.close("client_closed"), 5)
    assert [unit.real_samples for unit in adapter.units] == [
        UNIT_SAMPLES,
        UNIT_SAMPLES,
        UNIT_SAMPLES // 2,
    ]
    assert [unit.start_sample for unit in adapter.units] == [
        0,
        UNIT_SAMPLES,
        2 * UNIT_SAMPLES,
    ]
    assert [len(unit.pcm) for unit in adapter.units] == [
        UNIT_SAMPLES * frame_bytes,
        UNIT_SAMPLES * frame_bytes,
        UNIT_SAMPLES // 2 * frame_bytes,
    ]
    assert b"".join(unit.pcm for unit in adapter.units) == interleaved
    assert drained.accepted_end_ms == 2.5 * NATIVE_UNIT_MS


@pytest.mark.asyncio
async def test_a_stereo_append_must_hold_whole_frames():
    adapter = ScriptedAdapter()
    runtime = SessionRuntime(
        "test", STEREO_CAPABILITIES, lambda: adapter, RuntimeLimits()
    )
    runtime.start()
    try:
        await runtime.update(audio_patch(STEREO_FORMAT, STEREO_FORMAT), "open")
        with pytest.raises(ProtocolError):
            await runtime.append(b"\1\0", 0, None, "append")
    finally:
        await asyncio.wait_for(runtime.close("client_closed"), 5)


@pytest.mark.asyncio
@pytest.mark.parametrize(("channels", "chunk_format"), [(1, PCM16), (2, PCM16_STEREO)])
async def test_the_coordinator_adapter_names_the_negotiated_layout(
    channels: int, chunk_format: str
):
    coordinator = RecordingCoordinator()
    adapter = CoordinatorAdapter(
        Client(coordinator),
        request_builder=lambda config: OmniRequest(inputs=None),
        output_converter=lambda output: [],
        atomic_consumption=True,
    )
    input_format = STEREO_FORMAT if channels == 2 else MONO_FORMAT

    async def discard(event, unit=None) -> None:
        pass

    await adapter.open("s", {"audio": {"input": {"format": input_format}}}, discard)
    try:
        pcm = bytes(UNIT_SAMPLES * 2 * channels)
        await asyncio.wait_for(
            adapter.process(Unit(0, 0, pcm, UNIT_SAMPLES)), TEST_WAIT_TIMEOUT_SECONDS
        )
    finally:
        await adapter.close()
    (chunk,) = coordinator.appended
    assert chunk.format == chunk_format
    assert chunk.payload == pcm
    assert chunk.duration_ms == NATIVE_UNIT_MS


def test_interleaved_pcm16_deinterleaves_and_interleaves_losslessly():
    left = np.arange(-UNIT_SAMPLES, UNIT_SAMPLES, 2, dtype="<i2")
    right = -left
    interleaved = np.stack([left, right], axis=1).astype("<i2").tobytes()
    channels = np.frombuffer(interleaved, "<i2").reshape(-1, 2)
    assert np.array_equal(channels[:, 0], left)
    assert np.array_equal(channels[:, 1], right)
    assert channels.astype("<i2").tobytes() == interleaved


def test_paced_splits_never_cut_a_stereo_frame():
    frame_count = 4801
    payload = np.arange(frame_count * 2, dtype="<i2").tobytes()
    output = OutputChunk(
        session_identity=SessionIdentity("s"),
        seq=0,
        input_seq=0,
        modality="audio",
        t_start_ms=0.0,
        duration_ms=frame_count * 1000 / 48_000,
        payload=payload,
        format=PCM16_STEREO,
    )
    for head_ms in (0.03, 1.0, 7.77, 33.3, 99.99):
        split = split_audio(output, len(payload), head_ms)
        assert split is not None
        (head, _), (tail, _) = split
        assert len(head.payload) % 4 == 0
        assert head.payload + tail.payload == payload
    assert split_audio(output, len(payload), 0.01) is None
