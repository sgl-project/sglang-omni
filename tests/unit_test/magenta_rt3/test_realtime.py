# SPDX-License-Identifier: Apache-2.0
import asyncio
import base64
import io
import wave

import pytest

from sglang_omni.models.magenta_rt3.config import (
    INGEST_STAGE,
    MagentaRT3SessionPipelineConfig,
)
from sglang_omni.models.magenta_rt3.realtime import (
    MagentaRT3OutputConverter,
    MagentaRT3RealtimeAdapter,
    create_realtime_deployment,
)
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import CONFIGURE
from sglang_omni.serve.realtime.negotiation import SessionNegotiation
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    ResponseFinished,
    ResponseStarted,
)
from sglang_omni.serve.realtime.schema import AudioReference
from sglang_omni.serve.realtime.types import ProtocolError

MONO_AUDIO = {
    "input": {"format": {"type": "audio/pcm", "rate": 48_000}},
    "output": {"format": {"type": "audio/pcm", "rate": 48_000}},
}


class RecordingClient:
    def __init__(self) -> None:
        self.controls: list[tuple[TimedChunk, list[str] | None]] = []

    async def control_session(
        self, session_identity, event, *, stages=None, should_preempt=False
    ):
        self.controls.append((event, stages))


def test_capabilities_advertise_48_khz_mono_or_stereo_frames():
    deployment = create_realtime_deployment(
        RecordingClient(),
        MagentaRT3SessionPipelineConfig(model_path="model", max_sessions=2),
    )
    capabilities = deployment.capabilities
    assert (
        capabilities.input_sample_rate_hz
        == capabilities.output_sample_rate_hz
        == 48_000
    )
    assert capabilities.native_unit_ms == 40
    assert capabilities.output_modalities == ("audio",)
    assert capabilities.input_channels == capabilities.output_channels == (1, 2)
    assert capabilities.plugin_output_ports == ()
    assert capabilities.supports_sampling_updates
    assert capabilities.supports_instruction_updates
    assert capabilities.supports_reference_audio
    assert deployment.max_connections == 2


def test_negotiation_takes_model_controls_and_rejects_other_rates():
    deployment = create_realtime_deployment(
        RecordingClient(), MagentaRT3SessionPipelineConfig(model_path="model")
    )
    negotiation = SessionNegotiation(
        model="mrt3", capabilities=deployment.capabilities, limits=deployment.limits
    )
    config, _ = negotiation.negotiate(
        {},
        "CREATED",
        {"sglang": {"sampling": {"top_k": 40, "magenta_rt3": {"role": "bass"}}}},
    )
    opened, _ = negotiation.negotiate(
        config, "OPEN", {"sglang": {"sampling": {"magenta_rt3": {"role": "drums"}}}}
    )
    assert opened["sglang"]["sampling"] == {
        "top_k": 40,
        "magenta_rt3": {"role": "drums"},
    }
    with pytest.raises(ProtocolError):
        negotiation.negotiate(
            {},
            "CREATED",
            {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}},
        )
    with pytest.raises(ProtocolError):
        negotiation.negotiate(
            {}, "CREATED", {"sglang": {"sampling": {"magenta_rt3": {"role": "vocals"}}}}
        )


def test_adapter_enables_partial_audio_delivery():
    adapter = MagentaRT3RealtimeAdapter(RecordingClient())
    assert adapter.deliver_partial_audio


def test_update_sends_one_ordered_configure_to_ingest():
    client = RecordingClient()
    adapter = MagentaRT3RealtimeAdapter(client)
    adapter.session_identity = SessionIdentity("s")
    adapter.build_session_request(
        {"audio": MONO_AUDIO, "sglang": {"sampling": {"seed": 1}}}
    )
    asyncio.run(adapter.update_at_input({"sglang": {"sampling": {"seed": 1}}}, 0))
    assert client.controls == []
    asyncio.run(
        adapter.update_at_input({"sglang": {"sampling": {"seed": 2}}}, 100 * 1920 + 7)
    )
    ((event, stages),) = client.controls
    assert stages == [INGEST_STAGE]
    assert event.payload == {
        "type": CONFIGURE,
        "sampling": {"seed": 2},
        "instructions": None,
        "apply_from_sample": 100 * 1920,
    }


def test_invalid_updates_are_rejected_before_they_apply():
    client = RecordingClient()
    adapter = MagentaRT3RealtimeAdapter(client)
    adapter.session_identity = SessionIdentity("s")
    adapter.build_session_request(
        {"audio": MONO_AUDIO, "instructions": "warm jazz piano"}
    )
    with pytest.raises(ProtocolError) as rejected:
        asyncio.run(adapter.update_at_input({"sglang": {"sampling": {"top_k": 0}}}, 0))
    assert rejected.value.code == "invalid_request"
    with pytest.raises(ProtocolError):
        asyncio.run(
            adapter.update_at_input(
                {
                    "instructions": "techno",
                    "sglang": {"sampling": {"magenta_rt3": {"style_tokens": [1] * 12}}},
                },
                0,
            )
        )
    assert client.controls == []


def test_a_reference_recording_becomes_an_audio_style_prompt():
    adapter = MagentaRT3RealtimeAdapter(RecordingClient())
    reference = AudioReference(
        media_type="audio/wav", data=base64.b64encode(silent_wav()).decode()
    )
    request = adapter.build_session_request(
        {"audio": MONO_AUDIO, "sglang": {"reference_audio": reference}}
    )
    assert request.params["style_audio"] == reference.data
    with pytest.raises(ProtocolError):
        adapter.build_session_request(
            {
                "audio": MONO_AUDIO,
                "sglang": {
                    "reference_audio": reference,
                    "sampling": {"magenta_rt3": {"style_tokens": [1] * 12}},
                },
            }
        )


def silent_wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(48_000)
        writer.writeframes(bytes(48_000))
    return buffer.getvalue()


def test_the_reply_is_one_audio_response_per_input():
    converter = MagentaRT3OutputConverter()
    identity = SessionIdentity("s")

    def chunk(payload: bytes, eos: bool) -> OutputChunk:
        return OutputChunk(
            session_identity=identity,
            seq=0,
            input_seq=0,
            modality="audio",
            t_start_ms=0,
            duration_ms=40,
            payload=payload,
            format="pcm16",
            eos=eos,
        )

    first = converter(chunk(b"\x01\x00", False))
    last = converter(chunk(b"\x02\x00", True))
    assert [type(event) for event in first] == [ResponseStarted, AudioDelta]
    assert [type(event) for event in last] == [
        AudioDelta,
        AudioFinished,
        ResponseFinished,
    ]


def test_the_output_channel_count_rides_on_the_open_request_only():
    client = RecordingClient()
    adapter = MagentaRT3RealtimeAdapter(client)
    adapter.session_identity = SessionIdentity("s")
    stereo_audio = {
        direction: {"format": {"type": "audio/pcm", "rate": 48_000, "channels": 2}}
        for direction in ("input", "output")
    }
    mono_request = adapter.build_session_request({"audio": MONO_AUDIO})
    stereo_session = {"audio": stereo_audio, "sglang": {"sampling": {"seed": 1}}}
    stereo_request = adapter.build_session_request(stereo_session)
    assert mono_request.params["output_channels"] == 1
    assert stereo_request.params["output_channels"] == 2
    asyncio.run(adapter.update(stereo_session))
    assert client.controls == []


def test_negotiation_grants_stereo_in_and_out():
    deployment = create_realtime_deployment(
        RecordingClient(), MagentaRT3SessionPipelineConfig(model_path="model")
    )
    negotiation = SessionNegotiation(
        model="mrt3", capabilities=deployment.capabilities, limits=deployment.limits
    )
    stereo_format = {"type": "audio/pcm", "rate": 48_000, "channels": 2}
    config, granted = negotiation.negotiate(
        {},
        "CREATED",
        {
            "audio": {
                "input": {"format": stereo_format},
                "output": {"format": stereo_format},
            }
        },
    )
    assert granted["input_audio_format"] == granted["output_audio_format"]
    assert granted["output_audio_format"] == stereo_format
    assert granted["input_audio_channels"] == granted["output_audio_channels"]
    assert granted["output_audio_channels"] == [1, 2]
    assert config["audio"]["output"]["format"] == stereo_format
    with pytest.raises(ProtocolError):
        negotiation.negotiate(
            {},
            "CREATED",
            {"audio": {"input": {"format": {**stereo_format, "channels": 3}}}},
        )
