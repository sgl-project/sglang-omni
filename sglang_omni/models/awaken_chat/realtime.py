# SPDX-License-Identifier: Apache-2.0
"""Project each voiced run into one realtime response."""

from sglang_omni.client.client import Client
from sglang_omni.models.awaken_chat.config import (
    SAMPLE_RATE_HZ,
    AwakenChatPipelineConfig,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import OutputChunk
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import Capabilities

# note (wirybeaver): The checkpoint consumes five codec tokens per 200 ms unit.
FRAME_MS = 200


def session_request(config: SessionConfiguration) -> OmniRequest:
    return OmniRequest(
        inputs=None,
        params={
            "instructions": config.get("instructions", ""),
            "seed": config.get("sglang", {}).get("sampling", {}).get("seed"),
        },
    )


class AwakenOutputConverter:
    def __init__(self) -> None:
        self.response_id: str | None = None
        self.transcript: str = ""
        self.has_audio: bool = False

    def __call__(self, output: OutputChunk) -> list[OutputEvent]:
        frame = output.payload
        assert isinstance(frame, dict)
        text, pcm = frame["text"], frame["pcm"]
        events: list[OutputEvent] = []
        if self.response_id is None:
            if not (text or pcm):
                return []
            else:
                identity = output.session_identity
                self.response_id = f"{identity.id}-{identity.open_index}-{output.seq}"
                events.append(ResponseStarted(self.response_id))
        else:
            pass
        item_id = f"{self.response_id}-message"
        if text:
            self.transcript += text
            events.append(TextDelta(self.response_id, item_id, text))
        else:
            pass
        if pcm:
            self.has_audio = True
            events.append(AudioDelta(self.response_id, item_id, pcm))
        else:
            pass
        if frame["released"] or output.eos:
            events.append(TextFinished(self.response_id, item_id, self.transcript))
            if self.has_audio:
                events.append(AudioFinished(self.response_id, item_id))
            else:
                pass
            events.append(
                ResponseFinished(
                    self.response_id,
                    item_id,
                    self.transcript,
                    self.has_audio,
                    "completed",
                    "input_audio_ended" if output.eos else "end_of_turn",
                )
            )
            self.response_id = None
            self.transcript = ""
            self.has_audio = False
        else:
            pass
        return events


def create_realtime_deployment(
    client: Client, pipeline_config: AwakenChatPipelineConfig
) -> RealtimeDeployment:
    return RealtimeDeployment(
        capabilities=Capabilities(
            input_sample_rate_hz=SAMPLE_RATE_HZ,
            output_sample_rate_hz=SAMPLE_RATE_HZ,
            output_modalities=("audio", "text"),
            native_unit_ms=FRAME_MS,
            tail_policy="pad",
            sampling_parameters=("seed",),
        ),
        adapter_factory=lambda: CoordinatorAdapter(
            client,
            request_builder=session_request,
            output_converter=AwakenOutputConverter(),
            input_sample_rate_hz=SAMPLE_RATE_HZ,
            atomic_consumption=True,
        ),
        max_connections=pipeline_config.max_sessions,
        limits=runtime_limits_for_pipeline(pipeline_config),
    )
