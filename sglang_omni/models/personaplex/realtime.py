# SPDX-License-Identifier: Apache-2.0
"""Serves PersonaPlex over /v1/realtime as a native full-duplex session."""

from __future__ import annotations

import sys

import numpy as np

from sglang_omni.client.client import Client
from sglang_omni.models.personaplex.architecture import SAMPLE_RATE, SAMPLES_PER_FRAME
from sglang_omni.models.personaplex.config import (
    PersonaPlexSessionPipelineConfig,
    PersonaPlexSessionSampling,
)
from sglang_omni.models.personaplex.prompts import packaged_voices
from sglang_omni.models.weight_loader import resolve_model_path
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
from sglang_omni.serve.realtime.types import MS_PER_SECOND, Capabilities, RuntimeLimits

# note (Zhiyuan Liang): Output units are 80 ms frames, so 2 s of quiet after the agent speaks is 25 units.
TURN_END_QUIET_FRAMES = 25
# note (Zhiyuan Liang): MIBURI's idle gate on the same Mimi audio, IDLE_MAX_AUDIO_NORM 0.5 over 3 frames, as a PCM16 RMS per frame: 0.5 / sqrt(3 * 1920) * 32768.
QUIET_FRAME_RMS = 216


def build_session_request(
    config: PersonaPlexSessionPipelineConfig, session: SessionConfiguration
) -> OmniRequest:
    """The deployment's voice, role prompt and sampling under the session's own;
    the request takes offline PersonaPlex params."""
    extension = session.get("sglang", {})
    params = {
        **config.sampling.model_dump(exclude_none=True),
        **extension.get("sampling", {}),
    }
    for name, value in (
        ("voice", extension.get("voice", config.voice)),
        ("instructions", session.get("instructions", config.instructions)),
    ):
        if value is not None:
            params[name] = value
        else:
            pass
    return OmniRequest(inputs=None, params=params)


class PersonaPlexOutputConverter:
    """Each spoken turn of the agent is one response: its audio every frame and the words it speaks as it speaks them, finished by 2 s of quiet after it has spoken or when the caller's input ends."""

    def __init__(self) -> None:
        self.response_id: str | None = None
        self.item_id: str | None = None
        self.response_number = 0
        self.text = ""
        self.audio = False
        self.has_spoken = False
        self.quiet_frames = 0

    def __call__(self, output: OutputChunk) -> list[OutputEvent]:
        value = output.payload
        events: list[OutputEvent] = []
        if value["text"] or value["pcm"]:
            if self.response_id is None:
                session_identity = output.session_identity
                self.response_id = (
                    f"{session_identity.id}-o{session_identity.open_index}"
                    f"-r{self.response_number}"
                )
                self.item_id = self.response_id + "-message"
                events.append(ResponseStarted(self.response_id))
            else:
                pass
            if value["text"]:
                self.text += value["text"]
                events.append(TextDelta(self.response_id, self.item_id, value["text"]))
            else:
                pass
            if value["pcm"]:
                self.audio = True
                events.append(AudioDelta(self.response_id, self.item_id, value["pcm"]))
                samples = np.frombuffer(value["pcm"], dtype="<i2").astype(np.float32)
                is_quiet = float(np.sqrt(np.mean(np.square(samples)))) < QUIET_FRAME_RMS
            else:
                is_quiet = True
            if value["text"]:
                self.has_spoken = True
                self.quiet_frames = 0
            elif not is_quiet:
                self.quiet_frames = 0
            elif self.has_spoken:
                self.quiet_frames += 1
            else:
                pass
        else:
            pass
        if output.eos:
            events.extend(self.finish("input_audio_ended"))
        elif self.quiet_frames == TURN_END_QUIET_FRAMES:
            # note (Zhiyuan Liang): The audio stream goes on in the next response, so the pause reason tells a client to keep playing what it has buffered.
            events.extend(self.finish("pause"))
        else:
            pass
        return events

    def finish(self, reason: str) -> list[OutputEvent]:
        if self.response_id is None:
            return []
        else:
            pass
        events: list[OutputEvent] = [
            TextFinished(self.response_id, self.item_id, self.text)
        ]
        if self.audio:
            events.append(AudioFinished(self.response_id, self.item_id))
        else:
            pass
        events.append(
            ResponseFinished(
                self.response_id,
                self.item_id,
                self.text,
                self.audio,
                "completed",
                reason,
            )
        )
        self.response_id = None
        self.response_number += 1
        self.text = ""
        self.audio = False
        self.has_spoken = False
        self.quiet_frames = 0
        return events


def create_realtime_deployment(
    client: Client, pipeline_config: PersonaPlexSessionPipelineConfig
) -> RealtimeDeployment:
    capabilities = Capabilities(
        input_sample_rate_hz=SAMPLE_RATE,
        output_sample_rate_hz=SAMPLE_RATE,
        output_modalities=("audio", "text"),
        native_unit_ms=SAMPLES_PER_FRAME * MS_PER_SECOND // SAMPLE_RATE,
        tail_policy="pad",
        sampling_parameters=tuple(PersonaPlexSessionSampling.model_fields),
        voices=packaged_voices(resolve_model_path(pipeline_config.model_path)),
        plugin_output_ports=pipeline_config.plugin_output_ports(),
    )

    def create_adapter() -> CoordinatorAdapter:
        return CoordinatorAdapter(
            client,
            request_builder=lambda session: build_session_request(
                pipeline_config, session
            ),
            output_converter=PersonaPlexOutputConverter(),
            input_sample_rate_hz=SAMPLE_RATE,
            atomic_consumption=True,
            plugin_output_ports=capabilities.plugin_output_ports,
        )

    return RealtimeDeployment(
        capabilities=capabilities,
        adapter_factory=create_adapter,
        limits=runtime_limits_for_pipeline(
            pipeline_config,
            # note (Zhiyuan Liang): An agent that never goes quiet never ends its response, so a response's text has no cap of its own; at one text token per frame, the LM context length bounds it.
            RuntimeLimits(max_history_chars=sys.maxsize),
        ),
        max_connections=pipeline_config.max_sessions,
    )


__all__ = [
    "QUIET_FRAME_RMS",
    "TURN_END_QUIET_FRAMES",
    "PersonaPlexOutputConverter",
    "build_session_request",
    "create_realtime_deployment",
]
