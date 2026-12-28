# SPDX-License-Identifier: Apache-2.0
"""The voice variant of LLaVA-OneVision-2.5: its session stages as one node of a cascade that recognizes speech, decides when the model looks and speaks, and speaks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

from pydantic import Field, model_validator

from sglang_omni.config.schema import EngineArgs, StageConfig
from sglang_omni.config.session_audio import StageGroup
from sglang_omni.models.llava_onevision2_5.config import (
    LlavaOnevision25SessionPipelineConfig,
)
from sglang_omni.models.llava_onevision2_5.constants import (
    ARCHITECTURE,
    DEFAULT_CONTEXT_LENGTH,
    PREPROCESSING_STAGE,
    THINKER_STAGE,
    VISION_ENCODER_STAGE,
)
from sglang_omni.models.llava_onevision2_5.voice_config import (
    INPUT_ENDED,
    VoiceConfig,
    VoiceSpeakerConfig,
)
from sglang_omni.models.llava_onevision2_5.voice_routes import (
    VoiceNodes,
    check_voice_routes,
)
from sglang_omni.models.streaming_cascade import session as cascade_session
from sglang_omni.models.streaming_cascade.base import ComponentConfig, control_chunk
from sglang_omni.models.streaming_cascade.config import (
    ComponentGraphConfig,
    StreamingCascadePipelineConfig,
)
from sglang_omni.models.streaming_cascade.running_transcript import (
    RunningTranscriptConfig,
)
from sglang_omni.models.turn_detection.node import TURN_DETECTION_STAGE
from sglang_omni.models.vad.node import VAD_STAGE
from sglang_omni.proto.request import StagePayload
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import PCM16
from sglang_omni.scheduling.session import (
    DEFAULT_MAX_CONCURRENCY,
    SessionContext,
    SessionScheduler,
)

CASCADE_FACTORY = "sglang_omni.models.streaming_cascade.session.create_scheduler"
VOICE_CASCADE_FACTORY = (
    "sglang_omni.models.llava_onevision2_5.voice_pipeline.create_cascade_scheduler"
)
MODEL_STAGES = (PREPROCESSING_STAGE, VISION_ENCODER_STAGE, THINKER_STAGE)


class VoiceHooks(cascade_session.ComponentHooks):
    """The stage of the voice component. Of the audio it passes on only that it has ended, and as a control: a component that is given the end itself takes nothing after it, and the last question is still to come then."""

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        if chunk.format != PCM16:
            return super().append(chunk, payload, context)
        elif chunk.eos:
            ending = control_chunk(INPUT_ENDED, chunk.t_start_ms)
            return super().append(ending, payload, context)
        else:
            payload.data = {"accepted": True}
            return payload


def create_cascade_scheduler(
    name: str, settings: dict[str, object], timeout_s: float, max_open_sessions: int
) -> SessionScheduler:
    """The factory of every component stage; importing this module registers the two voice kinds first, which a spawned stage process would not know otherwise."""
    graph = ComponentGraphConfig.model_validate(settings)
    if isinstance(graph.node(name).component, VoiceConfig):
        return SessionScheduler(
            VoiceHooks(name, graph, timeout_s),
            max_open_sessions=max_open_sessions,
            max_concurrency=DEFAULT_MAX_CONCURRENCY,
        )
    else:
        return cascade_session.create_scheduler(
            name, settings, timeout_s, max_open_sessions
        )


class LlavaOnevision25VoicePipelineConfig(
    StreamingCascadePipelineConfig, LlavaOnevision25SessionPipelineConfig
):
    """A cascade by its graph and its server, and the session variant by the options and the engine of its model."""

    architecture: ClassVar[str] = ARCHITECTURE
    realtime_deployment_factory: ClassVar[str] = (
        "sglang_omni.models.llava_onevision2_5.voice_realtime.build_voice_deployment"
    )
    stage_groups: ClassVar[tuple[StageGroup, ...]] = (
        *StreamingCascadePipelineConfig.stage_groups,
        StageGroup(
            lambda: LlavaOnevision25SessionPipelineConfig.model_fields[
                "stages"
            ].get_default(call_default_factory=True),
            None,
            None,
        ),
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        **StreamingCascadePipelineConfig.stage_config_types,
        **LlavaOnevision25SessionPipelineConfig.stage_config_types,
    }
    max_sessions: int = Field(default=2, ge=1)
    "Conversations open at the same time; the engine must hold all of them at their largest."

    @model_validator(mode="after")
    def use_voice_cascade_factory(self) -> LlavaOnevision25VoicePipelineConfig:
        self.stages = [
            (
                stage.model_copy(update={"factory_path": VOICE_CASCADE_FACTORY})
                if stage.factory_path == CASCADE_FACTORY
                else stage
            )
            for stage in self.stages
        ]
        return self

    @model_validator(mode="after")
    def check_routes(self) -> LlavaOnevision25VoicePipelineConfig:
        components = self.component_graph()
        voice_name = self.node_of_kind(components, VoiceConfig)
        detector_names = [
            name
            for name, node in self.session_nodes.items()
            if node.stages == [TURN_DETECTION_STAGE]
        ]
        has_vad = any(
            VAD_STAGE in (node.stages or ()) for node in self.session_nodes.values()
        )
        if len(detector_names) == 1 and not has_vad:
            pass
        else:
            raise ValueError(
                f"a voice session of LLaVA-OneVision-2.5 needs one node with the stage {TURN_DETECTION_STAGE}, and none with {VAD_STAGE}, because only the former sends the audio, the ends of speech and the commits in one order"
            )
        recognizer_names = components.transcript_sources(voice_name)
        if len(recognizer_names) == 1:
            pass
        else:
            raise ValueError(
                f"node {voice_name!r} must read the transcripts of one recognizer, or every question is answered more than once, not those of {', '.join(recognizer_names)}"
            )
        recognizer = components.node(recognizer_names[0]).component
        if isinstance(recognizer, RunningTranscriptConfig):
            raise ValueError(
                f"node {recognizer_names[0]!r} cannot be a {recognizer.kind}: it sends one transcript for utterances that end close together, and {voice_name!r} would wait for the others"
            )
        else:
            pass
        [model_name] = [
            name
            for name, node in self.session_nodes.items()
            if tuple(node.stages or ()) == MODEL_STAGES
        ]
        check_voice_routes(
            self.session_graph(),
            VoiceNodes(
                detector=detector_names[0],
                recognizer=recognizer_names[0],
                voice=voice_name,
                model=model_name,
                speaker=self.node_of_kind(components, VoiceSpeakerConfig),
            ),
        )
        return self

    def node_of_kind(
        self, components: ComponentGraphConfig, kind: type[ComponentConfig]
    ) -> str:
        names = [
            node.name for node in components.nodes if isinstance(node.component, kind)
        ]
        if len(names) == 1:
            return names[0]
        else:
            raise ValueError(
                f"session_nodes needs one node of the kind {kind.model_fields['kind'].default}, not {len(names)}"
            )

    @property
    def is_proactive(self) -> bool:
        components = self.component_graph()
        return components.node(
            self.node_of_kind(components, VoiceConfig)
        ).component.is_proactive

    def component_graph(self) -> ComponentGraphConfig:
        """The declared components, with the limits of the model for the one that has to keep within them."""
        if not any(
            tuple(node.stages or ()) == MODEL_STAGES
            for node in self.session_nodes.values()
        ):
            raise ValueError(
                f"session_nodes needs a node for the model, with the stages {', '.join(MODEL_STAGES)}"
            )
        else:
            pass
        settings = (self.stage_named(THINKER_STAGE).engine or EngineArgs()).overrides()
        context_length = settings.get("context_length") or DEFAULT_CONTEXT_LENGTH
        limits = {
            "context_length": context_length,
            "max_answers_per_session": self.max_answers_per_session,
        }
        graph = super().component_graph()
        voice_names = [
            node.name for node in graph.nodes if isinstance(node.component, VoiceConfig)
        ]
        for name in voice_names:
            declared = sorted(limits.keys() & self.session_nodes[name].options.keys())
            if declared:
                raise ValueError(
                    f"node {name!r} cannot set {', '.join(declared)}: the limits come from the model, as {THINKER_STAGE}.engine.context_length and max_answers_per_session"
                )
            else:
                pass
        return graph.apply({"nodes": dict.fromkeys(voice_names, limits)})

    def stage_factory_kwargs(self, stage_name: str) -> Mapping[str, object]:
        if stage_name in MODEL_STAGES:
            return LlavaOnevision25SessionPipelineConfig.stage_factory_kwargs(
                self, stage_name
            )
        else:
            return super().stage_factory_kwargs(stage_name)
