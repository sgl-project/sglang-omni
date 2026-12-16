# SPDX-License-Identifier: Apache-2.0
from collections.abc import Mapping
from typing import ClassVar

from pydantic import Field

from sglang_omni.config.schema import SessionNodeConfig, StageConfig
from sglang_omni.models.avtr.node import (
    AVTR_STAGE,
    AvtrFactoryArgs,
    AvtrStageConfig,
    avtr_stage,
)
from sglang_omni.models.personaplex.architecture import SAMPLE_RATE
from sglang_omni.models.personaplex.config import (
    CODE2WAV_STAGE,
    LM_STAGE,
    MIMI_ENCODE_STAGE,
    PREPROCESSING_STAGE,
    PersonaPlexSessionPipelineConfig,
    personaplex_session_stages_factory,
)
from sglang_omni.models.personaplex.session_hooks import PERSONAPLEX_REPLY
from sglang_omni.models.speech_video_common.formats import JPEG_FRAME
from sglang_omni.proto.session import GRAPH_INPUT
from sglang_omni.proto.streams import PCM16, PluginPort

SPEECH_NODE = "speech"
SPEECH_VIDEO_NODE = "speech_video"


def avtr_personaplex_stages_factory() -> list[StageConfig]:
    stage = avtr_stage()
    stage.factory = AvtrFactoryArgs(
        speech_sample_rate_hz=SAMPLE_RATE, input_sample_rate_hz=SAMPLE_RATE
    )
    return [*personaplex_session_stages_factory(), stage]


class AvtrPersonaPlexPipelineConfig(PersonaPlexSessionPipelineConfig):
    """Full-duplex PersonaPlex sessions with an AVTR-1 avatar that speaks with the model's voice and listens to the user."""

    architecture: ClassVar[str] = "AvtrForPersonaPlex"
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        **PersonaPlexSessionPipelineConfig.stage_config_types,
        AVTR_STAGE: AvtrStageConfig,
    }

    stages: list[StageConfig] = Field(default_factory=avtr_personaplex_stages_factory)
    session_nodes: dict[str, SessionNodeConfig] = Field(
        default_factory=lambda: {
            SPEECH_NODE: SessionNodeConfig(
                stages=[
                    PREPROCESSING_STAGE,
                    MIMI_ENCODE_STAGE,
                    LM_STAGE,
                    CODE2WAV_STAGE,
                ],
                inputs=[GRAPH_INPUT],
            ),
            SPEECH_VIDEO_NODE: SessionNodeConfig(
                stages=[AVTR_STAGE],
                inputs=[
                    f"{GRAPH_INPUT}:{PCM16}",
                    f"{SPEECH_NODE}:{PERSONAPLEX_REPLY}",
                ],
            ),
        }
    )
    session_publish: dict[str, list[str]] = Field(
        default_factory=lambda: {
            SPEECH_NODE: [PERSONAPLEX_REPLY],
            SPEECH_VIDEO_NODE: [JPEG_FRAME],
        }
    )

    def plugin_output_ports(self) -> tuple[PluginPort, ...]:
        return self.stage_named(AVTR_STAGE).session_ports().plugin_output

    def stage_factory_kwargs(self, stage_name: str) -> Mapping[str, object]:
        kwargs = super().stage_factory_kwargs(stage_name)
        if stage_name == AVTR_STAGE:
            return {
                **kwargs,
                "max_output_lead_ms": self.max_output_lead_ms,
                "timed_speech_format": PERSONAPLEX_REPLY,
            }
        else:
            return kwargs


EntryClass = AvtrPersonaPlexPipelineConfig
