# SPDX-License-Identifier: Apache-2.0
"""A turn-based Fish audio dialog and speaker, paced by the realtime Session graph."""

from dataclasses import replace
from typing import ClassVar, Literal

from pydantic import Field, StrictBool, model_validator

from sglang_omni.config.schema import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.config.session_audio import StageGroup
from sglang_omni.models.fish_realtime.atd_node import (
    FISH_ATD_PORTS,
    FishAtdStageConfig,
    fish_atd_stage,
)
from sglang_omni.models.streaming_cascade import session as cascade_session
from sglang_omni.models.streaming_cascade.base import (
    ComponentConfig,
    probe_openai_service,
)
from sglang_omni.models.streaming_cascade.components import COMPONENTS
from sglang_omni.models.streaming_cascade.config import StreamingCascadePipelineConfig
from sglang_omni.proto.streams import (
    PCM16,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    TEXT_DELTA,
    TRUNCATE,
    SessionPorts,
)
from sglang_omni.scheduling.session import SessionScheduler

CASCADE_FACTORY = "sglang_omni.models.streaming_cascade.session.create_scheduler"
FISH_CASCADE_FACTORY = (
    "sglang_omni.models.fish_realtime.config.create_cascade_scheduler"
)


class FishDialogConfig(ComponentConfig):
    """OpenAI-compatible base_url includes the API prefix, typically /v1."""

    session_fields: ClassVar[frozenset[str]] = frozenset(
        {"system_prompt", "temperature", "max_tokens"}
    )

    kind: Literal["fish_audio_dialog"] = "fish_audio_dialog"
    base_url: str = Field(pattern=r"^https?://[^/]+")
    model: str = Field(min_length=1)
    api_key_env: str = "FISH_THINKER_API_KEY"
    system_prompt: str = "Answer the caller concisely in their language."
    temperature: float = Field(default=0.6, ge=0, le=2)
    max_tokens: int = Field(default=2048, ge=1, le=2048)
    max_utterance_seconds: int = Field(default=60, ge=1, le=120)
    max_history_turns: int = Field(default=4, ge=1, le=16)
    lookback_ms: int = Field(default=960, ge=320, le=3200)
    # note (wenyao): ATD never starts its silence timeout after an idle backchannel.
    backchannel_silence_chunks: int = Field(default=6, ge=1, le=64)


# note (zhaochenyang20): the pipeline config registry imports this module in the server process, and each spawned cascade stage process imports it through FISH_CASCADE_FACTORY, so the kind exists wherever a Fish graph is parsed.
COMPONENTS.register(
    FishDialogConfig,
    "sglang_omni.models.fish_realtime.dialog.FishDialog",
    consumes=frozenset({PCM16, SESSION_CONTROL, SESSION_CONTROL_INTERNAL}),
    produces=frozenset({TEXT_DELTA, SESSION_CONTROL, SESSION_CONTROL_INTERNAL}),
    opens_turns=True,
    probe=probe_openai_service,
)


def create_cascade_scheduler(
    name: str, settings: dict[str, object], timeout_s: float, max_open_sessions: int
) -> SessionScheduler:
    """The cascade stage factory of a Fish Session; importing this module registers the Fish dialog kind first."""
    return cascade_session.create_scheduler(
        name, settings, timeout_s, max_open_sessions
    )


class FishRealtimePipelineConfig(StreamingCascadePipelineConfig):
    architecture: ClassVar[str] = "FishRealtime1TurnBased"
    is_realtime_only: ClassVar[bool] = True
    max_sessions: Literal[1] = 1
    stage_groups: ClassVar[tuple[StageGroup, ...]] = (
        StageGroup(lambda: [fish_atd_stage()], None, FISH_ATD_PORTS),
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "fish_atd": FishAtdStageConfig,
    }

    @model_validator(mode="after")
    def use_fish_cascade_factory(self) -> "FishRealtimePipelineConfig":
        """Start cascade stages from this module, which a spawned stage process would not import otherwise."""
        self.stages = [
            (
                stage.model_copy(update={"factory_path": FISH_CASCADE_FACTORY})
                if stage.factory_path == CASCADE_FACTORY
                else stage
            )
            for stage in self.stages
        ]
        return self

    def session_ports(self) -> SessionPorts:
        ports = super().session_ports()
        return replace(
            ports,
            controls=ports.controls - {TRUNCATE},
            hot_settings=ports.hot_settings & {"turn_detection"},
        )


class FishThinkerFactoryArgs(FactoryArgs):
    enable_thinking: StrictBool | None = None
    atd_path: str | None = None
    trust_checkpoint_code: StrictBool = False


class FishThinkerStageConfig(EngineStageConfig):
    factory: FishThinkerFactoryArgs = Field(default_factory=FishThinkerFactoryArgs)


class FishThinkerPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "FishRealtime1Thinker"
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "thinker": FishThinkerStageConfig,
    }
    stages: list[StageConfig] = [
        FishThinkerStageConfig(
            name="thinker",
            process="thinker",
            gpu=0,
            terminal=True,
            allow_child_processes=True,
            factory_path="sglang_omni.models.fish_realtime.engine.create_scheduler",
        )
    ]


EntryClass = FishRealtimePipelineConfig
Variants = {"thinker": FishThinkerPipelineConfig}
