# SPDX-License-Identifier: Apache-2.0
"""Pipelines of Sophon-Realtime.

The model path is a Sophon-Realtime checkpoint whose config.json names its thinker, talker and voices subdirectories. The speech pipeline (default) takes speech and returns the reply's text and speech: the thinker streams every reply token to the talker, which starts speaking from the first token, and to decode when the client streams. The text pipeline is the thinker alone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from sglang_omni.config.schema import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.config.topology import compile_logical_processes
from sglang_omni.models.qwen3_tts.config import (
    Qwen3TTSPipelineConfig,
    Qwen3TTSStageFactoryKwargs,
)
from sglang_omni.models.sophon_realtime.duplex_config import SophonDuplexOptions
from sglang_omni.models.sophon_realtime.routing import DECODE, TALKER, THINKER, VOCODER
from sglang_omni.pipeline.replicas import expand_replica_stages
from sglang_omni.platforms import current_platform
from sglang_omni.utils.checkpoint import resolve_checkpoint

PACKAGE = "sglang_omni.models.sophon_realtime"
ARCHITECTURE = "SophonRealtimeForConditionalGeneration"
PREPROCESSING = "preprocessing"
THINKER_MAX_NEW_TOKENS = 240
THINKER_MAX_RUNNING_REQUESTS = 16
THINKER_CONTEXT_LENGTH = 16384
# Measured on Arc Pro B60: the talker's 23 ms decode step ends inside the pause, and the pause plus the thinker's step stays under the 80 ms codec frame.
XPU_SHARED_CARD_SPOKEN_DECODE_PAUSE_MS = 40.0


def checkpoint_subdirectory(model_path: str, config_key: str, default: str) -> str:
    """The subdirectory config.json names under config_key, in a local checkpoint or a downloaded Hub repo."""
    checkpoint = Path(resolve_checkpoint(model_path))
    config_path = checkpoint / "config.json"
    if config_path.is_file():
        subdirectory = json.loads(config_path.read_text()).get(config_key) or default
    else:
        subdirectory = default
    path = checkpoint / subdirectory
    return str(path) if path.is_dir() else str(checkpoint)


def vision_subdirectory(model_path: str) -> str | None:
    """The vision tower a checkpoint ships beside its thinker (vision/ with visual.safetensors), if any."""
    checkpoint = Path(resolve_checkpoint(model_path))
    config_path = checkpoint / "config.json"
    if config_path.is_file():
        subdirectory = (
            json.loads(config_path.read_text()).get("vision_subdir") or "vision"
        )
    else:
        subdirectory = "vision"
    path = checkpoint / subdirectory
    return str(path) if (path / "visual.safetensors").is_file() else None


def thinker_stage(*, speech: bool) -> EngineStageConfig:
    """The thinker; in the speech pipeline it hands its result to decode and streams its tokens on."""
    if speech:
        wiring = {
            "next": DECODE,
            "stream_to": [TALKER, DECODE],
            "stream_done_to_fn": f"{PACKAGE}.routing.thinker_stream_done_targets",
        }
    else:
        wiring = {"terminal": True}
    return EngineStageConfig(
        name=THINKER,
        process="thinker",
        factory_path=f"{PACKAGE}.stages.create_sophon_thinker_executor",
        factory=FactoryArgs(
            max_new_tokens=THINKER_MAX_NEW_TOKENS, speech_pipeline=speech
        ),
        engine=EngineArgs(
            max_running_requests=THINKER_MAX_RUNNING_REQUESTS,
            context_length=THINKER_CONTEXT_LENGTH,
        ),
        gpu=0,
        **wiring,
    )


class SophonRealtimeThinkerPipelineConfig(PipelineConfig):
    """The thinker alone: speech in, text out."""

    architecture: ClassVar[str] = ARCHITECTURE
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        THINKER: EngineStageConfig
    }
    model_path: str
    entry_stage: str = THINKER
    stages: list[StageConfig] = [thinker_stage(speech=False)]

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, str | None]:
        if stage_name == THINKER:
            return {
                "model_path": checkpoint_subdirectory(
                    self.model_path, "thinker_subdir", "thinker"
                ),
                "vision_path": vision_subdirectory(self.model_path),
            }
        else:
            return {}


class SophonRealtimeSpeechPipelineConfig(Qwen3TTSPipelineConfig):
    """Speech in, reply text and speech out, with the Flash talker on Qwen3-TTS; with --enable-realtime, also native full duplex on /v1/realtime."""

    architecture: ClassVar[str] = ARCHITECTURE
    requires_model_capabilities: ClassVar[bool] = False
    server_warmup_request_factory: ClassVar[str | None] = None
    realtime_deployment_factory: ClassVar[str | None] = (
        f"{PACKAGE}.duplex_deployment.build_realtime_deployment"
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        THINKER: EngineStageConfig,
        TALKER: EngineStageConfig,
    }
    model_path: str
    duplex: SophonDuplexOptions = Field(default_factory=SophonDuplexOptions)
    entry_stage: str = PREPROCESSING
    terminal_stages_fn: str | None = f"{PACKAGE}.routing.terminal_stages"
    stages: list[StageConfig] = [
        StageConfig(
            name=PREPROCESSING,
            process="thinker",
            factory_path=f"{PACKAGE}.routing.create_preprocessing_executor",
            next=[THINKER, TALKER],
            route_fn=f"{PACKAGE}.routing.preprocessing_next_stages",
            project_payload={
                TALKER: f"{PACKAGE}.routing.project_preprocessing_to_talker"
            },
        ),
        thinker_stage(speech=True),
        StageConfig(
            name=DECODE,
            process="thinker",
            factory_path=f"{PACKAGE}.stages.create_sophon_decode_executor",
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
        # The vocoder comes before the talker engine so its weights are resident when the KV pool is sized.
        StageConfig(
            name=VOCODER,
            process="talker",
            factory_path="sglang_omni.models.qwen3_tts.stages.create_vocoder_executor",
            factory=FactoryArgs(dtype="bfloat16"),
            gpu=0,
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
        EngineStageConfig(
            name=TALKER,
            process="talker",
            factory_path=f"{PACKAGE}.talker_stages.create_sophon_flash_talker_executor",
            factory=FactoryArgs(dtype="bfloat16"),
            gpu=0,
            next=VOCODER,
            stream_to=[VOCODER],
            can_accept_stream_before_payload=True,
        ),
    ]

    def preprocessing_in_own_process(self) -> bool:
        """The preprocessing stage is an identity stage, not the Qwen3-TTS prompt frontend."""
        return False

    def stage_factory_kwargs(self, stage_name: str) -> Qwen3TTSStageFactoryKwargs:
        if stage_name in (THINKER, DECODE):
            kwargs = {
                "model_path": checkpoint_subdirectory(
                    self.model_path, "thinker_subdir", "thinker"
                )
            }
            if stage_name == THINKER:
                kwargs["vision_path"] = vision_subdirectory(self.model_path)
            else:
                pass
            # Two processes on one Intel XPU run their kernels in turn, so a talker step that overlaps the thinker's takes 310 to 400 ms on Arc Pro B60 against 23 ms alone, and speech stalls until the reply is written.
            if stage_name == THINKER and current_platform.is_xpu():
                plan, stages = compile_logical_processes(self)
                stages, topology = expand_replica_stages(stages, plan)
                cards: dict[str, set[int]] = {THINKER: set(), TALKER: set()}
                for stage in stages:
                    logical_name = topology.logical_name(stage.name)
                    if logical_name in cards and stage.gpu is not None:
                        cards[logical_name].update(
                            [stage.gpu] if isinstance(stage.gpu, int) else stage.gpu
                        )
                    else:
                        pass
                if not cards[THINKER].isdisjoint(cards[TALKER]):
                    kwargs["spoken_decode_pause_ms"] = (
                        XPU_SHARED_CARD_SPOKEN_DECODE_PAUSE_MS
                    )
                else:
                    pass
            else:
                pass
            return kwargs
        elif stage_name == PREPROCESSING:
            return {}
        else:
            return {
                **super().stage_factory_kwargs(stage_name),
                "model_path": checkpoint_subdirectory(
                    self.model_path, "talker_subdir", "talker"
                ),
            }

    def requires_uploaded_voice_for_named_voice(self) -> bool:
        return False

    def supports_uploaded_voice_references(self) -> bool:
        return False


EntryClass = SophonRealtimeSpeechPipelineConfig

Variants = {
    "speech": SophonRealtimeSpeechPipelineConfig,
    "text": SophonRealtimeThinkerPipelineConfig,
    # note (BKtensor): imported only when a profile names it, so the Sophon Session kinds add nothing to other models' imports.
    "cascade": "sglang_omni.models.sophon_realtime.cascade:SophonRealtimeCascadePipelineConfig",
}
