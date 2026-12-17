# SPDX-License-Identifier: Apache-2.0
"""Speech translation with ordered subtitle windows."""

from typing import ClassVar

from sglang_omni.config.schema import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.models.index_translate.config import echo_checkpoint, kv_pool_defaults
from sglang_omni.platforms import current_platform

PACKAGE = "sglang_omni.models.index_translate"


class IndexEchoS2TTPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "IndexEchoS2TT"
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "translate": EngineStageConfig
    }

    @classmethod
    def process_local_edges(cls) -> frozenset[tuple[str, str]]:
        return frozenset({("translate", "subtitles")})

    stages: list[StageConfig] = [
        StageConfig(
            name="windows",
            process="translate",
            factory_path=f"{PACKAGE}.subtitles.create_windows",
            next=["translate", "subtitles"],
            route_fn=f"{PACKAGE}.subtitles.next_window",
        ),
        EngineStageConfig(
            name="translate",
            process="translate",
            factory_path=f"{PACKAGE}.stages.create_executor",
            factory=FactoryArgs(dtype="bfloat16"),
            engine=EngineArgs(max_running_requests=16, context_length=8192),
            gpu=0,
            stream_to=["subtitles"],
            stream_done_to_fn=f"{PACKAGE}.subtitles.stream_done_targets",
            next=["translate", "subtitles"],
            route_fn=f"{PACKAGE}.subtitles.next_window",
        ),
        StageConfig(
            name="subtitles",
            process="translate",
            factory_path=f"{PACKAGE}.subtitles.create_subtitles",
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, object]:
        if stage_name in ("windows", "translate"):
            return {
                "model_path": str(echo_checkpoint(self)),
                **kv_pool_defaults(self.stage_named(stage_name), 131072),
            }
        else:
            return {}

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        defaults = super().resolved_stage_env_defaults(stage_name)
        if stage_name == "translate" and current_platform.is_cuda():
            defaults.setdefault("SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND", "1")
        else:
            pass
        return defaults

    def supports_audio_translation(self) -> bool:
        return True


EntryClass = IndexEchoS2TTPipelineConfig
