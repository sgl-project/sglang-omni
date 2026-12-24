# SPDX-License-Identifier: Apache-2.0
"""SherryOmni 1.0 native single-device pipeline."""

from typing import ClassVar

from pydantic import Field

from sglang_omni.config import PipelineConfig, StageConfig

PACKAGE = "sglang_omni.models.sherry_omni.stages"
ROUTES = "sglang_omni.models.qwen3_omni.request_builders"


def stages():
    return [
        StageConfig(
            name="thinker",
            process="thinker",
            gpu=0,
            gpu_memory_fraction=0.74,
            factory_path=f"{PACKAGE}.create_thinker",
            next=["decode", "talker_ar"],
            route_fn=f"{ROUTES}.resolve_thinker_stream_done_targets",
        ),
        StageConfig(
            name="decode",
            process="thinker",
            factory_path=f"{PACKAGE}.create_decode",
            terminal=True,
        ),
        StageConfig(
            name="talker_ar",
            process="speech",
            gpu=0,
            gpu_memory_fraction=0.09,
            factory_path=f"{PACKAGE}.create_talker",
            next="code2wav",
            stream_to=["code2wav"],
            project_payload={"code2wav": f"{ROUTES}.project_talker_to_code2wav"},
        ),
        StageConfig(
            name="code2wav",
            process="speech",
            gpu=0,
            gpu_memory_fraction=0.02,
            factory_path=f"{PACKAGE}.create_vocoder",
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]


class SherryOmniPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "SherryOmniForConditionalGeneration"
    model_path: str
    terminal_stages_fn: str | None = f"{ROUTES}.resolve_terminal_stages"
    stages: list[StageConfig] = Field(default_factory=stages)


EntryClass = SherryOmniPipelineConfig
