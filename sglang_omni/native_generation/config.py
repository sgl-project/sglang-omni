# SPDX-License-Identifier: Apache-2.0
"""Configuration of a model that native SGLang multimodal_gen serves."""

from collections.abc import Mapping

from sglang_omni.config.runtime import (
    merge_stage_factory_kwargs,
    resolve_stage_factory_kwargs,
    resolve_stage_typed_kwargs,
)
from sglang_omni.config.schema import FactoryArgs, PipelineConfig, StageConfig
from sglang_omni.native_generation import GENERATION_FACTORY_PATH, ROUTE_PREFIXES


class NativeGenerationPipelineConfig(PipelineConfig):
    model_path: str
    stages: list[StageConfig] = [
        StageConfig(
            name="generation",
            process="generation",
            factory_path=GENERATION_FACTORY_PATH,
            allow_child_processes=True,
            factory=FactoryArgs(),
            gpu=0,
            terminal=True,
            # The stage serves native SGLang's media routes from its own process.
            http_routes=list(ROUTE_PREFIXES),
        )
    ]


def native_generation_metrics_enabled(pipeline_config: PipelineConfig) -> bool:
    """Check the effective diffusion settings before the stage workers start."""
    for stage in pipeline_config.stages:
        if stage.factory_path != GENERATION_FACTORY_PATH:
            continue
        else:
            pass
        kwargs = merge_stage_factory_kwargs(
            resolve_stage_factory_kwargs(stage, pipeline_config),
            resolve_stage_typed_kwargs(stage),
        )
        overrides = kwargs.get("server_args_overrides")
        if isinstance(overrides, Mapping) and overrides.get("enable_metrics"):
            return True
        else:
            pass
    return False
