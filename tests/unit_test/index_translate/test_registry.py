# SPDX-License-Identifier: Apache-2.0
"""Pipeline registry registration for the Index-Translate family."""

from __future__ import annotations

from sglang_omni.models.index_translate.config import (
    IndexEchoPipelineConfig,
    IndexOmniPipelineConfig,
    IndexS2STPipelineConfig,
)
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY


def test_family_architectures_resolve_to_their_pipeline_configs() -> None:
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config("IndexEchoForConditionalGeneration")
        is IndexEchoPipelineConfig
    )
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config("IndexOmniForConditionalGeneration")
        is IndexOmniPipelineConfig
    )
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config("IndexEchoS2ST") is IndexS2STPipelineConfig
    )


def test_family_config_classes_resolve_by_name() -> None:
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config_cls_by_name("IndexEchoPipelineConfig")
        is IndexEchoPipelineConfig
    )
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config_cls_by_name("IndexOmniPipelineConfig")
        is IndexOmniPipelineConfig
    )
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config_cls_by_name("IndexS2STPipelineConfig")
        is IndexS2STPipelineConfig
    )
