# SPDX-License-Identifier: Apache-2.0
"""The model registry imports with this package present and maps its architecture to the offline pipeline."""

from sglang_omni.models.magenta_rt3.config import MagentaRT3PipelineConfig
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.utils.hf import MAGENTA_RT3_ARCHITECTURE


def test_registry_maps_the_architecture_to_the_offline_pipeline():
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config(MAGENTA_RT3_ARCHITECTURE)
        is MagentaRT3PipelineConfig
    )
