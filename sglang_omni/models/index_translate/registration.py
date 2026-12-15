# SPDX-License-Identifier: Apache-2.0
"""SGLang-side multimodal registration for Index-Translate architectures."""

from __future__ import annotations

from sglang_omni.models.index_translate.constants import MULTIMODAL_ARCHITECTURES


def register_multimodal_architectures() -> None:
    """Mark the custom architectures as multimodal before ModelConfig is built."""
    from sglang.srt.configs import model_config

    for architecture in MULTIMODAL_ARCHITECTURES:
        if architecture not in model_config.multimodal_model_archs:
            model_config.multimodal_model_archs.append(architecture)
        else:
            pass


__all__ = ["register_multimodal_architectures"]
