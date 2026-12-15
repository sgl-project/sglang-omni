# SPDX-License-Identifier: Apache-2.0
"""Architecture names and checkpoint view directories for Index-Translate."""

from __future__ import annotations

ECHO_ARCH = "IndexEchoForConditionalGeneration"
ECHO_ARCH_ALIASES = ("index_echo_s2tt",)
OMNI_PIPELINE_ARCH = "IndexOmniForConditionalGeneration"
OMNI_PIPELINE_ARCH_ALIASES = ("index_translate_omni", "index_omni_split")
OMNI_DENSE_THINKER_ARCH = "IndexOmniThinkerForCausalLM"
OMNI_MOE_THINKER_ARCH = "IndexOmniMoeThinkerForCausalLM"
S2ST_ARCH = "IndexEchoS2ST"
S2ST_ARCH_ALIASES = ("index_s2st", "index_echo_s2st")
ECHO_VIEW_DIRNAME = "sglang_view"
OMNI_VIEW_DIRNAME = "sglang_split_view"
DEFAULT_OMNI_CONTEXT_LENGTH = 4096
DEFAULT_MAX_S2ST_AUDIO_BYTES = 64 * 1024 * 1024
MULTIMODAL_ARCHITECTURES = (
    ECHO_ARCH,
    OMNI_DENSE_THINKER_ARCH,
    OMNI_MOE_THINKER_ARCH,
)

__all__ = [
    "ECHO_ARCH",
    "ECHO_ARCH_ALIASES",
    "ECHO_VIEW_DIRNAME",
    "DEFAULT_MAX_S2ST_AUDIO_BYTES",
    "DEFAULT_OMNI_CONTEXT_LENGTH",
    "MULTIMODAL_ARCHITECTURES",
    "OMNI_DENSE_THINKER_ARCH",
    "OMNI_MOE_THINKER_ARCH",
    "OMNI_PIPELINE_ARCH",
    "OMNI_PIPELINE_ARCH_ALIASES",
    "OMNI_VIEW_DIRNAME",
    "S2ST_ARCH",
    "S2ST_ARCH_ALIASES",
]
