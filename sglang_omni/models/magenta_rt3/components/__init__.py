# SPDX-License-Identifier: Apache-2.0
"""Magenta RealTime 3 model components: the language model, its frame graphs, the SpectroStream codec and MusicCoCa."""

from sglang_omni.models.magenta_rt3.components.depthformer import (
    MagentaRT3LanguageModel,
    MagentaRT3StreamState,
)
from sglang_omni.models.magenta_rt3.components.frame_graph import MagentaRT3FrameRunner
from sglang_omni.models.magenta_rt3.components.musiccoca import (
    MusicCoCa,
    load_musiccoca,
)
from sglang_omni.models.magenta_rt3.components.spectrostream import (
    SpectroStreamCodec,
    load_spectrostream_codec,
)

__all__ = [
    "MagentaRT3FrameRunner",
    "MagentaRT3LanguageModel",
    "MagentaRT3StreamState",
    "MusicCoCa",
    "SpectroStreamCodec",
    "load_musiccoca",
    "load_spectrostream_codec",
]
