# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from sglang_omni.config.schema import StageConfig
from sglang_omni.proto.streams import SessionPorts


class ChunkRendererStageConfig(StageConfig):
    """The stage of a model that renders a reply's picture behind the speech video session; its ports follow from its own options."""

    def session_ports(self) -> SessionPorts:
        raise NotImplementedError
