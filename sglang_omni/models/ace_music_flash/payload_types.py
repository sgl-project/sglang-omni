# SPDX-License-Identifier: Apache-2.0
"""Cross-stage state for ACE Music generation."""

from dataclasses import dataclass

from sglang_omni.scheduling.pipeline_state import DeclarativeStateBase, wire


@dataclass
class AceMusicFlashState(DeclarativeStateBase):
    condition_json: str = wire("")
    music_tokens: list[int] = wire(default_factory=list, codec="list")
    seed: int | None = wire(None)


__all__ = ["AceMusicFlashState"]
