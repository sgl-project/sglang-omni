from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sglang_omni.scheduling.pipeline_state import DeclarativeStateBase, wire

if TYPE_CHECKING:
    import torch
else:
    pass

INPUT_SAMPLE_RATE = 16_000
OUTPUT_SAMPLE_RATE = 22_050
VOICECHAT_FORMAT = "voicechat"
# One frame between stages that are separate Session nodes, and how many frames the finished input has.
FRAME_FORMAT = "voicechat_frame"
INPUT_END_FORMAT = "voicechat_input_end"
TOOL_CALLS = "tool_calls"


@dataclass
class NemotronVoiceChatState(DeclarativeStateBase):
    # 16 kHZ mono audio
    waveform: torch.Tensor | None = wire(None, codec="typed_tensor")
    acoustic_frames: torch.Tensor | None = wire(None, codec="typed_tensor")
    num_frames: int = wire(0, codec="int")
    text_ids: list = wire(default_factory=list, codec="list")
    codes: torch.Tensor | None = wire(None, codec="typed_tensor")
