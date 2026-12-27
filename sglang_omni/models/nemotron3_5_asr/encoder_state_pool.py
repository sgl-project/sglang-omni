# SPDX-License-Identifier: Apache-2.0
"""Device lifecycle for Nemotron streaming encoder slots."""

import torch

from sglang_omni.audio.encoder_state_pool import (
    EncoderPoolLayout,
    EncoderStatePool,
    EncoderStateSlot,
)
from sglang_omni.utils.device import has_device_streams

__all__ = ["EncoderPoolLayout", "EncoderStateSlot", "NemotronEncoderStatePool"]


class NemotronEncoderStatePool(EncoderStatePool):
    def close(self) -> None:
        if has_device_streams(self.layout.device):
            torch.get_device_module(self.layout.device).synchronize(self.layout.device)
        else:
            pass
        super().close()
