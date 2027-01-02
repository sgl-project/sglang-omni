# SPDX-License-Identifier: Apache-2.0
"""Mimi's one-frame streaming encode for one session at a time, replayed through a device graph."""

from __future__ import annotations

import logging
import time

import torch

from sglang_omni.models.personaplex.architecture import SAMPLES_PER_FRAME
from sglang_omni.models.personaplex.components.mimi import MimiCodec
from sglang_omni.models.personaplex.mimi_decode_graph import GRAPH_WARMUP_STEPS
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import DeviceGraphBackend

logger = logging.getLogger(__name__)


class CapturedMimiEncoder:
    """An encoder state at fixed addresses and the graph that advances it by one frame."""

    def __init__(self, codec: MimiCodec, graph_backend: DeviceGraphBackend) -> None:
        device = codec.device
        device_module = torch.get_device_module(device)
        capture_stream = device_module.Stream(device=device)
        with torch.inference_mode(), device_module.device(device):
            capture_stream.wait_stream(device_module.current_stream(device))
            with device_module.stream(capture_stream):
                self.state = codec.init_encode_state(batch_size=1)
                self.input_waveform = torch.zeros(
                    1, 1, SAMPLES_PER_FRAME, device=device
                )
                for _ in range(GRAPH_WARMUP_STEPS):
                    codec.encode_step(self.input_waveform, self.state)
            with graph_backend.capture(
                stream=capture_stream, thread_local_errors=True
            ) as self.graph:
                self.output_codes = codec.encode_step(self.input_waveform, self.state)
            device_module.current_stream(device).wait_stream(capture_stream)
            self.state.reset()
            device_module.synchronize(device)

    @torch.inference_mode()
    def encode_frame(self, waveform_B1T: torch.Tensor) -> torch.Tensor:
        """One 80 ms frame → codes [1, 8, 1], valid until the next frame."""
        self.input_waveform.copy_(waveform_B1T)
        self.graph.replay()
        return self.output_codes


def capture_mimi_encoders(
    codec: MimiCodec, *, num_sessions: int
) -> list[CapturedMimiEncoder]:
    """One captured encoder per session that can be open, or none where the platform encodes eagerly."""
    graph_backend = (
        current_platform.get_device_graph_backend(codec.device)
        if current_platform.enable_mimi_encode_graph()
        else None
    )
    if graph_backend is None:
        logger.info(f"PersonaPlex Mimi session encode runs eager on {codec.device}")
        return []
    else:
        capture_started = time.perf_counter()
        encoders = [
            CapturedMimiEncoder(codec, graph_backend) for _ in range(num_sessions)
        ]
        logger.info(
            f"PersonaPlex Mimi encode graphs: {num_sessions} sessions in "
            f"{time.perf_counter() - capture_started:.1f}s"
        )
        return encoders


__all__ = ["CapturedMimiEncoder", "capture_mimi_encoders"]
