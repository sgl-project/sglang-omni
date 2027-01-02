# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""The Magenta RealTime 3 frame step over chosen state rows, recorded as one device graph."""

from __future__ import annotations

import logging
import time

import torch

from sglang_omni.models.magenta_rt3.architecture import MASKED_TOKEN
from sglang_omni.models.magenta_rt3.components.depthformer import (
    MagentaRT3LanguageModel,
    MagentaRT3StreamState,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph

logger = logging.getLogger(__name__)

# Note (Junnan Li): Eager steps before the capture, so lazy library handles are created outside it.
GRAPH_WARMUP_STEPS = 2


class MagentaRT3FrameRunner:
    """Steps batch_size rows of one state in place, chosen per call; every other row is untouched.

    Every call steps exactly batch_size distinct rows directly against their live KV cache slots, so the kernels, and with them each row's result, do not depend on how many rows the caller needs.
    """

    def __init__(
        self,
        model: MagentaRT3LanguageModel,
        state: MagentaRT3StreamState,
        *,
        batch_size: int,
    ) -> None:
        state_rows = state.frame_index.shape[0]
        assert 0 < batch_size <= state_rows, (batch_size, state_rows)
        self.model = model
        self.state = state
        self.batch_size = batch_size
        device = state.frame_index.device
        self.row_indices = torch.arange(batch_size, device=device)
        self.audio_codes = torch.full(
            (batch_size, model.config.input_audio_codebooks),
            MASKED_TOKEN,
            dtype=torch.long,
            device=device,
        )
        self.depth_cache = model.allocate_depth_cache(batch_size)
        self.graph: ReplayableGraph | None = None
        self.output_codes = self.run_rows()
        graph_backend = current_platform.get_device_graph_backend(device)
        if graph_backend is None:
            pass
        else:
            device_module = torch.get_device_module(device)
            capture_stream = device_module.Stream(device=device)
            capture_started = time.perf_counter()
            with torch.inference_mode(), device_module.device(device):
                current_stream = device_module.current_stream(device)
                capture_stream.wait_stream(current_stream)
                with device_module.stream(capture_stream):
                    for _ in range(GRAPH_WARMUP_STEPS):
                        self.run_rows()
                with graph_backend.capture(
                    pool=graph_backend.graph_pool_handle(),
                    stream=capture_stream,
                    thread_local_errors=True,
                ) as graph:
                    self.output_codes = self.run_rows()
                self.graph = graph
                current_stream.wait_stream(capture_stream)
                device_module.synchronize(device)
            logger.info(
                f"Magenta RT3 frame graph: batch {batch_size} in "
                f"{time.perf_counter() - capture_started:.1f}s"
            )
        model.reset_streams(state, torch.arange(state_rows, device=device))

    @torch.inference_mode()
    def run_rows(self) -> torch.Tensor:
        return self.model.step(
            self.state, self.row_indices, self.audio_codes, self.depth_cache
        )

    @torch.inference_mode()
    def step(
        self, row_indices: torch.Tensor, audio_codes: torch.Tensor
    ) -> torch.Tensor:
        """One frame for batch_size distinct rows, reading audio_codes [batch_size, 8].

        Returns the rows' output codes [batch_size, 12], valid until the next step.
        """
        self.row_indices.copy_(row_indices, non_blocking=True)
        self.audio_codes.copy_(audio_codes)
        if self.graph is None:
            self.output_codes = self.run_rows()
        else:
            self.graph.replay()
        return self.output_codes


__all__ = ["MagentaRT3FrameRunner"]
