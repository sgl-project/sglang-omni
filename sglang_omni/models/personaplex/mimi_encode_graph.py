# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import time

import torch
from sglang.srt.utils.common import is_pin_memory_available

from sglang_omni.models.personaplex.architecture import SAMPLES_PER_FRAME
from sglang_omni.models.personaplex.components.mimi import MimiCodec
from sglang_omni.models.personaplex.mimi_decode_graph import GRAPH_WARMUP_STEPS
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph

logger = logging.getLogger(__name__)


class MimiEncodeSlots:
    def __init__(self, codec: MimiCodec, *, num_slots: int) -> None:
        self.codec = codec
        self.num_slots = num_slots
        self.pin_memory = is_pin_memory_available(codec.device)
        self.host_slot_indices = self.slot_index_rows(1)
        # Note (Junnan Li): Every step encodes num_slots rows, padded with zero frames on
        # one scratch slot, because the fp32 GEMM and TF32 conv kernels change with the
        # batch size and their rounding flips quantizer argmins, so a session's codes
        # would depend on how many sessions share its step.
        self.scratch_slot = num_slots
        self.encode_state = codec.init_encode_state(batch_size=num_slots + 1)
        self.free_slots = list(reversed(range(num_slots)))
        device = codec.device
        self.slot_indices = torch.arange(num_slots, device=device)
        self.input_waveform = torch.zeros(
            (num_slots, 1, SAMPLES_PER_FRAME), dtype=torch.float32, device=device
        )
        self.graph: ReplayableGraph | None = None
        self.output_codes: torch.Tensor | None = None
        graph_backend = (
            current_platform.get_device_graph_backend(device)
            if current_platform.is_cuda()
            else None
        )
        if graph_backend is None:
            logger.info(f"PersonaPlex Mimi streaming encode runs eager on {device}")
        else:
            device_module = torch.get_device_module(device)
            capture_stream = device_module.Stream(device=device)
            capture_started = time.perf_counter()
            allocated_bytes_before = device_module.memory_allocated(device)
            with (
                torch.inference_mode(),
                device_module.device(device),
                current_platform.graph_capture_attention(),
            ):
                capture_stream.wait_stream(device_module.current_stream(device))
                try:
                    with device_module.stream(capture_stream):
                        for _ in range(GRAPH_WARMUP_STEPS):
                            self.encode_rows(self.input_waveform, self.slot_indices)
                    with graph_backend.capture(
                        stream=capture_stream, thread_local_errors=True
                    ) as graph:
                        output_codes = self.encode_rows(
                            self.input_waveform, self.slot_indices
                        )
                except torch.cuda.OutOfMemoryError:
                    logger.warning(
                        f"PersonaPlex Mimi encode graph capture ran out of memory at "
                        f"{num_slots} slots; encode runs eager at the same width. "
                        f"Lower max_sessions to capture it"
                    )
                else:
                    self.graph = graph
                    self.output_codes = output_codes
                device_module.current_stream(device).wait_stream(capture_stream)
                self.encode_state.reset()
                device_module.synchronize(device)
            graph_bytes = (
                device_module.memory_allocated(device) - allocated_bytes_before
            )
            logger.info(
                f"PersonaPlex Mimi encode graph over {num_slots} slots: "
                f"captured={self.graph is not None} in "
                f"{time.perf_counter() - capture_started:.1f}s, "
                f"{graph_bytes / 2**20:.0f}MiB"
            )

    @torch.inference_mode()
    def acquire(self) -> int:
        slot_index = self.free_slots.pop()
        self.encode_state.reset_row(slot_index)
        return slot_index

    def release(self, slot_index: int) -> None:
        self.free_slots.append(slot_index)

    @torch.inference_mode()
    def slot_index_rows(self, frames: int) -> torch.Tensor:
        return torch.empty(
            frames, self.num_slots, dtype=torch.long, pin_memory=self.pin_memory
        )

    @torch.inference_mode()
    def encode_step(
        self, waveform_B1T: torch.Tensor, slot_indices: list[int], *, frame: int
    ) -> torch.Tensor:
        """One 80 ms frame per row; codes [B, 8, 1] hold only until the next step."""
        batch_size = len(slot_indices)
        # Note (Junnan Li): One index row per frame step, as the steps run back to back
        # without a host sync.
        if frame >= self.host_slot_indices.shape[0]:
            self.host_slot_indices = self.slot_index_rows(frame + 1)
        else:
            pass
        host_rows = self.host_slot_indices[frame]
        host_rows.numpy()[:batch_size] = slot_indices
        host_rows.numpy()[batch_size:] = self.scratch_slot
        self.slot_indices.copy_(host_rows, non_blocking=True)
        self.input_waveform[:batch_size].copy_(waveform_B1T)
        self.input_waveform[batch_size:].zero_()
        if self.graph is None:
            codes = self.encode_rows(self.input_waveform, self.slot_indices)
        else:
            self.graph.replay()
            codes = self.output_codes
        return codes[:batch_size]

    def encode_rows(
        self, waveform_B1T: torch.Tensor, rows: torch.Tensor
    ) -> torch.Tensor:
        selected = self.encode_state.select_rows(rows)
        codes = self.codec.encode_step(waveform_B1T, selected)
        self.encode_state.store_rows(rows, selected)
        return codes


__all__ = ["MimiEncodeSlots"]
