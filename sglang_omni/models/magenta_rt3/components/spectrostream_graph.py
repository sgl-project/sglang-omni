# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""SpectroStream streaming encode and decode for many streams at once, replayed through device graphs.

Each stream owns a slot: one row of an encode and a decode state stacked over
every slot, kept at fixed addresses and zeroed when the next stream takes it. A
step gathers the rows of the slots it serves, steps them as one batch, and writes
them back. Steps of up to max_batch_size slots replay the device graph captured
for that batch size; larger batches, and platforms without codec graphs, run the
same step eagerly.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Literal

import torch

from sglang_omni.models.magenta_rt3.components.spectrostream import (
    AUDIO_CHANNELS,
    SAMPLES_PER_FRAME,
    SpectroStreamCodec,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import DeviceGraphBackend, ReplayableGraph

logger = logging.getLogger(__name__)

# Note (Junnan Li): Eager steps before the first capture of a batch size, so lazy library handles and FFT plans are created outside the capture.
GRAPH_WARMUP_STEPS = 2

StepKind = Literal["encode", "decode"]


@dataclass(kw_only=True)
class CapturedStep:
    graph: ReplayableGraph
    slot_indices: torch.Tensor
    step_input: torch.Tensor
    step_output: torch.Tensor


class SpectroStreamSlots:
    """Encode and decode states for num_slots streams, stepped in batches through device graphs.

    Both directions run in float32. Note (Junnan Li): bfloat16 decoder outputs
    drift by up to 3e-2, float16 overflows, and the encoder's nearest-code search
    flips on small embedding errors.
    """

    def __init__(
        self,
        codec: SpectroStreamCodec,
        *,
        num_slots: int,
        max_batch_size: int,
        encode_codebook_count: int,
        decode_codebook_count: int,
    ) -> None:
        self.codec = codec
        self.num_slots = num_slots
        self.encode_codebook_count = encode_codebook_count
        self.decode_codebook_count = decode_codebook_count
        graph_backend = (
            current_platform.get_device_graph_backend(codec.device)
            if current_platform.enable_codec_decode_graph()
            else None
        )
        self.encode_state = codec.init_encode_state(num_slots)
        self.decode_state = codec.init_decode_state(num_slots)
        self.free_slots = list(reversed(range(num_slots)))
        self.graphs: dict[tuple[StepKind, int], CapturedStep] = {}
        if graph_backend is None:
            logger.info(f"SpectroStream streaming steps run eager on {codec.device}")
        else:
            self.capture_graphs(
                graph_backend, max_batch_size=min(max_batch_size, num_slots)
            )

    def capture_graphs(
        self, graph_backend: DeviceGraphBackend, *, max_batch_size: int
    ) -> None:
        device = self.codec.device
        device_module = torch.get_device_module(device)
        capture_stream = device_module.Stream(device=device)
        graph_pool = graph_backend.graph_pool_handle()
        capture_started = time.perf_counter()
        allocated_bytes_before = device_module.memory_allocated(device)
        with torch.inference_mode(), device_module.device(device):
            capture_stream.wait_stream(device_module.current_stream(device))
            # Note (Junnan Li): Largest batch first, so smaller graphs reuse its blocks from the shared pool.
            for batch_size in range(max_batch_size, 0, -1):
                for kind in ("encode", "decode"):
                    with device_module.stream(capture_stream):
                        slot_indices = torch.arange(batch_size, device=device)
                        if kind == "encode":
                            step_input = torch.zeros(
                                (batch_size, SAMPLES_PER_FRAME, AUDIO_CHANNELS),
                                device=device,
                            )
                        else:
                            step_input = torch.zeros(
                                (batch_size, self.decode_codebook_count),
                                dtype=torch.long,
                                device=device,
                            )
                        for _ in range(GRAPH_WARMUP_STEPS):
                            self.step_rows(kind, step_input, slot_indices)
                    with graph_backend.capture(
                        pool=graph_pool, stream=capture_stream, thread_local_errors=True
                    ) as graph:
                        step_output = self.step_rows(kind, step_input, slot_indices)
                    self.graphs[(kind, batch_size)] = CapturedStep(
                        graph=graph,
                        slot_indices=slot_indices,
                        step_input=step_input,
                        step_output=step_output,
                    )
            device_module.current_stream(device).wait_stream(capture_stream)
            self.encode_state.reset()
            self.decode_state.reset()
            device_module.synchronize(device)
        graph_bytes = device_module.memory_allocated(device) - allocated_bytes_before
        logger.info(
            f"SpectroStream encode and decode graphs: batches of 1-{max_batch_size} over "
            f"{self.num_slots} slots in {time.perf_counter() - capture_started:.1f}s, "
            f"{graph_bytes / 2**20:.0f}MiB"
        )

    @torch.inference_mode()
    def acquire(self) -> int | None:
        """A zeroed slot for a new stream, or None when every slot is taken."""
        if not self.free_slots:
            return None
        else:
            pass
        slot_index = self.free_slots.pop()
        self.encode_state.reset_row(slot_index)
        self.decode_state.reset_row(slot_index)
        return slot_index

    def release(self, slot_index: int) -> None:
        self.free_slots.append(slot_index)

    def encode_step(
        self, waveform: torch.Tensor, slot_indices: list[int]
    ) -> torch.Tensor:
        """[B, 1920, 2] samples for B distinct slots → [B, encode_codebook_count] codes.

        The codes describe each slot's previous frame; a slot's first step yields zeros.
        """
        return self.run_step("encode", waveform, slot_indices)

    def decode_step(self, codes: torch.Tensor, slot_indices: list[int]) -> torch.Tensor:
        """[B, decode_codebook_count] codes for B distinct slots → [B, 1920, 2] samples.

        The output is valid until the next step.
        """
        return self.run_step("decode", codes, slot_indices)

    @torch.inference_mode()
    def run_step(
        self, kind: StepKind, step_input: torch.Tensor, slot_indices: list[int]
    ) -> torch.Tensor:
        assert step_input.shape[0] == len(slot_indices) == len(set(slot_indices))
        captured_step = self.graphs.get((kind, len(slot_indices)))
        if captured_step is None:
            rows = torch.tensor(
                slot_indices, dtype=torch.long, device=self.codec.device
            )
            return self.step_rows(kind, step_input, rows)
        else:
            # Note (Junnan Li): A copy from pageable memory would wait for the device to drain first.
            captured_step.slot_indices.copy_(
                torch.tensor(slot_indices, dtype=torch.long, pin_memory=True),
                non_blocking=True,
            )
            captured_step.step_input.copy_(step_input)
            captured_step.graph.replay()
            return captured_step.step_output

    def step_rows(
        self, kind: StepKind, step_input: torch.Tensor, rows: torch.Tensor
    ) -> torch.Tensor:
        """The step a graph captures: gather the rows, step them, write them back."""
        if kind == "encode":
            selected = self.encode_state.select_rows(rows)
            step_output = self.codec.encode_step(
                step_input, selected, self.encode_codebook_count
            )
            self.encode_state.store_rows(rows, selected)
        else:
            selected = self.decode_state.select_rows(rows)
            step_output = self.codec.decode_step(step_input, selected)
            self.decode_state.store_rows(rows, selected)
        return step_output


__all__ = ["SpectroStreamSlots"]
