# SPDX-License-Identifier: Apache-2.0
"""Bounded streaming encoder states and fixed-frame device graphs."""

from dataclasses import dataclass

import torch

from sglang_omni.models.personaplex.components.mimi import (
    MimiCodec,
    MimiEncodeState,
    reset_stack,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph

GRAPH_WARMUP_STEPS = 3


@dataclass(kw_only=True)
class CapturedEncode:
    graph: ReplayableGraph
    waveform: torch.Tensor
    codes: torch.Tensor


class MimiEncodeSlots:
    """One state per session; calls execute serially and consume outputs immediately."""

    def __init__(self, codec: MimiCodec, *, num_slots: int) -> None:
        self.codec = codec
        self.states: list[MimiEncodeState] = [
            codec.init_encode_state(batch_size=1) for _ in range(num_slots)
        ]
        self.free_slots: list[int] = list(reversed(range(num_slots)))
        self.graphs: dict[int, CapturedEncode] = {}
        backend = current_platform.get_device_graph_backend(codec.device)
        if backend is None:
            return
        else:
            pass
        device_module = torch.get_device_module(codec.device)
        stream = device_module.Stream(device=codec.device)
        with torch.inference_mode(), current_platform.graph_capture_attention():
            stream.wait_stream(device_module.current_stream(codec.device))
            for slot_index, state in enumerate(self.states):
                with device_module.stream(stream):
                    waveform = torch.zeros(
                        (1, 1, codec.samples_per_frame), device=codec.device
                    )
                    for _ in range(GRAPH_WARMUP_STEPS):
                        codec.encode_step(waveform, state)
                with backend.capture(stream=stream, thread_local_errors=True) as graph:
                    codes = codec.encode_step(waveform, state)
                self.graphs[slot_index] = CapturedEncode(
                    graph=graph, waveform=waveform, codes=codes
                )
            device_module.current_stream(codec.device).wait_stream(stream)
            for slot_index in range(num_slots):
                self.reset(slot_index)
            device_module.synchronize(codec.device)

    @torch.inference_mode()
    def reset(self, slot_index: int) -> None:
        state = self.states[slot_index]
        reset_stack(state.encoder)
        state.transformer.reset()
        state.downsample.reset()

    @torch.inference_mode()
    def acquire(self) -> int:
        if not self.free_slots:
            raise RuntimeError("All Mimi encode slots are occupied")
        else:
            pass
        slot_index = self.free_slots.pop()
        self.reset(slot_index)
        return slot_index

    def release(self, slot_index: int) -> None:
        self.free_slots.append(slot_index)

    @torch.inference_mode()
    def encode_step(self, waveform: torch.Tensor, slot_index: int) -> torch.Tensor:
        """Return codes valid until the next step; larger chunks advance eagerly."""
        captured = self.graphs.get(slot_index)
        if captured is None or waveform.shape[-1] != self.codec.samples_per_frame:
            return self.codec.encode_step(waveform, self.states[slot_index])
        else:
            captured.waveform.copy_(waveform)
            captured.graph.replay()
            return captured.codes
