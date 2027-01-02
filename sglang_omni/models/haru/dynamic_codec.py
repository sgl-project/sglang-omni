# SPDX-License-Identifier: Apache-2.0
"""Route selected Haru sessions through prebuilt native codec graphs."""

from __future__ import annotations

import torch

from sglang_omni.models.haru.codec import VibeVoiceCodec
from sglang_omni.models.haru.codec_stream import HAS_CUDA_TRITON, open_stream

if HAS_CUDA_TRITON:
    from sglang_omni.models.haru.codec_triton.stream import FrameGraph
else:
    pass

CODEC_GRAPH_BUCKETS = (1, 2, 4, 8, 10, 16, 32)


class DynamicCodecDirection:
    """One persistent state per slot, with native graphs as temporary workspaces."""

    @torch.no_grad()
    def __init__(
        self, graphs: dict[int, FrameGraph], capacity: int, dtype: torch.dtype
    ) -> None:
        self.graphs = graphs
        self.dtype = dtype
        first = next(iter(graphs.values()))
        self.device = first.input.device
        self.state = [
            torch.zeros(
                (capacity, *layer.shape[1:]), device=layer.device, dtype=layer.dtype
            )
            for layer in first.states[first.live_state_index]
        ]

    @torch.no_grad()
    def step(self, slots: list[int], frames: torch.Tensor) -> torch.Tensor:
        """Advance only the selected slots, returning rows in scheduler order."""
        outputs = []
        for start in range(0, len(slots), CODEC_GRAPH_BUCKETS[-1]):
            selected = slots[start : start + CODEC_GRAPH_BUCKETS[-1]]
            count = len(selected)
            if count == 1:
                slot = selected[0]
                graph = self.graphs[1]
                views = [pool[slot : slot + 1] for pool in self.state]
                torch._foreach_copy_(  # noqa: leading-underscore  # torch's multi-tensor copy
                    graph.states[graph.live_state_index], views
                )
                output = graph.step(frames[start : start + count], self.dtype)
                torch._foreach_copy_(  # noqa: leading-underscore  # torch's multi-tensor copy
                    views, graph.states[graph.live_state_index]
                )
                outputs.append(output)
                continue
            else:
                pass
            width = next(width for width in self.graphs if width >= count)
            graph = self.graphs[width]
            indices = torch.tensor(
                selected,
                dtype=torch.long,
                device="cpu",
                pin_memory=self.device.type == "cuda",
            ).to(self.device, non_blocking=True)
            for pool, live in zip(
                self.state, graph.states[graph.live_state_index], strict=True
            ):
                torch.index_select(pool, 0, indices, out=live[:count])
                if count < width:
                    live[count:].zero_()
                else:
                    pass
            chunk = frames[start : start + count]
            if count < width:
                padded = chunk.new_zeros((width, *chunk.shape[1:]))
                padded[:count].copy_(chunk)
                chunk = padded
            else:
                pass
            output = graph.step(chunk, self.dtype)
            for pool, live in zip(
                self.state, graph.states[graph.live_state_index], strict=True
            ):
                pool.index_copy_(0, indices, live[:count])
            outputs.append(output[:count])
        if len(outputs) == 1:
            return outputs[0]
        else:
            return torch.cat(outputs, dim=0)

    @torch.no_grad()
    def reset(self, slot: int) -> None:
        for layer in self.state:
            layer[slot].zero_()


class DynamicCodec:
    """Prebuild the encoder and decoder workspaces used by the scheduler."""

    @torch.no_grad()
    def __init__(self, codec: VibeVoiceCodec, capacity: int) -> None:
        max_width = next(
            width
            for width in CODEC_GRAPH_BUCKETS
            if width >= min(capacity, CODEC_GRAPH_BUCKETS[-1])
        )
        encoder_graphs = {}
        decoder_graphs = {}
        for width in CODEC_GRAPH_BUCKETS:
            if width <= max_width:
                stream = open_stream(codec, backend="triton", batch_size=width)
                stream.encoder_graph.capture()
                stream.decoder_graph.capture()
                encoder_graphs[width] = stream.encoder_graph
                decoder_graphs[width] = stream.decoder_graph
            else:
                pass
        self.encoder = DynamicCodecDirection(encoder_graphs, capacity, codec.dtype)
        self.decoder = DynamicCodecDirection(decoder_graphs, capacity, codec.dtype)

    def reset(self, slot: int) -> None:
        self.encoder.reset(slot)
        self.decoder.reset(slot)
