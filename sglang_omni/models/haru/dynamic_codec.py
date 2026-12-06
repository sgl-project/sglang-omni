# SPDX-License-Identifier: Apache-2.0
"""Persistent Haru codec state with prebuilt Triton graph buckets."""

from __future__ import annotations

from typing import Literal

import torch
import triton
import triton.language as tl
from haru.codec_triton.stream import TritonCodecStream, _FrameGraph
from haru.models.vibevoice_codec import VibeVoiceCodec, open_stream

from sglang_omni.models.haru.codec_batches import (
    CODEC_BATCH_BUCKETS,
    MAX_CODEC_GRAPH_BATCH_SIZE,
    plan_codec_batches,
)

CODEC_STATE_MOVE_BLOCK_SIZE = 512


@triton.jit
def move_codec_state(
    canonical_state,
    packed_state,
    codec_slots,
    layer_offsets,
    layer_sizes,
    total_state_size: tl.constexpr,
    graph_batch_size: tl.constexpr,
    live_row_count: tl.constexpr,
    scatter: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(1)
    layer = tl.program_id(2)
    column = tl.program_id(0) * block_size + tl.arange(0, block_size)
    layer_offset = tl.load(layer_offsets + layer)
    layer_size = tl.load(layer_sizes + layer)
    codec_slot = tl.load(codec_slots + row, row < live_row_count, other=0)
    canonical_row = canonical_state + codec_slot * total_state_size + layer_offset
    packed_row = packed_state + layer_offset * graph_batch_size + row * layer_size
    valid_state_element = (column < layer_size) & (row < live_row_count)
    if scatter:
        state_values = tl.load(packed_row + column, valid_state_element, other=0)
        tl.store(canonical_row + column, state_values, valid_state_element)
    else:
        state_values = tl.load(canonical_row + column, valid_state_element, other=0)
        tl.store(packed_row + column, state_values, column < layer_size)


class DynamicCodecDirection:
    def __init__(
        self,
        codec: VibeVoiceCodec,
        slot_capacity: int,
        direction: Literal["encode", "decode"],
    ) -> None:
        self.codec = codec
        self.direction = direction
        self.state_layout: list[tuple[int, int, tuple[int, ...]]] = []
        self.total_state_size = 0
        self.max_layer_size = 0
        self.canonical_state: torch.Tensor
        self.layer_offsets: torch.Tensor
        self.layer_sizes: torch.Tensor
        self.buckets: dict[int, tuple[_FrameGraph, torch.Tensor]] = {}

        max_batch_size = min(slot_capacity, MAX_CODEC_GRAPH_BATCH_SIZE)
        max_graph_batch_size = next(
            bucket_size
            for bucket_size in CODEC_BATCH_BUCKETS
            if bucket_size >= max_batch_size
        )
        graph_batch_sizes = tuple(
            bucket_size
            for bucket_size in CODEC_BATCH_BUCKETS
            if bucket_size <= max_graph_batch_size
        )

        for graph_batch_size in graph_batch_sizes:
            codec_stream: TritonCodecStream = open_stream(
                codec, batch=graph_batch_size, backend="triton"
            )
            if direction == "encode":
                frame_graph = (
                    codec_stream._encoder
                )  # noqa: leading-underscore -- Haru 0.1.1 has no public graph handle.
            elif direction == "decode":
                frame_graph = (
                    codec_stream._decoder
                )  # noqa: leading-underscore -- Haru 0.1.1 has no public graph handle.
            else:
                raise ValueError(f"unsupported Haru codec direction: {direction}")
            if (
                frame_graph.graphs
                or frame_graph.current != 0
                or len(frame_graph.states) != 2
            ):
                raise RuntimeError("unexpected Haru codec graph initialization")
            else:
                pass

            layer_shapes = [tuple(state.shape[1:]) for state in frame_graph.states[0]]
            layer_sizes = [state[0].numel() for state in frame_graph.states[0]]
            if any(
                state.shape[0] != graph_batch_size
                or state.dtype != torch.bfloat16
                or not state.is_contiguous()
                for state_bank in frame_graph.states
                for state in state_bank
            ):
                raise RuntimeError("unsupported Haru codec state layout")
            else:
                pass

            if not self.state_layout:
                for layer_shape, layer_size in zip(
                    layer_shapes, layer_sizes, strict=True
                ):
                    self.state_layout.append(
                        (self.total_state_size, layer_size, layer_shape)
                    )
                    self.total_state_size += layer_size
                self.max_layer_size = max(layer_sizes)
                self.canonical_state = torch.zeros(
                    slot_capacity,
                    self.total_state_size,
                    device=codec.device,
                    dtype=torch.bfloat16,
                )
                self.layer_offsets = torch.tensor(
                    [offset for offset, _, _ in self.state_layout],
                    device=codec.device,
                    dtype=torch.int32,
                )
                self.layer_sizes = torch.tensor(
                    layer_sizes, device=codec.device, dtype=torch.int32
                )
            elif [
                (layer_size, layer_shape)
                for _, layer_size, layer_shape in self.state_layout
            ] != list(zip(layer_sizes, layer_shapes, strict=True)):
                raise RuntimeError("inconsistent Haru codec state layouts")
            else:
                pass

            packed_state_banks = torch.zeros(
                (2, graph_batch_size * self.total_state_size),
                device=codec.device,
                dtype=torch.bfloat16,
            )
            frame_graph.states = [
                [
                    state_bank[
                        layer_offset
                        * graph_batch_size : (layer_offset + layer_size)
                        * graph_batch_size
                    ].view(graph_batch_size, *layer_shape)
                    for layer_offset, layer_size, layer_shape in self.state_layout
                ]
                for state_bank in packed_state_banks
            ]
            frame_graph.build()
            self.buckets[graph_batch_size] = (frame_graph, packed_state_banks)

        with torch.no_grad():
            for live_row_count in range(
                1, min(slot_capacity, MAX_CODEC_GRAPH_BATCH_SIZE) + 1
            ):
                if direction == "encode":
                    frames = torch.zeros(
                        live_row_count,
                        codec.config.frame_samples,
                        device=codec.device,
                        dtype=codec.dtype,
                    )
                elif direction == "decode":
                    frames = torch.zeros(
                        live_row_count,
                        1,
                        codec.config.latent_dim,
                        device=codec.device,
                        dtype=codec.dtype,
                    )
                else:
                    raise ValueError(f"unsupported Haru codec direction: {direction}")
                self.step(list(range(live_row_count)), frames)
            self.canonical_state.zero_()
            torch.cuda.synchronize(codec.device)

    @torch.no_grad()
    def step(self, slots: list[int], frames: torch.Tensor) -> torch.Tensor:
        output_chunks: list[torch.Tensor] = []
        for batch_start, live_row_count, graph_batch_size in plan_codec_batches(
            len(slots)
        ):
            frame_graph, packed_state_banks = self.buckets[graph_batch_size]
            chunk_slots = torch.tensor(
                slots[batch_start : batch_start + live_row_count],
                device=self.codec.device,
                dtype=torch.long,
            )
            chunk_frames = frames[batch_start : batch_start + live_row_count]
            if live_row_count < graph_batch_size:
                chunk_frames = torch.cat(
                    (
                        chunk_frames,
                        chunk_frames.new_zeros(
                            (
                                graph_batch_size - live_row_count,
                                *chunk_frames.shape[1:],
                            )
                        ),
                    )
                )
            else:
                pass

            self.move_state(
                packed_state_banks[frame_graph.current],
                chunk_slots,
                live_row_count,
                graph_batch_size,
                scatter=False,
            )
            output = frame_graph.step(chunk_frames, self.codec.dtype)
            self.move_state(
                packed_state_banks[frame_graph.current],
                chunk_slots,
                live_row_count,
                graph_batch_size,
                scatter=True,
            )
            output_chunks.append(output[:live_row_count])

        if len(output_chunks) == 1:
            return output_chunks[0]
        else:
            return torch.cat(output_chunks)

    @torch.no_grad()
    def reset(self, slot: int) -> None:
        self.canonical_state[slot].zero_()

    def move_state(
        self,
        packed_state: torch.Tensor,
        codec_slots: torch.Tensor,
        live_row_count: int,
        graph_batch_size: int,
        *,
        scatter: bool,
    ) -> None:
        move_codec_state[
            (
                triton.cdiv(self.max_layer_size, CODEC_STATE_MOVE_BLOCK_SIZE),
                graph_batch_size,
                len(self.state_layout),
            )
        ](
            self.canonical_state,
            packed_state,
            codec_slots,
            self.layer_offsets,
            self.layer_sizes,
            self.total_state_size,
            graph_batch_size,
            live_row_count,
            scatter,
            CODEC_STATE_MOVE_BLOCK_SIZE,
        )
