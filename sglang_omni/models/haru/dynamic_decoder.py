"""Persistent Haru decoder state with prebuilt Triton graph buckets."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from haru.codec_triton.stream import TritonCodecStream, _FrameGraph
from haru.models.vibevoice_codec import VibeVoiceCodec, open_stream

from sglang_omni.models.haru.decoder_batches import (
    DECODER_BATCH_BUCKETS,
    MAX_DECODER_GRAPH_BATCH_SIZE,
    plan_decoder_batches,
)

STATE_MOVE_BLOCK_SIZE = 512


@triton.jit
def move_decoder_state(
    canonical_state,
    packed_state,
    decoder_slots,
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
    decoder_slot = tl.load(decoder_slots + row, row < live_row_count, other=0)
    canonical_row = canonical_state + decoder_slot * total_state_size + layer_offset
    packed_row = packed_state + layer_offset * graph_batch_size + row * layer_size
    valid_state_element = (column < layer_size) & (row < live_row_count)
    if scatter:
        state_values = tl.load(packed_row + column, valid_state_element, other=0)
        tl.store(canonical_row + column, state_values, valid_state_element)
    else:
        state_values = tl.load(canonical_row + column, valid_state_element, other=0)
        tl.store(packed_row + column, state_values, column < layer_size)


class DynamicDecoder:
    def __init__(self, codec: VibeVoiceCodec, slot_capacity: int) -> None:
        assert slot_capacity > 0
        self.codec = codec
        self.slot_capacity = slot_capacity
        self.state_layout: list[tuple[int, int, tuple[int, ...]]] = []
        self.total_state_size = 0
        self.max_layer_size = 0
        self.canonical_state: torch.Tensor
        self.layer_offsets: torch.Tensor
        self.layer_sizes: torch.Tensor
        self.buckets: dict[
            int, tuple[_FrameGraph, tuple[torch.Tensor, torch.Tensor]]
        ] = {}

        largest_graph_batch_size = min(slot_capacity, MAX_DECODER_GRAPH_BATCH_SIZE)
        graph_batch_sizes = tuple(
            bucket_size
            for bucket_size in DECODER_BATCH_BUCKETS
            if bucket_size < largest_graph_batch_size
        ) + (
            next(
                bucket_size
                for bucket_size in DECODER_BATCH_BUCKETS
                if bucket_size >= largest_graph_batch_size
            ),
        )

        for graph_batch_size in graph_batch_sizes:
            codec_stream: TritonCodecStream = open_stream(
                codec, batch=graph_batch_size, backend="triton"
            )
            decoder_graph = (
                codec_stream._decoder
            )  # noqa: leading-underscore -- Haru 0.1.1 has no public graph handle.
            if (
                decoder_graph.graphs
                or decoder_graph.current != 0
                or len(decoder_graph.states) != 2
            ):
                raise RuntimeError("unexpected Haru decoder graph initialization")
            else:
                pass

            layer_shapes = [tuple(state.shape[1:]) for state in decoder_graph.states[0]]
            layer_sizes = [state[0].numel() for state in decoder_graph.states[0]]
            if any(
                state.shape[0] != graph_batch_size
                or state.dtype != torch.bfloat16
                or not state.is_contiguous()
                for state_bank in decoder_graph.states
                for state in state_bank
            ):
                raise RuntimeError("unsupported Haru decoder state layout")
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
                raise RuntimeError("inconsistent Haru decoder state layouts")
            else:
                pass

            first_state_bank = torch.zeros(
                graph_batch_size * self.total_state_size,
                device=codec.device,
                dtype=torch.bfloat16,
            )
            second_state_bank = torch.zeros_like(first_state_bank)
            packed_state_banks = (first_state_bank, second_state_bank)
            decoder_graph.states = [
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
            decoder_graph.build()
            self.buckets[graph_batch_size] = (decoder_graph, packed_state_banks)

        with torch.no_grad():
            for live_row_count in range(
                1, min(slot_capacity, MAX_DECODER_GRAPH_BATCH_SIZE) + 1
            ):
                self.decode(
                    list(range(live_row_count)),
                    torch.zeros(
                        live_row_count,
                        1,
                        codec.config.latent_dim,
                        device=codec.device,
                        dtype=codec.dtype,
                    ),
                )
            self.canonical_state.zero_()
            torch.cuda.synchronize(codec.device)

    @torch.no_grad()
    def decode(self, decoder_slots: list[int], latents: torch.Tensor) -> torch.Tensor:
        audio_chunks: list[torch.Tensor] = []
        for batch_start, live_row_count, graph_batch_size in plan_decoder_batches(
            len(decoder_slots)
        ):
            decoder_graph, packed_state_banks = self.buckets[graph_batch_size]
            chunk_slots = torch.tensor(
                decoder_slots[batch_start : batch_start + live_row_count],
                device=self.codec.device,
                dtype=torch.long,
            )
            chunk_latents = latents[batch_start : batch_start + live_row_count]
            if live_row_count < graph_batch_size:
                chunk_latents = torch.cat(
                    (
                        chunk_latents,
                        chunk_latents.new_zeros(
                            (
                                graph_batch_size - live_row_count,
                                *chunk_latents.shape[1:],
                            )
                        ),
                    )
                )
            else:
                pass

            self.move_state(
                decoder_graph,
                packed_state_banks[decoder_graph.current],
                chunk_slots,
                live_row_count,
                graph_batch_size,
                scatter=False,
            )
            decoded_audio = decoder_graph.step(chunk_latents, self.codec.dtype)
            self.move_state(
                decoder_graph,
                packed_state_banks[decoder_graph.current],
                chunk_slots,
                live_row_count,
                graph_batch_size,
                scatter=True,
            )
            audio_chunks.append(decoded_audio[:live_row_count])

        if len(audio_chunks) == 1:
            return audio_chunks[0]
        else:
            return torch.cat(audio_chunks)

    @torch.no_grad()
    def reset(self, decoder_slot: int) -> None:
        self.canonical_state[decoder_slot].zero_()

    def move_state(
        self,
        decoder_graph: _FrameGraph,
        packed_state: torch.Tensor,
        decoder_slots: torch.Tensor,
        live_row_count: int,
        graph_batch_size: int,
        *,
        scatter: bool,
    ) -> None:
        move_decoder_state[
            (
                triton.cdiv(self.max_layer_size, STATE_MOVE_BLOCK_SIZE),
                graph_batch_size,
                len(self.state_layout),
            )
        ](
            self.canonical_state,
            packed_state,
            decoder_slots,
            self.layer_offsets,
            self.layer_sizes,
            self.total_state_size,
            graph_batch_size,
            live_row_count,
            scatter,
            STATE_MOVE_BLOCK_SIZE,
        )
