# SPDX-License-Identifier: Apache-2.0
"""Zonos3 streams decoded as their codes arrive: a slot carries every causal layer's state, so each frame passes the codec trunk once."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch

from sglang_omni.models.zonos3.components.codec import (
    CODEBOOK_COUNT,
    CONVNEXT_DEPTH,
    HEAD_FRAMES_PER_CODE_FRAME,
    STAGE_PATCH_SIZE,
    Zonos3CodecDecoder,
)
from sglang_omni.models.zonos3.components.codec_decoder_kernels import (
    add_fused_layer_branches,
    convnext_stack_with_history,
    fused_layers,
)
from sglang_omni.models.zonos3.components.codec_kernels import write_rotary_ring
from sglang_omni.models.zonos3.components.codec_layers import ConvNeXtBlock, patch_up
from sglang_omni.models.zonos3.components.codec_transformer import rotary_tables
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph
from sglang_omni.scheduling.audio_vocoder import CodecSlotSchedule

if current_platform.is_cuda():
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
else:
    pass

# note (zhaochenyang20): FA3 reads a slot's ring through a page table; 16-frame pages keep the tables small, and on one H100 a ring layer's append and window attention took 9-30 us against 35-100 us for index writes, gathers and masked memory-efficient attention.
RING_PAGE_FRAMES = 16
# Eager passes on the capture stream before each capture, so lazily initialized kernels and workspaces exist first.
GRAPH_WARMUP_ITERATIONS = 2


@dataclass(kw_only=True)
class SlotPass:
    """Static inputs (rows, codebooks x frames + 2) of one fixed-shape pass: each row's codes, slot and real frame count.

    Once captured, replaying graph writes the rows' new complex spectra (rows, bins, frames x 16) into spectra.
    """

    inputs: torch.Tensor
    graph: ReplayableGraph | None = None
    spectra: list[torch.Tensor] = field(default_factory=list)


def pass_input_views(
    inputs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The codes (rows, codebooks, frames), slots (rows,) and real frame counts (rows,) packed in a pass's inputs."""
    return (
        inputs[:, :-2].unflatten(1, (CODEBOOK_COUNT, -1)),
        inputs[:, -2],
        inputs[:, -1],
    )


@dataclass(kw_only=True)
class Zonos3DecoderStream:
    """One stream's slot, the frames its slot has decoded, and its kept spectra (bins, head frames) per resolution.

    The spectra start at spectra_first_head_frame, early enough to synthesize every sample not yet sent.
    """

    slot: int
    pushed_frame_count: int = 0
    spectra: list[torch.Tensor] = field(default_factory=list)
    spectra_first_head_frame: int = 0


def convnext_blocks(layers: Iterable[torch.nn.Module]) -> list[ConvNeXtBlock]:
    """Validate the causal blocks once, before allocating slot histories or capturing passes."""
    blocks: list[ConvNeXtBlock] = []
    for layer in layers:
        assert isinstance(layer, ConvNeXtBlock)
        blocks.append(layer)
    return blocks


class Zonos3DecoderSlots:
    """The decoder state of up to stream_slots streams in static buffers, advanced together by fixed-shape passes.

    A slot holds a stream's frame count, its ConvNeXt inputs and per-layer rings of rotated keys and values that FA3 reads through page tables; padding rows of a pass point at a scratch slot past the last, and every (rows, frames) pass is a captured graph.
    """

    def __init__(
        self,
        decoder: Zonos3CodecDecoder,
        *,
        stream_slots: int,
        row_buckets: tuple[int, ...],
        pass_frame_buckets: tuple[int, ...],
        max_stream_frames: int,
    ) -> None:
        self.decoder = decoder
        self.max_stream_frames = max_stream_frames
        self.device = decoder.to_external_kernel.device
        self.schedule = CodecSlotSchedule(
            stream_slots=stream_slots,
            row_buckets=row_buckets,
            pass_frame_buckets=pass_frame_buckets,
        )
        buffer_count = stream_slots + 1
        self.quantizer_blocks: list[ConvNeXtBlock] = convnext_blocks(
            decoder.quantizer.semantic_head[:CONVNEXT_DEPTH]
        )
        self.head_blocks: list[ConvNeXtBlock] = convnext_blocks(decoder.head.blocks)
        semantic_block = self.quantizer_blocks[0]
        head_block = self.head_blocks[0]
        with torch.inference_mode():
            self.seen_frame_counts = torch.zeros(
                buffer_count, dtype=torch.long, device=self.device
            )
            self.quantizer_histories = torch.zeros(
                CONVNEXT_DEPTH,
                buffer_count,
                semantic_block.dwconv.left_padding,
                semantic_block.dwconv.in_channels,
                dtype=semantic_block.dwconv.weight.dtype,
                device=self.device,
            )
            self.head_histories = torch.zeros(
                len(self.head_blocks),
                buffer_count,
                head_block.dwconv.left_padding,
                head_block.dwconv.in_channels,
                dtype=head_block.dwconv.weight.dtype,
                device=self.device,
            )
            self.window_frames: list[int] = []
            self.page_tables: list[torch.Tensor] = []
            self.ring_keys: list[torch.Tensor] = []
            self.ring_values: list[torch.Tensor] = []
            for stage_index, stage in enumerate(decoder.transformer_stages):
                states_per_frame = STAGE_PATCH_SIZE**stage_index
                self.window_frames.append(stage.spec.context_frames - 1)
                # A ring holds the attention window plus the longest pass; a stage's page table maps position p to ring entry p mod the ring length.
                ring_pages = math.ceil(
                    (
                        self.window_frames[-1]
                        + max(pass_frame_buckets) * states_per_frame
                    )
                    / RING_PAGE_FRAMES
                )
                self.page_tables.append(
                    (
                        torch.arange(buffer_count, device=self.device)[:, None]
                        * ring_pages
                        + torch.arange(
                            # A pass appends its whole frame bucket, padded frames included, past the last real frame.
                            math.ceil(
                                (max_stream_frames + max(pass_frame_buckets))
                                * states_per_frame
                                / RING_PAGE_FRAMES
                            ),
                            device=self.device,
                        )[None, :]
                        % ring_pages
                    ).to(torch.int32)
                )
                for rings in (self.ring_keys, self.ring_values):
                    rings.append(
                        torch.zeros(
                            stage.spec.layer_count,
                            buffer_count * ring_pages,
                            RING_PAGE_FRAMES,
                            stage.spec.head_count,
                            stage.spec.model_dimension // stage.spec.head_count,
                            dtype=stage.input_proj.weight.dtype,
                            device=self.device,
                        )
                    )
            self.passes: dict[tuple[int, int], SlotPass] = {}
            for row_count in row_buckets:
                for frame_count in pass_frame_buckets:
                    inputs = torch.zeros(
                        row_count, CODEBOOK_COUNT * frame_count + 2, dtype=torch.long
                    )
                    pass_input_views(inputs)[1].fill_(self.schedule.scratch_slot)
                    self.passes[(row_count, frame_count)] = SlotPass(
                        inputs=inputs.to(self.device)
                    )

    @torch.inference_mode()
    def acquire(self) -> Zonos3DecoderStream | None:
        """A stream in a free slot with empty state, or None when every slot is held; runs on the decode stream."""
        slot = self.schedule.acquire()
        if slot is None:
            return None
        else:
            pass
        self.seen_frame_counts[slot].zero_()
        self.quantizer_histories[:, slot].zero_()
        self.head_histories[:, slot].zero_()
        return Zonos3DecoderStream(slot=slot)

    def release(self, decoder_stream: Zonos3DecoderStream) -> None:
        self.schedule.release(decoder_stream.slot)

    @torch.inference_mode()
    def capture_graphs(self, *, use_shared_device_graph: bool) -> None:
        """Capture every pass over the scratch slot, largest first so the shared pool grows once."""
        device_module = torch.get_device_module(self.device)
        with device_module.device(self.device):
            current_stream = device_module.current_stream(self.device)
            capture_stream = device_module.Stream(device=self.device)
            capture_stream.wait_stream(current_stream)
            # note (zhaochenyang20): Only these passes may share this pool. The decode stream copies out each spectrum before the next replay.
            if use_shared_device_graph:
                graph_backend = current_platform.get_device_graph_backend(self.device)
                assert graph_backend is not None
                graph_pool = graph_backend.graph_pool_handle()
            else:
                graph_backend = None
                graph_pool = torch.cuda.graph_pool_handle()
            for row_count in reversed(self.schedule.row_buckets):
                for frame_count in reversed(self.schedule.pass_frame_buckets):
                    slot_pass = self.passes[(row_count, frame_count)]
                    with device_module.stream(capture_stream):
                        for _ in range(GRAPH_WARMUP_ITERATIONS):
                            self.run_pass(slot_pass)
                    graph: ReplayableGraph
                    if graph_backend is None:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(
                            graph,
                            pool=graph_pool,
                            stream=capture_stream,
                            capture_error_mode="thread_local",
                        ):
                            slot_pass.spectra = self.run_pass(slot_pass)
                    else:
                        with graph_backend.capture(
                            pool=graph_pool,
                            stream=capture_stream,
                            thread_local_errors=True,
                        ) as graph:
                            slot_pass.spectra = self.run_pass(slot_pass)
                    slot_pass.graph = graph
            current_stream.wait_stream(capture_stream)
            device_module.synchronize(self.device)

    def run_pass(self, slot_pass: SlotPass) -> list[torch.Tensor]:
        """Advance the rows' slots by the pass's codes; returns the complex spectra (rows, bins, frames x 16) per resolution.

        Only device tensors of fixed shapes take part, so the same code records a graph and runs eagerly.
        """
        quantizer = self.decoder.quantizer
        codes, row_slots, valid_frame_counts = pass_input_views(slot_pass.inputs)
        hidden_states = quantizer.semantic_quantizer.decode(codes[:, 0])
        hidden_states = convnext_stack_with_history(
            self.quantizer_blocks,
            hidden_states,
            self.quantizer_histories,
            row_slots,
            valid_frame_counts,
            pad_slot=self.schedule.scratch_slot,
        )
        hidden_states = quantizer.semantic_head[CONVNEXT_DEPTH](
            hidden_states.transpose(1, 2)
        )
        for codebook_index, residual_quantizer in enumerate(
            quantizer.residual_quantizers
        ):
            hidden_states = hidden_states + residual_quantizer.decode(
                codes[:, codebook_index + 1]
            )
        seen_frame_counts = self.seen_frame_counts[row_slots]
        for stage_index, stage in enumerate(self.decoder.transformer_stages):
            if stage_index == 0:
                hidden_states = hidden_states.to(stage.input_proj.weight.dtype)
            else:
                hidden_states = patch_up(hidden_states, STAGE_PATCH_SIZE)
            hidden_states = stage.input_proj(
                hidden_states.transpose(1, 2)
            ).contiguous()
            row_count, frame_count, model_dimension = hidden_states.shape
            first_positions = seen_frame_counts * STAGE_PATCH_SIZE**stage_index
            positions = first_positions[:, None] + torch.arange(
                frame_count, device=self.device
            )
            rotary_cos, rotary_signed_sin = rotary_tables(
                positions[:, None].float(),
                model_dimension // stage.spec.head_count,
            )
            page_table = self.page_tables[stage_index][row_slots]
            # note (zhaochenyang20): SGLang 1.0 ships FA3 without KV append. Resolve the ring writes once for all layers of this stage.
            pages = page_table.gather(1, positions // RING_PAGE_FRAMES).long()
            ring_frames = pages * RING_PAGE_FRAMES + positions % RING_PAGE_FRAMES
            ring_frames.masked_fill_(valid_frame_counts[:, None] == 0, -1)
            cache_lengths = (first_positions + frame_count).int()
            normalized_states = stage.layers[0].norm1(hidden_states)
            for layer_index, (layer, next_norm) in enumerate(fused_layers(stage)):
                ring_keys = self.ring_keys[stage_index][layer_index]
                ring_values = self.ring_values[stage_index][layer_index]
                query = write_rotary_ring(
                    layer.qkv(normalized_states),
                    rotary_cos,
                    rotary_signed_sin,
                    ring_frames,
                    ring_keys,
                    ring_values,
                )
                attention = flash_attn_with_kvcache(
                    query,
                    ring_keys,
                    ring_values,
                    cache_seqlens=cache_lengths,
                    page_table=page_table,
                    causal=True,
                    window_size=(self.window_frames[stage_index], 0),
                )
                hidden_states, normalized_states = add_fused_layer_branches(
                    layer,
                    hidden_states,
                    attention.reshape(row_count, frame_count, model_dimension),
                    next_norm,
                )
            if stage.output_proj is None:
                pass
            else:
                hidden_states = stage.output_proj(hidden_states)
            hidden_states = hidden_states.transpose(1, 2)
        head = self.decoder.head
        head_valid_frame_counts = valid_frame_counts * HEAD_FRAMES_PER_CODE_FRAME
        hidden_states = convnext_stack_with_history(
            self.head_blocks,
            hidden_states,
            self.head_histories,
            row_slots,
            head_valid_frame_counts,
            pad_slot=self.schedule.scratch_slot,
        )
        self.seen_frame_counts.index_add_(0, row_slots, valid_frame_counts)
        return head.spectra(hidden_states)

    @torch.inference_mode()
    def advance(
        self, decoder_streams: list[Zonos3DecoderStream], codes: list[torch.Tensor]
    ) -> None:
        """Run each stream's new (codebooks, frames) codes through its slot and append their spectra to its kept spectra.

        Streams go in passes of at most max(row_buckets) rows and max(pass_frame_buckets) frames each, on the caller's stream.
        """
        for decoder_stream, stream_codes in zip(decoder_streams, codes, strict=True):
            if (
                decoder_stream.pushed_frame_count + stream_codes.shape[1]
                > self.max_stream_frames
            ):
                raise ValueError(
                    f"Zonos3 decoder slots hold streams of at most {self.max_stream_frames} frames"
                )
            else:
                pass
        for plan in self.schedule.plan_passes(
            [stream_codes.shape[1] for stream_codes in codes]
        ):
            slot_pass = self.passes[(plan.padded_row_count, plan.padded_frame_count)]
            host_inputs = torch.zeros(slot_pass.inputs.shape, dtype=torch.long)
            host_codes, host_row_slots, host_valid_frame_counts = pass_input_views(
                host_inputs
            )
            host_row_slots.fill_(self.schedule.scratch_slot)
            for row, stream_index in enumerate(plan.stream_indices):
                frame_count = plan.frame_counts[row]
                host_codes[row, :, :frame_count] = codes[stream_index][
                    :, plan.first_frame : plan.first_frame + frame_count
                ]
                host_row_slots[row] = decoder_streams[stream_index].slot
                host_valid_frame_counts[row] = frame_count
            # note (zhaochenyang20): The host allocator keeps the pinned block alive until the asynchronous copy completes.
            slot_pass.inputs.copy_(host_inputs.pin_memory(), non_blocking=True)
            assert slot_pass.graph is not None
            slot_pass.graph.replay()
            for row, stream_index in enumerate(plan.stream_indices):
                decoder_stream = decoder_streams[stream_index]
                frame_count = plan.frame_counts[row]
                new_spectra = [
                    spectrum[row, :, : frame_count * HEAD_FRAMES_PER_CODE_FRAME]
                    for spectrum in slot_pass.spectra
                ]
                if decoder_stream.spectra:
                    decoder_stream.spectra = [
                        torch.cat([kept, new], dim=-1)
                        for kept, new in zip(
                            decoder_stream.spectra, new_spectra, strict=True
                        )
                    ]
                else:
                    decoder_stream.spectra = [
                        spectrum.clone() for spectrum in new_spectra
                    ]
                decoder_stream.pushed_frame_count += frame_count
