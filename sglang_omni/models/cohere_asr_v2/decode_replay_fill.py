# SPDX-License-Identifier: Apache-2.0
"""Fast fill of the Cohere ASR v2 decode CUDA graph inputs."""

from __future__ import annotations

import dataclasses
import logging

import torch
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    FillContext,
    GraphSlot,
    PaddingPolicy,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)

from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner

logger = logging.getLogger(__name__)

COPIED_SLOT_NAMES = frozenset(
    {
        "input_ids",
        "positions",
        "out_cache_loc",
        "req_pool_indices",
        "seq_lens",
        "seq_lens_cpu",
        "mrope_positions",
        "encoder_lens",
    }
)
# note (0xjeffro): ForwardBatch.init_new passes these by reference from the ScheduleBatch, which replaces them only on filter and merge.
BATCH_HELD_SLOT_NAMES = frozenset({"req_pool_indices", "encoder_lens"})
RESET_PADDING_POLICIES = frozenset({PaddingPolicy.ZERO, PaddingPolicy.FILL_SENTINEL})

# (raw_bs, padded_bs, raw_num_tokens, padded_num_tokens) of one replay.
ReplayShape = tuple[int, int, int, int]
# (slot name, first padded row, end padded row) of one padding reset.
PaddedTailKey = tuple[str, int, int]


@dataclasses.dataclass(kw_only=True)
class DecodeSlotFillState:
    """What one decode graph input buffer is known to hold since the fast fill last wrote it."""

    slot: GraphSlot
    is_host: bool
    # Pad-valued rows copied over the padded tail; None when the slot keeps its tail.
    pad_rows: torch.Tensor | None
    held_source: torch.Tensor | None = None
    held_source_version: int = 0
    held_row_count: int = 0
    # Rows [pad_start_row, pad_end_row) hold the pad value.
    pad_start_row: int = 0
    pad_end_row: int = 0

    def holds(self, source: torch.Tensor, row_count: int) -> bool:
        return (
            self.held_source is source
            and self.held_row_count == row_count
            and self.held_source_version
            == source._version  # noqa: leading-underscore  # torch's in-place write counter
        )

    def record_copy(self, source: torch.Tensor, row_count: int) -> None:
        if self.slot.name in BATCH_HELD_SLOT_NAMES and not source.is_inference():
            self.held_source = source
            self.held_source_version = (
                source._version  # noqa: leading-underscore  # torch's in-place write counter
            )
            self.held_row_count = row_count
        else:
            self.held_source = None
        self.pad_start_row = max(self.pad_start_row, row_count)

    def record_reset(self, first_row: int, end_row: int) -> None:
        if (
            self.pad_start_row < self.pad_end_row
            and first_row <= self.pad_end_row
            and self.pad_start_row <= end_row
        ):
            self.pad_start_row = min(self.pad_start_row, first_row)
            self.pad_end_row = max(self.pad_end_row, end_row)
        else:
            self.pad_start_row, self.pad_end_row = first_row, end_row
        if self.held_source is not None and first_row < self.held_row_count:
            self.held_source = None
        else:
            pass

    def forget(self) -> None:
        self.held_source = None
        self.pad_start_row = self.pad_end_row = 0


class CohereAsrV2DecodeReplayFill:
    """The registry's fill_from without the writes whose bytes are already in place.

    Buffer contents after every fill equal the shared fill's, byte for byte: a held
    batch tensor is not copied again while unchanged, a padded tail already holding the
    pad value is not reset again, and the rest goes out in one foreach copy.
    """

    def __init__(self, registry: CudaGraphBufferRegistry) -> None:
        self.registry_fill_from = registry.fill_from
        slots = [registry.get_slot(name) for name in registry.slot_names()]
        self.slot_states: list[DecodeSlotFillState] = []
        with torch.inference_mode(False):
            for slot in slots:
                if slot.padding_policy in RESET_PADDING_POLICIES:
                    pad_value = (
                        0
                        if slot.padding_policy is PaddingPolicy.ZERO
                        else slot.pad_value
                    )
                    pad_rows = torch.full(
                        (slot.buffer.shape[-1 if slot.slice_fn else 0],),
                        pad_value,
                        dtype=slot.dtype,
                        device=slot.buffer.device,
                    )
                else:
                    pad_rows = None
                self.slot_states.append(
                    DecodeSlotFillState(
                        slot=slot,
                        is_host=(
                            slot.device is not None
                            and torch.device(slot.device).type == "cpu"
                        ),
                        pad_rows=pad_rows,
                    )
                )
        self.copied_states = [
            state
            for state in self.slot_states
            if state.slot.copy_from_fb and state.slot.slice_fn is None
        ]
        self.sliced_copy_slot_names = [
            slot.name for slot in slots if slot.copy_from_fb and slot.slice_fn
        ]
        self.padded_states = [
            state
            for state in self.slot_states
            if state.pad_rows is not None and state.slot.axis != "none"
        ]
        self.post_fill_slots = [slot for slot in slots if slot.post_fill is not None]
        self.destination_views: dict[ReplayShape, list[torch.Tensor]] = {}
        self.fill_contexts: dict[ReplayShape, FillContext] = {}
        self.padding_pairs: dict[
            PaddedTailKey, list[tuple[torch.Tensor, torch.Tensor]]
        ] = {}
        self.has_filled = False

    def forget(self) -> None:
        """Drop what the buffers are known to hold, after a write outside this fill."""
        for state in self.slot_states:
            state.forget()

    def cache_replay_shape(self, replay_shape: ReplayShape) -> list[torch.Tensor]:
        raw_bs, padded_bs, raw_num_tokens, padded_num_tokens = replay_shape
        with torch.inference_mode(False):
            destinations = [
                state.slot.buffer[
                    : raw_bs if state.slot.axis == "bs" else raw_num_tokens
                ]
                for state in self.copied_states
            ]
        self.destination_views[replay_shape] = destinations
        self.fill_contexts[replay_shape] = FillContext(
            raw_bs=raw_bs,
            padded_bs=padded_bs,
            raw_num_tokens=raw_num_tokens,
            padded_num_tokens=padded_num_tokens,
        )
        return destinations

    def cache_padding_rows(
        self, state: DecodeSlotFillState, first_row: int, end_row: int
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        slot = state.slot
        with torch.inference_mode(False):
            if slot.slice_fn is not None:
                # The same tail GraphSlot.reset_padding resets, one contiguous row per leading index.
                tails = list(
                    slot.slice_fn(slot.buffer, end_row)[..., first_row:end_row]
                )
            else:
                tails = [slot.buffer[first_row:end_row]]
            pairs = [(tail, state.pad_rows[: end_row - first_row]) for tail in tails]
        self.padding_pairs[(slot.name, first_row, end_row)] = pairs
        return pairs

    def fill_from(
        self,
        forward_batch: ForwardBatch,
        *,
        raw_bs: int,
        padded_bs: int,
        raw_num_tokens: int,
        padded_num_tokens: int,
        pp_proxy_tensors: PPProxyTensors | None = None,
        skip_slots: frozenset[str] = frozenset(),
    ) -> None:
        if (
            skip_slots
            or pp_proxy_tensors is not None
            or any(
                isinstance(getattr(forward_batch, name), torch.Tensor)
                for name in self.sliced_copy_slot_names
            )
        ):
            self.forget()
            self.registry_fill_from(
                forward_batch,
                raw_bs=raw_bs,
                padded_bs=padded_bs,
                raw_num_tokens=raw_num_tokens,
                padded_num_tokens=padded_num_tokens,
                pp_proxy_tensors=pp_proxy_tensors,
                skip_slots=skip_slots,
            )
            return
        else:
            pass
        replay_shape = (raw_bs, padded_bs, raw_num_tokens, padded_num_tokens)
        destinations = self.destination_views.get(replay_shape)
        if destinations is None:
            destinations = self.cache_replay_shape(replay_shape)
        else:
            pass
        device_destinations: list[torch.Tensor] = []
        device_sources: list[torch.Tensor] = []
        for state, destination in zip(self.copied_states, destinations, strict=True):
            source = getattr(forward_batch, state.slot.name)
            if not isinstance(source, torch.Tensor):
                continue
            else:
                pass
            row_count = destination.shape[0]
            if state.holds(source, row_count):
                pass
            elif state.is_host or source.dtype != destination.dtype:
                destination.copy_(source)
            else:
                device_destinations.append(destination)
                device_sources.append(source)
            state.record_copy(source, row_count)
        for state in self.padded_states:
            if state.slot.axis == "bs":
                first_row, end_row = raw_bs, padded_bs
            else:
                first_row, end_row = raw_num_tokens, padded_num_tokens
            if first_row >= end_row or (
                state.pad_start_row <= first_row and end_row <= state.pad_end_row
            ):
                continue
            else:
                pass
            pairs = self.padding_pairs.get((state.slot.name, first_row, end_row))
            if pairs is None:
                pairs = self.cache_padding_rows(state, first_row, end_row)
            else:
                pass
            for tail, pad_rows in pairs:
                if state.is_host:
                    tail.copy_(pad_rows)
                else:
                    device_destinations.append(tail)
                    device_sources.append(pad_rows)
            state.record_reset(first_row, end_row)
        if device_destinations:
            torch._foreach_copy_(  # noqa: leading-underscore  # torch's multi-tensor copy
                device_destinations, device_sources
            )
        else:
            pass
        fill_context = self.fill_contexts[replay_shape]
        for slot in self.post_fill_slots:
            slot.post_fill(slot.buffer, forward_batch, fill_context)
        if not self.has_filled:
            self.has_filled = True
            logger.info("Cohere ASR v2 decode graph inputs use the fast replay fill")
        else:
            pass


def unsupported_slot_name(registry: CudaGraphBufferRegistry) -> str | None:
    """The first enabled slot the fast fill cannot copy or reset like the shared fill."""
    for name in registry.slot_names():
        slot = registry.get_slot(name)
        if slot.buffer is None or slot.source_fn is not None:
            return name
        elif slot.copy_from_fb and (
            name not in COPIED_SLOT_NAMES
            or slot.axis == "none"
            or (
                slot.slice_fn is not None
                and (name != "mrope_positions" or slot.buffer.dim() != 2)
            )
        ):
            return name
        elif not slot.copy_from_fb and (slot.post_fill is None or slot.axis != "none"):
            return name
        elif (
            slot.padding_policy is PaddingPolicy.FILL_SENTINEL
            and slot.pad_value is None
        ):
            return name
        else:
            pass
    return None


def install_cohere_asr_v2_decode_replay_fill(
    sglang_runner: SGLModelRunner,
) -> CohereAsrV2DecodeReplayFill | None:
    """Give this runner's decode graph registry the fast fill; None when a write outside fill_from could reach its buffers."""
    graph_runner = sglang_runner.decode_cuda_graph_runner
    prefill_runner = sglang_runner.prefill_cuda_graph_runner
    eager_runner = sglang_runner.eager_runner
    if not isinstance(graph_runner, DecodeCudaGraphRunner) or not isinstance(
        eager_runner, EagerRunner
    ):
        reason = "decode CUDA graphs are off"
    elif not graph_runner.model_runner.spec_algorithm.is_none() or graph_runner.is_dllm:
        reason = (
            "speculative and diffusion replays stage graph inputs outside fill_from"
        )
    elif (slot_name := unsupported_slot_name(graph_runner.buffer_registry)) is not None:
        reason = f"slot {slot_name} needs the shared fill"
    elif isinstance(prefill_runner, PrefillCudaGraphRunner):
        registry = graph_runner.buffer_registry
        decode_storages = {
            registry.get_slot(name).buffer.untyped_storage().data_ptr()
            for name in registry.slot_names()
        }
        prefill_registry = prefill_runner.buffer_registry
        prefill_tensors = [
            getattr(prefill_runner.buffers, buffer_field.name)
            for buffer_field in dataclasses.fields(prefill_runner.buffers)
        ] + [
            prefill_registry.get_slot(name).buffer
            for name in prefill_registry.slot_names()
        ]
        shared_storages = decode_storages & {
            tensor.untyped_storage().data_ptr()
            for tensor in prefill_tensors
            if isinstance(tensor, torch.Tensor)
        }
        reason = (
            "the prefill graph runner shares decode input storage"
            if shared_storages
            else None
        )
    elif prefill_runner is None or prefill_runner is eager_runner:
        reason = None
    else:
        reason = f"prefill runs on an unrecognized {type(prefill_runner).__name__}"
    if reason is not None:
        logger.info(f"Cohere ASR v2 fast decode replay fill stays off: {reason}")
        return None
    else:
        pass

    replay_fill = CohereAsrV2DecodeReplayFill(graph_runner.buffer_registry)
    graph_runner.buffer_registry.fill_from = replay_fill.fill_from
    eager_load_batch = eager_runner.load_batch
    graph_capture = graph_runner.capture

    # note (0xjeffro): the eager registry coalesces its batch-axis buffers with the decode graph's through the process-wide input-buffer pool.
    def load_eager_batch(
        forward_batch: ForwardBatch, pp_proxy_tensors: PPProxyTensors | None = None
    ) -> ForwardBatch:
        replay_fill.forget()
        return eager_load_batch(forward_batch, pp_proxy_tensors)

    def capture_graphs() -> None:
        try:
            graph_capture()
        finally:
            replay_fill.forget()

    eager_runner.load_batch = load_eager_batch
    graph_runner.capture = capture_graphs
    logger.info(
        "Cohere ASR v2 decode graph inputs skip unchanged batch tensors and padding "
        "already reset"
    )
    return replay_fill
