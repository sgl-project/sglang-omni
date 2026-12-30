# SPDX-License-Identifier: Apache-2.0
"""Step-level continuous batching of the Euler samplers over packed target tokens.

Each request owns one latent slot and one persistent condition-token span in the shared KV pool, moving one Euler step per batcher step so requests join or leave between any two steps. Active conditioned rows and dropped CFG branch rows are packed end to end into a single token sequence with zero inter-request padding; FlashAttention attends to each row's frames and retained condition tokens through a one-token page table.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import torch

from sglang_omni.models.irodori_tts.attention import (
    PagedContext,
    build_scheduler_metadata,
    device_tensor,
    flash_kernels,
)
from sglang_omni.models.irodori_tts.encoders import bucket
from sglang_omni.models.irodori_tts.model import IrodoriModel
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import DeviceGraphPool, ReplayableGraph

# note (XXXXRT666): rectified flow sampling starts just below t = 1, as in training; MeanFlow starts at 1
RECTIFIED_FLOW_START = 0.999
# note (shichangs): cache two maximum-length schedules and allow extra rows only when concurrent clips need them
MODULATION_CACHE_ROWS = 256
GUIDED_CONDITIONS = ("text", "speaker", "voice", "style")
SEGMENT_NAMES = ("text", "speaker", "voice", "style", "untagged", "latent")
SEGMENT_IDS = {name: index for index, name in enumerate(SEGMENT_NAMES)}
CONDITIONED_SEGMENTS = (True, True, True, True, False, True)
# note (XXXXRT666): a capture costs about two eager steps and a replay saves most of one, so a rectified-flow layout captures only when it keeps its membership for this many more steps
GRAPH_MIN_STEPS = 4
# note (XXXXRT666): launch-bound steps round their packed tokens, row count, max query length and page width to these buckets so requests share a small set of CUDA graphs without thrashing
GRAPH_TOKEN_BUCKETS = (
    64,
    128,
    192,
    256,
    384,
    512,
    640,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    5120,
    6144,
    7168,
    8192,
    10240,
    12288,
    14336,
    16384,
)
GRAPH_ROW_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)
GRAPH_FRAME_BUCKETS = (128, 256, 512, 1024, 1500, 2048)
GRAPH_WIDTH_BUCKETS = (256, 512, 1024, 2048, 4096)
GRAPH_CACHE_ENTRIES = 128
# note (siju-samuel): on an XPU B60 a replayed step took 0.28 to 0.60 of an eager one up to 256 packed tokens, 0.91 at 384 and 1.03 to 1.68 from 512, where padding sends attention to its masked fallback
XPU_GRAPH_MAX_TOKENS = 256
INITIAL_CONDITION_TOKENS_PER_REQUEST = 256
INITIAL_FRAME_TOKENS_PER_REQUEST = 512
MIN_CONDITION_CAPACITY = 16
MIN_FRAME_CAPACITY = 64
# note (XXXXRT666): the tag branch reads the transcript without its tags in place of the full transcript; every branch keeps a continuation's preceding audio, as in the original
BRANCH_SEGMENTS = {
    "text": (False, True, True, True, False, True),
    "speaker": (True, False, True, True, False, True),
    "voice": (True, True, False, True, False, True),
    "style": (True, True, True, False, False, True),
    "tag": (False, True, True, True, True, True),
}

GraphKey = tuple[int, int, int, int]


@dataclass(frozen=True, kw_only=True)
class GuidanceSettings:
    """One request's guidance: scales, the flow time each condition's guidance starts at, and which conditions it has."""

    scales: dict[str, float]
    start_times: dict[str, float]
    end_time: float
    tag_scale: float
    tag_start_time: float
    present: dict[str, bool]
    has_tag_branch: bool

    def branches(self, flow_time: float) -> tuple[tuple[str, float], ...]:
        """Dropped branches and their coefficients at flow_time."""
        branches = []
        for name in GUIDED_CONDITIONS:
            if (
                self.present[name]
                and self.scales[name] > 0
                and self.start_times[name] <= flow_time <= self.end_time
            ):
                branches.append((name, self.scales[name]))
            else:
                pass
        # note (XXXXRT666): text guidance splits into words (untagged - null) and tags (full - untagged); the tag coefficient is the tag scale minus the text scale already applied to (full - null)
        tag_coefficient = (
            self.tag_scale if self.tag_start_time <= flow_time <= self.end_time else 0.0
        ) - (
            self.scales["text"]
            if self.present["text"]
            and self.start_times["text"] <= flow_time <= self.end_time
            else 0.0
        )
        if self.has_tag_branch and tag_coefficient != 0:
            branches.append(("tag", tag_coefficient))
        else:
            pass
        return tuple(branches)


@dataclass(kw_only=True)
class FlowRequest:
    """One request's sampling state. keys and values (layers, tokens, heads, head_dim) hold its condition tokens; segments names each token's condition; target_start is the rotary position of the first target frame, the length of a continuation's preceding audio."""

    request_id: str
    frames: int
    num_steps: int
    guidance: GuidanceSettings | None
    keys: torch.Tensor
    values: torch.Tensor
    segments: np.ndarray
    noise: torch.Tensor
    use_nonuniform_steps: bool = False
    target_start: int = 0
    step: int = 0
    slot: int = -1
    condition_start: int = 0
    branch_offsets: dict[tuple[bool, ...], np.ndarray] = field(default_factory=dict)

    def step_stride(self, step: int) -> int:
        """Number of intervals on the original time grid covered by one Euler update."""
        # note (XXXXRT666): preserve the first 14 and last two intervals of the 40-step grid. The eight triples in between still land on the guidance boundary at 20.
        if self.use_nonuniform_steps and 14 <= step < 38:
            return 3
        else:
            return 1


@dataclass(kw_only=True)
class StepLayout:
    """Device buffers of one packed arrangement of rows, reused while no request joins, leaves or crosses a guidance boundary."""

    table_index: torch.Tensor
    table_step: torch.Tensor
    token_slot: torch.Tensor
    token_weight: torch.Tensor
    context: PagedContext
    table: torch.Tensor
    steps_left: int
    graph_key: GraphKey | None = None
    steps_taken: int = 0
    graph: ReplayableGraph | None = None
    combine_index: torch.Tensor | None = None


@dataclass(kw_only=True)
class FinishedRequest:
    request: FlowRequest
    latents: torch.Tensor


def branch_combine_index(
    rows: list[tuple[int, tuple[bool, ...], float]],
    row_frames: np.ndarray,
    query_starts: np.ndarray,
    request_count: int,
    token_count: int,
) -> np.ndarray:
    """Tokens summed into each packed token's slot, (1 + len(BRANCH_SEGMENTS), token_count): a conditioned frame's own token first, then its branch rows in packing order; token_count stands for nothing, so branch and padding tokens add zero."""
    frames = int(query_starts[request_count])
    combine = np.full(
        (len(BRANCH_SEGMENTS) + 1, token_count), token_count, dtype=np.int64
    )
    combine[0, :frames] = np.arange(frames)
    filled = np.ones(request_count, dtype=np.int64)
    for row in range(request_count, len(rows)):
        index = rows[row][0]
        start = int(query_starts[index])
        count = int(row_frames[row])
        combine[filled[index], start : start + count] = query_starts[row] + np.arange(
            count
        )
        filled[index] += 1
    return combine


def condition_offsets(request: FlowRequest, allowed: tuple[bool, ...]) -> np.ndarray:
    cached = request.branch_offsets.get(allowed)
    if cached is not None:
        return cached
    else:
        offsets = np.flatnonzero(np.asarray(allowed)[request.segments]).astype(np.int32)
        request.branch_offsets[allowed] = offsets
        return offsets


@dataclass(kw_only=True)
class FlowBatcher:
    """Runs every admitted request one packed Euler step per call to step."""

    model: IrodoriModel
    max_requests: int
    device: torch.device
    graph_max_row_frames: int
    active: list[FlowRequest] = field(default_factory=list)
    table_offsets: dict[int, int] = field(default_factory=dict)
    table: torch.Tensor | None = None
    layout_key: tuple[object, ...] | None = None
    layout: StepLayout | None = None
    key_pool: torch.Tensor | None = None
    value_pool: torch.Tensor | None = None
    condition_capacity: int = 0
    frame_capacity: int = 0
    free_spans: list[tuple[int, int]] = field(default_factory=list)
    layer_offsets: torch.Tensor | None = None
    capture_stream: torch.Stream | None = None
    graph_pool: DeviceGraphPool | None = None
    captures: OrderedDict[GraphKey, StepLayout] = field(default_factory=OrderedDict)

    def __post_init__(self) -> None:
        config = self.model.config
        # note (XXXXRT666): one trailing dummy slot absorbs bucket-padding writes without touching any active request
        self.slots = torch.zeros(
            self.max_requests + 1,
            config.max_clip_frames,
            config.latent_dim,
            device=self.device,
        )
        self.free_slots = list(range(self.max_requests))

    @property
    def is_meanflow(self) -> bool:
        return self.model.config.is_meanflow

    def flow_time(self, step: int, num_steps: int) -> float:
        start = 1.0 if self.is_meanflow else RECTIFIED_FLOW_START
        return start * (1.0 - step / num_steps)

    def table_offset(self, num_steps: int) -> int:
        """Find or build a schedule's modulation rows, reclaiming inactive schedules when the cache fills."""
        offset = self.table_offsets.get(num_steps)
        if offset is not None:
            return offset
        else:
            pass
        times = torch.tensor(
            [self.flow_time(step, num_steps) for step in range(num_steps)],
            device=self.device,
        )
        intervals = (
            torch.full_like(times, 1.0 / num_steps) if self.is_meanflow else None
        )
        rows = self.model.step_modulations(times, intervals)
        if self.table is None:
            offset = 0
            self.table = rows
        elif self.table.shape[1] + num_steps <= MODULATION_CACHE_ROWS:
            offset = self.table.shape[1]
            self.table = torch.cat((self.table, rows), dim=1)
        else:
            offset = 0
            active_offsets: dict[int, int] = {}
            active_rows = []
            for steps in dict.fromkeys(request.num_steps for request in self.active):
                start = self.table_offsets[steps]
                active_rows.append(self.table[:, start : start + steps])
                active_offsets[steps] = offset
                offset += steps
            self.table = torch.cat([*active_rows, rows], dim=1) if active_rows else rows
            self.table_offsets = active_offsets
        self.table_offsets[num_steps] = offset
        # note (XXXXRT666): captured steps read the table tensor they were captured with
        self.clear_captures()
        return offset

    def clear_captures(self) -> None:
        """Drop every cached graph and its pool handle so the next capture allocates a fresh pool."""
        # note (XXXXRT666): PyTorch releases a graph pool once its last CUDAGraph dies, so reusing the old handle fails inside CUDACachingAllocator
        self.captures.clear()
        self.layout = None
        self.layout_key = None
        self.graph_pool = None

    def grow_pool(
        self, dtype: torch.dtype, min_condition: int, min_frames: int
    ) -> None:
        """Allocate or compact the persistent KV pool, keeping page 0 zeroed for padding and dummy rows."""
        config = self.model.config
        layers = config.num_layers
        heads = config.num_heads
        head_dim = config.model_dim // heads
        new_condition = max(
            self.condition_capacity,
            MIN_CONDITION_CAPACITY,
            self.max_requests * INITIAL_CONDITION_TOKENS_PER_REQUEST,
        )
        while new_condition < min_condition:
            new_condition *= 2
        new_frames = max(
            self.frame_capacity,
            MIN_FRAME_CAPACITY,
            self.max_requests * INITIAL_FRAME_TOKENS_PER_REQUEST,
        )
        while new_frames < min_frames:
            new_frames *= 2
        new_key = torch.empty(
            (layers * new_condition + new_frames, 1, heads, head_dim),
            dtype=dtype,
            device=self.device,
        )
        new_value = torch.empty_like(new_key)
        new_key[0].zero_()
        new_value[0].zero_()
        cursor = 1
        if self.key_pool is not None and self.value_pool is not None:
            old_frames_start = layers * self.condition_capacity
            new_frames_start = layers * new_condition
            old_key_bank = self.key_pool[:old_frames_start].view(
                layers, self.condition_capacity, heads, head_dim
            )
            old_value_bank = self.value_pool[:old_frames_start].view(
                layers, self.condition_capacity, heads, head_dim
            )
            new_key_bank = new_key[:new_frames_start].view(
                layers, new_condition, heads, head_dim
            )
            new_value_bank = new_value[:new_frames_start].view(
                layers, new_condition, heads, head_dim
            )
            for request in self.active:
                token_count = int(request.segments.shape[0])
                if token_count > 0:
                    old_start = request.condition_start
                    new_key_bank[:, cursor : cursor + token_count].copy_(
                        old_key_bank[:, old_start : old_start + token_count]
                    )
                    new_value_bank[:, cursor : cursor + token_count].copy_(
                        old_value_bank[:, old_start : old_start + token_count]
                    )
                    request.condition_start = cursor
                    cursor += token_count
                else:
                    pass
        else:
            pass
        self.key_pool = new_key
        self.value_pool = new_value
        self.condition_capacity = new_condition
        self.frame_capacity = new_frames
        self.free_spans = (
            [(cursor, new_condition - cursor)] if cursor < new_condition else []
        )
        self.layer_offsets = (
            torch.arange(layers, device=self.device, dtype=torch.int32)[:, None, None]
            * new_condition
        )
        self.clear_captures()

    def allocate_condition(self, token_count: int) -> int | None:
        if token_count == 0:
            return 0
        else:
            pass
        for index, (span_start, span_length) in enumerate(self.free_spans):
            if span_length >= token_count:
                remainder = span_length - token_count
                if remainder > 0:
                    self.free_spans[index] = (span_start + token_count, remainder)
                else:
                    self.free_spans.pop(index)
                return span_start
            else:
                pass
        return None

    def free_condition(self, start: int, token_count: int) -> None:
        if token_count <= 0:
            return
        else:
            pass
        end = start + token_count
        merged: list[tuple[int, int]] = []
        inserted = False
        for span_start, span_length in self.free_spans:
            span_end = span_start + span_length
            if span_end < start:
                merged.append((span_start, span_length))
            elif end < span_start:
                if not inserted:
                    merged.append((start, end - start))
                    inserted = True
                else:
                    pass
                merged.append((span_start, span_length))
            else:
                start = min(start, span_start)
                end = max(end, span_end)
        if not inserted:
            merged.append((start, end - start))
        else:
            pass
        self.free_spans = merged

    @torch.inference_mode()
    def admit(self, requests: list[FlowRequest]) -> None:
        if not requests:
            return
        else:
            assert len(requests) <= len(self.free_slots)
        config = self.model.config
        layers = config.num_layers
        heads = config.num_heads
        head_dim = config.model_dim // heads
        for request in requests:
            token_count = int(request.segments.shape[0])
            pool_dtype = (
                request.keys.dtype
                if token_count > 0
                else self.model.in_proj.weight.dtype
            )
            if self.key_pool is None:
                self.grow_pool(pool_dtype, token_count + 1, request.frames)
            else:
                pass
            start = self.allocate_condition(token_count)
            if start is None:
                used = sum(int(item.segments.shape[0]) for item in self.active)
                self.grow_pool(pool_dtype, used + token_count + 1, self.frame_capacity)
                start = self.allocate_condition(token_count)
                assert start is not None
            else:
                pass
            if token_count > 0:
                assert self.key_pool is not None and self.value_pool is not None
                frames_start = layers * self.condition_capacity
                self.key_pool[:frames_start].view(
                    layers, self.condition_capacity, heads, head_dim
                )[:, start : start + token_count].copy_(request.keys)
                self.value_pool[:frames_start].view(
                    layers, self.condition_capacity, heads, head_dim
                )[:, start : start + token_count].copy_(request.values)
            else:
                pass
            request.condition_start = start
            request.slot = self.free_slots.pop()
            self.slots[request.slot, : request.frames] = request.noise
            self.table_offset(request.num_steps)
            self.active.append(request)
        self.layout_key = None

    def remove(self, request_ids: set[str]) -> list[FlowRequest]:
        removed = [
            request for request in self.active if request.request_id in request_ids
        ]
        for request in removed:
            self.active.remove(request)
            self.free_slots.append(request.slot)
            self.free_condition(request.condition_start, int(request.segments.shape[0]))
            request.condition_start = 0
        if removed:
            self.layout_key = None
        else:
            pass
        if (
            not self.active
            and self.table is not None
            and self.table.shape[1] > MODULATION_CACHE_ROWS
        ):
            self.table = None
            self.table_offsets.clear()
            self.clear_captures()
        else:
            pass
        return removed

    def request_branches(self, request: FlowRequest) -> tuple[tuple[str, float], ...]:
        return self.request_branches_at(request, request.step)

    def resolve_graph_key(
        self, valid_tokens: int, row_count: int, max_frames: int, max_page_count: int
    ) -> GraphKey | None:
        if self.device.type == "xpu":
            max_tokens = min(self.graph_max_row_frames, XPU_GRAPH_MAX_TOKENS)
        else:
            max_tokens = self.graph_max_row_frames
        if self.device.type not in ("cuda", "xpu") or valid_tokens > max_tokens:
            return None
        else:
            token_bucket = bucket(valid_tokens, GRAPH_TOKEN_BUCKETS)
            row_bucket = bucket(row_count, GRAPH_ROW_BUCKETS)
        if token_bucket is None or row_bucket is None:
            return None
        else:
            pad_tokens = token_bucket - valid_tokens
            frame_bucket = bucket(max(max_frames, pad_tokens), GRAPH_FRAME_BUCKETS)
            width_bucket = bucket(max_page_count, GRAPH_WIDTH_BUCKETS)
        if frame_bucket is None or width_bucket is None:
            return None
        else:
            return (token_bucket, row_bucket, frame_bucket, width_bucket)

    def allocate_layout(
        self,
        token_count: int,
        row_slots: int,
        max_query_length: int,
        width: int,
        steps_left: int,
        graph_key: GraphKey | None,
    ) -> StepLayout:
        assert self.key_pool is not None and self.value_pool is not None
        assert self.table is not None
        layers = self.model.config.num_layers
        frames_start = layers * self.condition_capacity
        context = PagedContext(
            key_pool=self.key_pool,
            value_pool=self.value_pool,
            page_tables=torch.empty(
                (layers, row_slots, width), dtype=torch.int32, device=self.device
            ),
            page_counts=torch.empty(
                (row_slots,), dtype=torch.int32, device=self.device
            ),
            query_starts=torch.empty(
                (row_slots + 1,), dtype=torch.int32, device=self.device
            ),
            token_rows=torch.empty(
                (token_count,), dtype=torch.int32, device=self.device
            ),
            token_frames=torch.empty(
                (token_count,), dtype=torch.int32, device=self.device
            ),
            token_positions=torch.empty(
                (token_count,), dtype=torch.int32, device=self.device
            ),
            max_query_length=max_query_length,
            frames_start=frames_start,
            kernels=flash_kernels(self.device, self.key_pool.dtype),
        )
        return StepLayout(
            table_index=torch.empty((row_slots,), dtype=torch.long, device=self.device),
            table_step=torch.empty((row_slots,), dtype=torch.long, device=self.device),
            token_slot=torch.empty(
                (token_count,), dtype=torch.long, device=self.device
            ),
            token_weight=torch.empty(
                (token_count,), dtype=torch.float32, device=self.device
            ),
            context=context,
            table=self.table,
            steps_left=steps_left,
            graph_key=graph_key,
            combine_index=(
                torch.empty(
                    (len(BRANCH_SEGMENTS) + 1, token_count),
                    dtype=torch.long,
                    device=self.device,
                )
                if self.device.type == "xpu"
                else None
            ),
        )

    def prepare_layout(
        self, branches: list[tuple[tuple[str, float], ...]]
    ) -> StepLayout:
        """Build or reuse a packed layout for all active requests and their CFG branches in a single contiguous batch."""
        requests = self.active
        config = self.model.config
        layers = config.num_layers
        heads = config.num_heads
        head_dim = config.model_dim // heads
        max_clip_frames = config.max_clip_frames
        rows: list[tuple[int, tuple[bool, ...], float]] = []
        strides = [request.step_stride(request.step) for request in requests]
        step_sizes = [
            self.flow_time(stride, request.num_steps)
            - self.flow_time(0, request.num_steps)
            for request, stride in zip(requests, strides, strict=True)
        ]
        for index, (step_size, request_branches) in enumerate(
            zip(step_sizes, branches, strict=True)
        ):
            conditioned_scale = 1.0 + sum(
                coefficient for _, coefficient in request_branches
            )
            rows.append((index, CONDITIONED_SEGMENTS, step_size * conditioned_scale))
        for index, (step_size, request_branches) in enumerate(
            zip(step_sizes, branches, strict=True)
        ):
            for name, coefficient in request_branches:
                rows.append((index, BRANCH_SEGMENTS[name], -step_size * coefficient))
        row_count = len(rows)
        row_frames = np.array(
            [requests[index].frames for index, _, _ in rows], dtype=np.int32
        )
        token_offsets_list = [
            condition_offsets(requests[index], allowed) for index, allowed, _ in rows
        ]
        max_page_count = max(
            int(row_frames[row]) + int(token_offsets_list[row].shape[0])
            for row in range(row_count)
        )
        valid_tokens = int(row_frames.sum())
        max_frames = int(row_frames.max())
        graph_key = self.resolve_graph_key(
            valid_tokens, row_count, max_frames, max_page_count
        )
        if graph_key is not None:
            token_count, row_bucket, max_query_length, width = graph_key
            # note (XXXXRT666): one extra row holds the bucket's trailing padding tokens, leaving real rows untouched
            row_slots = row_bucket + 1
        else:
            token_count = valid_tokens
            row_slots = row_count
            max_query_length = max_frames
            width = max_page_count
        if self.key_pool is None or token_count > self.frame_capacity:
            pool_dtype = (
                self.key_pool.dtype
                if self.key_pool is not None
                else self.model.in_proj.weight.dtype
            )
            self.grow_pool(
                pool_dtype,
                max(self.condition_capacity, MIN_CONDITION_CAPACITY),
                token_count,
            )
        else:
            pass
        assert self.key_pool is not None and self.layer_offsets is not None
        frames_start = layers * self.condition_capacity
        pad_tokens = token_count - valid_tokens
        dummy_slot = self.max_requests * max_clip_frames

        # note (XXXXRT666): pack every int32 layout array into one pinned host buffer so the batch uploads in a single async copy
        base_table_size = row_slots * width
        total_ints = token_count * 4 + (row_slots + 1) + row_slots * 3 + base_table_size
        packed_host = np.zeros(total_ints, dtype=np.int32)
        cursor = 0
        token_rows_host = packed_host[cursor : cursor + token_count]
        cursor += token_count
        token_frames_host = packed_host[cursor : cursor + token_count]
        cursor += token_count
        token_positions_host = packed_host[cursor : cursor + token_count]
        cursor += token_count
        token_slot_host = packed_host[cursor : cursor + token_count]
        cursor += token_count
        query_starts_host = packed_host[cursor : cursor + row_slots + 1]
        cursor += row_slots + 1
        page_counts_host = packed_host[cursor : cursor + row_slots]
        cursor += row_slots
        table_index_host = packed_host[cursor : cursor + row_slots]
        cursor += row_slots
        table_step_host = packed_host[cursor : cursor + row_slots]
        cursor += row_slots
        base_table_host = packed_host[cursor : cursor + base_table_size].reshape(
            row_slots, width
        )

        np.cumsum(row_frames, out=query_starts_host[1 : row_count + 1])
        query_starts_host[row_count + 1 :] = token_count
        real_rows = np.repeat(np.arange(row_count, dtype=np.int32), row_frames)
        real_frames = np.arange(valid_tokens, dtype=np.int32) - np.repeat(
            query_starts_host[:row_count], row_frames
        )
        row_slot_bases = np.array(
            [requests[index].slot * max_clip_frames for index, _, _ in rows],
            dtype=np.int32,
        )
        row_starts = np.array(
            [requests[index].target_start for index, _, _ in rows], dtype=np.int32
        )
        token_rows_host[:valid_tokens] = real_rows
        token_frames_host[:valid_tokens] = real_frames
        token_positions_host[:valid_tokens] = real_frames + np.repeat(
            row_starts, row_frames
        )
        token_slot_host[:valid_tokens] = (
            np.repeat(row_slot_bases, row_frames) + real_frames
        )
        if pad_tokens > 0:
            token_rows_host[valid_tokens:] = row_count
            token_slot_host[valid_tokens:] = dummy_slot
            page_counts_host[row_count] = 1
        else:
            pass

        row_weights_host = np.zeros(row_slots, dtype=np.float32)
        for row, (index, _, weight) in enumerate(rows):
            request = requests[index]
            frames = int(row_frames[row])
            offsets = token_offsets_list[row]
            token_length = int(offsets.shape[0])
            base_table_host[row, :frames] = (
                frames_start
                + int(query_starts_host[row])
                + np.arange(frames, dtype=np.int32)
            )
            if token_length > 0:
                base_table_host[row, frames : frames + token_length] = (
                    request.condition_start + offsets
                )
            else:
                pass
            page_counts_host[row] = frames + token_length
            table_index_host[row] = self.table_offsets[request.num_steps] + request.step
            table_step_host[row] = strides[index]
            row_weights_host[row] = weight

        steps_left = min(
            self.steps_in_phase(request, request_branches)
            for request, request_branches in zip(requests, branches, strict=True)
        )
        cached = self.captures.get(graph_key) if graph_key is not None else None
        if cached is not None:
            self.captures.move_to_end(graph_key)
            layout = cached
            layout.steps_left = steps_left
            layout.steps_taken = 0
        else:
            layout = self.allocate_layout(
                token_count, row_slots, max_query_length, width, steps_left, graph_key
            )

        packed_device = self.device_tensor(packed_host, torch.int32)
        row_weights_device = self.device_tensor(row_weights_host, torch.float32)
        cursor = 0
        layout.context.token_rows.copy_(packed_device[cursor : cursor + token_count])
        cursor += token_count
        layout.context.token_frames.copy_(packed_device[cursor : cursor + token_count])
        cursor += token_count
        layout.context.token_positions.copy_(
            packed_device[cursor : cursor + token_count]
        )
        cursor += token_count
        layout.token_slot.copy_(packed_device[cursor : cursor + token_count])
        cursor += token_count
        layout.context.query_starts.copy_(
            packed_device[cursor : cursor + row_slots + 1]
        )
        cursor += row_slots + 1
        layout.context.page_counts.copy_(packed_device[cursor : cursor + row_slots])
        cursor += row_slots
        layout.table_index.copy_(packed_device[cursor : cursor + row_slots])
        cursor += row_slots
        layout.table_step.copy_(packed_device[cursor : cursor + row_slots])
        cursor += row_slots
        base_table_device = packed_device[cursor : cursor + base_table_size].view(
            row_slots, width
        )
        # note (XXXXRT666): expand layer 0's page table to all layers on device; page 0 stays 0 and frame scratch pages stay shared
        is_condition = (base_table_device > 0) & (base_table_device < frames_start)
        layout.context.page_tables.copy_(
            base_table_device[None]
            + torch.where(is_condition[None], self.layer_offsets, 0)
        )
        layout.token_weight.copy_(row_weights_device[layout.context.token_rows.long()])
        if layout.combine_index is not None:
            layout.combine_index.copy_(
                self.device_tensor(
                    branch_combine_index(
                        rows, row_frames, query_starts_host, len(requests), token_count
                    ),
                    torch.long,
                )
            )
        else:
            pass
        metadata = build_scheduler_metadata(
            layout.context, heads, head_dim, self.key_pool.dtype
        )
        if cached is not None:
            existing = layout.context.scheduler_metadata
            if (
                existing is not None
                and metadata is not None
                and metadata.shape == existing.shape
            ):
                existing.copy_(metadata)
            elif existing is None and metadata is None:
                pass
            else:
                layout.graph = None
                layout.context.scheduler_metadata = metadata
                assert graph_key is not None
                self.captures.pop(graph_key, None)
                if not self.captures:
                    self.graph_pool = None
                else:
                    pass
        else:
            layout.context.scheduler_metadata = metadata
        return layout

    def device_tensor(self, values: object, dtype: torch.dtype) -> torch.Tensor:
        return device_tensor(values, dtype, self.device)

    def steps_in_phase(
        self, request: FlowRequest, branches: tuple[tuple[str, float], ...]
    ) -> int:
        """Updates before the request finishes or its branches or step size change."""
        stride = request.step_stride(request.step)
        step = request.step + stride
        while (
            step < request.num_steps
            and request.step_stride(step) == stride
            and self.request_branches_at(request, step) == branches
        ):
            step += stride
        return (step - request.step) // stride

    def request_branches_at(
        self, request: FlowRequest, step: int
    ) -> tuple[tuple[str, float], ...]:
        if request.guidance is None:
            return ()
        else:
            return request.guidance.branches(self.flow_time(step, request.num_steps))

    @torch.inference_mode()
    def step(self) -> list[FinishedRequest]:
        """Advance every active request one Euler update and return the ones that reached flow time 0."""
        branches = [self.request_branches(request) for request in self.active]
        key = tuple(
            (request.request_id, request_branches, request.step_stride(request.step))
            for request, request_branches in zip(self.active, branches, strict=True)
        )
        if key != self.layout_key or self.layout is None:
            self.layout = self.prepare_layout(branches)
            self.layout_key = key
        else:
            pass
        self.run_layout(self.layout)
        finished = []
        for request in self.active:
            request.step += request.step_stride(request.step)
            if request.step == request.num_steps:
                finished.append(
                    FinishedRequest(
                        request=request,
                        latents=self.slots[request.slot, : request.frames].clone(),
                    )
                )
            else:
                pass
        if finished:
            self.remove({item.request.request_id for item in finished})
        else:
            pass
        return finished

    def run_layout(self, layout: StepLayout) -> None:
        """One packed step. Replays a cached graph for its key when available; otherwise runs eagerly once and captures for the rest of the layout."""
        if layout.graph is not None:
            layout.graph.replay()
        elif (
            layout.graph_key is not None
            and self.is_meanflow
            and torch.version.cuda is not None
        ):
            # note (XXXXRT666): a four-step MeanFlow batch can change membership every step, but later batches reuse the same shape
            self.step_layout(layout)
            self.capture_and_store(layout.graph_key, layout)
        elif (
            layout.graph_key is not None
            and layout.steps_taken > 0
            and layout.steps_left - layout.steps_taken >= GRAPH_MIN_STEPS
        ):
            self.capture_and_store(layout.graph_key, layout).replay()
        else:
            self.step_layout(layout)
        layout.steps_taken += 1

    def capture_and_store(self, key: GraphKey, layout: StepLayout) -> ReplayableGraph:
        """Keep a capture for later layouts of its key, dropping the least recently used entry past GRAPH_CACHE_ENTRIES."""
        layout.graph = self.capture(layout)
        self.captures[key] = layout
        self.captures.move_to_end(key)
        while len(self.captures) > GRAPH_CACHE_ENTRIES:
            self.captures.popitem(last=False)
        return layout.graph

    def capture(self, layout: StepLayout) -> ReplayableGraph:
        """Capture one packed step on a side stream; torch.cuda.graph would synchronize and empty the allocator cache on every capture."""
        backend = torch.get_device_module(self.device)
        if self.capture_stream is None:
            self.capture_stream = backend.Stream(device=self.device)
        else:
            pass
        if self.graph_pool is None or not self.captures:
            self.graph_pool = backend.graph_pool_handle()
        else:
            pass
        self.capture_stream.wait_stream(backend.current_stream(self.device))
        # note (XXXXRT666): captures share one memory pool; a step keeps nothing it allocates, and steps replay one at a time on one stream
        with current_platform.get_device_graph_backend(self.device).capture(
            pool=self.graph_pool,
            stream=self.capture_stream,
            thread_local_errors=True,
            reclaim_memory=False,
        ) as graph:
            self.step_layout(layout)
        backend.current_stream(self.device).wait_stream(self.capture_stream)
        return graph

    def step_layout(self, layout: StepLayout) -> None:
        """Device work of one packed Euler step; reads step indices from layout.table_index so a CUDA graph can replay it."""
        flat_slots = self.slots.view(-1, self.model.config.latent_dim)
        modulation = layout.table[:, layout.table_index]
        velocity = self.model.velocity(
            flat_slots[layout.token_slot], modulation, layout.context
        )
        weighted = velocity * layout.token_weight[:, None]
        if layout.combine_index is None:
            flat_slots.index_add_(0, layout.token_slot, weighted)
        else:
            # note (siju-samuel): XPU's index_add_ adds the CFG branch rows of a frame in a different order every run; summing them in a fixed order first keeps a seed reproducible
            padded = torch.cat((weighted, weighted.new_zeros(1, weighted.shape[1])))
            flat_slots.index_add_(
                0, layout.token_slot, padded[layout.combine_index].sum(0)
            )
        layout.table_index.add_(layout.table_step)
