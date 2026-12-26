# SPDX-License-Identifier: Apache-2.0
"""Dual-block cache for the V5 flow sampler: a step reuses the middle DiT blocks' last residual when the front blocks' residual barely moved."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from sglang_omni.platforms import current_platform

if current_platform.is_cuda():
    import triton
    import triton.language as tl
else:
    pass

BlockReplay = Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor]
BlockCacheMode = Literal["off", "auto", "f1", "f2", "f4", "f8", "f16"]
FRONT_BLOCK_COUNTS: dict[BlockCacheMode, int] = {
    "off": 0,
    "auto": 8,
    "f1": 1,
    "f2": 2,
    "f4": 4,
    "f8": 8,
    "f16": 16,
}
# note (XXXXRT666): short schedules such as v5turbo's four steps always evaluate every block.
MIN_FLOW_STEPS = 16
RESIDUAL_EPSILON = 1e-6
# note (XXXXRT666): one program scans the frame partials for all guided rows. Bound it to 32 x 1024 values even at stride one.
MAX_COMPACT_ROWS = 32
# note (XXXXRT666): flooring the single-CTA cache decision tile at 16 x 256 covers up to 8 guided sentences x 1000 frames (stride 4) in one compiled binary.
CACHE_ROWS_BLOCK_MIN = 16
CACHE_SAMPLES_BLOCK_MIN = 256


if current_platform.is_cuda():

    @triton.jit(
        do_not_specialize=[
            "samples",
            "stride",
            "front_pitch",
            "input_pitch",
            "mask_pitch",
            "slots",
        ]
    )
    def residual_partials_kernel(
        front: tl.tensor,
        inputs: tl.tensor,
        previous: tl.tensor,
        mask: tl.tensor,
        residual: tl.tensor,
        partials: tl.tensor,
        samples: tl.tensor,
        stride: tl.tensor,
        front_pitch: tl.tensor,
        input_pitch: tl.tensor,
        mask_pitch: tl.tensor,
        slots: tl.tensor,
        CHANNELS: tl.constexpr,
    ) -> None:
        index = tl.program_id(0)
        row = index // samples
        frame = (index % samples) * stride
        columns = tl.arange(0, CHANNELS)
        offsets = frame * CHANNELS + columns
        # note (XXXXRT666): the front graph can have more frames per row than its input.
        after = tl.load(front + row * front_pitch + offsets).to(tl.float32)
        before = tl.load(inputs + row * input_pitch + offsets).to(tl.float32)
        value = after - before
        if mask is not None:
            valid = tl.load(mask + row * mask_pitch + frame)
            value = tl.where(valid, value, 0.0)
        else:
            pass
        flat = index * CHANNELS + columns
        cached = tl.load(previous + flat)
        tl.store(residual + flat, value)
        tl.store(partials + index, tl.sum(tl.abs(value - cached), axis=0))
        tl.store(partials + slots + index, tl.sum(tl.abs(cached), axis=0))

    @triton.jit(do_not_specialize=["samples", "rows", "threshold"])
    def cache_rows_kernel(
        partials: tl.tensor,
        decisions: tl.tensor,
        indices: tl.tensor,
        samples: tl.tensor,
        rows: tl.tensor,
        threshold: tl.tensor,
        EPSILON: tl.constexpr,
        ROWS: tl.constexpr,
        SAMPLES: tl.constexpr,
    ) -> None:
        row = tl.arange(0, ROWS)
        sample = tl.arange(0, SAMPLES)
        valid = (row[:, None] < rows) & (sample[None, :] < samples)
        offsets = row[:, None] * samples + sample[None, :]
        delta = tl.sum(tl.load(partials + offsets, mask=valid, other=0.0), axis=1)
        norm = tl.sum(
            tl.load(partials + rows * samples + offsets, mask=valid, other=0.0), axis=1
        )
        reuse = delta / (norm + EPSILON) < threshold
        tl.store(decisions + row, reuse, mask=row < rows)
        count = tl.cumsum((~reuse).to(tl.int32), axis=0)
        tl.store(indices + count - 1, row, mask=(row < rows) & ~reuse)

else:
    pass


@dataclass(frozen=True, kw_only=True)
class BlockCacheConfig:
    """mode sets how many front blocks run every step; threshold bounds the relative L1 change of their residual, measured on every downsample-th frame, for which a step skips the middle blocks; the first warmup_steps steps run every block."""

    mode: BlockCacheMode
    threshold: float
    warmup_steps: int
    downsample: int

    @property
    def captured_front_blocks(self) -> int:
        """Front blocks with graphs of their own. Only explicit modes get them."""
        if self.mode == "auto" or self.threshold == 0:
            return 0
        else:
            return FRONT_BLOCK_COUNTS[self.mode]

    def front_block_count(self, flow_steps: int) -> int:
        """Blocks that run on every step of a flow_steps sampling run; 0 turns the cache off."""
        if (
            flow_steps < MIN_FLOW_STEPS
            or flow_steps <= self.warmup_steps
            or self.threshold == 0
        ):
            return 0
        else:
            return FRONT_BLOCK_COUNTS[self.mode]


class BlockCache:
    """Cache each sentence and guidance branch independently for one sampling run."""

    def __init__(
        self,
        config: BlockCacheConfig,
        *,
        front_block_count: int,
        branch_count: int,
        front_replay: BlockReplay | None = None,
        middle_replays: tuple[tuple[int, BlockReplay], ...] = (),
    ) -> None:
        assert front_block_count > 0 and branch_count > 0
        self.config = config
        self.front_block_count = front_block_count
        self.branch_count = branch_count
        self.front_replay = front_replay
        self.middle_replays = middle_replays
        self.step = 0
        # note (XXXXRT666): keep both residuals from the last full evaluation of each row, so a run of small changes cannot accumulate unnoticed.
        self.front_residuals: torch.Tensor | None = None
        self.middle_residuals: torch.Tensor | None = None
        self.computed_steps = [0] * branch_count
        self.reused_steps = [0] * branch_count

    def run_blocks(
        self,
        blocks: nn.ModuleList,
        hidden_states: torch.Tensor,
        block_modulations: torch.Tensor,
        rotary_phases: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        valid_frames: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute one step, packing only branches that need the middle blocks."""
        assert hidden_states.shape[0] == self.branch_count
        front_count = self.front_block_count
        if self.front_replay is None:
            front = hidden_states
            for index in range(front_count):
                front = blocks[index](
                    front, block_modulations[index], rotary_phases, valid_mask
                )
        else:
            front = self.front_replay(
                hidden_states, block_modulations[:front_count], valid_frames
            )

        self.step += 1
        residual = None
        indices = None
        stride = self.config.downsample
        if (
            self.front_residuals is not None
            and self.front_replay is not None
            and self.branch_count <= MAX_COMPACT_ROWS
            and front.is_cuda
            and current_platform.is_cuda()
        ):
            rows, samples, channels = self.front_residuals.shape
            residual = torch.empty_like(self.front_residuals)
            partials = front.new_empty((2, rows, samples), dtype=torch.float32)
            decisions = front.new_empty(rows, dtype=torch.bool)
            indices = front.new_empty(rows, dtype=torch.int64)
            residual_partials_kernel[(rows * samples,)](
                front,
                hidden_states,
                self.front_residuals,
                valid_mask,
                residual,
                partials,
                samples,
                stride,
                front.stride(0),
                hidden_states.stride(0),
                valid_mask.stride(0) if valid_mask is not None else 0,
                rows * samples,
                channels,
            )
            cache_rows_kernel[(1,)](
                partials,
                decisions,
                indices,
                samples,
                rows,
                self.config.threshold,
                RESIDUAL_EPSILON,
                max(CACHE_ROWS_BLOCK_MIN, triton.next_power_of_2(rows)),
                max(CACHE_SAMPLES_BLOCK_MIN, triton.next_power_of_2(samples)),
            )
        elif self.step >= self.config.warmup_steps:
            residual = front[:, ::stride].float() - hidden_states[:, ::stride].float()
            if valid_mask is not None:
                residual *= valid_mask[:, ::stride]
            else:
                pass
            if self.front_residuals is not None:
                change = (residual - self.front_residuals).abs().sum((1, 2)) / (
                    self.front_residuals.abs().sum((1, 2)) + RESIDUAL_EPSILON
                )
                decisions = change < self.config.threshold
            else:
                pass
        else:
            pass
        if self.front_residuals is None:
            computed = list(range(self.branch_count))
        else:
            # note (XXXXRT666): synchronize once for all rows, including both guidance branches.
            computed = []
            for row, reuse in enumerate(decisions.tolist()):
                if reuse:
                    self.reused_steps[row] += 1
                else:
                    computed.append(row)
        if not computed:
            assert self.middle_residuals is not None
            return front + self.middle_residuals
        else:
            pass
        for row in computed:
            self.computed_steps[row] += 1

        if len(computed) == self.branch_count:
            indices = None
            packed = front
        else:
            if indices is None:
                indices = torch.tensor(computed, device="cpu").to(
                    front.device, non_blocking=True
                )
            else:
                indices = indices[: len(computed)]
            packed = front.index_select(0, indices)
            if valid_frames is not None:
                valid_frames = valid_frames.index_select(0, indices)
            else:
                pass
            if not self.middle_replays and valid_mask is not None:
                valid_mask = valid_mask.index_select(0, indices)
            else:
                pass
        if self.middle_replays:
            replay = next(
                run for rows, run in self.middle_replays if rows >= len(computed)
            )
            output = replay(packed, block_modulations[front_count:], valid_frames)
        else:
            output = packed
            for index in range(front_count, len(blocks)):
                output = blocks[index](
                    output, block_modulations[index], rotary_phases, valid_mask
                )
        if indices is None:
            if residual is not None:
                self.front_residuals = residual
                self.middle_residuals = output - front
            else:
                pass
            return output
        else:
            assert residual is not None and self.front_residuals is not None
            assert self.middle_residuals is not None
            self.front_residuals.index_copy_(
                0, indices, residual.index_select(0, indices)
            )
            self.middle_residuals.index_copy_(0, indices, output - packed)
            result = front + self.middle_residuals
            result.index_copy_(0, indices, output)
            return result


def warm_block_cache_kernels(
    *,
    channels: int,
    dtype: torch.dtype,
    device: torch.device,
    max_rows: int,
    max_samples: int,
) -> None:
    """Compile the out-of-graph V5 block-cache Triton kernels for every reachable tile."""
    if not current_platform.is_cuda() or device.type != "cuda":
        return
    else:
        pass
    capped_rows = min(max_rows, MAX_COMPACT_ROWS)
    front = torch.zeros((1, 1, channels), dtype=dtype, device=device)
    inputs = torch.zeros((1, 1, channels), dtype=dtype, device=device)
    previous = torch.zeros((1, 1, channels), dtype=torch.float32, device=device)
    residual = torch.empty_like(previous)
    partials = torch.zeros((2, 1, 1), dtype=torch.float32, device=device)
    mask = torch.ones((1, 1, 1), dtype=torch.bool, device=device)
    for valid_mask in (None, mask):
        residual_partials_kernel[(1,)](
            front,
            inputs,
            previous,
            valid_mask,
            residual,
            partials,
            1,
            1,
            front.stride(0),
            inputs.stride(0),
            valid_mask.stride(0) if valid_mask is not None else 0,
            1,
            channels,
        )
    decisions = torch.empty((1,), dtype=torch.bool, device=device)
    indices = torch.empty((1,), dtype=torch.int64, device=device)
    rows_limit = max(CACHE_ROWS_BLOCK_MIN, triton.next_power_of_2(max(1, capped_rows)))
    samples_limit = max(
        CACHE_SAMPLES_BLOCK_MIN, triton.next_power_of_2(max(1, max_samples))
    )
    rows_block = CACHE_ROWS_BLOCK_MIN
    while rows_block <= rows_limit:
        samples_block = CACHE_SAMPLES_BLOCK_MIN
        while samples_block <= samples_limit:
            cache_rows_kernel[(1,)](
                partials,
                decisions,
                indices,
                1,
                1,
                0.0,
                RESIDUAL_EPSILON,
                rows_block,
                samples_block,
            )
            samples_block *= 2
        rows_block *= 2
