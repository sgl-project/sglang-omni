# SPDX-License-Identifier: Apache-2.0
"""How the CuTe DSL kernels are cut into blocks on GPUs of any size. Nothing here needs a GPU."""

from __future__ import annotations

import math
import pkgutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.gpt_sovits import cutedsl
from sglang_omni.models.gpt_sovits.cutedsl.runtime import (
    HAS_CUTE_DSL,
    KERNEL_TARGETS,
    MAX_DECODE_ROWS,
    BlockLimits,
    find_target,
)
from sglang_omni.models.gpt_sovits.sovits_v5.block_cache import BlockCacheConfig
from sglang_omni.models.gpt_sovits.sovits_v5.dit import FP8_DTYPE

if HAS_CUTE_DSL:
    from sglang_omni.models.gpt_sovits.cutedsl import flow_sampler
    from sglang_omni.models.gpt_sovits.cutedsl.attention import fit_attention
    from sglang_omni.models.gpt_sovits.cutedsl.convolution import Shape
    from sglang_omni.models.gpt_sovits.cutedsl.decode import (
        WARPS,
        attention_bytes,
        logits_bytes,
    )
    from sglang_omni.models.gpt_sovits.cutedsl.decode_steps import Layout, layout
    from sglang_omni.models.gpt_sovits.cutedsl.flow_sampler import (
        CAPACITIES,
        EXPAND,
        GATED_LAYOUTS,
        POSITION_LAYOUTS,
        QUERY_KEY_VALUE,
        pack_chunks,
        pick_layout,
    )
    from sglang_omni.models.gpt_sovits.cutedsl.generator import split_every, warp_window
    from sglang_omni.models.gpt_sovits.cutedsl.residual import PairShape
    from sglang_omni.models.gpt_sovits.cutedsl.strips import STRIP_CHANNELS
    from sglang_omni.models.gpt_sovits.cutedsl.warp_tile import WarpTile
else:
    pass

pytestmark = pytest.mark.skipif(not HAS_CUTE_DSL, reason="CuTe DSL required")

SMALL, LARGE = 99 * 1024, 227 * 1024
H200 = BlockLimits(processors=132, shared_memory=LARGE)
# note (XXXXRT666): from an RTX 4060 to two dies of a B200 and beyond.
PROCESSORS = (20, 24, 28, 36, 46, 60, 68, 82, 108, 114, 128, 132, 148, 170, 200)
MOST_THREADS = 1024


def test_every_gpu_takes_the_newest_target_it_can_run() -> None:
    architectures = {
        (7, 5): None,
        (8, 0): "sm_80",
        (8, 6): "sm_80",
        (8, 9): "sm_89",
        (9, 0): "sm_90a",
        (10, 3): "sm_100",
        (12, 0): "sm_120",
    }
    for capability, architecture in architectures.items():
        target = find_target(capability)
        assert (target and target.architecture) == architecture


def test_fp8_weights_alternate_the_bytes_of_two_units() -> None:
    codes = (torch.arange(256 * 128) % 251).to(torch.uint8).view(256, 128)
    packed = pack_chunks(codes.view(FP8_DTYPE), 128)
    # note (XXXXRT666): 2 blocks of 128 outputs, 2 chunks of 64 inputs, 2 units of 32, 8 tiles of 16 outputs, and 16 bytes for each of 32 lanes.
    assert packed.shape == (2, 2, 2, 8, 32, 8)
    lane = packed[1, 1, 0, 3, 6].contiguous().view(torch.uint8).tolist()
    # note (XXXXRT666): lane 6 has outputs 1 and 9 of a tile, and inputs 4 and 5 of both strips of a unit.
    outputs = [128 + 3 * 16 + row for row in (1, 9)]
    expected = [
        int(codes[output, 64 + first + unit + byte])
        for first in (4, 12)
        for output in outputs
        for unit in (0, 16)
        for byte in (0, 1)
    ]
    assert lane == expected


@pytest.mark.parametrize("shared_memory", [SMALL, LARGE])
@pytest.mark.parametrize("capability", sorted(KERNEL_TARGETS))
def test_decode_blocks_fit_and_hold_every_row_once(
    capability: tuple[int, int], shared_memory: int
) -> None:
    target = KERNEL_TARGETS[capability]
    for processors in PROCESSORS:
        limits = BlockLimits(processors, shared_memory)
        for rows in range(1, MAX_DECODE_ROWS + 1):
            cut = layout(rows, target, limits)
            assert logits_bytes(cut.groups) <= shared_memory
            assert WARPS % cut.head_rows == 0
            assert target.dependent_launches or not cut.window
            if cut.window:
                assert cut.heads == 1
                assert attention_bytes(cut.head_rows, cut.window) <= shared_memory
                # note (XXXXRT666): the warps of a row take equal parts of a window, 32 tokens at a time.
                assert cut.window % (WARPS // cut.head_rows * 32) == 0
            else:
                pass
            # note (XXXXRT666): no block is larger than the batch needs.
            assert cut.head_rows < 2 * rows
            assert cut.groups < 2 * math.ceil(rows / 8)
            assert min(rows, 8) <= cut.norm_rows <= 8


def test_decode_blocks_on_an_h200_are_the_measured_ones() -> None:
    def cuts(capability: tuple[int, int], shared_memory: int) -> list[Layout]:
        limits = BlockLimits(H200.processors, shared_memory)
        return [
            layout(rows, KERNEL_TARGETS[capability], limits)
            for rows in (1, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128)
        ]

    def expected(*blocks: tuple[int, int, int, int, int]) -> list[Layout]:
        norm_rows = (1, 4, *[8] * 10)
        return [
            Layout(head_rows, window, groups, norm, units, heads)
            for (head_rows, window, groups, units, heads), norm in zip(
                blocks, norm_rows, strict=True
            )
        ]

    large = expected(
        *[(1, 512, 1, 64, 1)] * 2,
        *[(2, 512, 1, 64, 1)] * 4,
        *[(4, 320, 1, 64, 1)] * 2,
        *[(4, 0, 2, 64, 2)] * 2,
        *[(8, 0, 4, 64, 2)] * 2,
    )
    assert cuts((9, 0), LARGE) == large
    assert cuts((10, 0), LARGE) == large


def test_decode_blocks_on_geforce_gpus_are_the_measured_ones() -> None:
    def cuts(
        capability: tuple[int, int], processors: int
    ) -> list[tuple[int, int, int, int, int]]:
        limits = BlockLimits(processors, SMALL)
        blocks = [
            layout(rows, KERNEL_TARGETS[capability], limits)
            for rows in (1, 2, 4, 8, 16, 32, 64, 128)
        ]
        return [
            (cut.head_rows, cut.window, cut.groups, cut.units, cut.heads)
            for cut in blocks
        ]

    # note (XXXXRT666): a 4090, then a 5090.
    assert cuts((8, 9), 128) == [
        *[(1, 0, 1, 32, 1)] * 3,
        (2, 0, 1, 32, 1),
        (4, 0, 1, 64, 1),
        (4, 0, 1, 64, 2),
        *[(8, 0, 2, 64, 2)] * 2,
    ]
    assert cuts((12, 0), 170) == [
        *[(1, 512, 1, 64, 1)] * 3,
        *[(2, 256, 1, 64, 1)] * 2,
        (4, 128, 2, 64, 1),
        *[(4, 0, 2, 64, 1)] * 2,
    ]
    # note (XXXXRT666): a 4060 Ti, then a 5060 Ti.
    assert cuts((8, 9), 34) == [
        (1, 0, 1, 64, 1),
        (2, 0, 1, 64, 1),
        (4, 0, 1, 64, 1),
        (4, 0, 1, 64, 2),
        (4, 0, 2, 64, 2),
        *[(8, 0, 2, 64, 2)] * 3,
    ]
    assert cuts((12, 0), 36) == [
        *[(1, 512, 1, 64, 1)] * 2,
        (2, 256, 1, 64, 1),
        (4, 128, 1, 64, 1),
        (4, 0, 2, 64, 1),
        *[(8, 0, 2, 64, 2)] * 3,
    ]


def test_attention_holds_whole_memories_where_they_fit() -> None:
    # note (XXXXRT666): the heads and longest memories of the text encoders of V2 Pro and V5.
    shapes = [(96, 544, True), (96, 640, True), (96, 320, True), (96, 128, True)]
    shapes += [(128, 128, False), (128, 320, False)]
    for channels, keys, relative in shapes:
        assert not fit_attention(channels, keys, relative, H200).windowed
        limits = BlockLimits(processors=28, shared_memory=SMALL)
        shape = fit_attention(channels, keys, relative, limits)
        assert shape.shared_bytes <= SMALL
        assert shape.windowed or shape.keys == keys


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (12, 0)])
@pytest.mark.parametrize("taps", [1, 3, 7, 11])
def test_warp_tiles_fit_and_hold_every_channel_once(
    taps: int, capability: tuple[int, int]
) -> None:
    for outputs in (1, 16, 24, 32, 48, 64, 96, 100, 128, 192, 256, 384, 512, 768):
        for inputs in (outputs, 2 * outputs, 192):
            # note (XXXXRT666): the generators have no wider inputs, and dilate up to 384 channels.
            reach = 5 if inputs <= 384 else 1
            tile = WarpTile.for_shape(
                outputs, min(inputs, 768), KERNEL_TARGETS[capability]
            )
            strips = math.ceil(min(inputs, 768) / STRIP_CHANNELS)
            shape = Shape(STRIP_CHANNELS * strips, taps, tile, reach)
            blocks = math.ceil(outputs / tile.channels)
            assert (blocks - 1) * tile.channels < outputs <= blocks * tile.channels
            assert tile.threads <= MOST_THREADS
            assert 4 * shape.shared_words <= SMALL


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (12, 0)])
@pytest.mark.parametrize("taps", [3, 7, 11])
def test_residual_windows_fit_and_hold_every_channel(
    taps: int, capability: tuple[int, int]
) -> None:
    for channels in (16, 24, 32, 48, 64, 96, 128, 192):
        window = warp_window(channels, KERNEL_TARGETS[capability])
        shape = PairShape(channels, taps, window, reach=5)
        assert window.channels >= channels
        assert window.threads <= MOST_THREADS
        assert shape.frames > 0
        assert 4 * shape.shared_words <= SMALL


@pytest.mark.parametrize("length", [1, 5, 6, 7])
def test_a_split_keeps_the_last_run_short(length: int) -> None:
    items = list(range(length))
    runs = [items[run] for run in split_every(length, 3)]
    assert sum(runs, []) == items
    assert [len(run) for run in runs[:-1]] == [3] * ((length - 1) // 3)
    assert 0 < len(runs[-1]) <= 3


def test_the_kernels_import_without_what_python_3_12_added() -> None:
    """The project supports Python 3.11, while CI runs these tests on 3.12."""
    names = [
        module.name
        for module in pkgutil.iter_modules(cutedsl.__path__, f"{cutedsl.__name__}.")
    ]
    # note (XXXXRT666): on 3.12 torch._dynamo itself takes itertools.batched, once, when it is imported.
    lines = ["import itertools, torch._dynamo", "vars(itertools).pop('batched', None)"]
    lines += [f"import {name}" for name in names]
    subprocess.run([sys.executable, "-c", "\n".join(lines)], check=True)


def test_flow_layouts_follow_the_number_of_processors() -> None:
    choices = [
        QUERY_KEY_VALUE.warpgroup_layouts,
        EXPAND.warpgroup_layouts,
        GATED_LAYOUTS,
        POSITION_LAYOUTS,
    ]
    for layouts in choices:
        measured = [
            next(layout for limit, layout in layouts if tiles <= limit)
            for tiles in CAPACITIES
        ]
        assert [pick_layout(layouts, tiles, H200) for tiles in CAPACITIES] == measured
        for processors in PROCESSORS:
            limits = BlockLimits(processors, LARGE)
            for tiles in CAPACITIES:
                assert pick_layout(layouts, tiles, limits) in dict(layouts).values()


@pytest.mark.parametrize(
    "warmup_steps,full_steps,downsample,stride",
    [(0, 1, 4, 4), (1, 1, 64, 64), (3, 3, 200, 64)],
)
def test_the_block_cache_starts_full_and_always_samples_a_frame_of_each_tile(
    monkeypatch: pytest.MonkeyPatch,
    warmup_steps: int,
    full_steps: int,
    downsample: int,
    stride: int,
) -> None:
    choose, settle = Mock(), Mock()
    monkeypatch.setattr(flow_sampler, "compile_choose", lambda: choose)
    monkeypatch.setattr(flow_sampler, "compile_settle", lambda: settle)
    monkeypatch.setattr(flow_sampler, "current_stream", lambda: 0)
    sampler = Mock(
        spec=flow_sampler.FlowSampler,
        block_cache=BlockCacheConfig(
            mode="f1", threshold=0.05, warmup_steps=warmup_steps, downsample=downsample
        ),
    )
    for name in ("entered", "front", "front_added", "middle_added", "hidden"):
        setattr(sampler, name, name)
    sampler.configure_mock(change="change", work_list="work", sums="sums", max_rows=2)
    every = SimpleNamespace(tiles="tiles", rows="rows", row_tiles=9, capacity=16)
    for step in range(5):
        flow_sampler.FlowSampler.run_blocks(
            sampler, SimpleNamespace(front_blocks=1), every, step, 0
        )
    assert [call.args[-3] for call in choose.mock_calls] == [
        int(step < full_steps) for step in range(5)
    ]
    assert {call.args[-4] for call in choose.mock_calls} == {stride}
    assert {call.args[-2] for call in settle.mock_calls} == {stride}
