# SPDX-License-Identifier: Apache-2.0
"""The V5 block cache: when it is off, when it must compute every block, what a reused step returns, and that the guidance branches decide apart."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from sglang_omni.models.gpt_sovits.sovits_v5 import block_cache as block_cache_module
from sglang_omni.models.gpt_sovits.sovits_v5 import cfm, dit
from sglang_omni.models.gpt_sovits.sovits_v5.block_cache import (
    BlockCache,
    BlockCacheConfig,
    BlockCacheMode,
    warm_block_cache_kernels,
)

HIDDEN_CHANNELS = 64
BLOCK_COUNT = 6
FRONT_BLOCK_COUNT = 2
FRAMES = 24
PROMPT_FRAMES = 8
SEED = 7


def tiny_blocks() -> nn.ModuleList:
    torch.manual_seed(SEED)
    return nn.ModuleList(
        [dit.DiffusionTransformerBlock(HIDDEN_CHANNELS) for _ in range(BLOCK_COUNT)]
    ).eval()


def uncached(
    blocks: nn.ModuleList,
    hidden_states: torch.Tensor,
    block_modulations: torch.Tensor,
    rotary_phases: torch.Tensor,
) -> torch.Tensor:
    for block, modulation in zip(blocks, block_modulations, strict=True):
        hidden_states = block(hidden_states, modulation, rotary_phases)
    return hidden_states


def step_modulations() -> torch.Tensor:
    """One step's random block modulations [blocks, 6, hidden]."""
    return torch.randn(BLOCK_COUNT, dit.BLOCK_MODULATION_COUNT, HIDDEN_CHANNELS)


def middle_batch_sizes(blocks: nn.ModuleList) -> list[int]:
    """Batch sizes the first middle block runs on, appended per call."""
    sizes: list[int] = []
    blocks[FRONT_BLOCK_COUNT].register_forward_pre_hook(
        lambda module, inputs: sizes.append(inputs[0].shape[0])
    )
    return sizes


def block_cache(
    *, threshold: float, warmup_steps: int, branch_count: int
) -> BlockCache:
    config = BlockCacheConfig(
        mode="auto", threshold=threshold, warmup_steps=warmup_steps, downsample=2
    )
    return BlockCache(
        config, front_block_count=FRONT_BLOCK_COUNT, branch_count=branch_count
    )


@pytest.mark.parametrize(
    "mode,flow_steps,front_block_count",
    [
        ("off", 32, 0),
        ("auto", 32, 8),
        ("auto", 4, 0),
        ("f1", 16, 1),
        ("f2", 32, 2),
        ("f16", 32, 16),
        ("f4", 8, 0),
        ("f1", 15, 0),
    ],
)
def test_the_mode_and_step_count_pick_the_front_blocks(
    mode: BlockCacheMode, flow_steps: int, front_block_count: int
) -> None:
    config = BlockCacheConfig(mode=mode, threshold=0.02, warmup_steps=8, downsample=4)

    assert config.front_block_count(flow_steps) == front_block_count


@torch.inference_mode()
def test_warmup_steps_run_every_block_and_match_the_uncached_output() -> None:
    blocks = tiny_blocks()
    sizes = middle_batch_sizes(blocks)
    cache = block_cache(threshold=1e9, warmup_steps=3, branch_count=2)
    hidden_states = torch.randn(2, FRAMES, HIDDEN_CHANNELS)
    block_modulations = step_modulations()
    rotary_phases = dit.compute_rotary_phases(FRAMES, torch.device("cpu"))
    expected = uncached(blocks, hidden_states, block_modulations, rotary_phases)
    sizes.clear()

    outputs = [
        cache.run_blocks(blocks, hidden_states, block_modulations, rotary_phases)
        for _ in range(3)
    ]

    assert sizes == [2, 2, 2]
    assert all(torch.equal(output, expected) for output in outputs)
    assert cache.computed_steps == [3, 3] and cache.reused_steps == [0, 0]


@pytest.mark.parametrize("warmup_steps", [0, 1])
@torch.inference_mode()
def test_a_reused_step_adds_the_cached_middle_residual_without_running_the_middle_blocks(
    warmup_steps: int,
) -> None:
    blocks = tiny_blocks()
    sizes = middle_batch_sizes(blocks)
    cache = block_cache(threshold=0.5, warmup_steps=warmup_steps, branch_count=1)
    hidden_states = torch.randn(1, FRAMES, HIDDEN_CHANNELS)
    block_modulations = step_modulations()
    rotary_phases = dit.compute_rotary_phases(FRAMES, torch.device("cpu"))
    first = cache.run_blocks(blocks, hidden_states, block_modulations, rotary_phases)
    nudged = hidden_states + 1e-3 * torch.randn_like(hidden_states)

    second = cache.run_blocks(blocks, nudged, block_modulations, rotary_phases)

    front_output = uncached(
        blocks[:FRONT_BLOCK_COUNT],
        nudged,
        block_modulations[:FRONT_BLOCK_COUNT],
        rotary_phases,
    )
    first_front_output = uncached(
        blocks[:FRONT_BLOCK_COUNT],
        hidden_states,
        block_modulations[:FRONT_BLOCK_COUNT],
        rotary_phases,
    )
    assert sizes == [1]
    assert cache.computed_steps == [1] and cache.reused_steps == [1]
    torch.testing.assert_close(second, front_output + (first - first_front_output))


@torch.inference_mode()
def test_each_guidance_branch_keeps_its_own_residuals_and_decision() -> None:
    blocks = tiny_blocks()
    sizes = middle_batch_sizes(blocks)
    cache = block_cache(threshold=0.5, warmup_steps=1, branch_count=2)
    hidden_states = torch.randn(2, FRAMES, HIDDEN_CHANNELS)
    block_modulations = step_modulations()
    rotary_phases = dit.compute_rotary_phases(FRAMES, torch.device("cpu"))
    first = cache.run_blocks(blocks, hidden_states, block_modulations, rotary_phases)
    changed = hidden_states.clone()
    changed[1] = torch.randn(FRAMES, HIDDEN_CHANNELS)

    second = cache.run_blocks(blocks, changed, block_modulations, rotary_phases)

    assert sizes == [2, 1]
    assert cache.computed_steps == [1, 2] and cache.reused_steps == [1, 0]
    torch.testing.assert_close(second[0], first[0])
    torch.testing.assert_close(
        second[1:],
        uncached(blocks, changed[1:], block_modulations, rotary_phases),
    )


@torch.inference_mode()
def test_cache_ignores_padding_when_only_one_sentence_needs_recomputation() -> None:
    blocks = tiny_blocks()
    sizes = middle_batch_sizes(blocks)
    cache = block_cache(threshold=0.1, warmup_steps=1, branch_count=2)
    hidden_states = torch.randn(2, FRAMES, HIDDEN_CHANNELS)
    block_modulations = step_modulations()
    rotary_phases = dit.compute_rotary_phases(FRAMES, torch.device("cpu"))
    lengths = [8, 17]
    valid_mask = (torch.arange(FRAMES) < torch.tensor(lengths)[:, None]).unsqueeze(-1)
    cache.run_blocks(
        blocks, hidden_states, block_modulations, rotary_phases, valid_mask
    )
    changed = torch.randn_like(hidden_states)
    changed[0, : lengths[0]] = hidden_states[0, : lengths[0]]

    actual = cache.run_blocks(
        blocks, changed, block_modulations, rotary_phases, valid_mask
    )

    assert sizes == [2, 1]
    assert cache.reused_steps == [1, 0]
    for row, frames in enumerate(lengths):
        expected = uncached(
            blocks,
            changed[row : row + 1, :frames],
            block_modulations,
            rotary_phases[:frames],
        )
        torch.testing.assert_close(
            actual[row, :frames], expected[0], rtol=1e-4, atol=1e-5
        )


def tiny_flow(monkeypatch: pytest.MonkeyPatch) -> cfm.ConditionalFlowMatching:
    monkeypatch.setattr(dit, "HIDDEN_CHANNELS", HIDDEN_CHANNELS)
    monkeypatch.setattr(dit, "BLOCK_COUNT", BLOCK_COUNT)
    torch.manual_seed(SEED)
    return cfm.ConditionalFlowMatching().eval()


def sample(flow: cfm.ConditionalFlowMatching, config: BlockCacheConfig) -> torch.Tensor:
    inputs = torch.Generator().manual_seed(SEED)
    conditioning = torch.randn(1, FRAMES, dit.TEXT_CHANNELS, generator=inputs)
    prompt_mel = torch.randn(1, 100, PROMPT_FRAMES, generator=inputs)
    with torch.inference_mode():
        return flow.sample(
            conditioning,
            prompt_mel,
            flow_steps=32,
            guidance_rate=1.3,
            temperature=1.0,
            frame_lengths=[FRAMES],
            generators=[torch.Generator().manual_seed(SEED)],
            block_cache_config=config,
        )


def test_off_builds_no_cache_and_a_cache_that_never_reuses_matches_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow = tiny_flow(monkeypatch)
    never_reused = BlockCacheConfig(
        mode="f4", threshold=0.0, warmup_steps=8, downsample=4
    )
    computed = sample(flow, never_reused)

    def no_cache(*args: object, **kwargs: object) -> BlockCache:
        raise AssertionError("the off mode built a block cache")

    monkeypatch.setattr(cfm, "BlockCache", no_cache)
    off = sample(
        flow, BlockCacheConfig(mode="off", threshold=0.02, warmup_steps=8, downsample=4)
    )

    assert torch.equal(off, computed)


def test_the_cached_sampler_reuses_steps_and_stays_close_to_the_uncached_mel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow = tiny_flow(monkeypatch)
    caches: list[BlockCache] = []

    class RecordedBlockCache(BlockCache):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            caches.append(self)

    monkeypatch.setattr(cfm, "BlockCache", RecordedBlockCache)
    off = sample(
        flow, BlockCacheConfig(mode="off", threshold=0.02, warmup_steps=8, downsample=4)
    )
    cached = sample(
        flow, BlockCacheConfig(mode="f4", threshold=0.5, warmup_steps=8, downsample=4)
    )

    (cache,) = caches
    assert cache.branch_count == 2
    assert all(count >= 8 for count in cache.computed_steps)
    assert sum(cache.reused_steps) > 0
    assert [
        computed + reused
        for computed, reused in zip(cache.computed_steps, cache.reused_steps)
    ] == [32, 32]
    relative_error = (cached - off).norm() / off.norm()
    assert relative_error < 0.2


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@torch.inference_mode()
def test_warm_block_cache_kernels_covers_all_compact_shapes_without_recompiling() -> (
    None
):
    device = torch.device("cuda")
    device_index = torch.cuda.current_device()
    warm_block_cache_kernels(
        channels=HIDDEN_CHANNELS,
        dtype=torch.float16,
        device=device,
        max_rows=16,
        max_samples=250,
    )
    torch.cuda.synchronize()
    cache_kernels = (
        block_cache_module.residual_partials_kernel,
        block_cache_module.cache_rows_kernel,
    )
    warmed_counts = [
        len(kernel.device_caches[device_index][0]) for kernel in cache_kernels
    ]
    assert all(count >= 1 for count in warmed_counts)

    config = BlockCacheConfig(mode="f1", threshold=0.05, warmup_steps=1, downsample=4)
    blocks = nn.ModuleList(
        [
            dit.DiffusionTransformerBlock(HIDDEN_CHANNELS).to(
                device=device, dtype=torch.float16
            )
            for _ in range(2)
        ]
    ).eval()
    for rows, frames, with_mask in (
        (2, 128, False),
        (2, 380, False),
        (6, 512, True),
        (16, 1000, True),
    ):
        hidden = torch.randn(
            rows, frames, HIDDEN_CHANNELS, device=device, dtype=torch.float16
        )
        front_delta = torch.full_like(hidden, 0.25)

        def front_replay(
            states: torch.Tensor,
            block_modulations: torch.Tensor,
            valid_frames: torch.Tensor | None,
            delta: torch.Tensor = front_delta,
        ) -> torch.Tensor:
            del block_modulations, valid_frames
            return states + delta

        def middle_replay(
            states: torch.Tensor,
            block_modulations: torch.Tensor,
            valid_frames: torch.Tensor | None,
        ) -> torch.Tensor:
            del block_modulations, valid_frames
            return states * 1.1

        cache = BlockCache(
            config,
            front_block_count=1,
            branch_count=rows,
            front_replay=front_replay,
            middle_replays=((rows, middle_replay),),
        )
        modulations = torch.zeros(
            2,
            dit.BLOCK_MODULATION_COUNT,
            HIDDEN_CHANNELS,
            device=device,
            dtype=torch.float16,
        )
        rotary_phases = dit.compute_rotary_phases(frames, device)
        valid_mask = (
            torch.ones(rows, frames, 1, dtype=torch.bool, device=device)
            if with_mask
            else None
        )
        first = cache.run_blocks(blocks, hidden, modulations, rotary_phases, valid_mask)
        second = cache.run_blocks(
            blocks, hidden, modulations, rotary_phases, valid_mask
        )
        assert torch.allclose(first, second, rtol=1e-3, atol=1e-3)
        assert cache.reused_steps == [1] * rows
    torch.cuda.synchronize()
    assert [
        len(kernel.device_caches[device_index][0]) for kernel in cache_kernels
    ] == warmed_counts
