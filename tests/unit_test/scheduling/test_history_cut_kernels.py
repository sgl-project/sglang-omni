# SPDX-License-Identifier: Apache-2.0
"""Fused Triton history cut kernel against the eager per-layer KV move."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool

from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.sglang_backend import history_cut_kernels
from sglang_omni.scheduling.sglang_backend.history_cut import (
    DraftSessionKV,
    HistoryCut,
    KeyPositionShifter,
    NeoxKeyPositionShifter,
    cut_retained_kv,
    move_retained_kv,
)
from sglang_omni.scheduling.sglang_backend.history_cut_kernels import (
    LayerKVCache,
    layer_kv_buffers,
    warmup_neox_kv_cut_kernel,
)
from tests.unit_test.fixtures.accelerator import require_cuda

ROPE_THETA = 1_000_000.0
MAX_POSITIONS = 4096
ROW_SLACK_TOKENS = 4


def neox_cos_sin_cache(rotary_dimension: int, device: str) -> torch.Tensor:
    inverse_frequencies = 1.0 / (
        ROPE_THETA
        ** (
            torch.arange(0, rotary_dimension, 2, dtype=torch.float32) / rotary_dimension
        )
    )
    angles = torch.outer(
        torch.arange(MAX_POSITIONS, dtype=torch.float32), inverse_frequencies
    )
    return torch.cat((angles.cos(), angles.sin()), dim=-1).to(device)


def storage(buffer: torch.Tensor) -> torch.Tensor:
    return buffer.view(torch.uint8) if buffer.dtype.itemsize == 1 else buffer


def make_kv_cache(
    dtype: torch.dtype,
    device: str,
    *,
    layer_count: int = 2,
    head_count: int = 2,
    head_dimension: int = 32,
    size: int = 256,
    seed: int = 0,
    page_size: int = 1,
) -> MHATokenToKVPool:
    kv_cache = MHATokenToKVPool(
        size=size,
        page_size=page_size,
        dtype=dtype,
        head_num=head_count,
        head_dim=head_dimension,
        layer_num=layer_count,
        device=device,
        enable_memory_saver=False,
    )
    generator = torch.Generator().manual_seed(seed)
    for layer in layer_kv_buffers(kv_cache):
        for buffer in layer:
            random_values = torch.randn(buffer.shape, generator=generator).to(dtype)
            storage(buffer).copy_(storage(random_values).to(device))
    return kv_cache


def snapshot(kv_cache: LayerKVCache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [
        (
            storage(kv_cache.get_key_buffer(layer_id)).clone(),
            storage(kv_cache.get_value_buffer(layer_id)).clone(),
        )
        for layer_id in range(kv_cache.layer_num)
    ]


def assert_same_kv(
    kv_cache: LayerKVCache, expected: list[tuple[torch.Tensor, torch.Tensor]]
) -> None:
    for layer, expected_layer in zip(snapshot(kv_cache), expected, strict=True):
        for buffer, expected_buffer in zip(layer, expected_layer, strict=True):
            assert torch.equal(
                buffer.contiguous().view(torch.uint8),
                expected_buffer.contiguous().view(torch.uint8),
            )


def fp8_code_ordinal(codes: torch.Tensor) -> torch.Tensor:
    """Sign-magnitude FP8 byte codes as integers one apart per representable value, mapping both zeros to 0."""
    magnitudes = (codes & 0x7F).to(torch.int16)
    return torch.where((codes & 0x80) != 0, -magnitudes, magnitudes)


def session_rows(
    committed_token_count: int,
    slots: torch.Tensor,
    device: str,
    *,
    page_size: int = 1,
) -> tuple[SimpleNamespace, ReqKvInfo, list[tuple[int, int]]]:
    """A one-session request pool whose row holds slots, its KV record, and the row ranges the cut frees."""
    request_rows = ReqToTokenPool(
        size=1,
        max_context_len=slots.numel(),
        device=device,
        enable_memory_saver=False,
    )
    request_rows.req_to_token[0, : slots.numel()] = slots.to(torch.int32).to(device)
    kv = ReqKvInfo(
        req_pool_idx=0,
        kv_committed_len=committed_token_count,
        kv_allocated_len=slots.numel(),
    )
    freed_ranges: list[tuple[int, int]] = []
    rows = SimpleNamespace(
        req_to_token_pool=request_rows,
        page_size=page_size,
        free_kv_row=lambda kv, ranges: freed_ranges.extend(ranges),
    )
    return rows, kv, freed_ranges


def shuffled_slots(kv_cache: LayerKVCache, slot_count: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randperm(kv_cache.size, generator=generator)[:slot_count] + 1


def cut_session(
    kv_cache: LayerKVCache,
    cut: HistoryCut,
    committed_token_count: int,
    shift_key_positions: KeyPositionShifter,
    device: str,
    *,
    draft_kv: DraftSessionKV | None = None,
) -> torch.Tensor:
    """Cut a single session and return its shuffled slots."""
    slots = shuffled_slots(kv_cache, committed_token_count + ROW_SLACK_TOKENS)
    rows, kv, _ = session_rows(committed_token_count, slots, device)
    cut_retained_kv(rows, kv_cache, kv, cut, shift_key_positions, draft_kv=draft_kv)
    assert kv.kv_committed_len == committed_token_count - cut.length
    return slots


def require_triton() -> None:
    if (
        not current_platform.is_cuda()
        or history_cut_kernels.move_and_shift_neox_kv_kernel is None
    ):
        pytest.skip("requires Triton on NVIDIA CUDA")
    else:
        pass


@pytest.fixture
def fused_launches(monkeypatch: pytest.MonkeyPatch) -> Mock:
    launch = Mock(wraps=history_cut_kernels.launch_neox_kv_cut_kernel)
    monkeypatch.setattr(history_cut_kernels, "launch_neox_kv_cut_kernel", launch)
    return launch


def assert_kept_kv(
    kv_cache: LayerKVCache,
    before: list[tuple[torch.Tensor, torch.Tensor]],
    slots: torch.Tensor,
    committed_token_count: int,
    cut: HistoryCut,
    shifter: NeoxKeyPositionShifter,
) -> None:
    kept_positions = torch.tensor(
        [
            position
            for position in range(committed_token_count)
            if not cut.drops(position, position + 1)
        ]
    )
    kept_token_count = kept_positions.numel()
    distances = (kept_positions - torch.arange(kept_token_count)).to(
        shifter.cos_sin_cache.device
    )
    old_slots = slots[kept_positions]
    new_slots = slots[:kept_token_count]
    for layer_id, (keys, values) in enumerate(before):
        assert torch.equal(
            kv_cache.get_key_buffer(layer_id)[new_slots],
            shifter(keys[old_slots], distances),
        )
        assert torch.equal(
            kv_cache.get_value_buffer(layer_id)[new_slots], values[old_slots]
        )


CUDA_CUT_CASES = [
    pytest.param(4, 8, 128, 128, ((8, 104),), 424, id="dense-full-rope"),
    pytest.param(4, 4, 256, 64, ((8, 104),), 424, id="partial-rope"),
    pytest.param(2, 6, 96, 48, ((5, 37),), 200, id="non-power-of-two"),
    pytest.param(4, 8, 128, 128, ((12, 44), (110, 170)), 300, id="multi-range"),
    pytest.param(4, 8, 128, 128, ((8, 104),), 104, id="empty-kept-suffix"),
]


@pytest.mark.accelerator
@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float16, torch.float8_e5m2, torch.float8_e4m3fn],
    ids=["bf16", "fp16", "fp8_e5m2", "fp8_e4m3fn"],
)
@pytest.mark.parametrize(
    "layer_count,head_count,head_dimension,rotary_dimension,cut_ranges,committed_token_count",
    CUDA_CUT_CASES,
)
def test_fused_cut_matches_the_eager_cut(
    dtype: torch.dtype,
    layer_count: int,
    head_count: int,
    head_dimension: int,
    rotary_dimension: int,
    cut_ranges: tuple[tuple[int, int], ...],
    committed_token_count: int,
    fused_launches: Mock,
) -> None:
    """Overlap between chunks must not let a write destroy a later read."""
    require_cuda()
    require_triton()
    cut = HistoryCut(cut_ranges)
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(rotary_dimension, "cuda"))
    fused_cache, eager_cache = (
        make_kv_cache(
            dtype,
            "cuda",
            layer_count=layer_count,
            head_count=head_count,
            head_dimension=head_dimension,
            size=1024,
        )
        for _ in range(2)
    )
    supports_dtype = (
        dtype != torch.float8_e4m3fn or torch.cuda.get_device_capability() >= (8, 9)
    )
    should_fuse = supports_dtype and cut.ranges[0][1] < committed_token_count
    slots = cut_session(fused_cache, cut, committed_token_count, shifter, "cuda")
    assert fused_launches.called == should_fuse
    fused_launches.reset_mock()
    cut_session(eager_cache, cut, committed_token_count, shifter.__call__, "cuda")
    fused_launches.assert_not_called()

    if dtype.itemsize > 1 or not should_fuse:
        assert_same_kv(fused_cache, snapshot(eager_cache))
    else:
        # note (wangzihao): On SM89+ the intermediate FP16 conversion can shift an FP8 tie by one ULP.
        moved_slots = slots[cut.ranges[0][0] : committed_token_count - cut.length].to(
            "cuda"
        )
        for (fused_keys, fused_values), (eager_keys, eager_values) in zip(
            snapshot(fused_cache), snapshot(eager_cache), strict=True
        ):
            is_untouched = torch.ones(
                fused_keys.shape[0], dtype=torch.bool, device="cuda"
            )
            is_untouched[moved_slots] = False
            assert torch.equal(fused_values, eager_values)
            assert torch.equal(fused_keys[is_untouched], eager_keys[is_untouched])
            assert torch.equal(
                fused_keys[..., rotary_dimension:], eager_keys[..., rotary_dimension:]
            )
            code_distances = (
                fp8_code_ordinal(fused_keys[moved_slots, :, :rotary_dimension])
                - fp8_code_ordinal(eager_keys[moved_slots, :, :rotary_dimension])
            ).abs()
            assert int(code_distances.max()) <= 1
            assert float((code_distances != 0).to(torch.float32).mean()) < 0.01


@pytest.mark.accelerator
def test_consecutive_fused_cuts_match_eager_moves(fused_launches: Mock) -> None:
    """The second cut must shift the already rotated suffix and free only the remaining row tail."""
    require_cuda()
    require_triton()
    fused_cache, eager_cache = (
        make_kv_cache(torch.bfloat16, "cuda", head_dimension=128) for _ in range(2)
    )
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(64, "cuda"))
    committed_token_count = 200
    slot_count = committed_token_count + ROW_SLACK_TOKENS
    slots = shuffled_slots(fused_cache, slot_count).to("cuda")
    rows, record, freed_ranges = session_rows(committed_token_count, slots, "cuda")

    for start, end in ((8, 40), (8, 24)):
        cut = HistoryCut(((start, end),))
        cut_retained_kv(rows, fused_cache, record, cut, shifter)

        kept_token_count = committed_token_count - (end - start)
        move_retained_kv(
            layer_kv_buffers(eager_cache),
            slots[end:committed_token_count],
            slots[start:kept_token_count],
            torch.full((committed_token_count - end,), end - start, device="cuda"),
            shifter,
        )
        assert fused_launches.called
        fused_launches.reset_mock()
        assert record.kv_committed_len == kept_token_count
        assert_same_kv(fused_cache, snapshot(eager_cache))
        committed_token_count = kept_token_count

    assert freed_ranges == [(168, 204), (152, 168)]


@pytest.mark.accelerator
def test_warmup_preserves_kv_cache() -> None:
    """Warmup runs the kernel on live pools, so it must leave every KV byte as it found it."""
    require_cuda()
    require_triton()
    kv_cache = make_kv_cache(
        torch.bfloat16,
        "cuda",
        layer_count=4,
        head_count=8,
        head_dimension=128,
        size=4096,
    )
    before = snapshot(kv_cache)

    assert warmup_neox_kv_cut_kernel(kv_cache, neox_cos_sin_cache(128, "cuda"))
    torch.cuda.synchronize()

    assert_same_kv(kv_cache, before)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)]
)
def test_paged_cut_with_unaligned_ranges_keeps_whole_pages_and_frees_the_rest(
    device: str, fused_launches: Mock
) -> None:
    """An unaligned cut keeps the partially occupied page and frees only whole pages."""
    if device == "cuda":
        require_cuda()
        require_triton()
    else:
        pass
    page_size = 16
    cut = HistoryCut(((21, 37), (70, 93)))
    committed_token_count = 150
    kv_cache = make_kv_cache(torch.bfloat16, device, size=512, page_size=page_size)
    generator = torch.Generator().manual_seed(0)
    pages = torch.randperm(kv_cache.size // page_size, generator=generator)[:11] + 1
    slots = (pages[:, None] * page_size + torch.arange(page_size)).flatten()
    rows, kv, freed_ranges = session_rows(
        committed_token_count, slots, device, page_size=page_size
    )
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(32, device))
    before = snapshot(kv_cache)

    cut_retained_kv(rows, kv_cache, kv, cut, shifter)

    assert_kept_kv(kv_cache, before, slots, committed_token_count, cut, shifter)
    assert (kv.kv_committed_len, kv.kv_allocated_len) == (111, 111)
    assert freed_ranges == [(112, 176)]
    assert fused_launches.called == (device == "cuda")


def test_undersized_draft_pool_rejects_cut_before_target_move() -> None:
    """An invalid shared slot must not leave the target compacted and the draft unchanged."""
    target = make_kv_cache(torch.bfloat16, "cpu", size=128)
    draft = make_kv_cache(torch.bfloat16, "cpu", size=64)
    before = snapshot(target)
    rows, record, freed = session_rows(4, torch.tensor([1, 2, 3, 100]), "cpu")
    cache = neox_cos_sin_cache(32, "cpu")
    with pytest.raises(ValueError, match="draft KV pool"):
        cut_retained_kv(
            rows,
            target,
            record,
            HistoryCut(((1, 3),)),
            NeoxKeyPositionShifter(cache),
            draft_kv=DraftSessionKV(draft, cache),
        )
    assert_same_kv(target, before)
    assert (record.kv_committed_len, record.kv_allocated_len) == (4, 4)
    assert not freed


@pytest.mark.accelerator
def test_target_and_draft_both_take_the_fused_cut_and_match_the_eager_cut(
    fused_launches: Mock,
) -> None:
    """Target and draft move the same slots in separate fused launches."""
    require_cuda()
    require_triton()
    cut = HistoryCut(((12, 44), (110, 170)))
    committed_token_count = 300
    cos_sin_cache = neox_cos_sin_cache(64, "cuda")
    shifter = NeoxKeyPositionShifter(cos_sin_cache)
    fused_target, eager_target = (
        make_kv_cache(
            torch.bfloat16,
            "cuda",
            layer_count=4,
            head_count=4,
            head_dimension=64,
            size=512,
        )
        for _ in range(2)
    )
    fused_draft, eager_draft = (
        make_kv_cache(
            torch.bfloat16, "cuda", layer_count=1, head_dimension=64, size=512, seed=1
        )
        for _ in range(2)
    )
    draft_kv = DraftSessionKV(cache=fused_draft, cos_sin_cache=cos_sin_cache)

    cut_session(
        fused_target, cut, committed_token_count, shifter, "cuda", draft_kv=draft_kv
    )
    layer_counts = [call.args[0].layer_count for call in fused_launches.call_args_list]
    assert layer_counts == [4] * 7 + [1] * 7
    fused_launches.reset_mock()
    cut_session(eager_target, cut, committed_token_count, shifter.__call__, "cuda")
    cut_session(eager_draft, cut, committed_token_count, shifter.__call__, "cuda")
    fused_launches.assert_not_called()

    assert_same_kv(fused_target, snapshot(eager_target))
    assert_same_kv(fused_draft, snapshot(eager_draft))
