# SPDX-License-Identifier: Apache-2.0
"""Fused Triton history cut kernel against the eager per-layer KV move."""

from __future__ import annotations

from array import array
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.managers.io_struct import SessionParams, TokenizedGenerateReqInput
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    NoOpMHATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session

from sglang_omni.proto.session import SessionIdentity
from sglang_omni.scheduling.sglang_backend import ar_session, history_cut_kernels
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionAdapter,
    ARSessionBridge,
    BridgeSession,
)
from sglang_omni.scheduling.sglang_backend.history_cut import (
    DraftSessionKV,
    HistoryCut,
    KeyPositionShifter,
    NeoxKeyPositionShifter,
    cut_retained_kv,
    move_retained_kv,
)
from sglang_omni.scheduling.sglang_backend.history_cut_kernels import (
    MAX_TRITON_CUT_CHUNKS,
    LayerKVCache,
    layer_kv_buffers,
    try_move_retained_kv_triton,
    warmup_neox_kv_cut_kernel,
)
from sglang_omni.scheduling.sglang_backend.request_data import EmbeddingSpan
from tests.unit_test.fixtures.accelerator import require_cuda

ROPE_THETA = 1_000_000.0
MAX_POSITIONS = 4096
ROW_SLACK_TOKENS = 4
SESSION_ID = "session"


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
            storage(buffer).copy_(
                storage(torch.randn(buffer.shape, generator=generator).to(dtype)).to(
                    device
                )
            )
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
    protected_token_count: int = 0,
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
        cache_protected_len=protected_token_count,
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


def shuffled_slots(kv_cache: LayerKVCache, allocated_token_count: int) -> torch.Tensor:
    return (
        torch.randperm(kv_cache.size, generator=torch.Generator().manual_seed(1))[
            :allocated_token_count
        ]
        + 1
    )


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
    if history_cut_kernels.move_and_shift_neox_kv_kernel is None:
        pytest.skip("Triton is unavailable")
    else:
        pass


@pytest.fixture
def fused_launches(monkeypatch: pytest.MonkeyPatch) -> Mock:
    launch = Mock(wraps=history_cut_kernels.launch_neox_kv_cut_kernel)
    monkeypatch.setattr(history_cut_kernels, "launch_neox_kv_cut_kernel", launch)
    return launch


@pytest.mark.parametrize("rotary_dimension", [64, 16])
def test_neox_shifter_moves_an_encoded_key_to_its_new_position(
    rotary_dimension: int,
) -> None:
    """Shifting a key by d equals encoding it at p - d, including its unrotated tail."""
    head_dimension = 64
    cos_sin_cache = neox_cos_sin_cache(rotary_dimension, "cpu")
    generator = torch.Generator().manual_seed(0)
    raw_keys = torch.randn((32, 2, head_dimension), generator=generator)
    positions = torch.randint(256, 1024, (32,), generator=generator)
    distances = torch.randint(0, 256, (32,), generator=generator)
    shifter = NeoxKeyPositionShifter(cos_sin_cache)

    def encode(keys: torch.Tensor, at_positions: torch.Tensor) -> torch.Tensor:
        cosine, sine = cos_sin_cache[at_positions].unsqueeze(1).chunk(2, dim=-1)
        first_half, second_half = keys[..., :rotary_dimension].chunk(2, dim=-1)
        return torch.cat(
            (
                first_half * cosine - second_half * sine,
                second_half * cosine + first_half * sine,
                keys[..., rotary_dimension:],
            ),
            dim=-1,
        )

    shifted = shifter(encode(raw_keys, positions), distances)

    torch.testing.assert_close(
        shifted, encode(raw_keys, positions - distances), atol=1e-4, rtol=0
    )
    assert torch.equal(
        shifted[..., rotary_dimension:], raw_keys[..., rotary_dimension:]
    )


def test_fused_cut_declines_cpu_kv_without_touching_it() -> None:
    kv_cache = make_kv_cache(torch.bfloat16, "cpu", size=64)
    before = snapshot(kv_cache)
    cos_sin_cache = neox_cos_sin_cache(32, "cpu")

    assert not try_move_retained_kv_triton(
        layer_kv_buffers(kv_cache),
        torch.tensor([10, 11]),
        torch.tensor([1, 2]),
        torch.tensor([9, 9]),
        cos_sin_cache,
        chunk_size=9,
    )
    assert not warmup_neox_kv_cut_kernel(kv_cache, cos_sin_cache)
    assert_same_kv(kv_cache, before)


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


@pytest.mark.parametrize("rotary_dimension", [32, 16])
@pytest.mark.parametrize(
    "cut_ranges", [((8, 40),), ((12, 44), (110, 170))], ids=["single", "multi"]
)
def test_cpu_cut_falls_back_to_the_eager_move(
    rotary_dimension: int, cut_ranges: tuple[tuple[int, int], ...]
) -> None:
    """Eager fallback must still move the values and re-encode each kept key."""
    cut = HistoryCut(cut_ranges)
    kv_cache = make_kv_cache(torch.bfloat16, "cpu")
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(rotary_dimension, "cpu"))
    before = snapshot(kv_cache)

    slots = cut_session(kv_cache, cut, 200, shifter, "cpu")

    assert_kept_kv(kv_cache, before, slots, 200, cut, shifter)


@pytest.mark.parametrize("suffix_token_count", [0, MAX_TRITON_CUT_CHUNKS + 1])
def test_empty_and_over_cap_cuts_skip_triton_preparation(
    suffix_token_count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cut with no fused work must not allocate a GPU address table."""
    prepare = Mock(wraps=history_cut_kernels.prepare_triton_kv_cut)
    monkeypatch.setattr(history_cut_kernels, "prepare_triton_kv_cut", prepare)
    kv_cache = make_kv_cache(torch.bfloat16, "cpu")
    before = snapshot(kv_cache)
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(32, "cpu"))
    cut = HistoryCut(((10, 11),))
    committed_token_count = 11 + suffix_token_count

    slots = cut_session(kv_cache, cut, committed_token_count, shifter, "cpu")

    prepare.assert_not_called()
    assert_kept_kv(kv_cache, before, slots, committed_token_count, cut, shifter)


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
    (
        "layer_count",
        "head_count",
        "head_dimension",
        "rotary_dimension",
        "cut_ranges",
        "committed_token_count",
    ),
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
            seed=0,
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
    slots = shuffled_slots(fused_cache, committed_token_count + ROW_SLACK_TOKENS).to(
        "cuda"
    )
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
def test_warmup_compiles_the_only_binary_serving_cuts_use() -> None:
    """Warmup preserves KV and compiles the binary used by every chunk size."""
    require_cuda()
    require_triton()
    kv_cache = make_kv_cache(
        torch.bfloat16,
        "cuda",
        layer_count=4,
        head_count=8,
        head_dimension=128,
        size=4096,
        seed=0,
    )
    cos_sin_cache = neox_cos_sin_cache(128, "cuda")
    before = snapshot(kv_cache)

    assert warmup_neox_kv_cut_kernel(kv_cache, cos_sin_cache)
    torch.cuda.synchronize()

    assert_same_kv(kv_cache, before)

    def compiled_kernel_count() -> int:
        return sum(
            len(device_cache[0])
            for device_cache in history_cut_kernels.move_and_shift_neox_kv_kernel.device_caches.values()
        )

    compiled_count = compiled_kernel_count()
    generator = torch.Generator().manual_seed(0)
    for token_count, chunk_size in ((1536, 1536), (1023, 1023), (1023, 97), (1, 1)):
        slots = torch.randperm(4096, generator=generator)[: 2 * token_count] + 1
        assert try_move_retained_kv_triton(
            layer_kv_buffers(kv_cache),
            slots[token_count:].cuda(),
            slots[:token_count].cuda(),
            torch.randint(
                chunk_size, MAX_POSITIONS, (token_count,), generator=generator
            ).cuda(),
            cos_sin_cache,
            chunk_size=chunk_size,
        )
    torch.cuda.synchronize()
    assert compiled_count >= 1
    assert compiled_kernel_count() == compiled_count


@pytest.mark.accelerator
@pytest.mark.parametrize(
    ("suffix_token_count", "launch_count"),
    [(MAX_TRITON_CUT_CHUNKS, MAX_TRITON_CUT_CHUNKS), (MAX_TRITON_CUT_CHUNKS + 1, 0)],
)
def test_one_token_cut_takes_the_fused_path_up_to_the_launch_cap(
    suffix_token_count: int, launch_count: int, fused_launches: Mock
) -> None:
    """One token past the launch cap must switch to eager with identical results."""
    require_cuda()
    require_triton()
    cut = HistoryCut(((10, 11),))
    committed_token_count = 11 + suffix_token_count
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(64, "cuda"))
    fused_cache, eager_cache = (
        make_kv_cache(torch.bfloat16, "cuda", head_dimension=64) for _ in range(2)
    )

    cut_session(fused_cache, cut, committed_token_count, shifter, "cuda")
    cut_session(eager_cache, cut, committed_token_count, shifter.__call__, "cuda")

    assert fused_launches.call_count == launch_count
    assert_same_kv(fused_cache, snapshot(eager_cache))


@dataclass(kw_only=True)
class StridedKVCache:
    """Layouts the standard pool never allocates."""

    size: int
    page_size: int
    start_layer: int
    layer_num: int
    key_buffers: list[torch.Tensor]
    value_buffers: list[torch.Tensor]

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.key_buffers[layer_id - self.start_layer]

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self.value_buffers[layer_id - self.start_layer]


def strided_buffer(
    layout: Literal["padded-rows", "transposed-heads", "overlapping-rows"],
    generator: torch.Generator,
    *,
    slot_row_count: int,
    head_count: int,
    head_dimension: int,
) -> torch.Tensor:
    row_elements = head_count * head_dimension
    if layout == "padded-rows":
        base = torch.randn((slot_row_count, row_elements + 8), generator=generator)
        return (
            base.to(torch.bfloat16)
            .cuda()[:, :row_elements]
            .view(slot_row_count, head_count, head_dimension)
        )
    elif layout == "transposed-heads":
        base = torch.randn(
            (slot_row_count, head_dimension, head_count), generator=generator
        )
        return base.to(torch.bfloat16).cuda().transpose(1, 2)
    else:
        overlapping_row_stride = row_elements - head_dimension
        base = torch.randn(
            ((slot_row_count - 1) * overlapping_row_stride + row_elements,),
            generator=generator,
        )
        return (
            base.to(torch.bfloat16)
            .cuda()
            .as_strided(
                (slot_row_count, head_count, head_dimension),
                (overlapping_row_stride, head_dimension, 1),
            )
        )


def make_strided_kv_cache(
    layout: Literal["padded-rows", "transposed-heads", "overlapping-rows"],
) -> StridedKVCache:
    generator = torch.Generator().manual_seed(0)
    size, layer_count = 256, 2
    buffers = [
        strided_buffer(
            layout, generator, slot_row_count=size + 1, head_count=4, head_dimension=32
        )
        for _ in range(2 * layer_count)
    ]
    return StridedKVCache(
        size=size,
        page_size=1,
        start_layer=0,
        layer_num=layer_count,
        key_buffers=buffers[:layer_count],
        value_buffers=buffers[layer_count:],
    )


@pytest.mark.accelerator
def test_fused_cut_follows_a_padded_row_stride(fused_launches: Mock) -> None:
    """Padded KV rows must be addressed by their actual stride."""
    require_cuda()
    require_triton()
    cut = HistoryCut(((8, 40), (90, 120)))
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(32, "cuda"))
    fused_cache, eager_cache = (make_strided_kv_cache("padded-rows") for _ in range(2))

    cut_session(fused_cache, cut, 200, shifter, "cuda")
    cut_session(eager_cache, cut, 200, shifter.__call__, "cuda")

    assert fused_launches.called
    assert_same_kv(fused_cache, snapshot(eager_cache))


@pytest.mark.accelerator
@pytest.mark.parametrize("layout", ["transposed-heads", "overlapping-rows"])
def test_fused_cut_declines_a_layout_its_raw_pointers_cannot_address(
    layout: Literal["transposed-heads", "overlapping-rows"],
    fused_launches: Mock,
) -> None:
    """Non-contiguous heads and overlapping rows cannot be addressed safely."""
    require_cuda()
    require_triton()
    kv_cache = make_strided_kv_cache(layout)
    before = snapshot(kv_cache)

    assert not try_move_retained_kv_triton(
        layer_kv_buffers(kv_cache),
        torch.arange(40, 72, device="cuda"),
        torch.arange(8, 40, device="cuda"),
        torch.full((32,), 32, device="cuda"),
        neox_cos_sin_cache(32, "cuda"),
        chunk_size=32,
    )
    fused_launches.assert_not_called()
    assert_same_kv(kv_cache, before)


@pytest.mark.accelerator
@pytest.mark.parametrize("position_count", [9, 10], ids=["short", "exact"])
def test_fused_cut_requires_a_row_for_the_farthest_shift(
    position_count: int, fused_launches: Mock
) -> None:
    """The farthest shift is an inclusive RoPE row index."""
    require_cuda()
    require_triton()
    kv_cache = make_kv_cache(torch.bfloat16, "cuda", size=64)
    before = snapshot(kv_cache)
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(32, "cuda")[:position_count])
    cut = HistoryCut(((1, 10),))

    if position_count == 9:
        with pytest.raises(ValueError, match="RoPE cache"):
            cut_session(kv_cache, cut, 12, shifter, "cuda")
        fused_launches.assert_not_called()
        assert_same_kv(kv_cache, before)
    else:
        slots = cut_session(kv_cache, cut, 12, shifter, "cuda")
        assert fused_launches.called
        assert_kept_kv(kv_cache, before, slots, 12, cut, shifter)


@contextmanager
def unchanged_session_kv(
    device: str, committed_token_count: int, *, protected_token_count: int = 0
) -> Iterator[tuple[SimpleNamespace, ReqKvInfo, MHATokenToKVPool, MHATokenToKVPool]]:
    """Check both pools, the shared slots and the allocation after a refused cut."""
    target_cache, draft_cache = (
        make_kv_cache(torch.bfloat16, device, seed=seed) for seed in range(2)
    )
    slots = shuffled_slots(target_cache, committed_token_count + ROW_SLACK_TOKENS)
    rows, record, freed_ranges = session_rows(
        committed_token_count,
        slots,
        device,
        protected_token_count=protected_token_count,
    )
    target_before, draft_before = snapshot(target_cache), snapshot(draft_cache)

    yield rows, record, target_cache, draft_cache

    assert_same_kv(target_cache, target_before)
    assert_same_kv(draft_cache, draft_before)
    assert torch.equal(
        rows.req_to_token_pool.req_to_token[0, : slots.numel()].cpu(),
        slots.to(torch.int32),
    )
    assert (record.kv_committed_len, record.kv_allocated_len) == (
        committed_token_count,
        slots.numel(),
    )
    assert freed_ranges == []


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)]
)
@pytest.mark.parametrize("short_pool", ["target", "draft"])
def test_short_rope_cache_refuses_the_cut_before_either_pool_moves(
    device: str, short_pool: Literal["target", "draft"]
) -> None:
    """Both pools need enough RoPE rows for the cumulative shift across ranges."""
    if device == "cuda":
        require_cuda()
    else:
        pass
    cut = HistoryCut(((8, 40), (90, 120)))
    full_cache = neox_cos_sin_cache(32, device)
    short_cache = full_cache[: cut.length]
    shifter = NeoxKeyPositionShifter(
        short_cache if short_pool == "target" else full_cache
    )
    with unchanged_session_kv(device, 200) as (rows, record, target_cache, draft_cache):
        draft_kv = DraftSessionKV(
            cache=draft_cache,
            cos_sin_cache=short_cache if short_pool == "draft" else full_cache,
        )
        with pytest.raises(ValueError, match="RoPE cache"):
            cut_retained_kv(rows, target_cache, record, cut, shifter, draft_kv=draft_kv)


@pytest.mark.parametrize(
    ("source_shape", "target_shape", "distance_shape"),
    [((4,), (3,), (4,)), ((4,), (4,), (3,)), ((2, 2), (4,), (4,))],
    ids=["short-targets", "short-distances", "two-dimensional"],
)
def test_fused_cut_rejects_slot_and_distance_tensors_of_different_lengths(
    source_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
    distance_shape: tuple[int, ...],
) -> None:
    """Every source slot needs one target slot and one shift distance."""
    kv_cache = make_kv_cache(torch.bfloat16, "cpu", layer_count=1, size=64)

    with pytest.raises(ValueError, match="one length"):
        try_move_retained_kv_triton(
            layer_kv_buffers(kv_cache),
            torch.full(source_shape, 10),
            torch.full(target_shape, 1),
            torch.full(distance_shape, 9),
            neox_cos_sin_cache(32, "cpu"),
            chunk_size=9,
        )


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
    allocated_token_count = 176
    kv_cache = make_kv_cache(torch.bfloat16, device, size=512, page_size=page_size)
    generator = torch.Generator().manual_seed(0)
    pages = (
        torch.randperm(kv_cache.size // page_size, generator=generator)[
            : allocated_token_count // page_size
        ]
        + 1
    )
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

    def make_pools() -> tuple[MHATokenToKVPool, MHATokenToKVPool]:
        return (
            make_kv_cache(
                torch.bfloat16,
                "cuda",
                layer_count=4,
                head_count=4,
                head_dimension=64,
                size=512,
                seed=0,
            ),
            make_kv_cache(
                torch.bfloat16,
                "cuda",
                layer_count=1,
                head_count=2,
                head_dimension=64,
                size=512,
                seed=1,
            ),
        )

    fused_target, fused_draft = make_pools()
    eager_target, eager_draft = make_pools()

    cut_session(
        fused_target,
        cut,
        committed_token_count,
        shifter,
        "cuda",
        draft_kv=DraftSessionKV(cache=fused_draft, cos_sin_cache=cos_sin_cache),
    )
    layer_counts = [call.args[0].layer_count for call in fused_launches.call_args_list]
    assert layer_counts == [4] * 7 + [1] * 7
    fused_launches.reset_mock()
    cut_session(eager_target, cut, committed_token_count, shifter.__call__, "cuda")
    cut_session(eager_draft, cut, committed_token_count, shifter.__call__, "cuda")
    fused_launches.assert_not_called()

    assert_same_kv(fused_target, snapshot(eager_target))
    assert_same_kv(fused_draft, snapshot(eager_draft))


@dataclass
class HistoryCutAdapter(ARSessionAdapter):
    shifter: KeyPositionShifter

    def key_position_shifter(self) -> KeyPositionShifter:
        return self.shifter


def tokenized(request_id: str, input_ids: list[int]) -> TokenizedGenerateReqInput:
    return TokenizedGenerateReqInput(
        rid=request_id,
        input_text=None,
        input_ids=array("q", input_ids),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=3),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        session_params=SessionParams(id=SESSION_ID),
    )


def native_session_state(
    native_session: Session,
) -> tuple[list[int], list[int], list[int], tuple[int, int, int]]:
    [last_request] = native_session.turns.values()
    return (
        list(last_request.origin_input_ids),
        list(last_request.origin_input_ids_unpadded),
        list(last_request.full_untruncated_fill_ids),
        (
            native_session.committed_origin_len,
            native_session.committed_unpadded_len,
            native_session.committed_fill_len,
        ),
    )


@pytest.mark.parametrize(
    (
        "protected_token_count",
        "committed_token_count",
        "target_shape",
        "draft_position_count",
        "error",
    ),
    [
        (8, 36, (13, 32), 13, AssertionError),
        (0, 12, (13, 32), 13, AssertionError),
        (0, 36, (12, 32), 13, ValueError),
        (0, 36, (13, 32), 12, ValueError),
        (0, 36, (13,), 13, ValueError),
        (0, 36, (13, 0), 13, ValueError),
        (0, 36, (13, 15), 13, ValueError),
        (0, 36, (13, 48), 13, ValueError),
    ],
    ids=[
        "protected-prefix",
        "past-committed-kv",
        "target-rope",
        "draft-rope",
        "invalid-cache-rank",
        "zero-rotary-dimension",
        "odd-rotary-dimension",
        "oversized-rotary-dimension",
    ],
)
def test_bridge_refuses_a_cut_before_editing_the_ids_kv_or_spans(
    protected_token_count: int,
    committed_token_count: int,
    target_shape: tuple[int, ...],
    draft_position_count: int,
    error: type[AssertionError] | type[ValueError],
) -> None:
    """Invalid bounds or RoPE caches leave the native ids, both pools and spans untouched."""
    native_session = Session(0, SESSION_ID, streaming=True)
    first = native_session.create_req(
        tokenized("unit-0", list(range(100, 140))), None, 1000
    )
    first.output_ids = [200, 201, 202, 203]
    first.full_untruncated_fill_ids = array("q", [*range(100, 140), 200, 201, 202])
    native_session.finish_req(first)
    cut = HistoryCut(((4, 16),))
    embedding_spans = [
        EmbeddingSpan(start=1, end=3, input_embeds=torch.zeros(2, 1)),
        EmbeddingSpan(start=20, end=24, input_embeds=torch.zeros(4, 1)),
    ]
    bridge_session = BridgeSession(
        session_identity=SessionIdentity(SESSION_ID),
        embedding_spans=list(embedding_spans),
    )
    native_before = native_session_state(native_session)
    with unchanged_session_kv(
        "cpu", committed_token_count, protected_token_count=protected_token_count
    ) as (rows, record, target_cache, draft_cache):
        rows.session_records = Mock(return_value={SESSION_ID: record})
        scheduler = Mock(tree_cache=rows)
        scheduler.token_to_kv_pool_allocator.get_kvcache.return_value = target_cache
        bridge = ARSessionBridge(
            scheduler,
            HistoryCutAdapter(NeoxKeyPositionShifter(torch.zeros(target_shape))),
            draft_kv=DraftSessionKV(
                cache=draft_cache, cos_sin_cache=torch.zeros(draft_position_count, 32)
            ),
        )

        with pytest.raises(error):
            bridge.drop_history(bridge_session, native_session, cut)

    assert native_session_state(native_session) == native_before
    assert bridge_session.embedding_spans == embedding_spans


@pytest.mark.parametrize("pool_kind", ["cpu", "no-op"])
@pytest.mark.parametrize("use_draft", [False, True], ids=["target", "draft"])
def test_history_cut_warmup_declines_a_pool_the_kernel_cannot_serve(
    pool_kind: Literal["cpu", "no-op"], use_draft: bool
) -> None:
    """A CPU or placeholder KV pool must not prevent startup."""
    if pool_kind == "cpu":
        kv_cache = make_kv_cache(torch.bfloat16, "cpu", size=64)
    else:
        kv_cache = NoOpMHATokenToKVPool(
            size=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=32,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
    scheduler = Mock()
    scheduler.token_to_kv_pool_allocator.get_kvcache.return_value = kv_cache
    cos_sin_cache = neox_cos_sin_cache(32, "cpu")
    bridge = ARSessionBridge(
        scheduler,
        HistoryCutAdapter(NeoxKeyPositionShifter(cos_sin_cache)),
        draft_kv=(
            DraftSessionKV(cache=kv_cache, cos_sin_cache=cos_sin_cache)
            if use_draft
            else None
        ),
    )

    assert bridge.warmup_history_cut() is False


def make_warmup_bridge(
    device: str, *, neox_target: bool, use_draft: bool
) -> ARSessionBridge:
    def make_pool(layer_count: int) -> MHATokenToKVPool:
        return make_kv_cache(torch.bfloat16, device, layer_count=layer_count, size=64)

    scheduler = Mock()
    scheduler.token_to_kv_pool_allocator.get_kvcache.return_value = make_pool(2)
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(16, device))
    return ARSessionBridge(
        scheduler,
        HistoryCutAdapter(shifter if neox_target else shifter.__call__),
        draft_kv=(
            DraftSessionKV(
                cache=make_pool(1), cos_sin_cache=neox_cos_sin_cache(32, device)
            )
            if use_draft
            else None
        ),
    )


@pytest.mark.parametrize(
    ("neox_target", "use_draft", "expected_layer_counts", "expected_result"),
    [
        (False, False, [], False),
        (False, True, [1], True),
        (True, True, [2, 1], False),
    ],
    ids=["no-neox", "draft-only", "target-declined"],
)
def test_bridge_warms_every_neox_pool_even_if_the_target_stays_eager(
    neox_target: bool,
    use_draft: bool,
    expected_layer_counts: list[int],
    expected_result: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A custom target shifter or a declined target warmup must not skip the draft."""
    bridge = make_warmup_bridge("cpu", neox_target=neox_target, use_draft=use_draft)
    warmup = Mock(side_effect=[False, True] if neox_target else [True])
    monkeypatch.setattr(ar_session, "warmup_neox_kv_cut_kernel", warmup)

    assert bridge.warmup_history_cut() is expected_result
    assert [
        call.args[0].layer_num for call in warmup.call_args_list
    ] == expected_layer_counts


@pytest.mark.accelerator
@pytest.mark.parametrize(
    ("neox_target", "use_draft", "expected_layer_counts"),
    [(True, False, [2]), (True, True, [2, 1]), (False, True, [1])],
    ids=["target", "target-and-draft", "draft-only"],
)
def test_bridge_warms_the_cuda_history_cut_kernels(
    neox_target: bool,
    use_draft: bool,
    expected_layer_counts: list[int],
    fused_launches: Mock,
) -> None:
    require_cuda()
    require_triton()
    bridge = make_warmup_bridge("cuda", neox_target=neox_target, use_draft=use_draft)

    assert bridge.warmup_history_cut() is True
    assert {call.args[0].layer_count for call in fused_launches.call_args_list} == set(
        expected_layer_counts
    )
