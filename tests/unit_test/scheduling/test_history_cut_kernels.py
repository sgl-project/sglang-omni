# SPDX-License-Identifier: Apache-2.0
"""Fused Triton history cut kernel against the eager per-layer KV move."""

from __future__ import annotations

from array import array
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
from sglang.srt.utils.common import ceil_align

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
    TritonKVCutPlan,
    move_and_shift_neox_kv_kernel,
    prepare_triton_kv_cut,
    resolve_triton_dtype_code,
    try_move_retained_kv_triton,
    warmup_neox_kv_cut_kernel,
)
from sglang_omni.scheduling.sglang_backend.request_data import EmbeddingSpan
from tests.unit_test.fixtures.accelerator import require_cuda

ROPE_THETA = 1_000_000.0
MAX_POSITIONS = 4096
ROW_SLACK_TOKENS = 4
SESSION_ID = "session"


def neox_cos_sin_cache(rotary_dim: int, device: str) -> torch.Tensor:
    inverse_frequencies = 1.0 / (
        ROPE_THETA ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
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
    num_layers: int,
    num_heads: int,
    head_dim: int,
    size: int,
    seed: int,
) -> MHATokenToKVPool:
    kv_cache = MHATokenToKVPool(
        size=size,
        page_size=1,
        dtype=dtype,
        head_num=num_heads,
        head_dim=head_dim,
        layer_num=num_layers,
        device=device,
        enable_memory_saver=False,
    )
    generator = torch.Generator().manual_seed(seed)
    for layer_id in range(num_layers):
        for buffer in (
            kv_cache.get_key_buffer(layer_id),
            kv_cache.get_value_buffer(layer_id),
        ):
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
    """Sign-magnitude FP8 byte codes as integers one apart per representable value; both zeros map to 0."""
    magnitudes = (codes & 0x7F).to(torch.int16)
    return torch.where((codes & 0x80) != 0, -magnitudes, magnitudes)


def session_rows(
    kv_committed_len: int,
    slots: torch.Tensor,
    device: str,
    *,
    page_size: int = 1,
    cache_protected_len: int = 0,
) -> tuple[SimpleNamespace, ReqKvInfo, list[tuple[int, int]]]:
    """A one-session request pool whose row holds slots, its KV record, and the row ranges the cut frees."""
    request_rows = ReqToTokenPool(
        size=1,
        max_context_len=int(slots.numel()),
        device=device,
        enable_memory_saver=False,
    )
    request_rows.req_to_token[0, : slots.numel()] = slots.to(torch.int32).to(device)
    kv = ReqKvInfo(
        req_pool_idx=0,
        cache_protected_len=cache_protected_len,
        kv_committed_len=kv_committed_len,
        kv_allocated_len=int(slots.numel()),
    )
    freed_ranges: list[tuple[int, int]] = []
    rows = SimpleNamespace(
        req_to_token_pool=request_rows,
        page_size=page_size,
        free_kv_row=lambda kv, ranges: freed_ranges.extend(ranges),
    )
    return rows, kv, freed_ranges


def shuffled_slots(kv_cache: LayerKVCache, kv_allocated_len: int) -> torch.Tensor:
    return (
        torch.randperm(kv_cache.size, generator=torch.Generator().manual_seed(1))[
            :kv_allocated_len
        ]
        + 1
    )


def cut_session(
    kv_cache: LayerKVCache,
    cut: HistoryCut,
    kv_committed_len: int,
    shift_key_positions: KeyPositionShifter,
    device: str,
    *,
    draft_kv: DraftSessionKV | None = None,
) -> torch.Tensor:
    """Apply the cut to one session whose row holds shuffled slots; return those slots."""
    slots = shuffled_slots(kv_cache, kv_committed_len + ROW_SLACK_TOKENS)
    rows, kv, _ = session_rows(kv_committed_len, slots, device)
    cut_retained_kv(rows, kv_cache, kv, cut, shift_key_positions, draft_kv=draft_kv)
    assert kv.kv_committed_len == kv_committed_len - cut.length
    return slots


def moved_token_count(cut: HistoryCut, kv_committed_len: int) -> int:
    return kv_committed_len - cut.ranges[0][0] - cut.length


def expected_launch_count(cut: HistoryCut, kv_committed_len: int) -> int:
    first_range_length = cut.ranges[0][1] - cut.ranges[0][0]
    return -(-moved_token_count(cut, kv_committed_len) // first_range_length)


def plain_shift(shifter: NeoxKeyPositionShifter) -> KeyPositionShifter:
    """The same key shift as a plain function, which always takes the eager move."""

    def shift(keys: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
        return shifter(keys, distances)

    return shift


@pytest.fixture
def fused_launches(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The layer count of every fused launch; the real kernel still runs."""
    launch_layer_counts: list[int] = []
    launch = history_cut_kernels.launch_neox_kv_cut_kernel

    def counting_launch(
        plan: TritonKVCutPlan,
        grid: tuple[int, int],
        key_buffer_addresses: torch.Tensor,
        value_buffer_addresses: torch.Tensor,
        source_slots: torch.Tensor,
        target_slots: torch.Tensor,
        distances: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        token_offset: int,
        num_tokens: int,
    ) -> None:
        launch_layer_counts.append(plan.num_layers)
        launch(
            plan,
            grid,
            key_buffer_addresses,
            value_buffer_addresses,
            source_slots,
            target_slots,
            distances,
            cos_sin_cache,
            token_offset,
            num_tokens,
        )

    monkeypatch.setattr(
        history_cut_kernels, "launch_neox_kv_cut_kernel", counting_launch
    )
    return launch_layer_counts


@pytest.mark.parametrize("rotary_dim", [None, 16])
def test_neox_shifter_moves_an_encoded_key_to_its_new_position(
    rotary_dim: int | None,
) -> None:
    """A key RoPE-encoded at position p and shifted by d equals the same key encoded at p - d; partial RoPE keeps its tail."""
    head_dim = 64
    effective_rotary_dim = head_dim if rotary_dim is None else rotary_dim
    cos_sin_cache = neox_cos_sin_cache(effective_rotary_dim, "cpu")
    generator = torch.Generator().manual_seed(0)
    raw_keys = torch.randn((32, 2, head_dim), generator=generator)
    positions = torch.randint(256, 1024, (32,), generator=generator)
    distances = torch.randint(0, 256, (32,), generator=generator)
    shifter = NeoxKeyPositionShifter(cos_sin_cache, rotary_dim=rotary_dim)

    def encode(keys: torch.Tensor, at_positions: torch.Tensor) -> torch.Tensor:
        cosine, sine = cos_sin_cache[at_positions].unsqueeze(1).chunk(2, dim=-1)
        first_half, second_half = keys[..., :effective_rotary_dim].chunk(2, dim=-1)
        return torch.cat(
            (
                first_half * cosine - second_half * sine,
                second_half * cosine + first_half * sine,
                keys[..., effective_rotary_dim:],
            ),
            dim=-1,
        )

    shifted = shifter(encode(raw_keys, positions), distances)

    torch.testing.assert_close(
        shifted, encode(raw_keys, positions - distances), atol=1e-4, rtol=0
    )
    assert torch.equal(
        shifted[..., effective_rotary_dim:], raw_keys[..., effective_rotary_dim:]
    )


def test_fused_cut_declines_cpu_kv_without_touching_it() -> None:
    kv_cache = make_kv_cache(
        torch.bfloat16, "cpu", num_layers=2, num_heads=2, head_dim=32, size=64, seed=0
    )
    before = snapshot(kv_cache)

    assert not try_move_retained_kv_triton(
        kv_cache,
        torch.tensor([10, 11]),
        torch.tensor([1, 2]),
        torch.tensor([9, 9]),
        neox_cos_sin_cache(32, "cpu"),
        rotary_dim=None,
        chunk_size=9,
        max_shift_distance=9,
    )
    assert not warmup_neox_kv_cut_kernel(
        kv_cache, neox_cos_sin_cache(32, "cpu"), rotary_dim=None
    )
    for (keys, values), (keys_before, values_before) in zip(snapshot(kv_cache), before):
        assert torch.equal(keys, keys_before)
        assert torch.equal(values, values_before)


@pytest.mark.parametrize("rotary_dim", [None, 16])
@pytest.mark.parametrize(
    "cut_ranges", [((8, 40),), ((12, 44), (110, 170))], ids=["single", "multi"]
)
def test_cpu_cut_falls_back_to_the_eager_move(
    rotary_dim: int | None, cut_ranges: tuple[tuple[int, int], ...]
) -> None:
    """On a pool the fused kernel declines, each kept token still lands on its new slot with its key re-encoded."""
    kv_committed_len = 200
    cut = HistoryCut(cut_ranges)
    head_dim = 32
    kv_cache = make_kv_cache(
        torch.bfloat16,
        "cpu",
        num_layers=2,
        num_heads=2,
        head_dim=head_dim,
        size=256,
        seed=0,
    )
    shifter = NeoxKeyPositionShifter(
        neox_cos_sin_cache(head_dim if rotary_dim is None else rotary_dim, "cpu"),
        rotary_dim=rotary_dim,
    )
    before = snapshot(kv_cache)

    slots = cut_session(kv_cache, cut, kv_committed_len, shifter, "cpu")

    first_start = cut.ranges[0][0]
    kept_positions = [
        position
        for position in range(first_start, kv_committed_len)
        if not cut.drops(position, position + 1)
    ]
    new_positions = [cut.new_position(position) for position in kept_positions]
    old_slots = slots[kept_positions]
    new_slots = slots[new_positions]
    distances = torch.tensor(kept_positions) - torch.tensor(new_positions)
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
    ("num_layers", "num_heads", "head_dim", "rotary_dim", "cut_ranges", "kv_len"),
    CUDA_CUT_CASES,
)
def test_fused_cut_matches_the_eager_cut(
    dtype: torch.dtype,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    rotary_dim: int,
    cut_ranges: tuple[tuple[int, int], ...],
    kv_len: int,
    fused_launches: list[int],
) -> None:
    """Kept tokens overlap the cut, so a fused launch that reads a slot after another token overwrote it diverges here; the launch count shows the fused path ran."""
    require_cuda()
    cut = HistoryCut(cut_ranges)
    shifter = NeoxKeyPositionShifter(
        neox_cos_sin_cache(rotary_dim, "cuda"),
        rotary_dim=None if rotary_dim == head_dim else rotary_dim,
    )

    fused_cache, eager_cache = (
        make_kv_cache(
            dtype,
            "cuda",
            num_layers=num_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            size=1024,
            seed=0,
        )
        for _ in range(2)
    )
    plan = prepare_triton_kv_cut(
        fused_cache,
        shifter.cos_sin_cache,
        rotary_dim=shifter.rotary_dim,
        max_shift_distance=cut.length,
    )
    assert (plan is not None) == (
        resolve_triton_dtype_code(dtype, torch.device("cuda")) is not None
    )

    slots = cut_session(fused_cache, cut, kv_len, shifter, "cuda")
    assert fused_launches == [num_layers] * (
        expected_launch_count(cut, kv_len) if plan is not None else 0
    )
    fused_launches.clear()
    cut_session(eager_cache, cut, kv_len, plain_shift(shifter), "cuda")
    assert fused_launches == []

    if dtype.itemsize > 1 or plan is None:
        assert_same_kv(fused_cache, snapshot(eager_cache))
    else:
        # note (wangzihao): On SM89+ Triton lowers float32 to FP8 as cvt.rz.f16.f32 then cvt.rn.satfinite.{e4m3,e5m2}x2.f16x2, while eager rounds float32 to FP8 in one step, so a rotated key next to an FP8 tie may land 1 ULP away.
        moved_slots = slots[cut.ranges[0][0] : kv_len - cut.length].to("cuda")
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
                fused_keys[..., rotary_dim:], eager_keys[..., rotary_dim:]
            )
            if moved_slots.numel() > 0:
                code_distances = (
                    fp8_code_ordinal(fused_keys[moved_slots, :, :rotary_dim])
                    - fp8_code_ordinal(eager_keys[moved_slots, :, :rotary_dim])
                ).abs()
                assert int(code_distances.max()) <= 1
                assert float((code_distances != 0).to(torch.float32).mean()) < 0.01
            else:
                pass


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_consecutive_fused_cuts_match_eager_moves(fused_launches: list[int]) -> None:
    """The second cut must shift the already rotated suffix and free only the remaining row tail."""

    def make_pool() -> MHATokenToKVPool:
        return make_kv_cache(
            torch.bfloat16,
            "cuda",
            num_layers=2,
            num_heads=2,
            head_dim=128,
            size=256,
            seed=0,
        )

    fused_cache, eager_cache = make_pool(), make_pool()
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(64, "cuda"), rotary_dim=64)
    committed_length = 200
    slots = shuffled_slots(fused_cache, committed_length + ROW_SLACK_TOKENS).to("cuda")
    rows, record, freed_ranges = session_rows(committed_length, slots, "cuda")

    for start, end in ((8, 40), (8, 24)):
        cut = HistoryCut(((start, end),))
        cut_retained_kv(rows, fused_cache, record, cut, shifter)

        kept_length = committed_length - (end - start)
        move_retained_kv(
            eager_cache,
            slots[end:committed_length],
            slots[start:kept_length],
            torch.full((committed_length - end,), end - start, device="cuda"),
            shifter,
        )
        assert fused_launches == [2] * expected_launch_count(cut, committed_length)
        fused_launches.clear()
        assert record.kv_committed_len == kept_length
        assert_same_kv(fused_cache, snapshot(eager_cache))
        committed_length = kept_length

    assert freed_ranges == [(168, 204), (152, 168)]


@pytest.mark.accelerator
def test_warmup_compiles_the_only_binary_serving_cuts_use() -> None:
    """Warmup moves no KV byte, and cuts of any length or chunking afterwards reuse its binary instead of JIT-compiling mid-serving."""
    require_cuda()
    kv_cache = make_kv_cache(
        torch.bfloat16,
        "cuda",
        num_layers=4,
        num_heads=8,
        head_dim=128,
        size=4096,
        seed=0,
    )
    cos_sin_cache = neox_cos_sin_cache(128, "cuda")
    before = snapshot(kv_cache)

    assert warmup_neox_kv_cut_kernel(kv_cache, cos_sin_cache, rotary_dim=None)
    torch.cuda.synchronize()

    for (keys, values), (keys_before, values_before) in zip(snapshot(kv_cache), before):
        assert torch.equal(keys, keys_before)
        assert torch.equal(values, values_before)
    compiled_count = sum(
        len(device_cache[0])
        for device_cache in move_and_shift_neox_kv_kernel.device_caches.values()
    )
    generator = torch.Generator().manual_seed(0)
    for num_tokens, chunk_size in ((1536, 1536), (1023, 1023), (1023, 97), (1, 1)):
        slots = torch.randperm(4096, generator=generator)[: 2 * num_tokens] + 1
        assert try_move_retained_kv_triton(
            kv_cache,
            slots[num_tokens:].cuda(),
            slots[:num_tokens].cuda(),
            torch.randint(0, MAX_POSITIONS, (num_tokens,), generator=generator).cuda(),
            cos_sin_cache,
            rotary_dim=None,
            chunk_size=chunk_size,
            max_shift_distance=MAX_POSITIONS - 1,
        )
    torch.cuda.synchronize()
    assert compiled_count >= 1
    assert (
        sum(
            len(device_cache[0])
            for device_cache in move_and_shift_neox_kv_kernel.device_caches.values()
        )
        == compiled_count
    )


@pytest.mark.accelerator
@pytest.mark.parametrize(
    "moved_tokens", [MAX_TRITON_CUT_CHUNKS, MAX_TRITON_CUT_CHUNKS + 1]
)
def test_one_token_cut_takes_the_fused_path_up_to_the_launch_cap(
    moved_tokens: int, fused_launches: list[int]
) -> None:
    """A one-token first range launches once per kept token, so one token past the cap moves eagerly with the same result."""
    require_cuda()
    cut = HistoryCut(((10, 11),))
    kv_len = 11 + moved_tokens
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(64, "cuda"))
    fused_cache, eager_cache = (
        make_kv_cache(
            torch.bfloat16,
            "cuda",
            num_layers=2,
            num_heads=2,
            head_dim=64,
            size=256,
            seed=0,
        )
        for _ in range(2)
    )

    cut_session(fused_cache, cut, kv_len, shifter, "cuda")
    cut_session(eager_cache, cut, kv_len, plain_shift(shifter), "cuda")

    assert fused_launches == [2] * (
        moved_tokens if moved_tokens <= MAX_TRITON_CUT_CHUNKS else 0
    )
    assert_same_kv(fused_cache, snapshot(eager_cache))


@dataclass(kw_only=True)
class StridedKVCache:
    """A KV pool over caller-built per-layer buffers, for layouts the sglang pool never allocates."""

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
    num_slot_rows: int,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    row_elements = num_heads * head_dim
    if layout == "padded-rows":
        base = torch.randn((num_slot_rows, row_elements + 8), generator=generator)
        return (
            base.to(torch.bfloat16)
            .cuda()[:, :row_elements]
            .view(num_slot_rows, num_heads, head_dim)
        )
    elif layout == "transposed-heads":
        base = torch.randn((num_slot_rows, head_dim, num_heads), generator=generator)
        return base.to(torch.bfloat16).cuda().transpose(1, 2)
    else:
        overlapping_row_stride = row_elements - head_dim
        base = torch.randn(
            ((num_slot_rows - 1) * overlapping_row_stride + row_elements,),
            generator=generator,
        )
        return (
            base.to(torch.bfloat16)
            .cuda()
            .as_strided(
                (num_slot_rows, num_heads, head_dim),
                (overlapping_row_stride, head_dim, 1),
            )
        )


def make_strided_kv_cache(
    layout: Literal["padded-rows", "transposed-heads", "overlapping-rows"],
) -> StridedKVCache:
    generator = torch.Generator().manual_seed(0)
    size, num_layers = 256, 2
    buffers = [
        strided_buffer(
            layout, generator, num_slot_rows=size + 1, num_heads=4, head_dim=32
        )
        for _ in range(2 * num_layers)
    ]
    return StridedKVCache(
        size=size,
        page_size=1,
        start_layer=0,
        layer_num=num_layers,
        key_buffers=buffers[:num_layers],
        value_buffers=buffers[num_layers:],
    )


@pytest.mark.accelerator
def test_fused_cut_follows_a_padded_row_stride(fused_launches: list[int]) -> None:
    """Rows padded past heads * head_dim are addressed by their real stride, so the fused cut matches the eager cut."""
    require_cuda()
    cut = HistoryCut(((8, 40), (90, 120)))
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(32, "cuda"))
    fused_cache, eager_cache = (make_strided_kv_cache("padded-rows") for _ in range(2))

    cut_session(fused_cache, cut, 200, shifter, "cuda")
    cut_session(eager_cache, cut, 200, plain_shift(shifter), "cuda")

    assert fused_launches == [2] * expected_launch_count(cut, 200)
    assert_same_kv(fused_cache, snapshot(eager_cache))


@pytest.mark.accelerator
@pytest.mark.parametrize("layout", ["transposed-heads", "overlapping-rows"])
def test_fused_cut_declines_a_layout_its_raw_pointers_cannot_address(
    layout: Literal["transposed-heads", "overlapping-rows"],
    fused_launches: list[int],
) -> None:
    """Heads that are not contiguous, or rows that overlap the next row, would make raw-pointer writes corrupt other rows."""
    require_cuda()
    kv_cache = make_strided_kv_cache(layout)
    cos_sin_cache = neox_cos_sin_cache(32, "cuda")
    before = snapshot(kv_cache)

    assert (
        prepare_triton_kv_cut(
            kv_cache, cos_sin_cache, rotary_dim=None, max_shift_distance=32
        )
        is None
    )
    assert not try_move_retained_kv_triton(
        kv_cache,
        torch.arange(40, 72, device="cuda"),
        torch.arange(8, 40, device="cuda"),
        torch.full((32,), 32, device="cuda"),
        cos_sin_cache,
        rotary_dim=None,
        chunk_size=32,
        max_shift_distance=32,
    )
    assert fused_launches == []
    assert_same_kv(kv_cache, before)


@pytest.mark.accelerator
def test_fused_cut_declines_a_rope_cache_shorter_than_the_farthest_shift(
    fused_launches: list[int],
) -> None:
    """The kernel reads cos_sin_cache[distance] through a raw pointer, so a cache without that row keeps the cut off the kernel."""
    require_cuda()
    kv_cache = make_kv_cache(
        torch.bfloat16, "cuda", num_layers=2, num_heads=2, head_dim=32, size=64, seed=0
    )
    cos_sin_cache = neox_cos_sin_cache(32, "cuda")
    max_shift_distance = 9
    before = snapshot(kv_cache)

    assert (
        prepare_triton_kv_cut(
            kv_cache,
            cos_sin_cache[: max_shift_distance + 1],
            rotary_dim=None,
            max_shift_distance=max_shift_distance,
        )
        is not None
    )
    assert (
        prepare_triton_kv_cut(
            kv_cache,
            cos_sin_cache[:max_shift_distance],
            rotary_dim=None,
            max_shift_distance=max_shift_distance,
        )
        is None
    )
    assert not try_move_retained_kv_triton(
        kv_cache,
        torch.tensor([10, 11], device="cuda"),
        torch.tensor([1, 2], device="cuda"),
        torch.tensor([9, 9], device="cuda"),
        cos_sin_cache[:max_shift_distance],
        rotary_dim=None,
        chunk_size=9,
        max_shift_distance=max_shift_distance,
    )
    assert fused_launches == []
    assert_same_kv(kv_cache, before)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)]
)
@pytest.mark.parametrize("use_draft", [False, True], ids=["target", "draft"])
def test_cut_refuses_a_rope_cache_shorter_than_the_farthest_shift_before_any_edit(
    device: str, use_draft: bool
) -> None:
    """A cut whose farthest kept key moves past the target's or the draft's RoPE cache is refused before either pool, the row or the record changes."""
    if device == "cuda":
        require_cuda()
    else:
        pass
    cut = HistoryCut(((8, 40), (90, 120)))
    kv_committed_len = 200
    target_cache, draft_cache = (
        make_kv_cache(
            torch.bfloat16,
            device,
            num_layers=2,
            num_heads=2,
            head_dim=32,
            size=256,
            seed=seed,
        )
        for seed in range(2)
    )
    full_cos_sin_cache = neox_cos_sin_cache(32, device)
    short_cos_sin_cache = full_cos_sin_cache[: cut.length]
    shifter = NeoxKeyPositionShifter(
        full_cos_sin_cache if use_draft else short_cos_sin_cache
    )
    draft_kv = DraftSessionKV(
        cache=draft_cache,
        cos_sin_cache=short_cos_sin_cache if use_draft else full_cos_sin_cache,
    )
    slots = shuffled_slots(target_cache, kv_committed_len + ROW_SLACK_TOKENS)
    rows, kv, freed_ranges = session_rows(kv_committed_len, slots, device)
    target_before, draft_before = snapshot(target_cache), snapshot(draft_cache)

    with pytest.raises(ValueError, match="RoPE cache"):
        cut_retained_kv(rows, target_cache, kv, cut, shifter, draft_kv=draft_kv)

    assert_same_kv(target_cache, target_before)
    assert_same_kv(draft_cache, draft_before)
    assert torch.equal(
        rows.req_to_token_pool.req_to_token[0, : slots.numel()].cpu(),
        slots.to(torch.int32),
    )
    assert (kv.kv_committed_len, kv.kv_allocated_len) == (
        kv_committed_len,
        int(slots.numel()),
    )
    assert freed_ranges == []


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
    """The kernel reads target_slots[i] and distances[i] for every source slot, so a shorter or reshaped tensor is refused before any launch."""
    kv_cache = make_kv_cache(
        torch.bfloat16, "cpu", num_layers=1, num_heads=2, head_dim=32, size=64, seed=0
    )

    with pytest.raises(ValueError, match="one length"):
        try_move_retained_kv_triton(
            kv_cache,
            torch.full(source_shape, 10),
            torch.full(target_shape, 1),
            torch.full(distance_shape, 9),
            neox_cos_sin_cache(32, "cpu"),
            rotary_dim=None,
            chunk_size=9,
            max_shift_distance=9,
        )


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)]
)
def test_paged_cut_with_unaligned_ranges_keeps_whole_pages_and_frees_the_rest(
    device: str, fused_launches: list[int]
) -> None:
    """With 16-token pages and cut bounds off page edges, kept keys land re-encoded on their new slots, the kept pages stay whole, and every other slot of the row is freed."""
    if device == "cuda":
        require_cuda()
    else:
        pass
    page_size = 16
    cut = HistoryCut(((21, 37), (70, 93)))
    kv_committed_len = 150
    kv_allocated_len = 176
    kv_cache = MHATokenToKVPool(
        size=512,
        page_size=page_size,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=32,
        layer_num=2,
        device=device,
        enable_memory_saver=False,
    )
    generator = torch.Generator().manual_seed(0)
    for layer_id in range(2):
        for buffer in (
            kv_cache.get_key_buffer(layer_id),
            kv_cache.get_value_buffer(layer_id),
        ):
            buffer.copy_(torch.randn(buffer.shape, generator=generator).to(buffer))
    pages = (
        torch.randperm(kv_cache.size // page_size, generator=generator)[
            : kv_allocated_len // page_size
        ]
        + 1
    )
    slots = (pages[:, None] * page_size + torch.arange(page_size)).flatten()
    rows, kv, freed_ranges = session_rows(
        kv_committed_len, slots, device, page_size=page_size
    )
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(32, device))
    before = snapshot(kv_cache)

    cut_retained_kv(rows, kv_cache, kv, cut, shifter)

    kept_positions = [
        position
        for position in range(cut.ranges[0][0], kv_committed_len)
        if not cut.drops(position, position + 1)
    ]
    new_positions = [cut.new_position(position) for position in kept_positions]
    distances = torch.tensor(kept_positions) - torch.tensor(new_positions)
    for layer_id, (keys, values) in enumerate(before):
        assert torch.equal(
            kv_cache.get_key_buffer(layer_id)[slots[new_positions]],
            shifter(keys[slots[kept_positions]], distances.to(device)),
        )
        assert torch.equal(
            kv_cache.get_value_buffer(layer_id)[slots[new_positions]],
            values[slots[kept_positions]],
        )
        assert torch.equal(
            kv_cache.get_key_buffer(layer_id)[slots[: cut.ranges[0][0]]],
            keys[slots[: cut.ranges[0][0]]],
        )
    kept_length = kv_committed_len - cut.length
    assert freed_ranges == [(ceil_align(kept_length, page_size), kv_allocated_len)]
    kept_page_slots = set(slots[: ceil_align(kept_length, page_size)].tolist())
    freed_slots = {
        int(slot) for start, end in freed_ranges for slot in slots[start:end].tolist()
    }
    assert kept_page_slots.isdisjoint(freed_slots)
    assert kept_page_slots | freed_slots == set(slots.tolist())
    assert (kv.kv_committed_len, kv.kv_allocated_len) == (kept_length, kept_length)
    assert fused_launches == [2] * (
        expected_launch_count(cut, kv_committed_len) if device == "cuda" else 0
    )


@pytest.mark.accelerator
def test_target_and_draft_both_take_the_fused_cut_and_match_the_eager_cut(
    fused_launches: list[int],
) -> None:
    """A speculative session moves the target pool and the draft pool over the same slots, each in its own fused launches."""
    require_cuda()
    cut = HistoryCut(((12, 44), (110, 170)))
    kv_committed_len = 300
    cos_sin_cache = neox_cos_sin_cache(64, "cuda")
    shifter = NeoxKeyPositionShifter(cos_sin_cache)

    def make_pools() -> tuple[MHATokenToKVPool, MHATokenToKVPool]:
        return (
            make_kv_cache(
                torch.bfloat16,
                "cuda",
                num_layers=4,
                num_heads=4,
                head_dim=64,
                size=512,
                seed=0,
            ),
            make_kv_cache(
                torch.bfloat16,
                "cuda",
                num_layers=1,
                num_heads=2,
                head_dim=64,
                size=512,
                seed=1,
            ),
        )

    fused_target, fused_draft = make_pools()
    eager_target, eager_draft = make_pools()

    cut_session(
        fused_target,
        cut,
        kv_committed_len,
        shifter,
        "cuda",
        draft_kv=DraftSessionKV(cache=fused_draft, cos_sin_cache=cos_sin_cache),
    )
    launch_count = expected_launch_count(cut, kv_committed_len)
    assert fused_launches == [4] * launch_count + [1] * launch_count
    fused_launches.clear()
    cut_session(eager_target, cut, kv_committed_len, plain_shift(shifter), "cuda")
    cut_session(eager_draft, cut, kv_committed_len, plain_shift(shifter), "cuda")
    assert fused_launches == []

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
        "cache_protected_len",
        "kv_committed_len",
        "short_rope_pool",
        "rotary_dim",
        "error",
    ),
    [
        (8, 36, None, None, AssertionError),
        (0, 12, None, None, AssertionError),
        (0, 36, "target", None, ValueError),
        (0, 36, "draft", None, ValueError),
        (0, 36, None, 15, ValueError),
        (0, 36, None, 48, ValueError),
    ],
    ids=[
        "protected-prefix",
        "past-committed-kv",
        "target-rope",
        "draft-rope",
        "odd-rotary-dim",
        "oversized-rotary-dim",
    ],
)
def test_bridge_refuses_a_cut_before_editing_the_ids_kv_or_spans(
    cache_protected_len: int,
    kv_committed_len: int,
    short_rope_pool: Literal["target", "draft"] | None,
    rotary_dim: int | None,
    error: type[Exception],
) -> None:
    """Invalid cut bounds or RoPE dimensions must leave the native ids, both pools, the row and the spans untouched."""
    native_session = Session(0, SESSION_ID, streaming=True)
    first = native_session.create_req(
        tokenized("unit-0", list(range(100, 140))), None, 1000
    )
    first.output_ids = [200, 201, 202, 203]
    first.full_untruncated_fill_ids = array("q", [*range(100, 140), 200, 201, 202])
    native_session.finish_req(first)
    cut = HistoryCut(((4, 16),))
    target_cache, draft_cache = (
        make_kv_cache(
            torch.bfloat16,
            "cpu",
            num_layers=2,
            num_heads=2,
            head_dim=32,
            size=64,
            seed=seed,
        )
        for seed in range(2)
    )
    full_cos_sin_cache = neox_cos_sin_cache(32, "cpu")
    short_cos_sin_cache = full_cos_sin_cache[: cut.length]
    if rotary_dim is not None:
        target_cos_sin_cache = torch.zeros(cut.length + 1, rotary_dim)
    elif short_rope_pool == "target":
        target_cos_sin_cache = short_cos_sin_cache
    else:
        target_cos_sin_cache = full_cos_sin_cache
    slots = shuffled_slots(target_cache, kv_committed_len + ROW_SLACK_TOKENS)
    rows, record, freed_ranges = session_rows(
        kv_committed_len, slots, "cpu", cache_protected_len=cache_protected_len
    )
    scheduler = Mock()
    scheduler.tree_cache = SimpleNamespace(
        session_records=lambda: {SESSION_ID: record},
        req_to_token_pool=rows.req_to_token_pool,
        page_size=1,
        free_kv_row=rows.free_kv_row,
    )
    scheduler.token_to_kv_pool_allocator.get_kvcache.return_value = target_cache
    bridge = ARSessionBridge(
        scheduler,
        HistoryCutAdapter(
            NeoxKeyPositionShifter(target_cos_sin_cache, rotary_dim=rotary_dim)
        ),
        draft_kv=DraftSessionKV(
            cache=draft_cache,
            cos_sin_cache=(
                short_cos_sin_cache
                if short_rope_pool == "draft"
                else full_cos_sin_cache
            ),
        ),
    )
    embedding_spans = [
        EmbeddingSpan(start=1, end=3, input_embeds=torch.zeros(2, 1)),
        EmbeddingSpan(start=20, end=24, input_embeds=torch.zeros(4, 1)),
    ]
    bridge_session = BridgeSession(
        session_identity=SessionIdentity(SESSION_ID),
        embedding_spans=list(embedding_spans),
    )
    native_before = native_session_state(native_session)
    target_before, draft_before = snapshot(target_cache), snapshot(draft_cache)

    with pytest.raises(error):
        bridge.drop_history(bridge_session, native_session, cut)

    assert native_session_state(native_session) == native_before
    assert_same_kv(target_cache, target_before)
    assert_same_kv(draft_cache, draft_before)
    assert torch.equal(
        rows.req_to_token_pool.req_to_token[0, : slots.numel()],
        slots.to(torch.int32),
    )
    assert (record.kv_committed_len, record.kv_allocated_len) == (
        kv_committed_len,
        int(slots.numel()),
    )
    assert freed_ranges == []
    assert bridge_session.embedding_spans == embedding_spans


@pytest.mark.parametrize("pool_kind", ["cpu", "no-op", "zero-layers", "no-tensors"])
@pytest.mark.parametrize("use_draft", [False, True], ids=["target", "draft"])
def test_history_cut_warmup_declines_a_pool_the_kernel_cannot_serve(
    pool_kind: Literal["cpu", "no-op", "zero-layers", "no-tensors"], use_draft: bool
) -> None:
    """Startup warmup on a pool with no CUDA KV tensors leaves the cut eager instead of failing the stage."""
    if pool_kind == "cpu":
        kv_cache = make_kv_cache(
            torch.bfloat16,
            "cpu",
            num_layers=2,
            num_heads=2,
            head_dim=32,
            size=64,
            seed=0,
        )
    elif pool_kind == "no-op":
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
    else:
        kv_cache = SimpleNamespace(
            size=16,
            page_size=1,
            start_layer=0,
            layer_num=0 if pool_kind == "zero-layers" else 2,
            get_key_buffer=lambda layer_id: None,
            get_value_buffer=lambda layer_id: None,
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
    def make_pool(num_layers: int) -> MHATokenToKVPool:
        return make_kv_cache(
            torch.bfloat16,
            device,
            num_layers=num_layers,
            num_heads=2,
            head_dim=32,
            size=64,
            seed=0,
        )

    scheduler = Mock()
    scheduler.token_to_kv_pool_allocator.get_kvcache.return_value = make_pool(2)
    shifter = NeoxKeyPositionShifter(neox_cos_sin_cache(16, device), rotary_dim=16)
    return ARSessionBridge(
        scheduler,
        HistoryCutAdapter(shifter if neox_target else plain_shift(shifter)),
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
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize(
    ("neox_target", "use_draft", "expected_layer_counts"),
    [(True, False, [2]), (True, True, [2, 1]), (False, True, [1])],
    ids=["target", "target-and-draft", "draft-only"],
)
def test_bridge_warms_the_cuda_history_cut_kernels(
    neox_target: bool,
    use_draft: bool,
    expected_layer_counts: list[int],
    fused_launches: list[int],
) -> None:
    bridge = make_warmup_bridge("cuda", neox_target=neox_target, use_draft=use_draft)

    assert bridge.warmup_history_cut() is True
    assert fused_launches == expected_layer_counts
