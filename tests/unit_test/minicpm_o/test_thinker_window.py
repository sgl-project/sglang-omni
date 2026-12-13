# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o window selection and in-place cuts of streaming sessions."""

import random
from array import array
from copy import deepcopy
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError
from sglang.srt.managers.io_struct import SessionParams, TokenizedGenerateReqInput
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    NoOpMHATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session

from sglang_omni.audio.vad import StatelessVAD
from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.minicpm_o.engine_builder import (
    MiniCPMOThinkerEngineBuilder,
    check_window_kv_cache,
)
from sglang_omni.models.minicpm_o.native_config import (
    MiniCPMODuplexPipelineConfig,
    MiniCPMODuplexSampling,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.session_adapters import ThinkerAdapter
from sglang_omni.models.minicpm_o.special_tokens import REQUIRED_SPECIAL_TOKENS
from sglang_omni.models.minicpm_o.thinker_state import (
    MiniCPMOThinkerSessionState,
    ReplyUnit,
)
from sglang_omni.proto.session import SessionIdentity
from sglang_omni.scheduling.engine_factory import SGLangGenerationEngineBuilder
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionBridge,
    BridgeSession,
)
from sglang_omni.scheduling.sglang_backend.history_cut import (
    HistoryCut,
    cut_retained_kv,
    cut_token_ids,
    retained_history_length,
)
from sglang_omni.scheduling.sglang_backend.request_data import EmbeddingSpan
from tests.unit_test.fixtures.accelerator import require_cuda

IDENTITY = SessionIdentity("window")
HEAD_DIMENSION = 128
ROPE_THETA = 1_000_000.0


def make_adapter(window: MiniCPMODuplexWindow) -> ThinkerAdapter:
    tokenizer = Mock(unk_token_id=0, bad_token_ids=[])
    tokenizer.convert_tokens_to_ids.side_effect = dict(
        zip(REQUIRED_SPECIAL_TOKENS, range(1, len(REQUIRED_SPECIAL_TOKENS) + 1))
    ).get
    # note (0xtoward): SGLang's RotaryEmbedding imports a vLLM kernel when no GPU is visible, so the tests build its cos_sin_cache rows.
    angles = torch.outer(
        torch.arange(8192, dtype=torch.float32),
        1.0
        / ROPE_THETA
        ** (torch.arange(0, HEAD_DIMENSION, 2, dtype=torch.float32) / HEAD_DIMENSION),
    )
    adapter = ThinkerAdapter(
        tokenizer,
        64,
        window=window,
        rotary_embedding=SimpleNamespace(
            head_size=HEAD_DIMENSION,
            rotary_dim=HEAD_DIMENSION,
            is_neox_style=True,
            cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=-1),
        ),
    )
    adapter.states[IDENTITY] = MiniCPMOThinkerSessionState(
        sampling=MiniCPMODuplexSampling(), speech_detector=Mock(spec=StatelessVAD)
    )
    return adapter


def checkpoint_kept_units(
    prefix_length: int, unit_lengths: list[int], high: int, low: int
) -> list[list[int]]:
    """Units StreamDecoder.enforce_window in the checkpoint keeps after each unit ends."""
    kept: list[tuple[int, int]] = []
    cache_length = prefix_length
    kept_after_each_unit = []
    for unit_index, unit_length in enumerate(unit_lengths):
        kept.append((unit_index, unit_length))
        cache_length += unit_length
        if cache_length > high:
            while cache_length > low and kept:
                cache_length -= kept.pop(0)[1]
        else:
            pass
        kept_after_each_unit.append([index for index, _ in kept])
    return kept_after_each_unit


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_window_keeps_the_units_the_checkpoint_window_keeps(seed: int) -> None:
    """A unit's request starts with the last unit's </unit>, so the next <unit> lands where the checkpoint checks its cache."""
    window = MiniCPMODuplexWindow(
        basic_window_high_tokens=256, basic_window_low_tokens=192
    )
    adapter = make_adapter(window)
    state = adapter.states[IDENTITY]
    random_source = random.Random(seed)
    prefix_length = 17
    unit_lengths = [random_source.randint(13, 160) for _ in range(60)]
    expected = checkpoint_kept_units(prefix_length, unit_lengths, 256, 192)
    kept: list[int] = []
    for unit_index in range(len(unit_lengths) + 1):
        unit_token_index = prefix_length if unit_index == 0 else 1
        history_length = (
            0
            if unit_index == 0
            else prefix_length + sum(unit_lengths[index] for index in kept) - 1
        )
        cut = adapter.plan_history_cut(
            IDENTITY,
            SimpleNamespace(unit_token_index=unit_token_index),
            history_length,
            history_capacity=4096,
        )
        if cut is not None:
            adapter.on_history_cut(IDENTITY, cut)
            starts = [prefix_length]
            for index in kept[:-1]:
                starts.append(starts[-1] + unit_lengths[index])
            kept = [
                index
                for index, start in zip(kept, starts)
                if not cut.drops(start, start + unit_lengths[index])
            ]
            history_length -= cut.length
        else:
            pass
        if unit_index > 0:
            assert kept == expected[unit_index - 1]
        else:
            pass
        if unit_index < len(unit_lengths):
            state.unit_starts.append(history_length + unit_token_index)
            kept.append(unit_index)
        else:
            pass


def test_window_cuts_early_when_the_next_unit_would_not_fit() -> None:
    adapter = make_adapter(MiniCPMODuplexWindow())
    state = adapter.states[IDENTITY]
    state.unit_starts = [10, 110, 210, 310]
    request = SimpleNamespace(unit_token_index=1)

    assert adapter.plan_history_cut(IDENTITY, request, 409, 500) is None
    cut = adapter.plan_history_cut(IDENTITY, request, 409, 250)

    assert cut == HistoryCut(((10, 210),))
    assert state.unit_starts == [10, 110, 210, 310]
    adapter.on_history_cut(IDENTITY, cut)
    assert state.unit_starts == [10, 110]


def test_window_key_shift_rounds_the_exact_rotation_once() -> None:
    adapter = make_adapter(MiniCPMODuplexWindow())
    generator = torch.Generator().manual_seed(0)
    keys = torch.randn(64, 2, HEAD_DIMENSION, generator=generator)
    distances = torch.randint(1, 8000, (64,), generator=generator)
    angles = distances.to(torch.float64)[:, None, None] * ROPE_THETA ** (
        -torch.arange(0, HEAD_DIMENSION, 2, dtype=torch.float64) / HEAD_DIMENSION
    )
    first, second = keys.to(torch.bfloat16).to(torch.float64).chunk(2, dim=-1)
    exact = torch.cat(
        (
            first * angles.cos() + second * angles.sin(),
            second * angles.cos() - first * angles.sin(),
        ),
        dim=-1,
    )

    shifted = adapter.shift_key_positions(keys.to(torch.bfloat16), distances)

    assert shifted.dtype == torch.bfloat16
    error = (shifted.to(torch.float64) - exact).norm() / exact.norm()
    assert error <= 2**-8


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
        session_params=SessionParams(id=IDENTITY.id),
    )


def test_cut_token_ids_follow_the_sglang_streaming_session() -> None:
    """The bridge's history length and cut match what Session.create_req puts ahead of the next request."""
    session = Session(0, IDENTITY.id, streaming=True)
    first = session.create_req(tokenized("a", list(range(100, 120))), None, 1000)
    first.output_ids = [200, 201, 202, 203]
    first.full_untruncated_fill_ids = array("q", [*range(100, 120), 200, 201, 202])
    session.finish_req(first)

    assert retained_history_length(session) == 23
    cut_token_ids(session, HistoryCut(((2, 5), (10, 12))))
    second = session.create_req(tokenized("b", [300, 301]), None, 1000)

    kept = [
        *range(100, 102),
        *range(105, 110),
        *range(112, 120),
        200,
        201,
        202,
    ]
    assert list(second.origin_input_ids) == [*kept, 300, 301]
    assert len(second.origin_input_ids) - 2 == 23 - 5


def make_kv_cache(
    dtype: torch.dtype,
    device: str,
    *,
    layout: Literal["nhd", "hnd"] = "nhd",
    pool_type: type[MHATokenToKVPool] = MHATokenToKVPool,
) -> MHATokenToKVPool:
    return pool_type(
        size=256,
        page_size=1,
        dtype=dtype,
        head_num=2,
        head_dim=HEAD_DIMENSION,
        layer_num=2,
        device=device,
        enable_memory_saver=False,
        kv_cache_layout=layout,
    )


def storage(buffer: torch.Tensor) -> torch.Tensor:
    return buffer.view(torch.uint8) if buffer.dtype.itemsize == 1 else buffer


def test_rejected_cut_preserves_thinker_and_native_history_until_retry() -> None:
    """A short RoPE cache used to advance the thinker window even when the bridge refused the cut."""
    adapter = make_adapter(MiniCPMODuplexWindow())
    state = adapter.states[IDENTITY]
    state.unit_starts = [4, 14, 24, 34]
    state.reply_units = [
        ReplyUnit(
            unit_index=index,
            is_spoken=True,
            kept_token_count=token_count,
            perception_token_ids=[],
            perception_embedding_spans=[],
            is_turn_ended_at_start=False,
            generated_history_at_start=[],
        )
        for index, token_count in enumerate((10, 20, 30, 40))
    ]
    replies_before = deepcopy(state.reply_units)
    state.kept_token_count = 30
    native_session = Session(0, IDENTITY.id, streaming=True)
    token_ids = list(range(40))
    request = native_session.create_req(tokenized("first", token_ids), None, 1000)
    request.full_untruncated_fill_ids = array("q", token_ids)
    native_session.finish_req(request)
    spans = [
        EmbeddingSpan(start=start, end=start + 2, input_embeds=torch.ones(2, 1))
        for start in (8, 26)
    ]
    session = BridgeSession(session_identity=IDENTITY, embedding_spans=spans)
    scheduler = Mock()
    record = ReqKvInfo(req_pool_idx=0, kv_committed_len=40, kv_allocated_len=40)
    scheduler.tree_cache.session_records.return_value = {IDENTITY.id: record}
    scheduler.tree_cache.page_size = 1
    slots = torch.arange(1, 41, dtype=torch.int32).unsqueeze(0)
    scheduler.tree_cache.req_to_token_pool.req_to_token = slots.clone()
    kv_cache = make_kv_cache(torch.bfloat16, "cpu")
    scheduler.token_to_kv_pool_allocator.get_kvcache.return_value = kv_cache
    buffers = [
        buffer
        for layer_id in range(kv_cache.layer_num)
        for buffer in (
            kv_cache.get_key_buffer(layer_id),
            kv_cache.get_value_buffer(layer_id),
        )
    ]
    generator = torch.Generator().manual_seed(0)
    buffers_before = [buffer.normal_(generator=generator).clone() for buffer in buffers]
    bridge = ARSessionBridge(scheduler, adapter)
    cos_sin_cache = adapter.rotary_embedding.cos_sin_cache
    adapter.rotary_embedding.cos_sin_cache = cos_sin_cache[:20]

    cut = adapter.plan_history_cut(
        IDENTITY, SimpleNamespace(unit_token_index=1), 40, 21
    )
    assert cut == HistoryCut(((4, 24),))
    with pytest.raises(ValueError, match="RoPE cache"):
        bridge.drop_history(session, native_session, cut)

    assert state.unit_starts == [4, 14, 24, 34]
    assert state.reply_units == replies_before
    assert state.kept_token_count == 30
    assert list(request.origin_input_ids) == token_ids
    assert list(request.origin_input_ids_unpadded) == token_ids
    assert list(request.full_untruncated_fill_ids) == token_ids
    assert (
        native_session.committed_origin_len,
        native_session.committed_unpadded_len,
        native_session.committed_fill_len,
    ) == (40, 40, 40)
    assert session.embedding_spans is spans
    assert [(span.start, span.end) for span in spans] == [(8, 10), (26, 28)]
    assert all(torch.equal(span.input_embeds, torch.ones(2, 1)) for span in spans)
    assert (record.kv_committed_len, record.kv_allocated_len) == (40, 40)
    assert torch.equal(scheduler.tree_cache.req_to_token_pool.req_to_token, slots)
    scheduler.tree_cache.free_kv_row.assert_not_called()
    for buffer, original in zip(buffers, buffers_before, strict=True):
        assert torch.equal(buffer.view(torch.uint8), original.view(torch.uint8))

    adapter.rotary_embedding.cos_sin_cache = cos_sin_cache
    bridge.drop_history(session, native_session, cut)
    assert state.unit_starts == [4, 14]
    assert [(unit.unit_index, unit.kept_token_count) for unit in state.reply_units] == [
        (2, 10),
        (3, 20),
    ]
    assert state.kept_token_count == 10
    assert list(request.origin_input_ids) == token_ids[:4] + token_ids[24:]
    assert [(span.start, span.end) for span in session.embedding_spans] == [(6, 8)]
    scheduler.tree_cache.free_kv_row.assert_called_once_with(record, [(20, 40)])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.accelerator),
    ],
)
def test_cut_moves_the_kept_kv_down_the_session_row(
    dtype: torch.dtype, device: str
) -> None:
    if device == "cuda":
        require_cuda()
    else:
        pass
    kv_cache = make_kv_cache(dtype, device)
    request_rows = ReqToTokenPool(
        size=1, max_context_len=128, device=device, enable_memory_saver=False
    )
    generator = torch.Generator().manual_seed(0)
    slots = torch.randperm(255, generator=generator)[:104] + 1
    request_rows.req_to_token[0, :104] = slots.to(torch.int32).to(device)
    for layer_id in range(2):
        for buffer in (
            kv_cache.get_key_buffer(layer_id),
            kv_cache.get_value_buffer(layer_id),
        ):
            storage(buffer).copy_(
                storage(torch.randn(buffer.shape, generator=generator).to(dtype)).to(
                    device
                )
            )
    before = [
        (
            storage(kv_cache.get_key_buffer(layer)).clone(),
            storage(kv_cache.get_value_buffer(layer)).clone(),
        )
        for layer in range(2)
    ]
    kv = ReqKvInfo(
        req_pool_idx=0,
        cache_protected_len=0,
        kv_committed_len=100,
        kv_allocated_len=104,
    )
    rows = SimpleNamespace(
        req_to_token_pool=request_rows, page_size=1, free_kv_row=Mock()
    )
    shifts = []

    def record_shift(keys: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
        shifts.append(distances.cpu())
        return keys

    cut_retained_kv(rows, kv_cache, kv, HistoryCut(((10, 30), (50, 60))), record_shift)

    kept = [*range(10), *range(30, 50), *range(60, 100)]
    old_slots = slots[kept].to(torch.int64).to(device)
    new_slots = request_rows.req_to_token[0, :70].to(torch.int64)
    assert torch.equal(request_rows.req_to_token[0, :104].cpu(), slots.to(torch.int32))
    for layer_id, (keys, values) in enumerate(before):
        assert torch.equal(
            storage(kv_cache.get_key_buffer(layer_id))[new_slots], keys[old_slots]
        )
        assert torch.equal(
            storage(kv_cache.get_value_buffer(layer_id))[new_slots], values[old_slots]
        )
    assert all(
        torch.equal(distances, torch.tensor([20] * 20 + [30] * 40))
        for distances in shifts
    )
    rows.free_kv_row.assert_called_once_with(kv, [(70, 104)])
    assert (kv.kv_committed_len, kv.kv_allocated_len) == (70, 70)


@pytest.mark.parametrize(
    ("dtype", "layout", "pool_type", "refused"),
    [
        (torch.bfloat16, "nhd", MHATokenToKVPool, False),
        (torch.float8_e4m3fn, "nhd", MHATokenToKVPool, False),
        (torch.bfloat16, "hnd", MHATokenToKVPool, True),
        (torch.bfloat16, "nhd", NoOpMHATokenToKVPool, True),
    ],
    ids=["bf16", "fp8", "hnd", "subclass"],
)
def test_window_refuses_a_kv_cache_whose_rows_it_cannot_move(
    dtype: torch.dtype,
    layout: Literal["nhd", "hnd"],
    pool_type: type[MHATokenToKVPool],
    refused: bool,
) -> None:
    kv_cache = make_kv_cache(dtype, "cpu", layout=layout, pool_type=pool_type)
    check_window_kv_cache(MiniCPMODuplexWindow(sliding_window_mode="off"), kv_cache)
    if refused:
        with pytest.raises(ValueError, match="window.sliding_window_mode off"):
            check_window_kv_cache(MiniCPMODuplexWindow(), kv_cache)
    else:
        check_window_kv_cache(MiniCPMODuplexWindow(), kv_cache)


@pytest.mark.parametrize(
    ("sliding_window_mode", "skip_server_warmup", "expected_results"),
    [("basic", False, [False]), ("off", False, []), ("basic", True, [])],
)
def test_thinker_runtime_respects_window_and_server_warmup_settings(
    sliding_window_mode: Literal["basic", "off"],
    skip_server_warmup: bool,
    expected_results: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm the active window at startup unless the server opts out."""
    window = MiniCPMODuplexWindow(sliding_window_mode=sliding_window_mode)
    bridge_scheduler = Mock()
    allocator = bridge_scheduler.token_to_kv_pool_allocator
    allocator.get_kvcache.return_value = make_kv_cache(torch.bfloat16, "cpu")
    bridge = ARSessionBridge(bridge_scheduler, make_adapter(window))
    warmup_results: list[bool] = []
    warmup_history_cut = bridge.warmup_history_cut

    def recording_warmup() -> bool:
        warmup_results.append(warmup_history_cut())
        return warmup_results[-1]

    bridge.warmup_history_cut = recording_warmup
    scheduler = SimpleNamespace(session_bridge=bridge)
    runner = Mock()
    monkeypatch.setattr(
        SGLangGenerationEngineBuilder,
        "build_runtime",
        Mock(return_value=(scheduler, runner)),
    )
    builder = MiniCPMOThinkerEngineBuilder(window=window)

    built = builder.build_runtime(
        model_worker=Mock(),
        model=Mock(),
        output_proc=Mock(),
        tree_cache=Mock(),
        req_to_token_pool=Mock(),
        token_to_kv_pool_allocator=allocator,
        server_args=Mock(skip_server_warmup=skip_server_warmup),
        model_config=Mock(),
    )

    assert built == (scheduler, runner)
    assert warmup_results == expected_results


def test_window_settings_reach_the_thinker_stage() -> None:
    manager = ConfigManager(MiniCPMODuplexPipelineConfig(model_path="unused"))
    config = manager.merge_config(
        manager.parse_extra_args(
            [
                "--window.sliding_window_mode",
                "off",
                "--window.basic_window_high_tokens",
                "7000",
                "--window.basic_window_low_tokens",
                "5000",
            ]
        )
    )

    kwargs = config.stage_factory_kwargs("thinker")

    assert kwargs["sliding_window_mode"] == "off"
    assert (kwargs["basic_window_high_tokens"], kwargs["basic_window_low_tokens"]) == (
        7000,
        5000,
    )
    with pytest.raises(ValidationError, match="must be below"):
        MiniCPMODuplexWindow(
            basic_window_high_tokens=6000, basic_window_low_tokens=6000
        )
