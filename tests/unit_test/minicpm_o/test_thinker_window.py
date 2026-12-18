# SPDX-License-Identifier: Apache-2.0
"""The checkpoint's basic and context windows and the in-place cut of an SGLang session."""

import random
from array import array
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError
from sglang.srt.managers.io_struct import SessionParams, TokenizedGenerateReqInput
from sglang.srt.managers.schedule_batch import ReqKvInfo, ScheduleBatch
from sglang.srt.mem_cache.allocator import (
    PagedTokenToKVPoolAllocator,
    TokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    NoOpMHATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session

from sglang_omni.audio.vad import StatelessVAD
from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.minicpm_o.engine_builder import check_window_kv_cache
from sglang_omni.models.minicpm_o.native_config import (
    MiniCPMODuplexPipelineConfig,
    MiniCPMODuplexSampling,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.session_adapters import ThinkerAdapter
from sglang_omni.models.minicpm_o.special_tokens import REQUIRED_SPECIAL_TOKENS
from sglang_omni.models.minicpm_o.thinker_state import (
    DuplexUnitRequestData,
    MiniCPMOThinkerSessionState,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, SessionOperation, TimedChunk
from sglang_omni.proto.streams import CONTROL, INTERRUPT, SESSION_CONTROL, TRUNCATE
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionBridge,
    BridgeSession,
)
from sglang_omni.scheduling.sglang_backend.history_cut import (
    DraftSessionKV,
    HistoryCut,
    cut_retained_kv,
    cut_token_ids,
    retained_history_length,
    truncate_kv_row,
)
from tests.unit_test.fixtures.accelerator import require_cuda

IDENTITY = SessionIdentity("window")
HEAD_DIM = 128
ROPE_THETA = 1_000_000.0


def make_rotary_embedding() -> SimpleNamespace:
    # note (0xtoward): SGLang's RotaryEmbedding imports a vLLM kernel when no GPU is visible, so the tests build its cos_sin_cache rows.
    angles = torch.outer(
        torch.arange(8192, dtype=torch.float32),
        1.0
        / ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM),
    )
    return SimpleNamespace(
        head_size=HEAD_DIM,
        rotary_dim=HEAD_DIM,
        is_neox_style=True,
        cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=-1),
    )


def make_adapter(window: MiniCPMODuplexWindow) -> ThinkerAdapter:
    tokenizer = Mock(unk_token_id=0, bad_token_ids=[], all_special_ids=[61])
    tokenizer.encode.return_value = [55, 56, 57, 58]
    tokenizer.decode.return_value = ""
    tokenizer.convert_tokens_to_ids.side_effect = dict(
        zip(REQUIRED_SPECIAL_TOKENS, range(1, len(REQUIRED_SPECIAL_TOKENS) + 1))
    ).get
    adapter = ThinkerAdapter(
        tokenizer,
        64,
        random_seed=0,
        window=window,
        rotary_embedding=make_rotary_embedding(),
        is_draft_enabled=True,
    )
    adapter.states[IDENTITY] = MiniCPMOThinkerSessionState(
        sampling=MiniCPMODuplexSampling(), speech_detector=Mock(spec=StatelessVAD)
    )
    return adapter


class ContextSession:
    """A streaming session with real SGLang token arrays and a CPU scheduler boundary."""

    def __init__(self, window: MiniCPMODuplexWindow) -> None:
        self.adapter = make_adapter(window)
        self.state = self.adapter.states[IDENTITY]
        self.state.sampling.force_listen_count = 0
        self.state.speech_detector.score.return_value = []
        self.native = Session(0, IDENTITY.id, streaming=True)
        self.records: dict[str, ReqKvInfo] = {}
        self.scheduler = Mock(
            max_req_len=8191, model_config=SimpleNamespace(vocab_size=256)
        )
        self.scheduler.session_controller.get.return_value = self.native
        self.scheduler.tree_cache.session_records.return_value = self.records
        self.bridge = ARSessionBridge(self.scheduler, self.adapter)
        self.bridge.sessions[IDENTITY.id] = BridgeSession(session_identity=IDENTITY)

    def append(self, index: int, slices: int = 0) -> DuplexUnitRequestData:
        special = self.adapter.special
        tokens = []
        spans = []

        def add_span(modality: str) -> None:
            spans.append(
                dict(
                    modality=modality,
                    token_start=len(tokens),
                    token_end=len(tokens) + 2,
                    embedding_start=len(spans) * 2,
                    embedding_end=len(spans) * 2 + 2,
                )
            )
            tokens.extend([0, 0])

        if index == 0:
            tokens.extend([44, 45, special.audio_start])
            add_span("audio")
            tokens.extend([special.audio_end, 46])
        else:
            pass
        tokens.append(special.unit)
        for _ in range(slices):
            tokens.append(special.slice_start)
            add_span("image")
            tokens.append(special.slice_end)
        add_span("audio")
        payload = StagePayload(
            str(index),
            OmniRequest(None),
            dict(
                token_ids=tokens,
                embedding_spans=spans,
                input_embeds=torch.full((2 * len(spans), 2), float(index)),
            ),
        )
        chunk = TimedChunk("audio", index * 1000, 1000, index, b"")
        unit = self.bridge.accept(
            payload, SessionOperation("append", IDENTITY, (), chunk)
        )
        self.bridge.prepare_unit(unit, payload)
        data = self.adapter.build(IDENTITY, chunk, payload)
        self.bridge.create_session_request(payload, data)
        data.req.refresh_fill_ids()
        return data

    def control(self, control: str, keep_through_unit: int) -> None:
        self.adapter.control(
            IDENTITY,
            TimedChunk(
                CONTROL,
                0,
                0,
                0,
                {"type": control, "keep_through_unit": keep_through_unit, "t_ms": 0.0},
                format=SESSION_CONTROL,
                turn=0,
            ),
        )

    def finish(self, data: DuplexUnitRequestData, speech: list[int]) -> None:
        special = self.adapter.special
        data.output_ids = (
            [special.speak, *speech, special.chunk_eos] if speech else [special.listen]
        )
        data.generated_unit_ids = speech
        data.req.output_ids = array("q", data.output_ids)
        data.req.refresh_fill_ids()
        self.native.finish_req(data.req)
        self.bridge.result(self.bridge.units_by_request_id[data.req.rid], data)
        self.bridge.complete(data.req.rid, data)


def test_context_prefills_only_the_replacement_after_the_reference_audio() -> None:
    session = ContextSession(MiniCPMODuplexWindow(sliding_window_mode="context"))
    data = session.append(0)
    scheduler = session.scheduler
    scheduler.draft_worker = None
    scheduler.model_config.is_matryoshka = False
    scheduler.model_config.model_is_mrope = False
    scheduler.model_config.requires_mm_token_modalities = False
    scheduler.req_to_token_pool.req_to_token = torch.arange(64).reshape(1, 64)
    runner = scheduler.tp_worker.model_runner
    runner.device = "cpu"
    runner.model_config = scheduler.model_config
    runner.lora_manager = None
    runner.ngram_embedding_manager.enabled = False
    runner.is_draft_worker = False
    runner.prefill_attention_backend_str = "torch_native"
    with get_context().override_server_args():
        OmniScheduler.prefill_session_history(scheduler, data.req, 0, 5, (16, 46))
    batch = runner.forward.call_args.kwargs["forward_batch"]
    assert batch.positions.tolist() == [5, 6]
    assert batch.input_ids.tolist() == [16, 46]
    assert batch.extend_prefix_lens_cpu == [5]
    assert batch.out_cache_loc.tolist() == [5, 6]


def test_context_matches_checkpoint_tokens_and_spans_after_every_unit() -> None:
    session = ContextSession(MiniCPMODuplexWindow(sliding_window_mode="context"))
    special = session.adapter.special
    random_source = random.Random(2973)
    units: list[tuple[list[int], list[int], int]] = []
    previous: list[int] = []
    for index in range(135):
        slices = random_source.randrange(5)
        data = session.append(index, slices)
        expected = [44, 45, special.audio_start, 0, 0]
        if previous:
            expected.extend([55, 56, 57, 58, *previous])
        else:
            pass
        expected.extend([special.audio_end, 46])
        expected_spans = [(3, 5, 0)]
        current = [
            special.unit,
            *([special.slice_start, 0, 0, special.slice_end] * slices),
            0,
            0,
        ]
        for unit, _, number in [*units, (current, [], index)]:
            start = len(expected)
            expected.extend(unit)
            expected_spans.extend(
                (start + position, start + position + 2, number)
                for position, token in enumerate(unit)
                if token == 0 and unit[position - 1] != 0
            )
        assert list(data.req.origin_input_ids) == expected
        assert list(data.req.origin_input_ids_unpadded) == expected
        assert list(data.req.full_untruncated_fill_ids) == expected
        assert [
            (span.start, span.end, span.input_embeds[0, 0].item())
            for span in data.session_embedding_spans
        ] == expected_spans
        speech = (
            [
                special.tts_bos,
                *random_source.choices(range(20, 40), k=random_source.randint(7, 15)),
                61,
                special.turn_eos,
            ]
            if random_source.random() < 0.75
            else []
        )
        session.finish(data, speech)
        units.append(([*current, *data.output_ids, special.unit_end], speech, index))
        if len(units) > 24:
            _, dropped, _ = units.pop(0)
            previous.extend(
                token
                for token in dropped
                if token not in {special.tts_bos, special.turn_eos, 61}
            )
            previous = previous[-500:]
        else:
            pass
    assert len(previous) == 500
    session.scheduler.prefill_session_history.assert_not_called()


@pytest.mark.parametrize("control", [INTERRUPT, TRUNCATE])
def test_context_keeps_only_the_heard_part_of_a_reply(control: str) -> None:
    session = ContextSession(
        MiniCPMODuplexWindow(sliding_window_mode="context", context_max_units=3)
    )
    session.finish(session.append(0), [30])
    session.state.is_turn_ended = False
    session.finish(session.append(1), [31])
    session.finish(session.append(2), [32, session.adapter.special.turn_eos])
    session.control(control, 0)
    for index in range(3, 8):
        data = session.append(index)
        assert (
            31 not in data.req.origin_input_ids and 32 not in data.req.origin_input_ids
        )
        session.finish(data, [])
    assert session.state.previous_content_ids == [30]
    assert list(data.req.origin_input_ids[5:12]) == [
        55,
        56,
        57,
        58,
        30,
        session.adapter.special.audio_end,
        46,
    ]


def test_earlier_truncate_replays_all_inputs_but_keeps_only_heard_speech() -> None:
    basic = ContextSession(MiniCPMODuplexWindow(sliding_window_mode="basic"))
    context = ContextSession(
        MiniCPMODuplexWindow(sliding_window_mode="context", context_max_units=5)
    )
    for session in (basic, context):
        session.finish(session.append(0), [30])
        session.state.is_turn_ended = False
        session.finish(session.append(1), [31])
        session.finish(session.append(2), [32])
        session.control(INTERRUPT, 2)
        session.finish(session.append(3), [])
        session.control(TRUNCATE, 1)
        session.finish(session.append(4), [])
    assert context.state.unit_spoken_token_ids == [[30], [31], [], [], []]

    for session in (basic, context):
        session.control(TRUNCATE, 0)
        data = session.append(5)
        assert [
            span.input_embeds[0, 0].item() for span in data.session_embedding_spans
        ] == [0, 0, 1, 2, 3, 4, 5]
        session.finish(data, [])
    assert context.state.unit_spoken_token_ids == [[30], [], [], [], [], []]

    for index in range(6, 9):
        data = context.append(index)
        context.finish(data, [])
        assert context.state.previous_content_ids == [30]
    assert [
        span.input_embeds[0, 0].item() for span in data.session_embedding_spans
    ] == [0, 3, 4, 5, 6, 7, 8]


def test_context_dropping_listens_keeps_the_empty_previous_and_skips_prefill() -> None:
    session = ContextSession(
        MiniCPMODuplexWindow(sliding_window_mode="context", context_max_units=1)
    )
    session.finish(session.append(0), [])
    session.finish(session.append(1), [30])
    rows = session.scheduler.tree_cache
    rows.page_size = 1
    rows.req_to_token_pool.req_to_token = torch.arange(128).reshape(1, 128)
    allocator = session.scheduler.token_to_kv_pool_allocator
    allocator.get_kvcache.return_value = make_kv_cache(torch.bfloat16, "cpu")
    record = ReqKvInfo(req_pool_idx=0)
    length = retained_history_length(session.native) - 1
    record.set_row_len(length)
    session.records[IDENTITY.id] = record
    data = session.append(2)
    assert record.kv_committed_len == length - 5
    assert session.state.previous_content_ids == []
    assert list(data.req.origin_input_ids[5:8]) == [
        session.adapter.special.audio_end,
        46,
        session.adapter.special.unit,
    ]
    session.scheduler.prefill_session_history.assert_not_called()
    allocator.alloc.assert_not_called()


def test_context_growth_with_a_full_pool_preserves_a_retryable_prefix() -> None:
    session = ContextSession(
        MiniCPMODuplexWindow(sliding_window_mode="context", context_max_units=1)
    )
    session.adapter.previous_marker_ids = [55] * 10
    session.finish(session.append(0), [30])
    session.finish(session.append(1), [31])
    scheduler = session.scheduler
    rows = scheduler.tree_cache
    rows.req_to_token_pool.req_to_token = torch.arange(128).reshape(1, 128)
    rows.page_size = 1
    rows.evictable_size.return_value = 0
    allocator = scheduler.token_to_kv_pool_allocator
    allocator.page_size = 1
    allocator.alloc.return_value = None
    allocator.available_size.return_value = 0
    length = retained_history_length(session.native) - 1
    record = ReqKvInfo(req_pool_idx=0)
    record.set_row_len(length)
    session.records[IDENTITY.id] = record
    data = session.append(2)
    allocator.alloc.assert_called_once_with(4)
    rows.free_kv_row.assert_called_once_with(record, [(5, length)])
    assert record.kv_committed_len == record.kv_allocated_len == 5
    scheduler.prefill_session_history.assert_not_called()
    assert (
        session.bridge.check_session_capacity(data.req.rid, data)
        == "session KV capacity exhausted"
    )
    session.bridge.release_append_unit(data.req.rid)
    retried = session.append(3)
    assert session.state.previous_content_ids == [30]
    assert list(retried.req.origin_input_ids[5:16]) == [55] * 10 + [30]
    assert [
        span.input_embeds[0, 0].item() for span in retried.session_embedding_spans
    ] == [0, 1, 3]
    assert session.state.unit_spoken_token_ids == [[31]]


def test_context_drops_more_units_to_fit_growing_previous() -> None:
    session = ContextSession(MiniCPMODuplexWindow(sliding_window_mode="context"))
    session.finish(session.append(0), [31, 32])
    session.finish(session.append(1, 3), [33])
    session.finish(session.append(2, 5), [])
    session.scheduler.max_req_len = 71
    data = session.append(3, 1)
    assert session.state.previous_content_ids == [31, 32, 33]
    assert len(data.req.origin_input_ids) + data.max_new_tokens <= 72
    assert session.state.unit_starts == [14]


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
            SimpleNamespace(unit_token_index=unit_token_index, draft_token_ids=[]),
            history_length,
            history_capacity=4096,
        )
        if cut is not None:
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
    adapter.states[IDENTITY].unit_starts = [10, 110, 210, 310]
    request = SimpleNamespace(unit_token_index=1, draft_token_ids=[])

    assert adapter.plan_history_cut(IDENTITY, request, 409, 500) is None
    cut = adapter.plan_history_cut(IDENTITY, request, 409, 250)

    assert cut == HistoryCut(((10, 210),))
    assert adapter.states[IDENTITY].unit_starts == [10, 110]


def test_window_key_shift_rounds_the_exact_rotation_once() -> None:
    adapter = make_adapter(MiniCPMODuplexWindow())
    keys = torch.randn(64, 2, HEAD_DIM, generator=torch.Generator().manual_seed(0))
    distances = torch.arange(-32, 32) * 241
    angles = distances.to(torch.float64)[:, None, None] * ROPE_THETA ** (
        -torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM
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


def tokenized(rid: str, input_ids: list[int]) -> TokenizedGenerateReqInput:
    return TokenizedGenerateReqInput(
        rid=rid,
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
        session_params=SessionParams(id="session"),
    )


def test_cut_token_ids_follow_the_sglang_streaming_session() -> None:
    """The bridge's history length and cut match what Session.create_req puts ahead of the next request."""
    session = Session(0, "session", streaming=True)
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


def make_kv_cache(dtype: torch.dtype, device: str, **options) -> MHATokenToKVPool:
    return MHATokenToKVPool(
        size=256,
        page_size=options.pop("page_size", 1),
        dtype=dtype,
        head_num=2,
        head_dim=HEAD_DIM,
        layer_num=2,
        device=device,
        enable_memory_saver=False,
        **options,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("page_size", [1, 8])
@pytest.mark.parametrize("distance", [-5, 0, 2])
def test_context_splices_the_session_row(
    dtype: torch.dtype, page_size: int, distance: int
) -> None:
    session = ContextSession(
        MiniCPMODuplexWindow(
            sliding_window_mode="context",
            context_max_units=1,
            context_previous_max_tokens=2,
        )
    )
    session.adapter.previous_marker_ids = [55] * (6 - distance)
    rotary = make_rotary_embedding()
    scheduler = session.scheduler
    rows = scheduler.tree_cache
    rows.page_size = page_size
    rows.req_to_token_pool = scheduler.req_to_token_pool = ReqToTokenPool(
        size=1, max_context_len=128, device="cpu", enable_memory_saver=False
    )
    row = rows.req_to_token_pool.req_to_token[0]
    caches = [make_kv_cache(dtype, "cpu", page_size=page_size) for _ in range(2)]
    session.bridge.draft_kv = DraftSessionKV(caches[1], rotary.cos_sin_cache)
    if page_size == 1:
        allocator = TokenToKVPoolAllocator(256, dtype, "cpu", caches[0], False)
    else:
        allocator = PagedTokenToKVPoolAllocator(
            256, page_size, dtype, "cpu", caches[0], False
        )
    scheduler.token_to_kv_pool_allocator = allocator
    record = ReqKvInfo(req_pool_idx=0)
    session.records[IDENTITY.id] = record

    def free_row(kv: ReqKvInfo, ranges: list[tuple[int, int]]) -> None:
        for start, end in ranges:
            allocator.free(row[start:end].long())

    rows.free_kv_row.side_effect = free_row
    scheduler.prefill_session_history = partial(
        OmniScheduler.prefill_session_history, scheduler
    )
    forwards = []

    def keys_at(positions: torch.Tensor) -> torch.Tensor:
        keys = torch.full((len(positions), 2, HEAD_DIM), 0.015625)
        cosine, sine = rotary.cos_sin_cache[positions, None, :].chunk(2, dim=-1)
        first, second = keys.chunk(2, dim=-1)
        return torch.cat(
            (first * cosine - second * sine, second * cosine + first * sine), dim=-1
        )

    def write_kv(tokens: list[int], positions: torch.Tensor) -> None:
        slots = row[positions].long()
        for index, cache in enumerate(caches):
            for layer in range(2):
                keys = cache.get_key_buffer(layer)
                values = cache.get_value_buffer(layer)
                storage(keys)[slots] = storage(keys_at(positions).to(dtype))
                storage(values)[slots] = storage(
                    (torch.tensor(tokens) + layer + index).to(dtype)[:, None, None]
                )

    def forward(batch: ScheduleBatch) -> None:
        assert batch.is_prefill_only and batch.prefix_lens == [5]
        assert batch.seq_lens.tolist() == [5 + len(batch.input_ids)]
        assert batch.out_cache_loc.tolist() == row[5 : batch.seq_lens_sum].tolist()
        assert list(batch.reqs[0].origin_input_ids[5:]) == batch.input_ids.tolist()
        forwards.append(batch.input_ids.tolist())
        write_kv(batch.input_ids.tolist(), torch.arange(5, batch.seq_lens_sum))

    scheduler.draft_worker.forward_batch_generation.side_effect = forward
    for index, speech in enumerate(([30], [31], [32], [], [], [])):
        before = record.kv_committed_len
        data = session.append(index)
        if index == 2:
            assert record.kv_committed_len == before - distance
        else:
            pass
        if index >= 2:
            expected = [
                *session.adapter.previous_marker_ids,
                *[30, 31, 32][: index - 1][-2:],
                session.adapter.special.audio_end,
                46,
            ]
            assert forwards[-1] == expected
            assert len(forwards) == min(index - 1, 3)
            assert list(data.req.origin_input_ids[5 : 5 + len(expected)]) == expected
            assert data.session_embedding_spans[1].start == 5 + len(expected) + 1
        else:
            pass
        length = record.kv_committed_len
        slots = row[:length].long()
        if length:
            for number, cache in enumerate(caches):
                for layer in range(2):
                    keys = storage(cache.get_key_buffer(layer))[slots].view(dtype)
                    torch.testing.assert_close(
                        keys.float(), keys_at(torch.arange(length)), atol=2**-8, rtol=0
                    )
                    values = storage(cache.get_value_buffer(layer))[slots]
                    expected_values = (
                        torch.tensor(list(data.req.origin_input_ids[:length]))
                        + layer
                        + number
                    ).to(dtype)
                    assert torch.equal(
                        values,
                        storage(expected_values)[:, None, None].expand_as(values),
                    )
        else:
            pass
        session.finish(data, speech)
        tokens = list(data.req.full_untruncated_fill_ids)[:-1]
        new_pages = (len(tokens) + page_size - 1) // page_size
        old_pages = (length + page_size - 1) // page_size
        if length % page_size:
            row[length : old_pages * page_size] = row[length - 1] + torch.arange(
                1, old_pages * page_size - length + 1
            )
        else:
            pass
        if new_pages > old_pages:
            row[old_pages * page_size : new_pages * page_size] = allocator.alloc(
                (new_pages - old_pages) * page_size
            )
        else:
            pass
        record.set_row_len(len(tokens))
        write_kv(tokens[length:], torch.arange(length, len(tokens)))
        assert allocator.available_size() == 256 - new_pages * page_size
    truncate_kv_row(rows, record, 0)
    assert allocator.available_size() == 256


def storage(buffer: torch.Tensor) -> torch.Tensor:
    return buffer.view(torch.uint8) if buffer.dtype.itemsize == 1 else buffer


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
    ("kv_cache", "refused"),
    [
        (make_kv_cache(torch.bfloat16, "cpu"), False),
        (make_kv_cache(torch.float8_e4m3fn, "cpu"), False),
        (make_kv_cache(torch.bfloat16, "cpu", kv_cache_layout="hnd"), True),
        (
            NoOpMHATokenToKVPool(
                size=16,
                page_size=1,
                dtype=torch.bfloat16,
                head_num=2,
                head_dim=HEAD_DIM,
                layer_num=1,
                device="cpu",
                enable_memory_saver=False,
            ),
            True,
        ),
    ],
    ids=["bf16", "fp8", "hnd", "subclass"],
)
@pytest.mark.parametrize("mode", ["basic", "context"])
def test_window_refuses_a_kv_cache_whose_rows_it_cannot_move(
    mode: str, kv_cache: MHATokenToKVPool, refused: bool
) -> None:
    check_window_kv_cache(MiniCPMODuplexWindow(sliding_window_mode="off"), kv_cache)
    window = MiniCPMODuplexWindow(sliding_window_mode=mode)
    if refused:
        with pytest.raises(ValueError, match="window.sliding_window_mode off"):
            check_window_kv_cache(window, kv_cache)
    else:
        check_window_kv_cache(window, kv_cache)


def test_context_settings_reach_the_thinker_stage() -> None:
    manager = ConfigManager(MiniCPMODuplexPipelineConfig(model_path="unused"))
    config = manager.merge_config(
        manager.parse_extra_args(
            [
                "--window.sliding_window_mode",
                "context",
                "--window.context_max_units",
                "16",
                "--window.context_previous_max_tokens",
                "256",
            ]
        )
    )
    kwargs = config.stage_factory_kwargs("thinker")
    assert kwargs["sliding_window_mode"] == "context"
    assert kwargs["context_max_units"] == 16
    assert kwargs["context_previous_max_tokens"] == 256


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
