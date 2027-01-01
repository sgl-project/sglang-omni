# SPDX-License-Identifier: Apache-2.0
"""Sentence admission, completion and cancellation in the text-to-semantic engine."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from queue import Queue
from threading import RLock, Thread, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.arg_groups import memory_hook
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    FINISH_LENGTH,
    FINISH_MATCHED_TOKEN,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from torch import nn

from sglang_omni.config.schema import EngineArgs
from sglang_omni.models.gpt_sovits import decode_kernels, payload_types, stages
from sglang_omni.models.gpt_sovits.config import GPTSoVITSEngineFactoryArgs
from sglang_omni.models.gpt_sovits.decode_kernels import (
    DECODE_BURST_STEPS,
    SPLITK_DOWN_SPLITS,
    SPLITK_OUT_SPLITS,
    TRITON_BURSTS,
    advance_burst_decode,
    batched_decode_projection,
    embed_decode_fused,
    prepare_burst_decode,
    splitk_residual_norm,
    supports_pdl,
    warm_burst_decode_kernels,
    write_burst_slots,
    write_prefix_attention,
)
from sglang_omni.models.gpt_sovits.engine_builder import (
    GPTSoVITSEngineBuilder,
    TextToSemanticRequestBuilder,
    TextToSemanticResultAdapter,
    sampler_graph_batch_sizes,
)
from sglang_omni.models.gpt_sovits.hf_config import ARCHITECTURE, GPTSoVITSConfig
from sglang_omni.models.gpt_sovits.model_runner import (
    GPTSoVITSModelRunner,
    GPTSoVITSRequestData,
    TextToSemanticState,
)
from sglang_omni.models.gpt_sovits.payload_types import (
    GPTSoVITSState,
    HandoffEvents,
    SentenceStream,
)
from sglang_omni.models.gpt_sovits.scheduler import (
    WAV_REFILL_ROWS,
    GPTSoVITSScheduler,
    vocoder_stream_targets,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.generation_batch_policy import (
    build_generation_batch_overrides,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.server_args_builder import (
    build_sglang_server_args,
)

PHONE_COUNT = 6
PROMPT_SEMANTIC_COUNT = 10
CONFIG_CAP = 1500
EOS_TOKEN_ID = GPTSoVITSConfig().eos_token_id


def build_request(
    max_new_tokens: int,
    context_length: int,
    phone_counts: tuple[int, ...] = (PHONE_COUNT,),
    *,
    split_sentences: bool = True,
) -> GPTSoVITSRequestData:
    limits = GPTSoVITSEngineFactoryArgs()
    builder = TextToSemanticRequestBuilder(
        config=GPTSoVITSConfig(max_semantic_tokens=CONFIG_CAP),
        context_length=context_length,
        unsplit_context_length=limits.unsplit_context_length,
        max_sentence_tokens=limits.max_sentence_tokens,
    )
    state = GPTSoVITSState(
        split_sentences=split_sentences,
        max_new_tokens=max_new_tokens,
        sentences=[
            TextToSemanticState(
                phone_ids=torch.ones(phone_count, dtype=torch.int64),
                bert_features=torch.zeros(1024, phone_count),
                prompt_semantic_ids=torch.zeros(
                    PROMPT_SEMANTIC_COUNT, dtype=torch.int64
                ),
                top_k=15,
                top_p=1.0,
                temperature=1.0,
                repetition_penalty=1.35,
                seed=index,
            )
            for index, phone_count in enumerate(phone_counts)
        ],
        prompt_phone_count=3,
        reference_spectrogram=torch.zeros(1, 1025, 8),
        speaker_embedding=None,
        speed=1.0,
        noise_scale=0.5,
        reference_mel=None,
        flow_steps=None,
        guidance_rate=None,
    )
    return builder(
        StagePayload(request_id="r", request=OmniRequest(inputs=None), data=state)
    )


@pytest.mark.parametrize("max_new_tokens,expected", [(90_000, 768), (1, 1)])
def test_each_sentence_fits_both_the_request_and_checkpoint_limits(
    max_new_tokens: int, expected: int
) -> None:
    request = build_request(max_new_tokens, 2048, (6, 7))
    assert request.stage_payload.data.max_new_tokens == max_new_tokens
    for row in (request, *request.other_sentences):
        assert row.max_new_tokens == expected
        assert row.req.sampling_params.max_new_tokens == expected


def test_one_row_uses_the_split_mode_when_reserving_context() -> None:
    context = GPTSoVITSEngineFactoryArgs().context_length
    assert build_request(90_000, context, (758,)).max_new_tokens == 768
    with pytest.raises(ValueError, match="exceed the context length 1536"):
        build_request(90_000, context, (759,))
    assert build_request(767, context, (759,)).max_new_tokens == 767
    unsplit = build_request(90_000, context, (1562,), split_sentences=False)
    assert unsplit.max_new_tokens == CONFIG_CAP
    with pytest.raises(ValueError, match="exceed the context length 3072"):
        build_request(90_000, context, (1563,), split_sentences=False)


def engine_builder(limits: GPTSoVITSEngineFactoryArgs) -> GPTSoVITSEngineBuilder:
    return GPTSoVITSEngineBuilder(
        context_length=limits.context_length,
        unsplit_context_length=limits.unsplit_context_length,
        max_sentence_tokens=limits.max_sentence_tokens,
        max_running_requests=limits.max_running_requests,
        cuda_graph=False,
        async_decode=limits.async_decode,
        compile_sampler=False,
        sampler_cuda_graph=False,
    )


@pytest.mark.parametrize("split,unsplit", [(4097, 4096), (1536, 4097)])
def test_scheduler_context_must_fit_the_position_table(
    tmp_path: Path, split: int, unsplit: int
) -> None:
    GPTSoVITSConfig(max_position_embeddings=4096).save_pretrained(tmp_path)
    builder = engine_builder(
        GPTSoVITSEngineFactoryArgs(context_length=split, unsplit_context_length=unsplit)
    )
    with pytest.raises(ValueError, match="4096 positions"):
        builder.resolve_context_length(str(tmp_path))


@pytest.mark.parametrize(
    "platform,capacity_gib,max_prefill_tokens",
    [("cuda", 16, 40_960), ("xpu", 24, 16_384)],
)
@pytest.mark.parametrize(
    "requested_fraction,expected_fraction", [(None, 0.60), (0.75, 0.75)]
)
def test_static_memory_budget_on_16_gib_cuda_and_24_gib_xpu_cards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    capacity_gib: int,
    max_prefill_tokens: int,
    requested_fraction: float | None,
    expected_fraction: float,
) -> None:
    """Full prefill left a negative KV budget on 16 GiB CUDA and 24 GiB XPU cards at startup."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: platform == "cuda")
    monkeypatch.setattr(current_platform, "is_xpu", lambda: platform == "xpu")
    monkeypatch.setattr(
        memory_hook, "get_device_memory_capacity", lambda device: capacity_gib * 1024
    )
    GPTSoVITSConfig(architectures=[ARCHITECTURE]).save_pretrained(tmp_path)
    builder = engine_builder(GPTSoVITSEngineFactoryArgs())
    builder.pre_infra_setup(str(tmp_path))
    engine = EngineArgs(mem_fraction_static=requested_fraction)
    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="float16"),
        server_args_overrides=engine.overrides(),
    )
    server = build_sglang_server_args(
        str(tmp_path),
        context_length=builder.context_length,
        device=platform,
        **overrides,
    )
    builder.validate_before_infrastructure(server)
    assert resolution_result(server, "mem_fraction_static") == expected_fraction
    assert resolution_result(server, "max_prefill_tokens") == max_prefill_tokens
    assert resolution_result(server, "max_total_tokens") == 49_184


@pytest.mark.parametrize(
    "rows,token_limit,byte_limit,expected_slots",
    [
        (1, None, None, 3073),
        (32, None, None, 49_184),
        (64, None, None, 98_368),
        (128, None, None, 131_072),
        (128, 196_736, None, 196_736),
        (128, None, 8 * 1024**3, None),
    ],
)
def test_shared_kv_pool_respects_automatic_and_explicit_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    token_limit: int | None,
    byte_limit: int | None,
    expected_slots: int | None,
) -> None:
    monkeypatch.setattr(
        "sglang_omni.models.gpt_sovits.engine_builder.peek_stage_kv_cache_bytes",
        lambda: byte_limit,
    )
    GPTSoVITSConfig().save_pretrained(tmp_path)
    builder = engine_builder(GPTSoVITSEngineFactoryArgs(max_running_requests=rows))
    assert builder.resolve_context_length(str(tmp_path)) == 3072
    server = SimpleNamespace(
        disable_radix_cache=True,
        chunked_prefill_size=-1,
        enable_mixed_chunk=False,
        disable_overlap_schedule=True,
        tp_size=1,
        pp_size=1,
        dp_size=1,
        max_running_requests=rows,
        max_total_tokens=token_limit,
        cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(bs=None, max_bs=rows)),
    )
    builder.validate_before_infrastructure(server)
    assert resolution_result(server, "max_total_tokens") == expected_slots


def test_a_row_over_the_context_limit_is_rejected() -> None:
    with pytest.raises(
        ValueError, match="^GPT-SoVITS request: .*exceed the context length"
    ):
        build_request(100, PHONE_COUNT + PROMPT_SEMANTIC_COUNT + 99)


def test_a_short_cap_fits_a_context_the_config_cap_would_not() -> None:
    """The context check counts the request's own cap, not the config's 1500."""
    request_data = build_request(100, PHONE_COUNT + PROMPT_SEMANTIC_COUNT + 100)
    assert request_data.max_new_tokens == 100


@pytest.mark.parametrize(
    "finish_reason,output_ids,expected",
    [
        ("stop", [5, 6, EOS_TOKEN_ID], [5, 6]),
        # note (XXXXRT666): end-of-sequence may be the first draw; the request then keeps no semantic ids
        ("stop", [EOS_TOKEN_ID], []),
        ("length", [5, 6, 7], [5, 6, 7]),
    ],
)
def test_results_drop_a_trailing_eos(
    finish_reason: str, output_ids: list[int], expected: list[int]
) -> None:
    """A request its cap stops used to lose its first semantic id, so a cap of 1 returned no speech."""
    request_data = build_request(CONFIG_CAP, 4096)
    request_data.output_ids = output_ids
    request_data.finish_reason = finish_reason
    payload = TextToSemanticResultAdapter(eos_token_id=EOS_TOKEN_ID)(request_data)
    assert payload.data.sentences[0].semantic_ids.tolist() == expected
    assert payload.data.sentences[0].finish_reason == finish_reason


def test_a_longer_second_sentence_must_also_fit_the_context() -> None:
    with pytest.raises(ValueError, match="exceed the context length"):
        build_request(100, PHONE_COUNT + PROMPT_SEMANTIC_COUNT + 100, (6, 7))


@pytest.fixture
def scheduler(monkeypatch: pytest.MonkeyPatch) -> GPTSoVITSScheduler:
    """Use real enqueue and terminal handling without a model or KV pool."""
    monkeypatch.setattr(OmniScheduler, "__init__", lambda self: None)
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler.get_serving",
        lambda: SimpleNamespace(weight_version=None),
    )
    monkeypatch.setattr(
        OmniScheduler,
        "abort",
        lambda self, request_id, **kwargs: self.aborted_request_ids.add(request_id),
    )
    scheduler = GPTSoVITSScheduler()
    scheduler.request_admission_lock = RLock()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.outbox = Queue()
    scheduler.is_entry_rank = True
    scheduler.enable_overlap = False
    scheduler.max_req_len = 4095
    scheduler.max_queued_requests = None
    scheduler.enable_priority_scheduling = False
    scheduler.aborted_request_ids = set()
    scheduler.completed_request_ids = {}
    scheduler.deferred_request_payloads = {}
    scheduler.pending_stream_ingress = {}
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.request_finished_callback = None
    scheduler.abort_callback = None
    scheduler.stream_output_builder = None
    scheduler.inbox = Queue()
    scheduler.result_adapter = TextToSemanticResultAdapter(eos_token_id=EOS_TOKEN_ID)
    return scheduler


def test_the_engine_rests_behind_a_full_vocoder_backlog_until_a_batch_leaves(
    scheduler: GPTSoVITSScheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    next_batch = Mock(spec=ScheduleBatch)
    monkeypatch.setattr(OmniScheduler, "get_next_batch_to_run", lambda self: next_batch)
    scheduler.share_process_with_vocoder(1)
    backlog = scheduler.vocoder_backlog
    assert backlog is not None
    scheduler.max_running_requests = 2
    running = build_request(100, 4096)
    running.req.omni_data = running
    scheduler.running_batch = SimpleNamespace(reqs=[running.req])
    scheduler.last_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
    for index in range(backlog.capacity):
        assert scheduler.get_next_batch_to_run() is next_batch
        backlog.add(str(index))
    assert scheduler.get_next_batch_to_run() is None
    # note (XXXXRT666): resting right after a prefill would lose its rows, and a full engine keeps decoding.
    scheduler.last_batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    assert scheduler.get_next_batch_to_run() is next_batch
    scheduler.last_batch = None
    scheduler.running_batch.reqs.append(Mock())
    assert scheduler.get_next_batch_to_run() is next_batch
    scheduler.running_batch.reqs.pop()
    assert scheduler.get_next_batch_to_run() is None
    scheduler.abort("0")
    assert scheduler.inbox.get_nowait().type == "wakeup"
    assert scheduler.get_next_batch_to_run() is next_batch


@pytest.mark.parametrize("place", ["running", "waiting"])
def test_a_full_vocoder_backlog_does_not_hold_a_streaming_request(
    scheduler: GPTSoVITSScheduler, monkeypatch: pytest.MonkeyPatch, place: str
) -> None:
    next_batch = Mock(spec=ScheduleBatch)
    monkeypatch.setattr(OmniScheduler, "get_next_batch_to_run", lambda self: next_batch)
    scheduler.share_process_with_vocoder(1)
    backlog = scheduler.vocoder_backlog
    assert backlog is not None
    for index in range(backlog.capacity):
        backlog.add(str(index))
    scheduler.max_running_requests = 4
    scheduler.last_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
    wav, stream = build_request(100, 4096), build_request(100, 4096)
    for request in (wav, stream):
        request.req.omni_data = request
    scheduler.running_batch = SimpleNamespace(reqs=[wav.req])
    if place == "running":
        scheduler.running_batch.reqs.append(stream.req)
    else:
        move([stream.req], scheduler.waiting_queue)
    assert scheduler.get_next_batch_to_run() is None
    payload = stream.stage_payload
    assert payload is not None
    payload.request.params["stream"] = True
    assert scheduler.get_next_batch_to_run() is next_batch
    # note (XXXXRT666): a finished row leaves its data behind while a lookahead step still holds it.
    stream.req.omni_data = None
    assert scheduler.get_next_batch_to_run() is None


def test_document_refills_do_not_hold_other_requests_or_the_last_rows(
    scheduler: GPTSoVITSScheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        OmniScheduler, "get_new_batch_prefill", lambda self, batch: batch
    )
    scheduler.max_running_requests = 32
    document = build_request(100, 4096, (6,) * 40)
    scheduler.enqueue_built_request(document.stage_payload, False, document)
    rows = list(scheduler.waiting_queue)
    running = ScheduleBatch(reqs=rows[:31], batch_is_full=False)
    active = IndexedReqList(ListKind.WAITING)
    move(rows[:31], active)
    held = scheduler.get_new_batch_prefill(running)
    assert held.batch_to_run is None and held.running_batch is running

    available = ScheduleBatch(reqs=rows[:24], batch_is_full=False)
    assert scheduler.get_new_batch_prefill(available) is available
    move(rows[31:33], active)
    assert scheduler.get_new_batch_prefill(running) is running
    short = build_request(10, 4096).req
    short.rid = "another"
    move([rows[31], short, rows[32]], scheduler.waiting_queue)
    assert scheduler.get_new_batch_prefill(running) is running


def test_one_frontend_event_orders_all_sentences_before_ar(
    scheduler: GPTSoVITSScheduler,
) -> None:
    request = build_request(10, 4096, (6, 7))
    ready = Mock(spec=torch.cuda.Event)
    request.stage_payload.data.stream_event = ready
    scheduler.enqueue_built_request(request.stage_payload, False, request)
    assert len(scheduler.waiting_queue) == 2
    ready.wait.assert_called_once_with()
    ready.synchronize.assert_not_called()
    assert request.stage_payload.data.stream_event is None


@pytest.mark.parametrize("local", [True, False])
def test_semantic_uploads_finish_once_at_vocoder_handoff(
    scheduler: GPTSoVITSScheduler, monkeypatch: pytest.MonkeyPatch, local: bool
) -> None:
    stream = Mock(spec=torch.cuda.Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    handoff_events = Mock(spec=HandoffEvents)
    scheduler.handoff_events = handoff_events
    scheduler.prefix_rows = 8 if local else 0
    request = build_request(10, 4096, (6, 7))
    payload = request.stage_payload
    assert payload is not None
    for row in scheduler.built_request_rows(request):
        row.output_ids = [1, 2, EOS_TOKEN_ID]
        row.finish_reason = "stop"
        scheduler.emit_request_result(row.req.rid, scheduler.result_adapter(row))
    assert scheduler.outbox.get_nowait().data is payload
    assert scheduler.outbox.empty()
    if local:
        handoff_events.record.assert_called_once_with(stream)
        stream.synchronize.assert_not_called()
        assert payload.data.stream_event is handoff_events.record.return_value
    else:
        handoff_events.record.assert_not_called()
        stream.synchronize.assert_called_once_with()
        assert payload.data.stream_event is None


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA events")
def test_handoff_events_reuse_one_ring_per_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(payload_types, "HANDOFF_EVENT_COUNT", 2)
    handoff_events = HandoffEvents()
    stream = torch.cuda.Stream()
    first, second, third = (handoff_events.record(stream) for _ in range(3))
    assert second is not first
    assert third is first
    assert handoff_events.record(torch.cuda.Stream()) not in (first, second)


def test_only_a_backlog_of_wav_requests_waits_for_free_rows(
    scheduler: GPTSoVITSScheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        OmniScheduler, "get_new_batch_prefill", lambda self, batch: batch
    )
    scheduler.async_prefill = True
    scheduler.max_running_requests = 32
    pending = [build_request(100, 4096) for _ in range(WAV_REFILL_ROWS)]
    for index, request in enumerate(pending):
        request.req.rid = str(index)
        request.req.omni_data = request
    running = ScheduleBatch(
        reqs=[build_request(100, 4096).req for _ in range(31)], batch_is_full=False
    )
    move([request.req for request in pending[:-1]], scheduler.waiting_queue)
    assert scheduler.get_new_batch_prefill(running) is running
    move([pending[-1].req], scheduler.waiting_queue)
    assert scheduler.get_new_batch_prefill(running).batch_to_run is None
    available = ScheduleBatch(
        reqs=running.reqs[: 32 - WAV_REFILL_ROWS], batch_is_full=False
    )
    assert scheduler.get_new_batch_prefill(available) is available

    second = pending[1].stage_payload
    assert second is not None
    second.request.params["stream"] = True
    assert scheduler.get_new_batch_prefill(running) is running


def test_sentences_finish_out_of_order_and_emit_one_parent(
    scheduler: GPTSoVITSScheduler,
) -> None:
    request = build_request(2, 4096, (6, 8, 7))
    scheduler.enqueue_built_request(request.stage_payload, False, request)
    first, second, third = scheduler.waiting_queue
    assert len({first.rid, second.rid, third.rid}) == 3
    assert [row.omni_data.text_to_semantic.seed for row in scheduler.waiting_queue] == [
        0,
        1,
        2,
    ]
    second.finished_reason = FINISH_MATCHED_TOKEN(EOS_TOKEN_ID)
    second.output_ids.append(EOS_TOKEN_ID)
    first.finished_reason = FINISH_LENGTH(2)
    first.output_ids.extend([5, 6])
    scheduler.stream_output([second, first])
    assert scheduler.outbox.empty()
    third.finished_reason = FINISH_MATCHED_TOKEN(EOS_TOKEN_ID)
    third.output_ids.extend([7, EOS_TOKEN_ID])
    scheduler.stream_output([first, third])
    message = scheduler.outbox.get_nowait()
    assert message.request_id == "r" and message.type == "result"
    assert message.data is request.stage_payload
    sentences = message.data.data.sentences
    assert [sentence.semantic_ids.tolist() for sentence in sentences] == [
        [5, 6],
        [],
        [7],
    ]
    assert [sentence.finish_reason for sentence in sentences] == [
        "length",
        "stop",
        "stop",
    ]
    assert scheduler.outbox.empty()
    assert not scheduler.sentence_rows


def test_a_finished_first_sentence_is_not_failed_by_its_lookahead_step(
    scheduler: GPTSoVITSScheduler,
) -> None:
    request = build_request(2, 4096, (6, 8))
    scheduler.enqueue_built_request(request.stage_payload, False, request)
    first, second = scheduler.waiting_queue
    first.finished_reason = FINISH_MATCHED_TOKEN(EOS_TOKEN_ID)
    first.output_ids.append(EOS_TOKEN_ID)
    scheduler.stream_output([first])
    scheduler.handle_batch_failure(
        ScheduleBatch(reqs=[first], batch_is_full=False), RuntimeError("stale step")
    )
    assert not scheduler.aborted_request_ids
    assert scheduler.outbox.empty()
    second.finished_reason = FINISH_ABORT()
    scheduler.stream_output([second])
    assert scheduler.aborted_request_ids == {"r", second.rid}
    assert not scheduler.sentence_rows
    message = scheduler.outbox.get_nowait()
    assert message.request_id == "r" and message.type == "error"
    assert scheduler.outbox.empty()


def test_streaming_waits_for_a_contiguous_prefix_and_always_sends_the_parent(
    scheduler: GPTSoVITSScheduler,
) -> None:
    request = build_request(10, 4096, (6, 7, 8, 9))
    payload = request.stage_payload
    payload.request.params["stream"] = True
    scheduler.prefix_rows = 2
    scheduler.enqueue_built_request(payload, False, request)
    first, second, third, last = scheduler.waiting_queue
    for row in (second, first, third, last):
        row.finished_reason = FINISH_MATCHED_TOKEN(EOS_TOKEN_ID)
        row.output_ids.extend([6, EOS_TOKEN_ID])
        scheduler.stream_output([row])
        if row is first:
            message = scheduler.outbox.get_nowait()
            assert message.type == "stream" and message.target == "vocoder"
            assert message.request_id == "r" and message.data is payload
            assert payload.data.ready_sentences == 2
        elif row is last:
            message = scheduler.outbox.get_nowait()
            assert message.type == "result" and message.data is payload
            assert vocoder_stream_targets("r", payload) == ["vocoder"]
        else:
            assert scheduler.outbox.empty()
    assert not scheduler.sentence_rows and scheduler.outbox.empty()


def test_streamed_head_retires_once_and_the_tail_keeps_the_same_request(
    scheduler: GPTSoVITSScheduler,
) -> None:
    builder = TextToSemanticRequestBuilder(
        config=GPTSoVITSConfig(),
        context_length=1536,
        unsplit_context_length=3072,
        max_sentence_tokens=768,
    )
    scheduler.prefix_rows = 16
    scheduler.inbox = Queue()
    payload = build_request(100, 1536, (6, 7, 8)).stage_payload
    payload.request.params["stream"] = True
    state = payload.data
    state.stream = SentenceStream()
    first = replace(
        payload,
        data=replace(
            state, sentences=state.sentences[:1], resume_frontend=lambda: None
        ),
    )
    scheduler.on_stream_chunk("r", StreamItem(0, first, "preprocessing"))
    message = scheduler.inbox.get_nowait()
    assert message.type == "new_request" and message.data is first
    scheduler.enqueue_built_request(first, False, builder(first))
    row = scheduler.waiting_queue[0]
    row.finished_reason = FINISH_MATCHED_TOKEN(EOS_TOKEN_ID)
    row.output_ids.extend([10, EOS_TOKEN_ID])
    scheduler.stream_output([row])
    notice = scheduler.outbox.get_nowait()
    assert notice.type == "stream" and notice.data is first
    assert scheduler.outbox.empty()
    assert state.stream.notified_sentences == 1
    state.ready_sentences = 1
    tail = builder(payload)
    assert tail.text_to_semantic is state.sentences[1]
    assert len(tail.other_sentences) == 1
    group = scheduler.built_request_rows(tail)
    assert state.stream is first.data.stream
    for child in reversed(group):
        child.output_ids = [child.text_to_semantic.seed, EOS_TOKEN_ID]
        child.finish_reason = "stop"
        scheduler.emit_request_result(child.req.rid, scheduler.result_adapter(child))
    final = scheduler.outbox.get_nowait()
    assert final.type == "result" and final.data is payload
    assert [s.semantic_ids.tolist() for s in state.sentences] == [[10], [1], [2]]
    assert scheduler.outbox.empty() and not scheduler.sentence_rows


def test_listener_aborts_the_document_only_on_the_scheduler_thread(
    scheduler: GPTSoVITSScheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Releasing sibling rows on the listener thread raced decode retirement when a client disconnected."""
    monkeypatch.setenv("SGLANG_REQ_WAITING_TIMEOUT", "0")
    monkeypatch.setenv("SGLANG_REQ_RUNNING_TIMEOUT", "0")
    scheduler.scheduler_thread_id = get_ident()
    scheduler.tp_size = 1
    scheduler.inbox = Queue()
    scheduler.idle_wait_message = None
    request = build_request(10, 4096, (6, 7, 8))
    scheduler.enqueue_built_request(request.stage_payload, False, request)
    sentence_rows = scheduler.sentence_rows.copy()
    row_ids = set(sentence_rows)
    listener = Thread(target=scheduler.abort, args=("r",))
    listener.start()
    listener.join()

    assert not scheduler.aborted_request_ids
    assert scheduler.sentence_rows == sentence_rows
    assert scheduler.inbox.qsize() == 1
    assert scheduler.recv_requests() == []
    assert scheduler.aborted_request_ids == row_ids
    assert not scheduler.sentence_rows
    assert scheduler.inbox.empty()


@pytest.mark.parametrize("reason", ["cancel", "timeout", "terminal", "queue_full"])
def test_one_abort_ends_all_sentences(
    scheduler: GPTSoVITSScheduler, reason: str
) -> None:
    request = build_request(2, 4096, (6, 8))
    second = request.other_sentences[0].req
    scheduler.max_queued_requests = 1 if reason == "queue_full" else None
    scheduler.enqueue_built_request(request.stage_payload, False, request)
    if reason == "cancel":
        scheduler.abort("r")
    elif reason == "timeout":
        parent = scheduler.request_id_for_row(second.rid)
        assert parent == "r"
        scheduler.emit_request_error(parent, RuntimeError("timeout"))
        scheduler.abort(parent)
    elif reason == "terminal":
        scheduler.completed_request_ids[second.rid] = None
        scheduler.emit_request_error(second.rid, RuntimeError("terminal"))
    else:
        assert not scheduler.waiting_queue
    assert scheduler.aborted_request_ids == {"r", second.rid}
    assert not scheduler.sentence_rows
    scheduler.emit_request_error(second.rid, RuntimeError("late sibling"))
    if reason != "cancel":
        message = scheduler.outbox.get_nowait()
        assert message.request_id == "r" and message.type == "error"
    else:
        pass
    assert scheduler.outbox.empty()


@pytest.mark.parametrize("async_decode", [True, False])
@pytest.mark.parametrize("cuda", [True, False])
def test_only_cuda_lookahead_can_launch_whole_prompts(
    async_decode: bool,
    cuda: bool,
    scheduler: GPTSoVITSScheduler,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: cuda)
    builder = engine_builder(GPTSoVITSEngineFactoryArgs(async_decode=async_decode))
    settings = builder.extra_scheduler_kwargs()
    assert settings["enable_async_decode"] is async_decode
    scheduler.async_prefill = settings["async_prefill"]
    scheduler.session_bridge = None
    scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    batch = ScheduleBatch(
        reqs=[build_request(10, 4096).req],
        forward_mode=ForwardMode.EXTEND,
        batch_is_full=False,
    )
    assert scheduler.is_async_prefill_batch(batch) is (cuda and async_decode)


@pytest.mark.parametrize(
    "max_running_requests,expected",
    [(1, (1,)), (2, (1, 2)), (24, (1, 2, 4, 8, 16, 24)), (32, (1, 2, 4, 8, 16, 32))],
)
def test_sampler_graphs_cover_every_batch_up_to_the_running_cap(
    max_running_requests: int, expected: tuple[int, ...]
) -> None:
    assert sampler_graph_batch_sizes(max_running_requests) == expected


def test_requests_carry_no_history_sampling_terms_that_turn_off_the_lookahead() -> None:
    """The runner applies the repetition penalty from its own GPU state; a penalty in SGLang's params would send every step down the synchronous path."""
    sampling_params = build_request(CONFIG_CAP, 4096).req.sampling_params
    assert sampling_params.repetition_penalty == 1.0
    assert sampling_params.frequency_penalty == 0.0
    assert sampling_params.presence_penalty == 0.0
    assert sampling_params.min_new_tokens == 0


def test_burst_decode_steps_respects_context_kv_and_remaining_limits(
    scheduler: GPTSoVITSScheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    runner = object.__new__(GPTSoVITSModelRunner)
    runner.decode_graphs = {1: object(), 2: object()}
    runner.sampler_graph_batch_sizes = (1, 2)
    runner.burst_plan = TRITON_BURSTS
    short_burst, long_burst = TRITON_BURSTS.lengths
    long_burst_min_rows = TRITON_BURSTS.long_burst_min_rows
    scheduler.model_runner = runner
    scheduler.page_size = 1
    scheduler.async_pending = None
    scheduler.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.zeros((4, 100), dtype=torch.int32)
    )
    free_tokens = [100]
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        available_size=lambda: free_tokens[0]
    )
    request = build_request(10, 4096, (6, 6))
    rows = [request.req, request.other_sentences[0].req]
    for row, data in zip(rows, (request, request.other_sentences[0]), strict=True):
        row.omni_data = data
    batch = SimpleNamespace(
        reqs=rows,
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
        return_logprob=False,
        return_hidden_states=False,
        seq_lens_cpu=torch.tensor([20, 20], dtype=torch.int64),
    )
    assert scheduler.decode_burst_steps(batch) == short_burst
    batch.seq_lens_cpu = torch.tensor([98, 20], dtype=torch.int64)
    assert scheduler.decode_burst_steps(batch) == 1
    batch.seq_lens_cpu = torch.tensor([20, 20], dtype=torch.int64)
    free_tokens[0] = 6
    assert scheduler.decode_burst_steps(batch) == 1
    free_tokens[0] = 100
    rows[0].output_ids.extend([1] * 9)
    rows[1].output_ids.extend([1] * 9)
    assert scheduler.decode_burst_steps(batch) == 1
    del rows[0].output_ids[:]
    del rows[1].output_ids[:]
    scheduler.async_pending = SimpleNamespace(
        batch=SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            out_cache_loc=torch.zeros(2, dtype=torch.int64),
        )
    )
    assert scheduler.decode_burst_steps(batch) == 1
    scheduler.async_prefill = True
    scheduler.async_pending.batch.forward_mode = ForwardMode.EXTEND
    assert scheduler.decode_burst_steps(batch) == short_burst
    runner.sampler_graph_batch_sizes = (1, 2, 4, 8, 16)
    batch.reqs = rows.copy()
    for _ in range(long_burst_min_rows - len(rows)):
        extra = build_request(10, 4096)
        extra.req.omni_data = extra
        batch.reqs.append(extra.req)
    batch.seq_lens_cpu = torch.full((long_burst_min_rows,), 20)
    assert scheduler.decode_burst_steps(batch) == long_burst
    free_tokens[0] = 5 * long_burst_min_rows
    assert scheduler.decode_burst_steps(batch) == short_burst
    free_tokens[0] = 100
    batch.seq_lens_cpu[-1] = 98
    assert scheduler.decode_burst_steps(batch) == 1
    batch.seq_lens_cpu[-1] = 20
    batch.reqs.pop()
    batch.seq_lens_cpu = batch.seq_lens_cpu[:-1]
    assert scheduler.decode_burst_steps(batch) == short_burst
    batch.reqs = rows
    batch.seq_lens_cpu = batch.seq_lens_cpu[: len(rows)]
    for row in rows:
        row.sampling_params.max_new_tokens = 3
    assert scheduler.decode_burst_steps(batch) == 1
    scheduler.async_pending = None
    request.text_to_semantic.top_p = 0.9
    request.text_to_semantic.top_k = 200
    assert scheduler.decode_burst_steps(batch) == short_burst


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@pytest.mark.parametrize("burst_steps", [TRITON_BURSTS.lengths[0], DECODE_BURST_STEPS])
@torch.inference_mode()
def test_burst_decode_kernels_mask_eos_and_capped_rows_and_write_all_slots(
    burst_steps: int,
) -> None:
    device = torch.device("cuda")
    count, capacity = 3, 4
    scratch_row = 5
    req_to_token = torch.zeros((scratch_row, 32), dtype=torch.int32, device=device)
    req_pool_indices = torch.tensor([1, 3, 0], dtype=torch.int64, device=device)
    seq_lens_before = torch.tensor([10, 12, 8], dtype=torch.int64, device=device)
    burst_slots = torch.tensor(
        [[101], [201], [301]], dtype=torch.int64, device=device
    ) + torch.arange(burst_steps, device=device)
    write_burst_slots(req_to_token, req_pool_indices, seq_lens_before, burst_slots)
    for row, (pool_row, start) in enumerate(((1, 10), (3, 12), (0, 8))):
        assert torch.equal(
            req_to_token[pool_row, start : start + burst_steps], burst_slots[row]
        )

    row_finished = torch.zeros(scratch_row + 1, dtype=torch.uint8, device=device)
    generated_counts = torch.tensor(
        [1, 1, 1, 1, 1, 0], dtype=torch.int64, device=device
    )
    max_new_tokens = torch.tensor(
        [3, 100, 10, 10, 10, 0], dtype=torch.int64, device=device
    )
    decode_inputs = torch.zeros((4, capacity), dtype=torch.int64, device=device)
    # note (XXXXRT666): The next launch sees a prompt's first token before host-side EOS and length checks.
    prepare_burst_decode(
        req_pool_indices,
        torch.tensor([EOS_TOKEN_ID, 22, 33], dtype=torch.int64, device=device),
        seq_lens_before + burst_steps,
        burst_slots,
        row_finished,
        generated_counts,
        torch.tensor([1, 10, 10, 10, 10, 0], dtype=torch.int64, device=device),
        decode_inputs,
        capacity,
        scratch_row,
        EOS_TOKEN_ID,
    )
    assert decode_inputs[0].tolist() == [scratch_row, 3, scratch_row, scratch_row]
    assert decode_inputs[3].tolist() == [0, 201, 0, 0]
    input_ids = torch.tensor([11, 22, 33], dtype=torch.int64, device=device)
    prepare_burst_decode(
        req_pool_indices,
        input_ids,
        seq_lens_before + burst_steps,
        burst_slots,
        row_finished,
        generated_counts,
        max_new_tokens,
        decode_inputs,
        capacity,
        scratch_row,
        EOS_TOKEN_ID,
    )
    assert decode_inputs[0].tolist() == [1, 3, 0, scratch_row]
    assert decode_inputs[1].tolist() == [11, 22, 33, 0]
    assert decode_inputs[2].tolist() == [11, 13, 9, 1]
    assert decode_inputs[3].tolist() == [101, 201, 301, 0]

    burst_tokens = torch.full(
        (count * burst_steps,), -9, dtype=torch.int64, device=device
    )
    last_tokens = torch.zeros(capacity, dtype=torch.int64, device=device)
    for step in range(burst_steps):
        draws = [50 + step, EOS_TOKEN_ID if step == 0 else 998, 70 + step, 999]
        next_ids = torch.tensor(draws, dtype=torch.int64, device=device)
        for row in range(count):
            pool_row = int(decode_inputs[0, row].item())
            if pool_row != scratch_row:
                generated_counts[pool_row] += 1
            else:
                pass
        advance_burst_decode(
            decode_inputs,
            next_ids,
            burst_slots,
            burst_tokens,
            last_tokens,
            row_finished,
            generated_counts,
            max_new_tokens,
            count,
            step,
            burst_steps,
            scratch_row,
            EOS_TOKEN_ID,
        )
    assert burst_tokens.view(count, burst_steps).tolist() == [
        list(range(50, 50 + burst_steps)),
        [EOS_TOKEN_ID] + [-1] * (burst_steps - 1),
        [70, 71] + [-1] * (burst_steps - 2),
    ]
    assert last_tokens[:count].tolist() == [49 + burst_steps, EOS_TOKEN_ID, 71]
    assert row_finished.tolist() == [1, 0, 0, 1, 0, 0]


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@torch.inference_mode()
def test_warm_burst_decode_and_prefix_attention_avoid_runtime_triton_recompiles() -> (
    None
):
    device = torch.device("cuda")
    device_index = torch.cuda.current_device()
    max_batch_size = 128
    scratch_row = max_batch_size + 1
    req_to_token = torch.full((scratch_row, 64), 7, dtype=torch.int32, device=device)
    row_finished = torch.full((scratch_row + 1,), 1, dtype=torch.uint8, device=device)
    generated_counts = torch.full(
        (scratch_row + 1,), 5, dtype=torch.int64, device=device
    )
    max_new_tokens = torch.full(
        (scratch_row + 1,), 100, dtype=torch.int64, device=device
    )
    decode_inputs = torch.full((4, max_batch_size), 9, dtype=torch.int64, device=device)
    next_token_ids = torch.zeros(max_batch_size, dtype=torch.int64, device=device)
    burst_tokens = torch.full(
        (max_batch_size * DECODE_BURST_STEPS,), -3, dtype=torch.int64, device=device
    )
    last_tokens = torch.full((max_batch_size,), -4, dtype=torch.int64, device=device)

    warm_burst_decode_kernels(
        req_to_token,
        row_finished,
        generated_counts,
        max_new_tokens,
        decode_inputs,
        next_token_ids,
        burst_tokens,
        last_tokens,
        max_batch_size=max_batch_size,
        scratch_pool_row=scratch_row,
        eos_token_id=EOS_TOKEN_ID,
    )
    torch.cuda.synchronize()
    assert bool((req_to_token == 7).all())
    assert bool((row_finished == 1).all())
    assert bool((generated_counts == 5).all())
    assert bool((decode_inputs == 9).all())
    assert bool((burst_tokens == -3).all())
    assert bool((last_tokens == -4).all())

    burst_kernels = (
        decode_kernels.write_burst_slots_kernel,
        decode_kernels.prepare_burst_decode_kernel,
        decode_kernels.advance_burst_decode_kernel,
    )
    warmed_counts = [
        len(kernel.device_caches[device_index][0]) for kernel in burst_kernels
    ]
    assert all(count >= 1 for count in warmed_counts)

    slots_pool = torch.arange(
        1, max_batch_size * DECODE_BURST_STEPS + 8, dtype=torch.int64, device=device
    )
    req_pool_indices = torch.arange(max_batch_size, dtype=torch.int64, device=device)
    seq_lens = torch.full((max_batch_size,), 10, dtype=torch.int64, device=device)
    input_ids = torch.zeros(max_batch_size, dtype=torch.int64, device=device)
    for offset in (0, 1):
        for count in (1, 33, 64, 128):
            burst_slots = slots_pool[offset : offset + count * DECODE_BURST_STEPS].view(
                count, DECODE_BURST_STEPS
            )
            write_burst_slots(
                req_to_token, req_pool_indices[:count], seq_lens[:count], burst_slots
            )
            prepare_burst_decode(
                req_pool_indices[:count],
                input_ids[:count],
                seq_lens[:count] + DECODE_BURST_STEPS,
                burst_slots,
                row_finished,
                generated_counts,
                max_new_tokens,
                decode_inputs,
                max_batch_size,
                scratch_row,
                EOS_TOKEN_ID,
            )
            advance_burst_decode(
                decode_inputs,
                next_token_ids,
                burst_slots,
                burst_tokens,
                last_tokens,
                row_finished,
                generated_counts,
                max_new_tokens,
                count,
                0,
                DECODE_BURST_STEPS,
                scratch_row,
                EOS_TOKEN_ID,
            )
    torch.cuda.synchronize()
    assert [
        len(kernel.device_caches[device_index][0]) for kernel in burst_kernels
    ] == warmed_counts

    hidden = 512
    projected = torch.zeros((64, 3 * hidden), dtype=torch.float16, device=device)
    keys = torch.zeros((256, 16, 32), dtype=torch.float16, device=device)
    values = torch.zeros((256, 16, 32), dtype=torch.float16, device=device)
    output = torch.zeros((64, hidden), dtype=torch.float16, device=device)
    starts = torch.tensor([0], dtype=torch.int32, device=device)
    lengths = torch.tensor([16], dtype=torch.int32, device=device)
    phones = torch.tensor([8], dtype=torch.int32, device=device)
    write_prefix_attention(
        projected, keys, values, slots_pool[:64], starts, lengths, phones, output, 64
    )
    torch.cuda.synchronize()
    prefix_count = len(
        decode_kernels.prefix_attention_kernel.device_caches[device_index][0]
    )
    write_prefix_attention(
        projected, keys, values, slots_pool[1:65], starts, lengths, phones, output, 64
    )
    torch.cuda.synchronize()
    assert (
        len(decode_kernels.prefix_attention_kernel.device_caches[device_index][0])
        == prefix_count
    )


def test_long_non_streaming_request_pipelines_full_vocoder_batches(
    scheduler: GPTSoVITSScheduler,
) -> None:
    request = build_request(10, 4096, (6, 7, 8, 9, 10))
    payload = request.stage_payload
    scheduler.prefix_rows = 2
    scheduler.enqueue_built_request(payload, False, request)
    assert payload.data.stream is not None
    assert not payload.data.stream.emit_chunks
    rows = list(scheduler.waiting_queue)
    for index, row in enumerate(rows):
        row.finished_reason = FINISH_MATCHED_TOKEN(EOS_TOKEN_ID)
        row.output_ids.extend([6 + index, EOS_TOKEN_ID])
        scheduler.stream_output([row])
        if index == 0:
            assert scheduler.outbox.empty()
        elif index in (1, 3):
            notice = scheduler.outbox.get_nowait()
            assert notice.type == "stream" and notice.target == "vocoder"
            assert payload.data.ready_sentences == index + 1
        elif index == 4:
            final = scheduler.outbox.get_nowait()
            assert final.type == "result" and final.data is payload
            assert vocoder_stream_targets("r", payload) == ["vocoder"]
        else:
            assert scheduler.outbox.empty()
    assert not scheduler.sentence_rows and scheduler.outbox.empty()


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform.is_cuda(),
    reason="CUDA Triton decode kernels required",
)
def test_embed_decode_and_splitk_decode_kernels_match_reference() -> None:
    device = torch.device("cuda")
    use_pdl = supports_pdl(device)
    torch.manual_seed(7)
    rows = 16
    hidden_size = 512
    intermediate_size = 2048
    max_row = 31
    req_stride = 1536
    tokens = torch.randint(0, 1024, (rows,), dtype=torch.int64, device=device)
    lengths = torch.randint(20, 400, (rows,), dtype=torch.int64, device=device)
    pool_rows = torch.arange(rows, dtype=torch.int64, device=device)
    pool_rows[-1] = max_row + 1
    phone_counts = torch.randint(
        1, 30, (max_row + 1,), dtype=torch.int64, device=device
    )
    audio_embedding = torch.randn(1025, hidden_size, dtype=torch.float16, device=device)
    position_table = torch.randn(2048, hidden_size, dtype=torch.float16, device=device)
    position_alpha = torch.tensor([0.75], dtype=torch.float16, device=device)
    fused_hidden, fused_offsets = embed_decode_fused(
        tokens,
        lengths,
        pool_rows,
        phone_counts,
        audio_embedding,
        position_table,
        position_alpha,
        max_row=max_row,
        req_stride=req_stride,
        launch_pdl=use_pdl,
    )
    clamped = pool_rows.clamp_max(max_row)
    expected_offsets = clamped * req_stride
    expected_pos = (lengths - 1 - phone_counts[clamped]).clamp(0, 2047)
    expected_hidden = (
        audio_embedding[tokens] + position_alpha * position_table[expected_pos]
    )
    assert torch.equal(fused_offsets, expected_offsets)
    torch.testing.assert_close(fused_hidden, expected_hidden, rtol=2e-3, atol=1e-3)

    residual = torch.randn(rows, hidden_size, dtype=torch.float16, device=device)
    attended = torch.randn(rows, hidden_size, dtype=torch.float16, device=device)
    out_linear = nn.Linear(hidden_size, hidden_size, device=device, dtype=torch.float16)
    up_linear = nn.Linear(
        hidden_size, intermediate_size, device=device, dtype=torch.float16
    )
    down_linear = nn.Linear(
        intermediate_size, hidden_size, device=device, dtype=torch.float16
    )
    norm1 = nn.LayerNorm(hidden_size, device=device, dtype=torch.float16)
    norm2 = nn.LayerNorm(hidden_size, device=device, dtype=torch.float16)
    out_partials = torch.empty(
        (SPLITK_OUT_SPLITS, rows, hidden_size), dtype=torch.float32, device=device
    )
    down_partials = torch.empty(
        (SPLITK_DOWN_SPLITS, rows, hidden_size), dtype=torch.float32, device=device
    )
    with torch.no_grad():
        h1 = splitk_residual_norm(
            residual,
            attended,
            out_linear,
            norm1,
            out_partials,
            splits=SPLITK_OUT_SPLITS,
            launch_pdl=use_pdl,
        )
        act = batched_decode_projection(h1, up_linear, relu=True, launch_pdl=use_pdl)
        h2 = splitk_residual_norm(
            h1,
            act,
            down_linear,
            norm2,
            down_partials,
            splits=SPLITK_DOWN_SPLITS,
            launch_pdl=use_pdl,
        )
        ref_h1 = norm1((residual + out_linear(attended)).half())
        ref_act = torch.relu(up_linear(ref_h1))
        ref_h2 = norm2((ref_h1 + down_linear(ref_act)).half())
    assert (h1 - ref_h1).abs().max().item() <= 1e-2
    assert (act - ref_act).abs().max().item() <= 2e-2
    assert (h2 - ref_h2).abs().max().item() <= 1e-2


@pytest.mark.parametrize(
    ("membership", "limits", "limited"),
    [
        ("0::/pod/server\n", {"pod/server/cpu.max": "max 100000"}, None),
        (
            "0::/pod/server\n",
            {"pod/server/cpu.max": "max 100000", "pod/cpu.max": "800000 100000"},
            "pod/cpu.max",
        ),
        ("0::/\n", {"cpu.max": "400000 100000"}, "cpu.max"),
        (
            "4:cpu,cpuacct:/docker/server\n0::/\n",
            {"cpu,cpuacct/docker/server/cpu.cfs_quota_us": "-1"},
            None,
        ),
        (
            "4:cpu,cpuacct:/docker/server\n",
            {"cpu,cpuacct/docker/server/cpu.cfs_quota_us": "200000"},
            "cpu,cpuacct/docker/server/cpu.cfs_quota_us",
        ),
    ],
)
def test_cpu_quota_file_finds_a_quota_on_the_cgroup_or_an_ancestor(
    tmp_path: Path, membership: str, limits: dict[str, str], limited: str | None
) -> None:
    """Idle spin processes count against a CFS quota, so any limit up the hierarchy must refuse keep_cpus_awake."""
    for relative_path, limit in limits.items():
        (tmp_path / relative_path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative_path).write_text(limit + "\n")
    expected = tmp_path / limited if limited is not None else None
    assert stages.cpu_quota_file(membership, tmp_path) == expected


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="SCHED_IDLE is Linux only"
)
def test_idle_spin_process_exits_once_its_stage_process_is_gone() -> None:
    """A spin process whose stage process has gone must stop rather than keep its CPU busy."""
    spinner = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-c",
            stages.IDLE_SPIN_PROGRAM,
            str(min(os.sched_getaffinity(0))),
            str(os.getppid()),
        ]
    )
    assert spinner.wait(timeout=30) == 0
