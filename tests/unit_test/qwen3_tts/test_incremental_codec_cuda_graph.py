# SPDX-License-Identifier: Apache-2.0

import gc
import threading
import weakref
from asyncio import CancelledError
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Protocol
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.qwen3_tts import incremental_codec_cuda_graph, streaming_vocoder
from sglang_omni.models.qwen3_tts.incremental_codec import Qwen3TTSIncrementalCodecState
from sglang_omni.models.qwen3_tts.incremental_codec_cuda_graph import (
    CaptureResourceSet,
    IncrementalCodecGraphKey,
    IncrementalCodecGraphPool,
    Qwen3TTSIncrementalCodecCudaGraphRunner,
    split_frames_by_width,
)
from sglang_omni.models.qwen3_tts.streaming_vocoder import (
    IncrementalDecodeBatch,
    IncrementalDecodePlan,
    Qwen3TTSStreamingVocoderScheduler,
)
from sglang_omni.platforms.device_graph import DeviceGraphPool, batch_capture
from tests.unit_test.fixtures.accelerator import require_device_streams


class FakeGraph:
    def __init__(self) -> None:
        self.replays = 0
        self.resets = 0

    def replay(self) -> None:
        self.replays += 1

    def reset(self) -> None:
        self.resets += 1


class FailingGraph:
    def __init__(self) -> None:
        self.resets = 0

    def replay(self) -> None:
        raise RuntimeError("injected replay failure")

    def reset(self) -> None:
        self.resets += 1


def make_state(
    rows: int,
    *,
    offset: int = 0,
    device: torch.device | str = "cpu",
) -> Qwen3TTSIncrementalCodecState:
    positions = torch.arange(offset, offset + rows, dtype=torch.long, device=device)
    return Qwen3TTSIncrementalCodecState(
        transformer_context_length=2,
        frame_positions=positions,
        transformer_keys={
            0: torch.arange(rows * 2, dtype=torch.float32, device=device).view(
                rows, 1, 2, 1
            )
            + offset
        },
        transformer_values={
            0: torch.arange(rows * 2, dtype=torch.float32, device=device).view(
                rows, 1, 2, 1
            )
            + offset
            + 10
        },
        conv_histories={
            "conv": torch.arange(rows * 2, dtype=torch.float32, device=device).view(
                rows, 1, 2
            )
            + offset
            + 20
        },
        transconv_overlaps={
            "up": torch.arange(rows, dtype=torch.float32, device=device).view(
                rows, 1, 1
            )
            + offset
            + 30
        },
    )


def async_incremental_scheduler(
    device: torch.device,
) -> Qwen3TTSStreamingVocoderScheduler:
    device_module = torch.get_device_module(device)
    scheduler = Qwen3TTSStreamingVocoderScheduler.__new__(
        Qwen3TTSStreamingVocoderScheduler
    )
    scheduler.device = device
    scheduler.device_module = device_module
    scheduler.cuda_decode_failed = False
    scheduler.deterministic_inference = False
    scheduler.samples_per_frame = 1
    scheduler.pinned_staging_disabled = True
    scheduler.decode_staging = threading.local()
    scheduler.decode_stream = device_module.Stream(device=device)
    scheduler.followup_decode_stream = device_module.Stream(device=device)
    scheduler.followup_decode_streams = (scheduler.followup_decode_stream,)
    scheduler.initial_window_decode_graphs = None
    scheduler.worker_ctx = SimpleNamespace(graphs=None)
    return scheduler


def test_incremental_codec_graph_rejects_unknown_mode() -> None:
    with pytest.raises(
        ValueError, match="mode must be 'cold', 'warm', 'window' or 'tail'"
    ):
        Qwen3TTSIncrementalCodecCudaGraphRunner(
            SimpleNamespace(),
            device=torch.device("cpu"),
            dtype=torch.float32,
            num_quantizers=2,
            mode="unknown",
            fresh_frames=(8,),
            enabled=False,
            arena=SimpleNamespace(scratch_slot=0),
            graph_pool=IncrementalCodecGraphPool(stream_priority=0),
        )


class FakeArena:
    scratch_slot = 64

    def stage_index(self, slots):
        return torch.tensor(list(slots), dtype=torch.long)


def make_runner(
    graph_pool: IncrementalCodecGraphPool | None = None, **kwargs
) -> Qwen3TTSIncrementalCodecCudaGraphRunner:
    runner = Qwen3TTSIncrementalCodecCudaGraphRunner(
        SimpleNamespace(),
        device=torch.device("cpu"),
        dtype=torch.float32,
        num_quantizers=2,
        mode="warm",
        fresh_frames=(8,),
        enabled=False,
        arena=FakeArena(),
        graph_pool=graph_pool or IncrementalCodecGraphPool(stream_priority=0),
        **kwargs,
    )
    runner.enabled = True
    return runner


class DeviceSynchronizer(Protocol):
    def __call__(self, device: torch.device) -> None: ...


def no_op_synchronize(device: torch.device) -> None:
    """The DeviceSynchronizer a stand-in installs when a test injects no failure.
    It takes the device the contract passes and has nothing to wait for."""


def fail_synchronize(device: torch.device) -> None:
    raise RuntimeError("injected synchronize failure")


def stub_device_runtime(
    monkeypatch: pytest.MonkeyPatch,
    runner: Qwen3TTSIncrementalCodecCudaGraphRunner,
    *,
    synchronize: DeviceSynchronizer = no_op_synchronize,
) -> None:
    """Give a CPU runner the capture and teardown paths of a device that has streams."""
    monkeypatch.setattr(
        runner,
        "device_module",
        SimpleNamespace(
            synchronize=synchronize,
            empty_cache=lambda: None,
            mem_get_info=lambda device: (1 << 40, 1 << 40),
            memory_allocated=lambda device: 0,
            memory_reserved=lambda device: 0,
            Stream=lambda device, priority: SimpleNamespace(),
        ),
    )
    monkeypatch.setattr(
        runner, "graph_backend", SimpleNamespace(graph_pool_handle=SimpleNamespace)
    )
    monkeypatch.setattr(
        incremental_codec_cuda_graph,
        "has_device_streams",
        lambda device: True,
    )
    monkeypatch.setattr(incremental_codec_cuda_graph, "device_guard", nullcontext)


def make_entry(bucket: int, graph=None) -> SimpleNamespace:
    return SimpleNamespace(
        graph=graph or FakeGraph(),
        static_codes=torch.full((bucket, 2, 8), -1, dtype=torch.long),
        static_index=torch.full((bucket,), -1, dtype=torch.long),
        waveform=torch.arange(bucket * 32, dtype=torch.float32).view(bucket, 1, 32),
        static_valid_frames=None,
    )


def test_incremental_codec_graph_stages_padding_and_returns_borrowed_views() -> None:
    runner = make_runner(batch_sizes=(1, 4))
    entry = make_entry(4)
    runner.graphs[IncrementalCodecGraphKey(fresh_frames=8, batch_bucket=4)] = entry
    codes = torch.arange(3 * 2 * 8, dtype=torch.long).view(3, 2, 8)

    waveform = runner.decode_slots(codes, [5, 6, 7])

    assert waveform is not None
    assert entry.graph.replays == 1
    assert torch.equal(entry.static_codes[:3], codes)
    assert torch.equal(entry.static_codes[3], torch.zeros((2, 8), dtype=torch.long))
    # note (luojiaxuan): padded rows read and write the arena's scratch row.
    assert entry.static_index.tolist() == [5, 6, 7, FakeArena.scratch_slot]
    assert waveform.shape == (3, 1, 32)
    assert (
        waveform.untyped_storage().data_ptr()
        == entry.waveform.untyped_storage().data_ptr()
    )


def test_incremental_codec_graph_uses_smallest_available_bucket() -> None:
    runner = make_runner(batch_sizes=(1, 2, 4, 8))
    graphs = {
        IncrementalCodecGraphKey(8, bucket): make_entry(bucket) for bucket in (2, 4, 8)
    }
    runner.graphs = graphs

    assert (
        runner.decode_slots(torch.zeros(3, 2, 8, dtype=torch.long), [0, 1, 2])
        is not None
    )
    assert graphs[IncrementalCodecGraphKey(8, 2)].graph.replays == 0
    assert graphs[IncrementalCodecGraphKey(8, 4)].graph.replays == 1
    assert graphs[IncrementalCodecGraphKey(8, 8)].graph.replays == 0


def test_incremental_codec_graph_misses_uncaptured_frame_count() -> None:
    runner = make_runner(batch_sizes=(1, 2, 4))
    runner.graphs[IncrementalCodecGraphKey(8, 1)] = make_entry(1)

    assert runner.decode_slots(torch.zeros(1, 2, 3, dtype=torch.long), [0]) is None
    assert runner.stats()["runtime"]["fallback_counts"] == {
        "uncaptured_fresh_frames": 1
    }


@pytest.mark.parametrize(
    ("total", "widths", "expected"),
    [
        (7, (1, 2, 4), (4, 2, 1)),
        (8, (1, 2, 4), (4, 4)),
        (4, (1, 2, 4), (4,)),
        (37, (1, 2, 4, 8, 16, 32), (32, 4, 1)),
        (5, (2, 4), None),
        (3, (4,), None),
        (0, (1, 2), ()),
    ],
)
def test_split_frames_by_width_takes_the_largest_width_first(
    total: int, widths: tuple[int, ...], expected: tuple[int, ...] | None
) -> None:
    assert split_frames_by_width(total, widths) == expected


def test_incremental_codec_graph_splits_frames_by_captured_widths_only() -> None:
    runner = make_runner(batch_sizes=(1, 4))
    runner.graphs = {
        IncrementalCodecGraphKey(8, 1): make_entry(1),
        IncrementalCodecGraphKey(8, 4): make_entry(4),
        IncrementalCodecGraphKey(4, 1): make_entry(1),
        IncrementalCodecGraphKey(4, 4): make_entry(4),
    }

    assert runner.split_frames(20) == (8, 8, 4)
    assert runner.split_frames(8) == (8,)
    assert runner.split_frames(6) is None
    assert runner.largest_batch_bucket() == 4

    runner.enabled = False
    assert runner.split_frames(8) is None
    assert runner.largest_batch_bucket() == 0


def test_incremental_codec_graph_replay_failure_disables_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = make_runner(batch_sizes=(1,))
    key = IncrementalCodecGraphKey(8, 1)
    graph = FailingGraph()
    runner.graphs[key] = make_entry(1, graph=graph)
    stub_device_runtime(monkeypatch, runner)

    with pytest.raises(RuntimeError, match="injected replay failure"):
        runner.decode_slots(torch.zeros(1, 2, 8, dtype=torch.long), [0])

    stats = runner.stats()
    assert stats["enabled"] is False
    assert stats["runtime"]["replay_failures"] == 1
    assert stats["disable_reason"].startswith("runtime_replay_failed")
    assert runner.available_batch_sizes(8) == ()
    assert graph.resets == 1
    assert key not in runner.graphs


@pytest.mark.parametrize(
    ("synchronize", "expected_resets"),
    [(no_op_synchronize, 1), (fail_synchronize, 0)],
)
def test_incremental_codec_replay_failure_stops_every_runner_on_its_pool(
    monkeypatch: pytest.MonkeyPatch,
    synchronize: DeviceSynchronizer,
    expected_resets: int,
) -> None:
    """A failed replay freed the capture stream's cuBLAS workspace while the runners
    sharing that stream kept replaying, and their next replay hit an illegal address."""
    graph_pool = IncrementalCodecGraphPool(stream_priority=0)
    key = IncrementalCodecGraphKey(8, 1)
    failing_runner = make_runner(graph_pool, batch_sizes=(1,))
    failing_graph = FailingGraph()
    failing_runner.graphs[key] = make_entry(1, graph=failing_graph)
    sibling_runner = make_runner(graph_pool, batch_sizes=(1,))
    sibling_graph = FakeGraph()
    sibling_runner.graphs[key] = make_entry(1, graph=sibling_graph)
    other_pool_runner = make_runner(batch_sizes=(1,))
    other_pool_runner.graphs[key] = make_entry(1)
    stub_device_runtime(monkeypatch, failing_runner, synchronize=synchronize)
    codes = torch.zeros(1, 2, 8, dtype=torch.long)

    with pytest.raises(RuntimeError, match="injected replay failure"):
        failing_runner.decode_slots(codes, [0])

    assert sibling_runner.decode_slots(codes, [0]) is None
    assert sibling_graph.replays == 0
    assert sibling_runner.stats()["disable_reason"].startswith("runtime_replay_failed")
    assert failing_graph.resets == expected_resets
    assert sibling_graph.resets == expected_resets
    assert other_pool_runner.decode_slots(codes, [0]) is not None


def make_capture_runner(
    monkeypatch: pytest.MonkeyPatch,
    captures: list[tuple[bool, bool]],
    batch_sizes: tuple[int, ...] = (1,),
    graph_pool: IncrementalCodecGraphPool | None = None,
) -> Qwen3TTSIncrementalCodecCudaGraphRunner:
    runner = make_runner(graph_pool, batch_sizes=batch_sizes)
    runner.configured = True
    runner.enabled = False
    stub_device_runtime(monkeypatch, runner)
    runner.device_module.Stream = Mock()
    runner.device_module.current_stream = Mock()
    runner.device_module.device = nullcontext
    runner.device_module.stream = nullcontext
    runner.arena = Mock(scratch_slot=64)
    runner.decoder.decode = Mock(return_value=torch.zeros(1))

    def capture(
        *,
        pool: DeviceGraphPool,
        stream: torch.Stream,
        thread_local_errors: bool,
        reclaim_memory: bool = True,
    ) -> nullcontext[FakeGraph]:
        assert thread_local_errors
        assert pool is runner.graph_pool.handle
        assert stream is runner.graph_pool.capture_stream
        captures.append((gc.isenabled(), reclaim_memory))
        return nullcontext(FakeGraph())

    runner.graph_backend.capture = capture
    return runner


def make_device_capture_runner(
    monkeypatch: pytest.MonkeyPatch, captures: list[tuple[bool, bool]], *, cuda: bool
) -> Qwen3TTSIncrementalCodecCudaGraphRunner:
    """Exercise the accelerator stream path without allocating device memory."""
    runner = make_capture_runner(monkeypatch, captures, batch_sizes=(1, 2))
    runner.device = torch.device("meta")
    monkeypatch.setattr(torch, "get_device_module", lambda device: runner.device_module)
    monkeypatch.setattr(
        incremental_codec_cuda_graph,
        "current_platform",
        SimpleNamespace(is_cuda=lambda: cuda),
    )
    return runner


def assert_capture_stream_handoff(
    runner: Qwen3TTSIncrementalCodecCudaGraphRunner,
) -> None:
    caller_stream = runner.device_module.current_stream.return_value
    capture_stream = runner.device_module.Stream.return_value
    capture_stream.wait_stream.assert_called_once_with(caller_stream)
    caller_stream.wait_stream.assert_called_once_with(capture_stream)


def test_incremental_codec_warmup_releases_states_between_sync_and_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keeping warmup states through the allocator flush leaves their blocks unavailable to capture."""
    runner = make_device_capture_runner(monkeypatch, [], cuda=True)
    runner.WARMUP_ITERATIONS = 2
    states: list[weakref.ReferenceType[torch.Tensor]] = []
    live_counts: list[int] = []

    def gather(index: torch.Tensor) -> torch.Tensor:
        state = index.clone()
        states.append(weakref.ref(state))
        return state

    def record_live_states() -> None:
        live_counts.append(sum(state() is not None for state in states))

    runner.arena.gather_by_index = gather
    runner.decoder.decode = lambda codes, state, compiled: codes
    runner.device_module.Stream.return_value.synchronize = record_live_states
    runner.device_module.empty_cache = record_live_states
    runner.capture()

    assert runner.enabled
    assert live_counts[:2] == [2, 0]


@pytest.mark.parametrize("cuda", [True, False])
def test_incremental_codec_capture_flushes_before_each_headroom_check(
    monkeypatch: pytest.MonkeyPatch, cuda: bool
) -> None:
    captures: list[tuple[bool, bool]] = []
    runner = make_device_capture_runner(monkeypatch, captures, cuda=cuda)
    events = Mock()
    runner.device_module.Stream.return_value.synchronize = events.synchronize
    runner.device_module.empty_cache = events.empty_cache
    events.capture.side_effect = runner.graph_backend.capture
    runner.graph_backend.capture = events.capture
    events.collect.side_effect = gc.collect
    monkeypatch.setattr(gc, "collect", events.collect)
    events.mem_get_info.side_effect = runner.device_module.mem_get_info
    runner.device_module.mem_get_info = events.mem_get_info

    was_enabled = gc.isenabled()
    runner.capture()

    assert gc.isenabled() == was_enabled
    expected = (False, False) if cuda else (was_enabled, True)
    assert captures == [expected, expected]
    assert set(runner.available_batch_sizes(8)) == {1, 2}
    assert_capture_stream_handoff(runner)

    operations = [event[0] for event in events.mock_calls]
    entry = ["collect", "mem_get_info"] if was_enabled or not cuda else ["mem_get_info"]
    assert operations[: len(entry)] == entry
    expected_collections = (2 if was_enabled else 0) if cuda else 1
    assert events.collect.call_count == expected_collections
    warmup = ["synchronize", "empty_cache"] if cuda else ["synchronize"]
    after_capture = ["synchronize", "empty_cache", "mem_get_info"]
    for index in (i for i, name in enumerate(operations) if name == "capture"):
        assert operations[index - len(warmup) : index] == warmup
        assert operations[index + 1 : index + 1 + len(after_capture)] == after_capture


@pytest.mark.parametrize("fail_before_capture", [True, False])
def test_incremental_codec_headroom_failure_restores_gc_and_publishes_no_graphs(
    monkeypatch: pytest.MonkeyPatch, fail_before_capture: bool
) -> None:
    captures: list[tuple[bool, bool]] = []
    runner = make_device_capture_runner(monkeypatch, captures, cuda=True)
    low_memory = (2 << 30, 8 << 30)
    runner.device_module.mem_get_info = Mock(
        side_effect=(
            [low_memory] if fail_before_capture else [(4 << 30, 8 << 30), low_memory]
        )
    )
    was_enabled = gc.isenabled()
    runner.capture()

    assert gc.isenabled() == was_enabled
    assert not runner.enabled
    assert "headroom" in runner.disable_reason
    assert not runner.graphs
    if fail_before_capture:
        runner.device_module.Stream.assert_not_called()
        assert runner.graph_pool.handle is None
        assert not captures
    else:
        assert captures == [(False, False)]
        assert_capture_stream_handoff(runner)


def test_incremental_codec_capture_failure_stops_every_runner_on_its_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed capture freed the cuBLAS workspace the runners already captured on its
    stream read, and left them replaying with it while later runners captured there."""
    graph_pool = IncrementalCodecGraphPool(stream_priority=-1)
    captures: list[tuple[bool, bool]] = []
    captured_runner, failing_runner, later_runner = (
        make_capture_runner(monkeypatch, captures, graph_pool=graph_pool)
        for _ in range(3)
    )
    failing_runner.graph_backend.capture = Mock(
        side_effect=RuntimeError("injected capture failure")
    )

    captured_runner.capture()
    assert captured_runner.enabled is True
    captured_graph = captured_runner.graphs[IncrementalCodecGraphKey(8, 1)].graph
    first_stream = graph_pool.capture_stream
    first_pool = graph_pool.handle
    failing_runner.capture()
    later_runner.capture()

    captured_runner.device_module.Stream.assert_called_once_with(
        device=captured_runner.device, priority=-1
    )
    failed_capture = failing_runner.graph_backend.capture.call_args.kwargs
    assert failed_capture["stream"] is first_stream
    assert failed_capture["pool"] is first_pool
    assert captured_graph.resets == 1
    for runner in (captured_runner, failing_runner, later_runner):
        assert runner.enabled is False
        assert runner.graphs == {}
        assert runner.stats()["disable_reason"].startswith("capture_failed")


def test_incremental_codec_capture_rollback_retains_unsynchronized_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = make_runner()
    key = IncrementalCodecGraphKey(8, 1)
    temporary = {key: SimpleNamespace()}
    pool = (1, 2)
    capture_stream = Mock()
    runner.graph_pool.handle = pool
    runner.graph_pool.capture_stream = capture_stream

    stub_device_runtime(monkeypatch, runner, synchronize=fail_synchronize)

    runner.rollback_capture(temporary, reason="injected failure")

    assert temporary
    assert runner.stats()["retained_capture_resource_sets"] == 1
    retained = runner.retained_capture_resources[0]
    assert retained.keepalives == [temporary]
    assert retained.pool is pool
    assert retained.stream is capture_stream


def test_incremental_codec_capture_rollback_resets_temporary_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = make_runner()
    graph = FakeGraph()
    key = IncrementalCodecGraphKey(8, 1)
    temporary = {key: SimpleNamespace(graph=graph)}

    stub_device_runtime(monkeypatch, runner)

    runner.rollback_capture(temporary, reason="injected failure")

    assert graph.resets == 1
    assert temporary == {}


@pytest.mark.parametrize("cancel_last", [False, True])
def test_incremental_codec_warmup_shares_one_gc_guard(
    monkeypatch: pytest.MonkeyPatch, cancel_last: bool
) -> None:
    """Warmup shares one GC guard across runners, restores GC on cancellation and skips completed captures."""
    captures: list[tuple[bool, bool]] = []
    runners = [make_capture_runner(monkeypatch, captures) for _ in range(5)]
    guard = Mock(wraps=streaming_vocoder.freeze_gc_for_capture)
    monkeypatch.setattr(streaming_vocoder, "freeze_gc_for_capture", guard)
    collect = Mock(wraps=gc.collect)
    monkeypatch.setattr(gc, "collect", collect)
    platform = SimpleNamespace(is_cuda=lambda: True)
    for module in (streaming_vocoder, incremental_codec_cuda_graph):
        monkeypatch.setattr(module, "current_platform", platform)

    scheduler = Qwen3TTSStreamingVocoderScheduler.__new__(
        Qwen3TTSStreamingVocoderScheduler
    )
    scheduler.async_decode = True
    scheduler.initial_decode_graphs = Mock()
    scheduler.followup_graph_holders = ()
    scheduler.decodes_whole_requests = False
    scheduler.full_decode_graphs = Mock()
    scheduler.followup_incremental_graph_holders = tuple(runners[:2])
    scheduler.initial_incremental_decode_graphs = runners[2]
    scheduler.initial_window_decode_graphs = runners[3]
    scheduler.initial_tail_decode_graphs = runners[4]

    was_enabled = gc.isenabled()
    if cancel_last:
        # note (swsqy): ordinary capture errors trigger rollback. Cancellation must also unwind the shared GC guard.
        runners[-1].device_module.mem_get_info = Mock(
            side_effect=[(4 << 30, 8 << 30), CancelledError]
        )
        with pytest.raises(CancelledError):
            scheduler.warmup_now()
    else:
        scheduler.warmup_now()
        assert all(runner.enabled for runner in runners)
        assert gc.isenabled() == was_enabled
        scheduler.warmup_now()
    assert gc.isenabled() == was_enabled
    guard.assert_called_once_with()
    assert collect.call_count == (2 if was_enabled else 0)
    assert captures == [(False, False)] * len(runners)


@pytest.mark.parametrize(
    ("decodes_whole_requests", "windows_captured", "serves_whole_requests"),
    [(False, True, False), (True, True, True), (True, False, False)],
)
def test_incremental_codec_graphs_capture_during_vocoder_warmup(
    decodes_whole_requests: bool, windows_captured: bool, serves_whole_requests: bool
) -> None:
    """A server whose window graphs failed to capture decodes whole requests on its whole-utterance graphs and batch wait."""
    captures: list[str] = []

    def graph_holder(name: str, enabled: bool = True) -> SimpleNamespace:
        return SimpleNamespace(
            capture=lambda: captures.append(name),
            configured=True,
            capture_complete=False,
            enabled=enabled,
        )

    scheduler = Qwen3TTSStreamingVocoderScheduler.__new__(
        Qwen3TTSStreamingVocoderScheduler
    )
    scheduler.async_decode = True
    scheduler.decodes_whole_requests = decodes_whole_requests
    scheduler.max_batch_wait_s = 0.002
    scheduler.initial_decode_graphs = graph_holder("whole-sequence-initial")
    scheduler.followup_graph_holders = (graph_holder("whole-sequence-followup"),)
    scheduler.initial_incremental_decode_graphs = graph_holder("cold")
    scheduler.initial_window_decode_graphs = graph_holder("window", windows_captured)
    scheduler.initial_tail_decode_graphs = graph_holder("tail")
    scheduler.followup_incremental_graph_holders = (graph_holder("warm"),)
    scheduler.full_decode_graphs = graph_holder("full-decode")

    scheduler.warmup_now()

    assert captures == [
        "whole-sequence-initial",
        "whole-sequence-followup",
        "warm",
        "cold",
        "window",
        "tail",
        *([] if serves_whole_requests else ["full-decode"]),
    ]
    assert scheduler.decodes_whole_requests is serves_whole_requests
    assert scheduler.max_batch_wait_s == (0.0 if serves_whole_requests else 0.002)


@pytest.mark.accelerator
def test_incremental_codec_warmup_traces_a_compiled_shape_on_its_own_tensors() -> None:
    device = require_device_streams()
    traces: list[tuple] = []
    decodes: list[tuple] = []

    class Decoder:
        def precompile(self, codes, state):
            traces.append(
                (
                    codes,
                    state,
                    torch.is_inference_mode_enabled(),
                    torch.is_grad_enabled(),
                )
            )

        def decode(self, codes, state, *, compiled=False):
            decodes.append((codes, state, compiled))
            return torch.zeros(1, 1, 4, device=device)

    class Arena:
        scratch_slot = 3

        def gather_by_index(self, index):
            return SimpleNamespace(
                index=index,
                frame_positions=torch.zeros(int(index.shape[0]), device=device),
            )

    def runner(compile_fresh_frames):
        return Qwen3TTSIncrementalCodecCudaGraphRunner(
            Decoder(),
            device=device,
            dtype=torch.float32,
            num_quantizers=2,
            mode="cold",
            fresh_frames=(4,),
            batch_sizes=(1,),
            compile_fresh_frames=compile_fresh_frames,
            arena=Arena(),
            graph_pool=IncrementalCodecGraphPool(stream_priority=0),
            enabled=False,
        )

    static_codes = torch.zeros(1, 2, 4, dtype=torch.long, device=device)
    static_index = torch.full((1,), Arena.scratch_slot, dtype=torch.long, device=device)

    def warmup(codec_runner: Qwen3TTSIncrementalCodecCudaGraphRunner) -> None:
        with batch_capture(codec_runner.graph_backend, device=device) as capture_batch:
            resources = CaptureResourceSet(
                pool=capture_batch.pool,
                stream=capture_batch.stream,
                keepalives=[static_codes],
            )
            codec_runner.warmup_capture_shape(
                static_codes,
                None,
                static_index,
                resources,
                compiled=4 in codec_runner.compile_fresh_frames,
            )
            assert resources.keepalives == [static_codes]

    warmup(runner((4,)))
    assert len(traces) == 1
    codes, state, inference, grad = traces[0]
    assert codes is static_codes
    assert state.frame_positions.is_inference()
    assert state.index is static_index
    assert inference is True and grad is False
    assert decodes and all(entry[2] for entry in decodes)
    assert all(
        entry[0] is static_codes and entry[1].index is static_index for entry in decodes
    )

    traces.clear()
    decodes.clear()
    warmup(runner(()))

    assert traces == []
    assert decodes and not any(entry[2] for entry in decodes)


@pytest.mark.accelerator
def test_incremental_codec_launch_uses_graph_state_and_waveform() -> None:
    device = require_device_streams()
    scheduler = async_incremental_scheduler(device)

    graph_waveform = torch.tensor([[[10.0, 11.0]]], device=device)

    class GraphRunner:
        calls = 0

        def available_batch_sizes(self, fresh_frames):
            return (1,) if fresh_frames == 2 else ()

        def decode_slots(self, codes, slots):
            self.calls += 1
            assert codes.shape == (1, 2, 2)
            assert list(slots) == [0]
            return graph_waveform

    class EagerDecoder:
        calls = 0

        def decode(self, codes, state):
            self.calls += 1
            raise AssertionError("eager decoder must not run on a graph hit")

    graph_runner = GraphRunner()
    eager_decoder = EagerDecoder()
    scatters = []
    arena = SimpleNamespace(
        scatter=lambda slots, state: scatters.append((slots, state)),
        gather=lambda slots: (_ for _ in ()).throw(
            AssertionError("no gather on a hit")
        ),
    )
    scheduler.initial_incremental_decode_graphs = None
    scheduler.followup_incremental_graph_holders = (graph_runner,)
    scheduler.worker_ctx.incremental_graphs = graph_runner
    plan = IncrementalDecodePlan(
        decoder_input=torch.tensor([[[1, 2], [3, 4]]], device=device),
        slot=0,
        fresh_frames=2,
        reference_trim_frames=0,
        generated_frames=2,
        emitted_generated_frames=0,
    )
    batch = IncrementalDecodeBatch(decoder=eager_decoder, arena=arena, slots=[0])

    # note (0xtoward): Make followup_decode_stream wait on default-stream H2D copy of decoder_input before reading codes.
    scheduler.followup_decode_stream.wait_stream(
        torch.get_device_module(device).current_stream(device)
    )
    handle = scheduler.launch_decode_plans(
        [plan],
        stream=scheduler.followup_decode_stream,
        incremental=batch,
    )
    deltas = handle.resolve()

    assert graph_runner.calls == 1
    assert eager_decoder.calls == 0
    assert batch.cohort_state is None, "the graph reads and writes the arena itself"
    assert scatters == []
    assert len(deltas) == 1
    assert deltas[0].tolist() == [10.0, 11.0]


@pytest.mark.accelerator
def test_incremental_codec_launch_falls_back_to_eager_on_graph_miss() -> None:
    device = require_device_streams()
    scheduler = async_incremental_scheduler(device)

    cohort_state = make_state(1, offset=5, device=device)
    eager_waveform = torch.tensor([[[20.0, 21.0]]], device=device)

    class GraphRunner:
        calls = 0

        def available_batch_sizes(self, fresh_frames):
            return ()

        def decode_slots(self, codes, slots):
            self.calls += 1
            assert codes.shape == (1, 2, 2)
            assert list(slots) == [0]
            return None

    class EagerDecoder:
        calls = 0

        def decode(self, codes, state):
            self.calls += 1
            assert codes.shape == (1, 2, 2)
            assert state is cohort_state
            state.frame_positions = state.frame_positions + 2
            return eager_waveform

    graph_runner = GraphRunner()
    eager_decoder = EagerDecoder()
    scatters = []
    arena = SimpleNamespace(
        scatter=lambda slots, state: scatters.append((slots, state)),
        gather=lambda slots: cohort_state,
    )
    scheduler.initial_incremental_decode_graphs = None
    scheduler.followup_incremental_graph_holders = (graph_runner,)
    scheduler.worker_ctx.incremental_graphs = graph_runner
    plan = IncrementalDecodePlan(
        decoder_input=torch.tensor([[[1, 2], [3, 4]]], device=device),
        slot=0,
        fresh_frames=2,
        reference_trim_frames=0,
        generated_frames=2,
        emitted_generated_frames=0,
    )
    batch = IncrementalDecodeBatch(decoder=eager_decoder, arena=arena, slots=[0])

    # note (0xtoward): Make followup_decode_stream wait on default-stream H2D copy of decoder_input before reading codes.
    scheduler.followup_decode_stream.wait_stream(
        torch.get_device_module(device).current_stream(device)
    )
    handle = scheduler.launch_decode_plans(
        [plan],
        stream=scheduler.followup_decode_stream,
        incremental=batch,
    )
    deltas = handle.resolve()

    assert graph_runner.calls == 1
    assert eager_decoder.calls == 1
    assert batch.cohort_state is cohort_state
    assert cohort_state.frame_positions.tolist() == [7]
    assert scatters == [([0], cohort_state)]
    assert len(deltas) == 1
    assert deltas[0].tolist() == [20.0, 21.0]


def test_incremental_codec_graph_cohort_splits_at_largest_bucket() -> None:
    scheduler = Qwen3TTSStreamingVocoderScheduler.__new__(
        Qwen3TTSStreamingVocoderScheduler
    )
    scheduler.followup_incremental_graph_holders = (
        SimpleNamespace(
            available_batch_sizes=lambda fresh_frames: {8: (4, 2, 1)}.get(
                fresh_frames, ()
            )
        ),
    )

    def plan(slot: int, fresh_frames: int = 8) -> IncrementalDecodePlan:
        return IncrementalDecodePlan(
            decoder_input=torch.zeros(1, 2, fresh_frames, dtype=torch.long),
            slot=slot,
            fresh_frames=fresh_frames,
            reference_trim_frames=0,
            generated_frames=fresh_frames,
            emitted_generated_frames=0,
        )

    group = [(str(index), None, plan(index)) for index in range(10)]
    runner = scheduler.followup_incremental_graph_holders[0]
    split = scheduler.split_incremental_group_for_graph(group, runner=runner)

    assert [len(item) for item in split] == [4, 4, 2]
    assert [entry[0] for subgroup in split for entry in subgroup] == [
        str(index) for index in range(10)
    ]

    terminal = [("terminal", None, plan(11, fresh_frames=3))]
    assert scheduler.split_incremental_group_for_graph(terminal, runner=runner) == [
        terminal
    ]


def test_incremental_codec_warm_graph_uses_standard_batch_bucket_prefix() -> None:
    select = (
        Qwen3TTSStreamingVocoderScheduler.resolve_incremental_warm_graph_batch_sizes
    )

    assert select(max_batch_size=1) == (1,)
    assert select(max_batch_size=3) == (1, 2, 4)
    assert select(max_batch_size=5) == (1, 2, 4, 8)
    assert select(max_batch_size=8) == (1, 2, 4, 8)
    assert select(max_batch_size=16) == (1, 2, 4, 8)
