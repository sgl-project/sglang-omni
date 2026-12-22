# SPDX-License-Identifier: Apache-2.0
"""Each backend records into its own graph type with its own context keywords."""

from __future__ import annotations

import inspect
import runpy
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from textwrap import dedent
from types import SimpleNamespace, TracebackType
from typing import Literal

import pytest
import torch

import sglang_omni.platforms.device_graph as device_graph_module
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import (
    CudaDeviceGraphBackend,
    DeviceGraphBackend,
    NpuDeviceGraphBackend,
    XpuDeviceGraphBackend,
    batch_capture,
    freeze_gc_for_capture,
    npu_graph_capture_stream,
)
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from tests.unit_test.fixtures.accelerator import require_device_streams


def test_graph_backend_import_without_xpu_pool_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(torch.xpu, "_POOL_HANDLE", raising=False)
    module = runpy.run_path(inspect.getfile(CudaDeviceGraphBackend))

    assert module["XpuGraphPoolHandle"] == tuple[int, int]


def recording_module(graph_attr: str) -> SimpleNamespace:
    """A torch.cuda / torch.xpu stand-in that records how graph() was called."""
    calls: list[dict[str, object]] = []

    class Graph:
        pass

    def graph(**kwargs):
        calls.append(kwargs)
        return nullcontext()

    return SimpleNamespace(calls=calls, graph=graph, **{graph_attr: Graph})


def install_npu_internal_format(
    monkeypatch: pytest.MonkeyPatch,
    module: SimpleNamespace,
    *,
    initial: bool = True,
) -> None:
    """Back torch_npu's option getter with a fake torch.npu config/set_option."""

    def set_option(options: dict[str, str]) -> None:
        module.config.allow_internal_format = (
            options["ALLOW_INTERNAL_FORMAT"] == "enable"
        )

    module.config = SimpleNamespace(allow_internal_format=initial)
    module.set_option = set_option
    monkeypatch.setattr(
        device_graph_module,
        "torch_npu",
        SimpleNamespace(
            _C=SimpleNamespace(
                _npu_getOption=lambda name: (
                    b"enable" if module.config.allow_internal_format else b"disable"
                )
            )
        ),
    )


def test_cuda_backend_records_into_a_cuda_graph(monkeypatch) -> None:
    module = recording_module("CUDAGraph")
    monkeypatch.setattr(torch, "cuda", module)
    pool = object()

    with CudaDeviceGraphBackend().capture(
        pool=pool, stream="s", thread_local_errors=True
    ) as graph:
        pass

    assert isinstance(graph, module.CUDAGraph)
    assert module.calls[-1] == {
        "cuda_graph": graph,
        "pool": pool,
        "stream": "s",
        # CUDA scopes a capture failure to the process unless asked otherwise.
        "capture_error_mode": "thread_local",
    }


def test_cuda_backend_asks_for_nothing_it_was_not_given(monkeypatch) -> None:
    module = recording_module("CUDAGraph")
    monkeypatch.setattr(torch, "cuda", module)

    with CudaDeviceGraphBackend().capture() as graph:
        pass

    assert module.calls[-1] == {"cuda_graph": graph}


def test_xpu_backend_records_into_an_xpu_graph_without_error_mode(monkeypatch) -> None:
    """XPU's context declares no capture_error_mode and rejects it as TypeError."""
    module = recording_module("XPUGraph")
    monkeypatch.setattr(torch, "xpu", module)
    pool = object()

    with XpuDeviceGraphBackend().capture(
        pool=pool, stream="s", thread_local_errors=True
    ) as graph:
        pass

    assert isinstance(graph, module.XPUGraph)
    assert module.calls[-1] == {"xpu_graph": graph, "pool": pool, "stream": "s"}


@pytest.mark.parametrize("thread_local_errors", [False, True])
@pytest.mark.parametrize("initial_internal_format", [True, False])
def test_npu_backend_records_into_an_npu_graph(
    monkeypatch: pytest.MonkeyPatch,
    thread_local_errors: bool,
    initial_internal_format: bool,
) -> None:
    module = recording_module("NPUGraph")
    install_npu_internal_format(monkeypatch, module, initial=initial_internal_format)
    monkeypatch.setattr(torch, "npu", module, raising=False)
    pool = object()
    stream = object()
    seen_internal_format: list[bool] = []

    with NpuDeviceGraphBackend().capture(
        pool=pool, stream=stream, thread_local_errors=thread_local_errors
    ) as graph:
        seen_internal_format.append(module.config.allow_internal_format)

    assert isinstance(graph, module.NPUGraph)
    expected = {"npu_graph": graph, "pool": pool, "stream": stream}
    if thread_local_errors:
        expected["capture_error_mode"] = "thread_local"
    assert module.calls == [expected]
    assert seen_internal_format == [False]
    assert module.config.allow_internal_format is initial_internal_format


def test_default_graph_capture_uses_backend_stream() -> None:
    with npu_graph_capture_stream(torch.device("cuda"), None) as stream:
        assert stream is None


@pytest.mark.accelerator
def test_npu_graph_capture_stream_scope() -> None:
    if device_graph_module.torch_npu is None or not torch.npu.is_available():
        pytest.skip("Requires Ascend")
    else:
        pass
    device = torch.device("npu", torch.npu.current_device())
    caller = torch.npu.current_stream(device)
    limits = torch.npu.get_stream_limit(caller)
    cores = limits["vector_core_num"]
    if cores < 2:
        pytest.skip("Requires at least two vector cores")
    else:
        pass
    vector_cores = cores // 2
    with npu_graph_capture_stream(device, vector_cores) as stream:
        assert stream is not None
        assert torch.npu.get_stream_limit(stream) == {
            **limits,
            "vector_core_num": vector_cores,
        }
        assert torch.npu.get_stream_limit(caller) == limits
    assert torch.npu.get_stream_limit(stream) == limits
    with pytest.raises(RuntimeError, match="capture aborted"):
        with npu_graph_capture_stream(device, vector_cores) as interrupted:
            raise RuntimeError("capture aborted")
    assert torch.npu.get_stream_limit(interrupted) == limits
    with pytest.raises(ValueError, match="vector core limit"):
        with npu_graph_capture_stream(device, cores + 1):
            pytest.fail("Invalid vector limit entered capture")


@pytest.mark.parametrize("initial_internal_format", [True, False])
def test_npu_backend_restores_internal_formats_after_a_failed_capture(
    monkeypatch: pytest.MonkeyPatch, initial_internal_format: bool
) -> None:
    module = recording_module("NPUGraph")
    install_npu_internal_format(monkeypatch, module, initial=initial_internal_format)
    monkeypatch.setattr(torch, "npu", module, raising=False)

    with pytest.raises(RuntimeError, match="capture failed"):
        with NpuDeviceGraphBackend().capture(
            pool=None, stream=None, thread_local_errors=False
        ):
            assert module.config.allow_internal_format is False
            raise RuntimeError("capture failed")

    assert module.config.allow_internal_format is initial_internal_format


@pytest.mark.parametrize(
    "backend,graph_keyword,has_capture_error_mode",
    [
        ("cuda", "cuda_graph", True),
        pytest.param(
            "xpu",
            "xpu_graph",
            False,
            marks=pytest.mark.skipif(
                not hasattr(torch.xpu, "graph"),
                reason="This PyTorch build does not provide XPU graph contexts",
            ),
        ),
    ],
)
def test_each_backend_uses_the_keyword_its_torch_context_declares(
    backend: Literal["cuda", "xpu"],
    graph_keyword: str,
    has_capture_error_mode: bool,
) -> None:
    """Verify the real graph context keywords for each available backend."""
    graph_context = torch.cuda.graphs.graph if backend == "cuda" else torch.xpu.graph
    parameters = inspect.signature(graph_context).parameters

    assert graph_keyword in parameters
    assert ("capture_error_mode" in parameters) == has_capture_error_mode


@pytest.mark.parametrize(
    "backend",
    [CudaDeviceGraphBackend(), XpuDeviceGraphBackend(), NpuDeviceGraphBackend()],
)
def test_a_capture_that_raises_still_closes_its_context(backend, monkeypatch) -> None:
    """The graph context must see the body's exception, and must not swallow it."""
    seen: list[tuple] = []

    class Ctx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            seen.append(args)
            return False

    module = recording_module("CUDAGraph")
    module.graph = lambda **kwargs: Ctx()
    module.XPUGraph = module.CUDAGraph
    module.NPUGraph = module.CUDAGraph
    install_npu_internal_format(monkeypatch, module)
    monkeypatch.setattr(torch, "cuda", module)
    monkeypatch.setattr(torch, "xpu", module)
    monkeypatch.setattr(torch, "npu", module, raising=False)

    with pytest.raises(ValueError, match="capture body failed"):
        with backend.capture():
            raise ValueError("capture body failed")

    assert len(seen) == 1
    exc_type, exc_value, traceback = seen[0]
    assert exc_type is ValueError
    assert str(exc_value) == "capture body failed"
    assert traceback is not None


@pytest.mark.parametrize(
    "backend",
    [CudaDeviceGraphBackend(), XpuDeviceGraphBackend(), NpuDeviceGraphBackend()],
)
def test_a_graph_context_that_suppresses_is_honored(backend, monkeypatch) -> None:
    """A context that reports the exception handled leaves the caller running."""

    class Ctx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return True

    module = recording_module("CUDAGraph")
    module.graph = lambda **kwargs: Ctx()
    module.XPUGraph = module.CUDAGraph
    module.NPUGraph = module.CUDAGraph
    install_npu_internal_format(monkeypatch, module)
    monkeypatch.setattr(torch, "cuda", module)
    monkeypatch.setattr(torch, "xpu", module)
    monkeypatch.setattr(torch, "npu", module, raising=False)

    with backend.capture():
        raise ValueError("capture body failed")


@pytest.mark.parametrize(
    "backend, graph_attr, module_name",
    [
        (CudaDeviceGraphBackend(), "CUDAGraph", "cuda"),
        (NpuDeviceGraphBackend(), "NPUGraph", "npu"),
        (XpuDeviceGraphBackend(), "XPUGraph", "xpu"),
    ],
)
def test_each_backend_pools_through_its_own_module(
    backend, graph_attr, module_name, monkeypatch
) -> None:
    """The pool must come from the runtime that records the graph: MUSA records
    through torch.cuda while answering streams from its own module."""
    handle = (7, 11)
    module = recording_module(graph_attr)
    module.graph_pool_handle = lambda: handle
    monkeypatch.setattr(torch, module_name, module, raising=False)

    assert backend.graph_pool_handle() is handle


@pytest.mark.parametrize(
    "backend, graph_attr, module_name",
    [
        (
            ROCMOmniPlatform().get_device_graph_backend(torch.device("cuda", 0)),
            "CUDAGraph",
            "cuda",
        ),
        (NpuDeviceGraphBackend(), "NPUGraph", "npu"),
        (XpuDeviceGraphBackend(), "XPUGraph", "xpu"),
    ],
)
@pytest.mark.parametrize("inference_mode_enabled", [False, True])
def test_backend_opens_the_capture_outside_inference_mode(
    backend: DeviceGraphBackend | None,
    graph_attr: str,
    module_name: str,
    inference_mode_enabled: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capture setup must leave cached tensors mutable outside inference mode."""
    assert backend is not None
    begin_modes: list[bool] = []

    class CaptureContext:
        def __enter__(self) -> None:
            begin_modes.append(torch.is_inference_mode_enabled())
            return None

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_value: BaseException | None,
            traceback: TracebackType | None,
        ) -> bool:
            return False

    module = recording_module(graph_attr)
    module.graph = lambda **kwargs: CaptureContext()
    install_npu_internal_format(monkeypatch, module)
    monkeypatch.setattr(torch, module_name, module, raising=False)

    with torch.inference_mode(inference_mode_enabled):
        with backend.capture():
            body_mode = torch.is_inference_mode_enabled()
        assert torch.is_inference_mode_enabled() is inference_mode_enabled

    assert begin_modes == [False]
    assert body_mode is inference_mode_enabled


@pytest.mark.accelerator
@pytest.mark.parametrize("model_owned_first", [True, False], ids=["model", "engine"])
def test_captures_in_either_mode_leave_later_captures_working(
    model_owned_first: bool,
) -> None:
    """Model-owned runners capture under inference mode and SGLang captures under
    no_grad, in whichever order a stage happens to build them. Neither may leave
    the device unable to open the next capture."""
    device = require_device_streams()
    backend = current_platform.get_device_graph_backend(device)
    assert backend is not None
    static = torch.zeros(8, device=device)
    with torch.inference_mode():
        for _ in range(2):
            static.sin().sum()
            static.cos().sum()

    if model_owned_first:
        modes = [torch.inference_mode(), torch.no_grad()]
    else:
        modes = [torch.no_grad(), torch.inference_mode()]

    outputs = []
    graphs = []
    for mode in modes:
        with mode, backend.capture() as graph:
            outputs.append(static.cos().sum())
        graphs.append(graph)

    static.fill_(0.0)
    for graph in graphs:
        graph.replay()
    torch.get_device_module(device).synchronize(device)

    for output in outputs:
        assert float(output) == pytest.approx(8.0, abs=1e-4)


@pytest.mark.accelerator
def test_a_non_reclaiming_capture_replays_and_leaves_later_captures_working() -> None:
    device = require_device_streams()
    backend = current_platform.get_device_graph_backend(device)
    assert backend is not None
    if not backend.supports_non_reclaiming_capture():
        pytest.skip(f"{device.type} reclaims on every capture")
    else:
        pass
    device_module = torch.get_device_module(device)
    static = torch.zeros(8, device=device)
    pool = backend.graph_pool_handle()
    stream = device_module.Stream(device=device)

    with torch.inference_mode():
        stream.wait_stream(device_module.current_stream(device))
        with device_module.stream(stream):
            for _ in range(2):
                static.cos().sum()
        device_module.current_stream(device).wait_stream(stream)
        entry_stream = device_module.current_stream(device)
        with backend.capture(
            pool=pool, stream=stream, thread_local_errors=True, reclaim_memory=False
        ) as graph:
            assert device_module.current_stream(device) == stream
            replayed = static.cos().sum()
        device_module.synchronize(device)
        assert device_module.current_stream(device) == entry_stream

        static.fill_(1.0)
        graph.replay()
        device_module.synchronize(device)
        eager = static.cos().sum()
        assert float(replayed) == pytest.approx(float(eager), abs=1e-4)

    later = []
    later_graphs = []
    for mode in (torch.inference_mode(), torch.no_grad()):
        with mode, backend.capture() as later_graph:
            later.append(static.cos().sum())
        later_graphs.append(later_graph)
    for later_graph in later_graphs:
        later_graph.replay()
    device_module.synchronize(device)
    for output in later:
        assert float(output) == pytest.approx(float(eager), abs=1e-4)

    with torch.inference_mode(), backend.capture(reclaim_memory=False) as own_stream:
        streamless = static.cos().sum()
    own_stream.replay()
    device_module.synchronize(device)
    assert float(streamless) == pytest.approx(float(eager), abs=1e-4)


def test_freeze_gc_for_capture_preserves_gc_state() -> None:
    """Nested capture scopes must leave GC restoration to the outer scope."""
    script = dedent(
        """
        import gc
        import weakref

        from sglang_omni.platforms.device_graph import freeze_gc_for_capture

        class Cycle:
            pass

        gc.enable()
        gc.collect()
        with freeze_gc_for_capture():
            assert not gc.isenabled()
            cycle = Cycle()
            cycle.ref = cycle
            reference = weakref.ref(cycle)
            del cycle
            with freeze_gc_for_capture():
                assert not gc.isenabled()
                assert reference() is not None
            assert not gc.isenabled()
            assert reference() is not None
        assert gc.isenabled()
        assert reference() is None

        try:
            with freeze_gc_for_capture():
                assert not gc.isenabled()
                raise RuntimeError("capture failed")
        except RuntimeError as error:
            assert str(error) == "capture failed"
        else:
            raise AssertionError("capture exception did not propagate")
        assert gc.isenabled()

        gc.disable()
        with freeze_gc_for_capture():
            assert not gc.isenabled()
            cycle = Cycle()
            cycle.ref = cycle
            reference = weakref.ref(cycle)
            del cycle
        assert not gc.isenabled()
        assert reference() is not None
        gc.collect()
        assert reference() is None
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_freeze_gc_for_capture_preserves_permanent_generation() -> None:
    """Capture must leave previously frozen objects in the permanent generation."""
    script = dedent(
        """
        import gc
        import weakref

        from sglang_omni.platforms.device_graph import freeze_gc_for_capture

        class Cycle:
            pass

        gc.enable()
        gc.collect()
        existing = Cycle()
        existing.ref = existing
        existing_reference = weakref.ref(existing)
        gc.freeze()
        del existing
        with freeze_gc_for_capture():
            assert not gc.isenabled()
            assert existing_reference() is not None
            temporary = Cycle()
            temporary.ref = temporary
            temporary_reference = weakref.ref(temporary)
            del temporary
        assert gc.isenabled()
        gc.collect()
        assert existing_reference() is not None
        assert temporary_reference() is None
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_batch_capture_centralizes_stream_pool_and_explicit_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[object, ...]] = []
    pool_handle = (3, 7)

    class FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_stream(self, other: FakeStream) -> None:
            events.append(("wait_stream", self.name, other.name))

        def synchronize(self) -> None:
            events.append(("sync", self.name))

    caller_stream = FakeStream("caller")
    capture_stream = FakeStream("capture")
    fake_cuda = SimpleNamespace(
        current_stream=lambda device: caller_stream,
        Stream=lambda device: capture_stream,
        device=lambda device: nullcontext(),
        stream=lambda stream: nullcontext(),
        empty_cache=lambda: events.append(("empty_cache",)),
    )
    monkeypatch.setattr(torch, "get_device_module", lambda device: fake_cuda)

    class FakeBackend:
        def graph_pool_handle(self) -> tuple[int, int]:
            events.append(("pool",))
            return pool_handle

        def supports_non_reclaiming_capture(self) -> bool:
            return True

        @contextmanager
        def capture(
            self,
            *,
            pool=None,
            stream=None,
            thread_local_errors: bool = False,
            reclaim_memory: bool = True,
        ):
            events.append(
                ("capture", pool, stream.name, thread_local_errors, reclaim_memory)
            )
            yield SimpleNamespace(replay=lambda: None, reset=lambda: None)

    device = torch.device("cuda", 0)
    with batch_capture(
        FakeBackend(),
        device=device,
        thread_local_errors=True,
        freeze_gc=False,
    ) as batch:
        assert batch.pool == pool_handle
        assert batch.reclaim_memory is False
        batch.flush_allocator()
        with batch.capture():
            pass
        with batch.capture():
            pass
        assert batch.captured_count == 2

    assert events == [
        ("wait_stream", "capture", "caller"),
        ("pool",),
        ("sync", "capture"),
        ("empty_cache",),
        ("capture", pool_handle, "capture", True, False),
        ("capture", pool_handle, "capture", True, False),
        ("wait_stream", "caller", "capture"),
    ]


def test_batch_capture_defaults_to_reclaiming_on_reclaiming_backend_and_allows_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture_reclaim_flags: list[bool] = []

    class FakeStream:
        def wait_stream(self, other: FakeStream) -> None:
            return None

        def synchronize(self) -> None:
            return None

    fake_cuda = SimpleNamespace(
        current_stream=lambda device: FakeStream(),
        Stream=lambda device: FakeStream(),
        device=lambda device: nullcontext(),
        stream=lambda stream: nullcontext(),
        empty_cache=lambda: None,
    )
    monkeypatch.setattr(torch, "get_device_module", lambda device: fake_cuda)

    class ReclaimingBackend:
        def __init__(self, non_reclaiming: bool) -> None:
            self.non_reclaiming = non_reclaiming

        def graph_pool_handle(self) -> tuple[int, int]:
            return (1, 1)

        def supports_non_reclaiming_capture(self) -> bool:
            return self.non_reclaiming

        @contextmanager
        def capture(
            self,
            *,
            pool=None,
            stream=None,
            thread_local_errors: bool = False,
            reclaim_memory: bool = True,
        ):
            capture_reclaim_flags.append(reclaim_memory)
            yield SimpleNamespace(replay=lambda: None, reset=lambda: None)

    with batch_capture(
        ReclaimingBackend(non_reclaiming=False),
        device=torch.device("cuda", 0),
        freeze_gc=False,
    ) as batch:
        assert batch.reclaim_memory is True
        with batch.capture():
            pass

    with batch_capture(
        ReclaimingBackend(non_reclaiming=True),
        device=torch.device("cuda", 0),
        reclaim_memory=True,
        freeze_gc=False,
    ) as batch:
        assert batch.reclaim_memory is True
        with batch.capture():
            pass

    assert capture_reclaim_flags == [True, True]


@pytest.mark.accelerator
def test_batch_capture_replays_multiple_shapes_on_device() -> None:
    device = require_device_streams()
    backend = current_platform.get_device_graph_backend(device)
    assert backend is not None
    device_module = torch.get_device_module(device)
    captured_entries: list[tuple[torch.Tensor, object, torch.Tensor]] = []

    with torch.inference_mode(), freeze_gc_for_capture():
        with batch_capture(
            backend, device=device, thread_local_errors=True
        ) as capture_batch:
            flushed = False
            for index, size in enumerate((16, 8, 4)):
                static_input = torch.zeros(size, device=device)
                for _ in range(3 if index == 0 else 1):
                    static_input.sin().sum()
                if not flushed and not capture_batch.reclaim_memory:
                    capture_batch.flush_allocator()
                    flushed = True
                with capture_batch.capture() as graph:
                    output = static_input.cos().sum()
                captured_entries.append((static_input, graph, output))
        assert capture_batch.captured_count == 3

        for static_input, graph, output in captured_entries:
            static_input.fill_(0.5)
            graph.replay()
            device_module.synchronize(device)
            expected = static_input.cos().sum()
            assert float(output) == pytest.approx(float(expected), abs=1e-4)
