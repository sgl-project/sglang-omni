# SPDX-License-Identifier: Apache-2.0
"""Each backend records into its own graph type with its own context keywords."""

from __future__ import annotations

import inspect
import runpy
from contextlib import nullcontext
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
