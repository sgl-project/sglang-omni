# SPDX-License-Identifier: Apache-2.0
"""Graph capture for the model-owned graph paths, one backend per accelerator.

A model that captures its own graphs asks its platform for the backend instead of
naming torch.cuda. The graph object and the capture context's keywords differ per
accelerator, and SGLang resolves them explicitly for the same reason, so the
choice belongs on the platform rather than in a per-model branch.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from typing import Literal, Protocol, TypedDict

import torch
from torch.cuda import _POOL_HANDLE as CudaGraphPoolHandle

try:
    import torch_npu
except ImportError:
    # note (chaijiacheng888): only NPU stacks install torch_npu; the NPU backend
    # reads its option API lazily, so a non-NPU build can still import this.
    torch_npu = None

try:
    from torch.xpu import _POOL_HANDLE as XpuGraphPoolHandle
except ImportError:
    # note (cocoa): NPU stacks on PyTorch 2.10 do not expose XPU graph types.
    XpuGraphPoolHandle = tuple[int, int]

logger = logging.getLogger(__name__)


class CudaCaptureKwargs(TypedDict, total=False):
    pool: CudaGraphPoolHandle
    stream: torch.cuda.Stream
    capture_error_mode: Literal["thread_local"]


class NpuCaptureKwargs(TypedDict, total=False):
    pool: tuple[int, int]
    stream: torch.Stream
    capture_error_mode: Literal["thread_local"]


class XpuCaptureKwargs(TypedDict, total=False):
    pool: XpuGraphPoolHandle
    stream: torch.xpu.Stream


class ReplayableGraph(Protocol):
    def replay(self) -> None: ...

    def reset(self) -> None: ...


DeviceGraphPool = CudaGraphPoolHandle | XpuGraphPoolHandle | tuple[int, int]


class DeviceGraphBackend(Protocol):
    """Records a model-owned graph on one accelerator."""

    def capture(
        self,
        *,
        pool: DeviceGraphPool | None = None,
        stream: torch.Stream | None = None,
        thread_local_errors: bool = False,
        reclaim_memory: bool = True,
    ) -> AbstractContextManager[ReplayableGraph]:
        """Open a capture and yield the graph it records into.

        reclaim_memory=False asks the backend to open the capture directly, for
        a caller that cannot afford the capture context's device and pinned host
        cache flush. A backend that cannot serve a capture overlapping its own
        serving declines and reclaims anyway, so it is a request and not a
        guarantee; supports_non_reclaiming_capture reports which. The pool and
        stream such a capture used are not among the several a pool handle
        shares: on CUDA a reclaiming capture that reuses them comes back
        invalidated, so a non-reclaiming caller keeps its own.
        """
        ...

    def graph_pool_handle(self) -> DeviceGraphPool:
        """A pool handle several captures of this backend can share."""
        ...

    def supports_non_reclaiming_capture(self) -> bool:
        """Whether this backend honours reclaim_memory=False."""
        ...


class CudaDeviceGraphBackend:
    """CUDA, and the backends that present through torch.cuda: HIP and MUSA."""

    # One capture stream per device, reused: pool blocks are keyed by stream, so a
    # fresh stream per capture stops captures that share a pool from sharing its
    # memory, and a stream of another device records nothing of this one's work.
    capture_streams: dict[int, torch.cuda.Stream] = {}

    def __init__(self, *, opens_outside_inference_mode: bool = False) -> None:
        self.opens_outside_inference_mode = opens_outside_inference_mode

    def graph_pool_handle(self) -> CudaGraphPoolHandle:
        return torch.cuda.graph_pool_handle()

    def supports_non_reclaiming_capture(self) -> bool:
        return True

    @contextmanager
    def capture(
        self,
        *,
        pool: CudaGraphPoolHandle | None = None,
        stream: torch.cuda.Stream | None = None,
        thread_local_errors: bool = False,
        reclaim_memory: bool = True,
    ) -> Iterator[torch.cuda.CUDAGraph]:
        graph = torch.cuda.CUDAGraph()
        kwargs: CudaCaptureKwargs = {}
        if pool is not None:
            kwargs["pool"] = pool
        else:
            pass
        if stream is not None:
            kwargs["stream"] = stream
        else:
            pass
        if thread_local_errors:
            kwargs["capture_error_mode"] = "thread_local"
        else:
            pass
        if reclaim_memory:
            if self.opens_outside_inference_mode:
                capture = torch.cuda.graph(cuda_graph=graph, **kwargs)
                with ExitStack() as stack:
                    with torch.inference_mode(False):
                        stack.enter_context(capture)
                    yield graph
            else:
                with torch.cuda.graph(cuda_graph=graph, **kwargs):
                    yield graph
        else:
            begin_kwargs = {
                key: value for key, value in kwargs.items() if key != "stream"
            }
            if stream is not None:
                capture_stream = stream
            else:
                # CUDA declines to capture the legacy default stream, which is why
                # the capture context runs on a side stream of its own.
                device_index = torch.cuda.current_device()
                if device_index not in self.capture_streams:
                    self.capture_streams[device_index] = torch.cuda.Stream()
                else:
                    pass
                capture_stream = self.capture_streams[device_index]
                capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                if self.opens_outside_inference_mode:
                    with torch.inference_mode(False):
                        graph.capture_begin(**begin_kwargs)
                else:
                    graph.capture_begin(**begin_kwargs)
                try:
                    yield graph
                finally:
                    graph.capture_end()


class NpuDeviceGraphBackend:
    """Ascend NPU."""

    def graph_pool_handle(self) -> tuple[int, int]:
        return torch.npu.graph_pool_handle()

    def supports_non_reclaiming_capture(self) -> bool:
        return False

    @contextmanager
    def capture(
        self,
        *,
        pool: tuple[int, int] | None = None,
        stream: torch.Stream | None = None,
        thread_local_errors: bool = False,
        reclaim_memory: bool = True,
    ) -> Iterator[ReplayableGraph]:
        # supports_non_reclaiming_capture is False: a capture that overlaps serving
        # cannot check the host queue settings validate_npu_graph_environment
        # requires, and a private graph stream stalls without them.
        del reclaim_memory
        graph = torch.npu.NPUGraph()
        kwargs: NpuCaptureKwargs = {}
        if pool is not None:
            kwargs["pool"] = pool
        else:
            pass
        if stream is not None:
            kwargs["stream"] = stream
        else:
            pass
        if thread_local_errors:
            kwargs["capture_error_mode"] = "thread_local"
        else:
            pass
        # note (chaijiacheng888): capture rejects aclop, which internal formats select.
        previous_internal_format = torch_npu._C._npu_getOption(
            "ALLOW_INTERNAL_FORMAT"
        ).decode()  # noqa: leading-underscore  # torch-npu 2.10 has no public getter.
        torch.npu.config.allow_internal_format = False
        try:
            capture = torch.npu.graph(npu_graph=graph, **kwargs)
            with ExitStack() as stack:
                # note (cocoa): NPU capture caches tensors updated outside inference mode.
                with torch.inference_mode(False):
                    stack.enter_context(capture)
                yield graph
        finally:
            torch.npu.set_option({"ALLOW_INTERNAL_FORMAT": previous_internal_format})


def validate_npu_stream_limit_support() -> None:
    """Require the stream limit APIs when a vector core limit is requested."""
    npu_module = getattr(torch, "npu", None)
    missing_api_names = [
        api_name
        for api_name in ("get_stream_limit", "set_stream_limit", "reset_stream_limit")
        if not callable(getattr(npu_module, api_name, None))
    ]
    if missing_api_names:
        raise ValueError(
            "NPU graph vector core limit requires torch-npu with "
            f"{', '.join(missing_api_names)} support. Upgrade the matching CANN and torch-npu stack."
        )
    else:
        pass


@contextmanager
def npu_graph_capture_stream(
    device: torch.device, vector_cores: int | None
) -> Iterator[torch.Stream | None]:
    """Apply an optional vector core limit to a private capture stream."""
    if device.type != "npu" or vector_cores is None:
        yield None
        return
    else:
        pass
    validate_npu_stream_limit_support()
    stream = torch.npu.Stream(device=device)
    available_vector_cores = torch.npu.get_stream_limit(stream)["vector_core_num"]
    if not 1 <= vector_cores <= available_vector_cores:
        raise ValueError(
            f"NPU graph vector core limit must be in [1, {available_vector_cores}]"
        )
    else:
        pass
    try:
        torch.npu.set_stream_limit(stream, vector_num=vector_cores)
        actual_limits = torch.npu.get_stream_limit(stream)
        if actual_limits["vector_core_num"] != vector_cores:
            raise RuntimeError(
                f"NPU graph vector core limit did not take effect: {actual_limits}"
            )
        else:
            pass
        logger.info(f"Ascend graph capture stream limits: {actual_limits}")
        yield stream
    finally:
        torch.npu.reset_stream_limit(stream)


class XpuDeviceGraphBackend:
    """Intel XPU."""

    capture_streams: dict[int, torch.xpu.Stream] = {}

    def graph_pool_handle(self) -> XpuGraphPoolHandle:
        return torch.xpu.graph_pool_handle()

    def supports_non_reclaiming_capture(self) -> bool:
        return True

    @contextmanager
    def capture(
        self,
        *,
        pool: XpuGraphPoolHandle | None = None,
        stream: torch.xpu.Stream | None = None,
        thread_local_errors: bool = False,
        reclaim_memory: bool = True,
    ) -> Iterator[torch.xpu.XPUGraph]:
        # Note (siju): XPU's graph context declares no capture_error_mode and
        # rejects it as a TypeError, so the request is dropped, not translated.
        del thread_local_errors
        graph = torch.xpu.XPUGraph()
        kwargs: XpuCaptureKwargs = {}
        if pool is not None:
            kwargs["pool"] = pool
        else:
            pass
        if stream is not None:
            kwargs["stream"] = stream
        else:
            pass
        if reclaim_memory:
            capture = torch.xpu.graph(xpu_graph=graph, **kwargs)
            with ExitStack() as stack:
                # Note (siju): capture_begin registers the generator state in place, so
                # open it outside inference mode or later captures are refused.
                with torch.inference_mode(False):
                    stack.enter_context(capture)
                yield graph
        else:
            if stream is not None:
                capture_stream = stream
            else:
                device_index = torch.xpu.current_device()
                if device_index not in self.capture_streams:
                    self.capture_streams[device_index] = torch.xpu.Stream()
                else:
                    pass
                capture_stream = self.capture_streams[device_index]
                capture_stream.wait_stream(torch.xpu.current_stream())
            with torch.xpu.stream(capture_stream):
                # Note (siju): capture_begin registers the generator state in place, so
                # open it outside inference mode or later captures are refused.
                with torch.inference_mode(False):
                    graph.capture_begin(*(() if pool is None else (pool,)))
                try:
                    yield graph
                finally:
                    graph.capture_end()


@contextmanager
def freeze_gc_for_capture() -> Iterator[None]:
    """Suspend automatic cyclic GC during graph capture.

    Preserve the caller's GC state without explicitly freezing
    or unfreezing the heap.
    """
    if not gc.isenabled():
        yield
        return
    else:
        pass
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        try:
            gc.collect()
        finally:
            gc.enable()


class DeviceGraphBatchCapture:
    """Shared stream, graph pool, and allocator handle for multi-graph capture.

    Centralizes accelerator stream lifecycle, shared pool allocation, explicit
    allocator flushing, and backend capture delegation. Warmup scheduling,
    flush frequency, memory headroom checks, and rollback policy belong to the
    calling model runner.
    """

    def __init__(
        self,
        backend: DeviceGraphBackend,
        *,
        device: torch.device,
        pool: DeviceGraphPool,
        stream: torch.Stream | None,
        thread_local_errors: bool = False,
        reclaim_memory: bool | None = None,
    ) -> None:
        self.backend = backend
        self.device = device
        self.pool = pool
        self.stream = stream
        self.thread_local_errors = thread_local_errors
        if reclaim_memory is None:
            self.reclaim_memory = not backend.supports_non_reclaiming_capture()
        else:
            self.reclaim_memory = reclaim_memory
        self.captured_count: int = 0

    def flush_allocator(self) -> None:
        """Synchronize the capture stream and release cached allocator blocks."""
        if self.stream is not None:
            self.stream.synchronize()
        else:
            pass
        if self.device.type != "cpu":
            device_module = torch.get_device_module(self.device)
            empty_cache = getattr(device_module, "empty_cache", None)
            if empty_cache is not None:
                empty_cache()
            else:
                pass
        else:
            pass

    @contextmanager
    def capture(self) -> Iterator[ReplayableGraph]:
        """Record one graph into the shared pool on the batch capture stream."""
        with self.backend.capture(
            pool=self.pool,
            stream=self.stream,
            thread_local_errors=self.thread_local_errors,
            reclaim_memory=self.reclaim_memory,
        ) as graph:
            yield graph
        self.captured_count += 1


@contextmanager
def batch_capture(
    backend: DeviceGraphBackend,
    *,
    device: torch.device,
    pool: DeviceGraphPool | None = None,
    stream: torch.Stream | None = None,
    thread_local_errors: bool = False,
    reclaim_memory: bool | None = None,
    freeze_gc: bool = True,
) -> Iterator[DeviceGraphBatchCapture]:
    """Open a shared stream, graph pool, and optional GC scope for capture."""
    if device.type == "cpu":
        device_context: AbstractContextManager[object] = nullcontext()
        stream_context: AbstractContextManager[object] = nullcontext()
        caller_stream: torch.Stream | None = None
        capture_stream = stream
    else:
        device_module = torch.get_device_module(device)
        caller_stream = device_module.current_stream(device)
        if stream is None:
            capture_stream = device_module.Stream(device=device)
        else:
            capture_stream = stream
        capture_stream.wait_stream(caller_stream)
        device_context = device_module.device(device)
        stream_context = device_module.stream(capture_stream)

    gc_context: AbstractContextManager[None] = (
        freeze_gc_for_capture() if freeze_gc else nullcontext()
    )
    try:
        with gc_context, device_context, stream_context:
            resolved_pool = backend.graph_pool_handle() if pool is None else pool
            yield DeviceGraphBatchCapture(
                backend,
                device=device,
                pool=resolved_pool,
                stream=capture_stream,
                thread_local_errors=thread_local_errors,
                reclaim_memory=reclaim_memory,
            )
    finally:
        if caller_stream is not None:
            caller_stream.wait_stream(capture_stream)
        else:
            pass


__all__ = [
    "CudaDeviceGraphBackend",
    "DeviceGraphBackend",
    "DeviceGraphBatchCapture",
    "DeviceGraphPool",
    "NpuDeviceGraphBackend",
    "ReplayableGraph",
    "XpuDeviceGraphBackend",
    "batch_capture",
    "freeze_gc_for_capture",
    "npu_graph_capture_stream",
    "validate_npu_stream_limit_support",
]
