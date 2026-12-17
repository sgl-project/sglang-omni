# SPDX-License-Identifier: Apache-2.0
"""Graph capture for the model-owned graph paths, one backend per accelerator.

A model that captures its own graphs asks its platform for the backend instead of
naming torch.cuda. The graph object and the capture context's keywords differ per
accelerator, and SGLang resolves them explicitly for the same reason, so the
choice belongs on the platform rather than in a per-model branch.
"""

from __future__ import annotations

import gc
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
    """Freeze long-lived Python objects during a graph capture batch.

    Leaves an already-frozen heap intact so nested batches or post-startup lazy
    captures do not unfreeze the serving process heap.
    """
    if gc.get_freeze_count() > 0:
        yield
    else:
        gc.collect()
        gc.freeze()
        try:
            yield
        finally:
            gc.unfreeze()
            gc.collect()


class DeviceGraphBatchCapture:
    """Shared state for capturing a family of graphs on one accelerator stream.

    Batch capture eliminates repeated per-graph GC collections and cache flushes
    when the backend honours reclaim_memory=False. Before the first capture of
    each warmup group opens its private graph pool, the capture stream is
    synchronized and the device allocator cache is flushed once so eager warmup
    blocks do not inflate peak reserved memory.
    """

    def __init__(
        self,
        backend: DeviceGraphBackend,
        *,
        device: torch.device,
        pool: DeviceGraphPool,
        stream: torch.Stream | None,
        thread_local_errors: bool = False,
        first_warmup_iters: int = 3,
        subsequent_warmup_iters: int = 1,
    ) -> None:
        if first_warmup_iters < 0 or subsequent_warmup_iters < 0:
            raise ValueError("Warmup iteration counts must be non-negative")
        else:
            pass
        self.backend = backend
        self.device = device
        self.pool = pool
        self.stream = stream
        self.thread_local_errors = thread_local_errors
        self.first_warmup_iters = first_warmup_iters
        self.subsequent_warmup_iters = subsequent_warmup_iters
        self.reclaim_memory = not backend.supports_non_reclaiming_capture()
        self.warmed_groups: set[str] = set()
        self.flushed_groups: set[str] = set()
        self.captured_count: int = 0

    def warmup_iters(self, group: str = "default") -> int:
        """Return warmup passes needed before capturing the next graph in group."""
        if group in self.warmed_groups:
            return self.subsequent_warmup_iters
        else:
            return self.first_warmup_iters

    def prepare_capture(self, group: str = "default") -> None:
        """Flush eager warmup blocks once per group before opening a graph pool."""
        self.warmed_groups.add(group)
        if self.reclaim_memory or group in self.flushed_groups:
            return
        else:
            pass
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
        self.flushed_groups.add(group)

    @contextmanager
    def capture(self, group: str = "default") -> Iterator[ReplayableGraph]:
        """Record one graph into the shared pool on the batch capture stream."""
        self.prepare_capture(group=group)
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
    first_warmup_iters: int = 3,
    subsequent_warmup_iters: int = 1,
    freeze_gc: bool = True,
) -> Iterator[DeviceGraphBatchCapture]:
    """Open a shared stream, graph pool, and GC freeze for multi-shape capture."""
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
                first_warmup_iters=first_warmup_iters,
                subsequent_warmup_iters=subsequent_warmup_iters,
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
]
