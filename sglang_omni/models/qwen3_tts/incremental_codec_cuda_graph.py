"""Device graphs for fixed-shape Qwen3-TTS incremental Codec decodes."""

from __future__ import annotations

import gc
import logging
import math
import os
import threading
from collections import Counter
from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Literal, TypedDict

import torch
from sglang.srt.model_executor.runner.base_cuda_graph_runner import freeze_gc

from sglang_omni.models.qwen3_tts.codec_state_arena import Qwen3TTSCodecStateArena
from sglang_omni.models.qwen3_tts.incremental_codec import (
    Qwen3TTSIncrementalCodecState,
    Qwen3TTSIncrementalDecoder,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import (
    DeviceGraphBackend,
    DeviceGraphPool,
    ReplayableGraph,
)
from sglang_omni.utils.device import device_guard, has_device_streams
from sglang_omni.utils.gpu_memory import format_bytes_gib

logger = logging.getLogger(__name__)


class IncrementalCodecGraphStats(TypedDict):
    configured: bool
    enabled: bool
    disable_reason: str | None
    binding: dict[str, str | int]
    graph_contract: dict[str, list[int]]
    build: dict[str, bool | list[dict[str, int]]]
    memory: dict[str, int | dict[str, int]]
    retained_capture_resource_sets: int
    runtime: dict[str, int | dict[str, int]]


@dataclass(frozen=True, slots=True)
class IncrementalCodecGraphKey:
    """One fixed incremental Codec execution shape."""

    fresh_frames: int
    batch_bucket: int


@dataclass(slots=True)
class CapturedIncrementalCodecGraph:
    graph: ReplayableGraph
    static_codes: torch.Tensor
    static_index: torch.Tensor
    waveform: torch.Tensor
    static_valid_frames: torch.Tensor | None = None


@dataclass(slots=True)
class CaptureResourceSet:
    """Strong references retained when capture completion cannot be proven."""

    pool: DeviceGraphPool | None
    stream: torch.Stream | None
    keepalives: list[
        torch.Tensor
        | ReplayableGraph
        | Qwen3TTSIncrementalCodecState
        | dict[IncrementalCodecGraphKey, CapturedIncrementalCodecGraph]
    ] = field(default_factory=list)


@dataclass(slots=True)
class IncrementalCodecGraphPool:
    """A graph pool and capture stream shared by runners that replay on one stream; safe
    only while each replay's output is copied out on that stream before the next replay.
    """

    stream_priority: int
    handle: DeviceGraphPool | None = None
    capture_stream: torch.Stream | None = None
    # note (ratish): a graph's reset frees its capture stream's cuBLAS workspace, which every
    # graph captured there reads, so these runners only stop and tear down together.
    runners: list[Qwen3TTSIncrementalCodecCudaGraphRunner] = field(default_factory=list)


class CaptureFailure(RuntimeError):
    pass


def split_frames_by_width(
    total_frames: int, widths: Iterable[int]
) -> tuple[int, ...] | None:
    """Split total_frames into the widths, largest first; None if it does not divide."""
    remaining = int(total_frames)
    split: list[int] = []
    for width in sorted(widths, reverse=True):
        while remaining >= width:
            split.append(width)
            remaining -= width
    return tuple(split) if remaining == 0 else None


class Qwen3TTSIncrementalCodecCudaGraphRunner:
    """Fixed-shape device Graph runner for incremental Codec decoding.

    One instance is configured for one accelerator and one lifecycle mode. It
    captures configured ``(fresh_frames, batch_bucket)`` shapes before serving,
    owns their mutable fixed-address code/state buffers, and replays the
    smallest captured batch bucket that fits a compatible cohort.

    COLD and WARM use separate instances because the initial and follow-up
    workers run on different device streams; each mutable buffer set must be
    replayed serially by only one worker. WINDOW is a second instance on the
    initial worker's stream holding the widths a wider decode is split into.
    TAIL, also on the initial worker's stream, decodes reference-prefixed first
    chunks of different widths padded to one captured width (decode_tail).
    Runners that replay on one stream share their graph_pool.
    """

    # note (ratish): one eager decode pays the shape's one-time setup; more capture the same
    # graph, bit for bit, at the same replay time.
    WARMUP_ITERATIONS = 1

    def __init__(
        self,
        decoder: Qwen3TTSIncrementalDecoder,
        *,
        device: torch.device,
        dtype: torch.dtype,
        num_quantizers: int,
        mode: Literal["cold", "warm", "window", "tail"],
        fresh_frames: tuple[int, ...],
        batch_sizes: tuple[int, ...] = (1, 2, 4, 8),
        min_free_gb: float = 3.0,
        enabled: bool = True,
        compile_fresh_frames: Sequence[int] = (),
        arena: Qwen3TTSCodecStateArena,
        graph_pool: IncrementalCodecGraphPool,
        emit_frames: int = 0,
    ) -> None:
        self.decoder = decoder
        self.compile_fresh_frames = frozenset((int(f) for f in compile_fresh_frames))
        self.arena = arena
        self.graph_pool = graph_pool
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_quantizers = int(num_quantizers)
        self.mode = str(mode).strip().lower()
        if self.mode not in {"cold", "warm", "window", "tail"}:
            raise ValueError(
                "incremental Codec graph mode must be 'cold', 'warm', 'window' or 'tail'"
            )
        else:
            pass
        self.fresh_frames = tuple(
            sorted({int(frames) for frames in fresh_frames if int(frames) > 0})
        )
        self.emit_frames = int(emit_frames)
        if self.mode == "tail":
            if self.emit_frames <= 0:
                raise ValueError("a tail incremental Codec graph needs emit_frames > 0")
            else:
                pass
            self.tail_frames = decoder.tail_frames(self.emit_frames)
            # note (ratish): a width below tail_frames can never hold a first chunk's tail.
            self.fresh_frames = tuple(
                frames for frames in self.fresh_frames if frames >= self.tail_frames
            )
        else:
            self.tail_frames = 0
        self.batch_sizes = tuple(
            sorted({int(size) for size in batch_sizes if int(size) > 0})
        )
        if not math.isfinite(float(min_free_gb)) or float(min_free_gb) < 0:
            raise ValueError("incremental Codec graph min_free_gb must be >= 0")
        else:
            pass
        self.min_free_bytes = int(float(min_free_gb) * 1024**3)
        self.device_module = torch.get_device_module(self.device)
        self.graph_backend: DeviceGraphBackend | None = (
            current_platform.get_device_graph_backend(self.device)
        )
        self.configured = bool(
            enabled
            and has_device_streams(self.device)
            and (self.graph_backend is not None)
            and (self.device.index is not None)
            and (self.num_quantizers > 0)
            and self.fresh_frames
            and self.batch_sizes
        )
        self.enabled = False
        self.disable_reason: str | None = None
        self.owner_pid = os.getpid()
        self.graphs: dict[IncrementalCodecGraphKey, CapturedIncrementalCodecGraph] = {}
        self.capture_complete = False
        self.memory_stats: dict[str, int | dict[str, int]] = {
            "min_free_bytes": self.min_free_bytes
        }
        self.retained_capture_resources: list[CaptureResourceSet] = []
        self.replays = 0
        self.replay_failures = 0
        self.misses: Counter[str] = Counter()
        self.graphs_lock = threading.Lock()
        self.graph_pool.runners.append(self)

    def capture(self, *, gc_frozen: bool = False) -> None:
        """Capture all shapes, reusing the scheduler's GC freeze when present."""
        if not self.configured or self.capture_complete:
            return
        else:
            pass
        self.capture_complete = True
        keys = [
            IncrementalCodecGraphKey(frames, batch_size)
            for frames in self.fresh_frames
            for batch_size in self.batch_sizes
        ]
        temporary: dict[IncrementalCodecGraphKey, CapturedIncrementalCodecGraph] = {}
        pool: DeviceGraphPool | None = None
        capture_stream: torch.Stream | None = None
        try:
            collection_guard = (
                nullcontext()
                if gc_frozen
                else freeze_gc(enable_cudagraph_gc=not current_platform.is_cuda())
            )
            with device_guard(self.device), collection_guard:
                before = self.memory_snapshot()
                self.memory_stats["before"] = before
                self.require_headroom(before["free_bytes"])
                if self.graph_pool.handle is None:
                    self.graph_pool.handle = self.graph_backend.graph_pool_handle()
                    self.graph_pool.capture_stream = self.device_module.Stream(
                        device=self.device, priority=self.graph_pool.stream_priority
                    )
                else:
                    pass
                pool = self.graph_pool.handle
                capture_stream = self.graph_pool.capture_stream
                for key in sorted(
                    keys,
                    key=lambda item: (item.batch_bucket, item.fresh_frames),
                    reverse=True,
                ):
                    temporary[key] = self.capture_graph(
                        key, pool=pool, capture_stream=capture_stream
                    )
                    self.device_module.empty_cache()
                    self.require_headroom(
                        self.device_module.mem_get_info(self.device)[0], key=key
                    )
                after = self.memory_snapshot()
                self.memory_stats["after"] = after
                self.memory_stats["graph_footprint_bytes"] = max(
                    0,
                    after["allocated_bytes"] - before["allocated_bytes"],
                    after["reserved_bytes"] - before["reserved_bytes"],
                )
        except Exception as exc:
            reason = f"capture_failed: {type(exc).__name__}: {exc}"
            self.rollback_capture(
                temporary, pool=pool, capture_stream=capture_stream, reason=reason
            )
            logger.warning(
                f"Qwen3-TTS incremental Codec graph capture on the {self.mode} runner disabled every runner on its stream: {reason}",
                exc_info=True,
            )
            return
        with self.graphs_lock:
            self.graphs = temporary
        self.enabled = bool(self.graphs)
        self.disable_reason = None if self.enabled else "no_graphs_captured"
        logger.info(
            "Qwen3-TTS incremental Codec graphs captured for %s",
            [
                (key.fresh_frames, key.batch_bucket)
                for key in sorted(
                    self.graphs, key=lambda item: (item.fresh_frames, item.batch_bucket)
                )
            ],
        )

    def memory_snapshot(self) -> dict[str, int]:
        free_bytes, total_bytes = self.device_module.mem_get_info(self.device)
        return {
            "allocated_bytes": int(self.device_module.memory_allocated(self.device)),
            "reserved_bytes": int(self.device_module.memory_reserved(self.device)),
            "free_bytes": int(free_bytes),
            "total_bytes": int(total_bytes),
        }

    def require_headroom(
        self, free_bytes: int, *, key: IncrementalCodecGraphKey | None = None
    ) -> None:
        if int(free_bytes) >= self.min_free_bytes:
            return
        else:
            pass
        key_text = (
            ""
            if key is None
            else f" after fresh_frames={key.fresh_frames} batch={key.batch_bucket}"
        )
        raise CaptureFailure(
            f"free VRAM {format_bytes_gib(int(free_bytes))} is below {format_bytes_gib(self.min_free_bytes)} headroom{key_text}"
        )

    def capture_graph(
        self,
        key: IncrementalCodecGraphKey,
        *,
        pool: DeviceGraphPool,
        capture_stream: torch.Stream,
    ) -> CapturedIncrementalCodecGraph:
        static_codes = torch.zeros(
            (key.batch_bucket, self.num_quantizers, key.fresh_frames),
            dtype=torch.long,
            device=self.device,
        )
        static_valid_frames = (
            torch.full(
                (key.batch_bucket,),
                key.fresh_frames,
                dtype=torch.long,
                device=self.device,
            )
            if self.mode == "tail"
            else None
        )
        resources = CaptureResourceSet(
            pool=pool, stream=capture_stream, keepalives=[static_codes]
        )
        graph: ReplayableGraph | None = None
        # note (ratish): the compiled decode guards on this index's inference flag, so the
        # warmups use it too; another index would recompile inside capture.
        static_index = self.scratch_index(key.batch_bucket)
        try:
            self.warmup_capture_shape(
                key, static_codes, static_valid_frames, static_index, resources
            )
            current_stream = self.device_module.current_stream(self.device)
            compiled = key.fresh_frames in self.compile_fresh_frames
            resources.keepalives.append(static_index)
            if static_valid_frames is not None:
                resources.keepalives.append(static_valid_frames)
            else:
                pass
            capture_stream.wait_stream(current_stream)
            try:
                # note (swsqy): CUDA warmup already synchronized the stream and released unused allocator blocks.
                with (
                    torch.inference_mode(),
                    self.graph_backend.capture(
                        pool=pool,
                        stream=capture_stream,
                        thread_local_errors=True,
                        reclaim_memory=not current_platform.is_cuda(),
                    ) as graph,
                ):
                    resources.keepalives.append(graph)
                    state = self.arena.gather_by_index(static_index)
                    waveform = self.decode_captured(
                        static_codes, static_valid_frames, state, compiled=compiled
                    )
                    self.arena.scatter_by_index(static_index, state)
            finally:
                self.device_module.set_stream(current_stream)
            resources.keepalives.append(waveform)
            current_stream.wait_stream(capture_stream)
            capture_stream.synchronize()
            return CapturedIncrementalCodecGraph(
                graph=graph,
                static_codes=static_codes,
                static_index=static_index,
                waveform=waveform,
                static_valid_frames=static_valid_frames,
            )
        except BaseException:
            synchronized = self.retain_capture_resources_if_unsynchronized(resources)
            if synchronized and graph is not None:
                self.reset_graph(graph, context=f"unpublished key {key}")
            else:
                pass
            raise

    def warmup_capture_shape(
        self,
        key: IncrementalCodecGraphKey,
        static_codes: torch.Tensor,
        static_valid_frames: torch.Tensor | None,
        static_index: torch.Tensor,
        resources: CaptureResourceSet,
    ) -> None:
        """Run eager decodes that settle one shape before graph capture."""
        capture_stream = resources.stream
        compiled = key.fresh_frames in self.compile_fresh_frames
        capture_stream.wait_stream(self.device_module.current_stream(self.device))
        with self.device_module.stream(capture_stream), torch.inference_mode():
            if compiled:
                trace_state = self.arena.gather_by_index(static_index)
                resources.keepalives.append(trace_state)
                self.decoder.precompile(static_codes, trace_state)
            else:
                pass
            for _ in range(self.WARMUP_ITERATIONS):
                warmup_state = self.arena.gather_by_index(static_index)
                resources.keepalives.append(warmup_state)
                self.decode_captured(
                    static_codes, static_valid_frames, warmup_state, compiled=compiled
                )
        capture_stream.synchronize()
        del resources.keepalives[1:]
        if current_platform.is_cuda():
            # note (swsqy): cached warmup blocks would compete with the private graph pool for free VRAM.
            self.device_module.empty_cache()
        else:
            pass

    def decode_captured(
        self,
        codes: torch.Tensor,
        valid_frames: torch.Tensor | None,
        state: Qwen3TTSIncrementalCodecState,
        *,
        compiled: bool,
    ) -> torch.Tensor:
        """The decode a captured graph holds: decode_tail in tail mode, decode otherwise."""
        if valid_frames is not None:
            return self.decoder.decode_tail(
                codes, valid_frames, state, self.emit_frames
            )
        else:
            return self.decoder.decode(codes, state, compiled=compiled)

    def retain_capture_resources_if_unsynchronized(
        self, resources: CaptureResourceSet
    ) -> bool:
        try:
            resources.stream.synchronize()
        except Exception:
            self.retained_capture_resources.append(resources)
            logger.exception(
                "Qwen3-TTS incremental Codec capture stream could not be synchronized; retaining partial capture resources"
            )
            return False
        return True

    @staticmethod
    def reset_graph(graph: ReplayableGraph, *, context: str) -> None:
        try:
            graph.reset()
        except Exception:
            logger.warning(
                "Failed to reset Qwen3-TTS incremental Codec graph during %s",
                context,
                exc_info=True,
            )

    def rollback_capture(
        self,
        temporary: dict[IncrementalCodecGraphKey, CapturedIncrementalCodecGraph],
        *,
        pool: DeviceGraphPool | None,
        capture_stream: torch.Stream | None,
        reason: str,
    ) -> None:
        if self.tear_down_pool(temporary, reason=reason, context="capture rollback"):
            self.retained_capture_resources.clear()
        else:
            self.retained_capture_resources.append(
                CaptureResourceSet(
                    pool=pool, stream=capture_stream, keepalives=[temporary]
                )
            )

    def synchronize_device(self, context: str) -> bool:
        """Prove every queued replay or capture finished; False keeps their memory alive."""
        try:
            with device_guard(self.device):
                self.device_module.synchronize(self.device)
        except RuntimeError as synchronize_exc:
            logger.warning(
                "Qwen3-TTS incremental Codec graph %s synchronize failed; retaining graph buffers for the process lifetime: %s",
                context,
                synchronize_exc,
            )
            return False
        return True

    def reset_graphs(
        self,
        graphs: dict[IncrementalCodecGraphKey, CapturedIncrementalCodecGraph],
        *,
        context: str,
    ) -> None:
        for key, captured in graphs.items():
            self.reset_graph(captured.graph, context=f"{context} for {key}")
        graphs.clear()

    def tear_down_pool(
        self,
        temporary: dict[IncrementalCodecGraphKey, CapturedIncrementalCodecGraph],
        *,
        reason: str,
        context: str,
    ) -> bool:
        """Stop every runner on this pool, then free their graphs and temporary.

        Returns False when the device cannot prove them idle, which keeps their memory.
        """
        for runner in self.graph_pool.runners:
            # note (ratish): a runner not captured yet stays off this pool's stream.
            runner.capture_complete = True
            runner.enabled = False
            runner.disable_reason = reason
        if not self.synchronize_device(context):
            return False
        else:
            pass
        self.reset_graphs(temporary, context=context)
        for runner in self.graph_pool.runners:
            with runner.graphs_lock:
                self.reset_graphs(runner.graphs, context=context)
        gc.collect()
        try:
            with device_guard(self.device):
                self.device_module.empty_cache()
        except RuntimeError as cleanup_exc:
            logger.warning(
                "Qwen3-TTS incremental Codec graph %s cleanup failed: %s",
                context,
                cleanup_exc,
            )
        return True

    def available_batch_sizes(self, fresh_frames: int) -> tuple[int, ...]:
        """Return published batch buckets for one fresh-frame count."""
        if not self.enabled:
            return ()
        else:
            pass
        return tuple(
            sorted(
                (
                    key.batch_bucket
                    for key in self.graphs
                    if key.fresh_frames == int(fresh_frames)
                ),
                reverse=True,
            )
        )

    def split_frames(self, total_frames: int) -> tuple[int, ...] | None:
        """Split total_frames into captured widths; None while disabled."""
        if not self.enabled:
            return None
        else:
            pass
        with self.graphs_lock:
            widths = {key.fresh_frames for key in self.graphs}
        return split_frames_by_width(total_frames, widths)

    def largest_batch_bucket(self) -> int:
        """The widest cohort one replay takes at any captured width; 0 while disabled."""
        if not self.enabled:
            return 0
        else:
            pass
        with self.graphs_lock:
            return max((key.batch_bucket for key in self.graphs), default=0)

    def scratch_index(self, bucket: int) -> torch.Tensor:
        return torch.full(
            (int(bucket),),
            int(self.arena.scratch_slot),
            dtype=torch.long,
            device=self.device,
        )

    def decode_slots(
        self,
        codes: torch.Tensor,
        slots: Sequence[int],
        valid_frames: Sequence[int] | None = None,
    ) -> torch.Tensor | None:
        """Replay the bucket that fits this cohort directly against the arena.

        Returns the borrowed waveform rows, or None on a graph miss. Rows past
        the cohort name the arena's scratch slot, whose conv state the exchanges
        skip. A tail runner takes each row's valid width and replays the smallest
        captured width that holds the codes.
        """
        if os.getpid() != self.owner_pid:
            raise RuntimeError(
                f"Qwen3-TTS incremental Codec graph runner belongs to PID {self.owner_pid}, but was used in PID {os.getpid()}"
            )
        else:
            pass
        if not self.enabled or not self.graphs:
            with self.graphs_lock:
                self.misses["disabled_or_uncaptured"] += 1
            return None
        else:
            pass
        self.validate_codes(codes)
        batch_size = int(codes.shape[0])
        code_frames = int(codes.shape[2])
        if batch_size != len(slots):
            raise ValueError("decode_slots needs one slot per code row")
        elif self.mode == "tail" and (
            valid_frames is None
            or len(valid_frames) != batch_size
            or not all(
                self.tail_frames <= int(frames) <= code_frames
                for frames in valid_frames
            )
        ):
            raise ValueError(
                f"a tail incremental Codec graph needs one valid width per row in [{self.tail_frames}, {code_frames}], got {valid_frames}"
            )
        elif self.mode != "tail" and valid_frames is not None:
            raise ValueError("only a tail incremental Codec graph takes valid widths")
        else:
            pass
        width = next(
            (
                frames
                for frames in self.fresh_frames
                if frames == code_frames
                or (self.mode == "tail" and frames > code_frames)
            ),
            None,
        )
        if width is None:
            with self.graphs_lock:
                self.misses["uncaptured_fresh_frames"] += 1
            return None
        else:
            pass
        bucket = next(
            (
                size
                for size in self.batch_sizes
                if size >= batch_size
                and IncrementalCodecGraphKey(width, size) in self.graphs
            ),
            None,
        )
        if bucket is None:
            with self.graphs_lock:
                self.misses["missing_batch_bucket"] += 1
            return None
        else:
            pass
        entry = self.graphs[IncrementalCodecGraphKey(width, bucket)]
        entry.static_index[:batch_size].copy_(self.arena.stage_index(slots))
        if batch_size < bucket:
            entry.static_index[batch_size:].fill_(int(self.arena.scratch_slot))
            entry.static_codes[batch_size:].zero_()
        else:
            pass
        entry.static_codes[:batch_size, :, :code_frames].copy_(codes)
        if code_frames < width:
            entry.static_codes[:batch_size, :, code_frames:].zero_()
        else:
            pass
        if entry.static_valid_frames is not None:
            entry.static_valid_frames[:batch_size].copy_(
                self.arena.staged("valid_frames", valid_frames)
            )
            entry.static_valid_frames[batch_size:].fill_(width)
        else:
            pass
        try:
            entry.graph.replay()
        except Exception as exc:
            self.replay_failures += 1
            reason = f"runtime_replay_failed: {type(exc).__name__}: {exc}"
            self.disable_runtime(reason)
            logger.exception(
                f"Qwen3-TTS incremental Codec graph replay on the {self.mode} runner disabled every runner on its stream"
            )
            raise
        self.replays += 1
        return entry.waveform[:batch_size]

    def validate_codes(self, codes: torch.Tensor) -> None:
        if codes.ndim != 3:
            raise ValueError("incremental Codec graph input must have shape [B, Q, T]")
        else:
            pass
        if int(codes.shape[0]) < 1:
            raise ValueError("incremental Codec graph input requires at least one row")
        else:
            pass
        if int(codes.shape[1]) != self.num_quantizers:
            raise ValueError(
                f"incremental Codec graph input must contain {self.num_quantizers} quantizers"
            )
        else:
            pass
        if codes.dtype != torch.long:
            raise TypeError("incremental Codec graph input must use torch.long")
        else:
            pass
        if codes.device != self.device:
            raise ValueError(
                f"incremental Codec graph input must be on {self.device}, got {codes.device}"
            )
        else:
            pass

    def disable_runtime(self, reason: str) -> None:
        self.tear_down_pool({}, reason=reason, context="runtime disable")

    def stats(self) -> IncrementalCodecGraphStats:
        with self.graphs_lock:
            captured_keys = sorted(
                self.graphs, key=lambda key: (key.fresh_frames, key.batch_bucket)
            )
            fallback_counts = dict(sorted(self.misses.items()))
        return {
            "configured": self.configured,
            "enabled": self.enabled,
            "disable_reason": self.disable_reason,
            "binding": {
                "mode": self.mode,
                "device": str(self.device),
                "dtype": str(self.dtype),
                "num_quantizers": self.num_quantizers,
                "owner_pid": self.owner_pid,
            },
            "graph_contract": {
                "fresh_frames": list(self.fresh_frames),
                "batch_sizes": list(self.batch_sizes),
            },
            "build": {
                "capture_complete": self.capture_complete,
                "captured_keys": [
                    {"fresh_frames": key.fresh_frames, "batch_bucket": key.batch_bucket}
                    for key in captured_keys
                ],
            },
            "memory": dict(self.memory_stats),
            "retained_capture_resource_sets": len(self.retained_capture_resources),
            "runtime": {
                "replays": self.replays,
                "replay_failures": self.replay_failures,
                "fallback_counts": fallback_counts,
            },
        }


__all__ = [
    "IncrementalCodecGraphKey",
    "IncrementalCodecGraphPool",
    "Qwen3TTSIncrementalCodecCudaGraphRunner",
    "split_frames_by_width",
]
