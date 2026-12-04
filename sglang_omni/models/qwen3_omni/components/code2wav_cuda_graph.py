"""Exact-shape device graphs for the Qwen3-Omni Code2Wav component."""

from __future__ import annotations

import contextlib
import gc
import logging
import math
import os
import threading
import traceback
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import dataclass
from types import ModuleType
from typing import Literal, TypeAlias, TypedDict

import torch

from sglang_omni.models.qwen3_omni.components.code2wav import Qwen3OmniIncrementalCodec
from sglang_omni.models.qwen3_omni.components.codec_state_pool import CodecStatePool
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import DeviceGraphBackend, ReplayableGraph

logger = logging.getLogger(__name__)
_MASK_SWAP_LOCK = threading.Lock()

GraphDecode: TypeAlias = Literal["window", "first", "next"]


class GraphKeyStats(TypedDict):
    batch_size: int
    frames: int
    decode: GraphDecode


class Tier1Stats(TypedDict):
    attempted_key_count: int
    published_key_count: int
    attempts: int
    skipped_keys: list[GraphKeyStats]
    disable_reason: str | None
    per_key_footprint_bytes: dict[str, int]


class MemoryStatsRequired(TypedDict):
    total_gpu_memory_fraction: float | None


class MemoryStats(MemoryStatsRequired, total=False):
    tier1: Tier1Stats
    before: dict[str, int]
    after: dict[str, int]
    after_rollback: dict[str, int]
    stage_budget_bytes: int
    loaded_model_footprint_bytes: int
    graph_budget_bytes: int
    graph_footprint_bytes: int


class BindingStats(TypedDict):
    device: str
    num_quantizers: int
    input_dtype: str
    owner_pid: int


class RuntimeStats(TypedDict):
    graph_replays: int
    replay_failures: int
    fallback_counts: dict[str, int]


class Code2WavGraphStats(TypedDict):
    enabled: bool
    disable_reason: str | None
    binding: BindingStats
    graph_contract: dict[str, list[GraphKeyStats]]
    build: dict[str, int]
    memory: MemoryStats
    runtime: RuntimeStats


@dataclass(frozen=True, slots=True)
class GraphKey:
    """One exact Code2Wav input shape, excluding fixed quantizer count: a stateless window with
    its left context, or a stream's first or later new frames decoded from its slot."""

    batch_size: int
    frames: int
    decode: GraphDecode = "window"

    def stats(self) -> GraphKeyStats:
        return {
            "batch_size": self.batch_size,
            "frames": self.frames,
            "decode": self.decode,
        }


@dataclass(frozen=True, slots=True)
class Code2WavRunResult:
    """Result metadata for either an exact graph replay or eager fallback.

    A replayed output is a borrowed static buffer. Before the next replay, the
    caller must either finish every read or enqueue every dependent read and copy
    on the same device stream so replay cannot overtake them. The tensor itself
    must not be retained or consumed concurrently; asynchronous host transfer must
    retain its destination and completion event until materialization finishes.
    This runner deliberately does not clone the output.
    """

    output: torch.Tensor
    execution_mode: str
    key: GraphKey | None
    fallback_reason: str | None


@dataclass(slots=True)
class CapturedGraph:
    graph: ReplayableGraph
    static_input: torch.Tensor
    static_output: torch.Tensor
    static_index: torch.Tensor | None = None


CaptureAttemptResult: TypeAlias = (
    tuple[Literal["shrink"], list[GraphKey]]
    | tuple[Literal["disable"], tuple[dict[GraphKey, CapturedGraph], str]]
    | tuple[
        Literal["published"],
        tuple[
            dict[GraphKey, CapturedGraph], tuple[int, int] | None, torch.Stream | None
        ],
    ]
)


class BuildFailure(RuntimeError):
    pass


@contextlib.contextmanager
def unpacked_sequence_mask() -> Generator[None, None, None]:
    from transformers import masking_utils

    if not _MASK_SWAP_LOCK.acquire(blocking=False):
        raise RuntimeError(
            "Code2Wav mask pin is already held; capture must stay single-threaded because it swaps a transformers global"
        )
    else:
        pass
    try:
        original = masking_utils.find_packed_sequence_indices
        masking_utils.find_packed_sequence_indices = lambda *args, **kwargs: None
        try:
            yield
        finally:
            masking_utils.find_packed_sequence_indices = original
    finally:
        _MASK_SWAP_LOCK.release()


@contextlib.contextmanager
def xpu_capture_pins() -> Generator[None, None, None]:
    if not current_platform.is_xpu():
        yield
        return
    else:
        pass
    with current_platform.graph_capture_attention(), unpacked_sequence_mask():
        yield


class TorchDeviceApi:

    @staticmethod
    def module(device: torch.device) -> ModuleType:
        return torch.get_device_module(device)

    def graph_backend(self, device: torch.device) -> DeviceGraphBackend | None:
        return current_platform.get_device_graph_backend(device)

    def device_context(self, device: torch.device) -> AbstractContextManager[None]:
        return self.module(device).device(device)

    def memory_stats(self, device: torch.device) -> dict[str, int]:
        module = self.module(device)
        free_bytes, total_bytes = module.mem_get_info(device)
        return {
            "allocated_bytes": int(module.memory_allocated(device)),
            "reserved_bytes": int(module.memory_reserved(device)),
            "max_reserved_bytes": int(module.max_memory_reserved(device)),
            "free_bytes": int(free_bytes),
            "total_bytes": int(total_bytes),
        }

    def empty_cache(self, device: torch.device) -> None:
        self.module(device).empty_cache()

    def new_static_input(
        self, shape: tuple[int, ...], *, device: torch.device
    ) -> torch.Tensor:
        return torch.zeros(shape, dtype=torch.long, device=device)

    def new_stream(self, device: torch.device) -> torch.Stream:
        return self.module(device).Stream(device=device)

    def warmup(
        self,
        model: Callable[[torch.Tensor], torch.Tensor],
        static_input: torch.Tensor,
        *,
        iterations: int,
        device: torch.device,
        stream: torch.Stream,
    ) -> None:
        module = self.module(device)
        current_stream = module.current_stream(device)
        stream.wait_stream(current_stream)
        with module.stream(stream), torch.inference_mode():
            for _ in range(iterations):
                model(static_input)
        current_stream.wait_stream(stream)

    def graph_pool_handle(self, device: torch.device) -> tuple[int, int]:
        return self.module(device).graph_pool_handle()

    def capture(
        self,
        model: Callable[[torch.Tensor], torch.Tensor],
        static_input: torch.Tensor,
        *,
        pool: tuple[int, int] | None,
        stream: torch.Stream,
    ) -> tuple[ReplayableGraph, torch.Tensor]:
        device = static_input.device
        module = self.module(device)
        current_stream = module.current_stream(device)
        stream.wait_stream(current_stream)
        backend = self.graph_backend(device)
        try:
            with torch.inference_mode():
                with backend.capture(
                    pool=pool, stream=stream, thread_local_errors=True
                ) as graph:
                    static_output = model(static_input)
        finally:
            module.set_stream(current_stream)
        current_stream.wait_stream(stream)
        return (graph, static_output)

    def synchronize(self, device: torch.device) -> None:
        self.module(device).synchronize(device)

    def is_accelerator_tensor(self, tensor: torch.Tensor, device: torch.device) -> bool:
        return tensor.device.type == device.type

    def tensor_device_matches(self, tensor: torch.Tensor, device: torch.device) -> bool:
        return tensor.device == device


class Code2WavCudaGraphRunner:
    """Exact-shape device graph runner for ``[B, Q, T]`` long codes.

    One instance is permanently bound to one model, device, quantizer
    count, ``torch.long`` input dtype, and owner process. The ``batch_size == 1``
    members of graph_keys form an atomic tier with the original semantics: any
    failure there disables the complete runner and leaves no partial matrix
    published. ``batch_size > 1`` members and every best_effort_keys member are
    best-effort. All keys share one mempool, whose
    total stays near the largest member's peak instead of paying that peak
    once per pool; because pool memory is only reclaimable as a whole, the
    retry unit is a whole capture attempt. Each attempt captures the best-effort
    keys first — largest-first, each followed by a budget check while the pool
    holds nothing serving depends on — then closes with the atomic tier, so an
    oversized best-effort graph can never take down the atomic tier that
    serving already relies on.
    """

    WARMUP_ITERATIONS = 2

    def __init__(
        self,
        model: Callable[[torch.Tensor], torch.Tensor],
        *,
        device: str | torch.device,
        num_quantizers: int,
        graph_keys: tuple[GraphKey, ...],
        best_effort_keys: tuple[GraphKey, ...],
        decode_stream: torch.Stream | None,
        device_api: TorchDeviceApi,
        incremental_codec: Qwen3OmniIncrementalCodec | None,
        codec_pool: CodecStatePool | None,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.decode_stream = decode_stream
        self.device_api = device_api
        self.incremental_codec = incremental_codec
        self.codec_pool = codec_pool
        if self.device.index is None:
            raise ValueError(
                f"Code2Wav graphs require a concrete device, got {self.device}"
            )
        else:
            pass
        if self.device_api.graph_backend(self.device) is None:
            raise ValueError(
                f"{current_platform.device_type} names no device graph backend, so Code2Wav cannot capture on {self.device}"
            )
        else:
            pass
        self.num_quantizers = int(num_quantizers)
        if self.num_quantizers <= 0:
            raise ValueError("Code2Wav graphs require a positive quantizer count")
        else:
            pass
        assert not set(graph_keys) & set(best_effort_keys)
        self.graph_keys = graph_keys + best_effort_keys
        self.tier0_keys = tuple((k for k in graph_keys if k.batch_size == 1))
        self.tier1_keys = (
            tuple((k for k in graph_keys if k.batch_size > 1)) + best_effort_keys
        )
        self.owner_pid = os.getpid()
        self.graphs: dict[GraphKey, CapturedGraph] = {}
        self.sizes_by_frames: dict[tuple[GraphDecode, int], tuple[int, ...]] = {}
        self.pool: tuple[int, int] | None = None
        self.capture_stream: torch.Stream | None = None
        self.enabled = False
        self.disable_reason: str | None = None
        self.build_stats: dict[str, int] = {
            "attempted_graph_count": 0,
            "published_graph_count": 0,
        }
        self.memory_stats: MemoryStats = {"total_gpu_memory_fraction": None}
        self.fallback_counts: Counter[str] = Counter()
        self.graph_replays = 0
        self.replay_failures = 0

    @classmethod
    def build(
        cls,
        model: Callable[[torch.Tensor], torch.Tensor],
        *,
        device: str | torch.device,
        num_quantizers: int,
        total_gpu_memory_fraction: float | None,
        graph_keys: tuple[GraphKey, ...],
        model_footprint_bytes: int,
        decode_stream: torch.Stream | None,
        best_effort_keys: tuple[GraphKey, ...] = (),
        device_api: TorchDeviceApi | None = None,
        incremental_codec: Qwen3OmniIncrementalCodec | None = None,
        codec_pool: CodecStatePool | None = None,
    ) -> Code2WavCudaGraphRunner:
        """Build the configured serving-reachable serial graphs.

        Graphs are captured on decode_stream, the stream the scheduler replays
        them from; None captures on a fresh stream per attempt.
        """
        runner = cls(
            model,
            device=device,
            num_quantizers=num_quantizers,
            graph_keys=graph_keys,
            best_effort_keys=best_effort_keys,
            decode_stream=decode_stream,
            device_api=TorchDeviceApi() if device_api is None else device_api,
            incremental_codec=incremental_codec,
            codec_pool=codec_pool,
        )
        runner._build(total_gpu_memory_fraction, model_footprint_bytes)
        return runner

    def _build(
        self, total_gpu_memory_fraction: float | None, model_footprint_bytes: int
    ) -> None:
        fraction = self.valid_fraction(total_gpu_memory_fraction)
        if fraction is None:
            self.disable_reason = "invalid_total_gpu_memory_fraction"
            return
        else:
            pass
        self.memory_stats["total_gpu_memory_fraction"] = fraction

        tier1_info: Tier1Stats = {
            "attempted_key_count": len(self.tier1_keys),
            "published_key_count": 0,
            "attempts": 0,
            "skipped_keys": [],
            "disable_reason": None,
            "per_key_footprint_bytes": {},
        }
        if self.tier1_keys:
            self.memory_stats["tier1"] = tier1_info
        else:
            pass
        try:
            with self.device_api.device_context(self.device):
                before = self.device_api.memory_stats(self.device)
        except Exception as exc:
            self.rollback_build(
                temporary={}, reason=f"capture_failed: {type(exc).__name__}: {exc}"
            )
            return
        self.memory_stats["before"] = before
        stage_budget = int(before["total_bytes"] * fraction)
        # note (ratish): the stage budget covers this model alone, so allocations
        # of other stages sharing the process must not shrink it.
        graph_budget = max(0, stage_budget - model_footprint_bytes)
        self.memory_stats.update(
            {
                "stage_budget_bytes": stage_budget,
                "loaded_model_footprint_bytes": model_footprint_bytes,
                "graph_budget_bytes": graph_budget,
            }
        )
        remaining = list(self.priority_order(self.tier1_keys))
        while True:
            if remaining:
                # note (ratish): a shrink drops at least one tier-1 key, so one attempt per
                # key reaches every smaller batch class; past that a footprint never settled.
                if tier1_info["attempts"] >= len(self.tier1_keys):
                    remaining = []
                else:
                    tier1_info["attempts"] += 1
            else:
                pass
            outcome, payload = self.capture_attempt(
                before=before,
                graph_budget=graph_budget,
                tier1_keys=tuple(remaining),
                tier1_info=tier1_info,
            )
            if outcome == "shrink":
                remaining = payload
                continue
            else:
                pass
            if outcome == "disable":
                temporary, reason = payload
                self.rollback_build(temporary=temporary, reason=reason)
                return
            else:
                pass
            temporary, pool, capture_stream = payload
            break
        self.pool = pool
        self.capture_stream = capture_stream
        self.graphs = {
            key: temporary[key] for key in self.graph_keys if key in temporary
        }
        sizes_by_frames: dict[tuple[GraphDecode, int], set[int]] = {}
        for key in self.graphs:
            sizes_by_frames.setdefault((key.decode, key.frames), set()).add(
                key.batch_size
            )
        self.sizes_by_frames = {
            shape: tuple(sorted(sizes, reverse=True))
            for shape, sizes in sizes_by_frames.items()
        }
        self.build_stats["published_graph_count"] = len(self.graphs)
        if self.tier1_keys:
            tier1_info["published_key_count"] = sum(
                (1 for key in self.tier1_keys if key in self.graphs)
            )
            tier1_info["skipped_keys"] = [
                key.stats() for key in self.tier1_keys if key not in self.graphs
            ]
            if tier1_info["skipped_keys"]:
                logger.warning(
                    "Code2Wav tier-1 graphs published %d/%d keys; skipped: %s",
                    tier1_info["published_key_count"],
                    len(self.tier1_keys),
                    tier1_info["skipped_keys"],
                )
            else:
                pass
        else:
            pass
        self.enabled = True
        logger.info(
            "Code2Wav device graph runner published %d exact graphs on %s",
            len(self.graphs),
            self.device,
        )

    def capture_attempt(
        self,
        *,
        before: dict[str, int],
        graph_budget: int,
        tier1_keys: tuple[GraphKey, ...],
        tier1_info: Tier1Stats,
    ) -> CaptureAttemptResult:
        """Capture every requested key into one fresh shared pool.

        Tier-1 keys go first, largest-first so the pool's peak blocks are laid
        down once, each followed by a budget check while the pool holds
        nothing serving depends on. A violation by the very first key (or by
        the combined footprint after tier 0, whose members are too small to be
        worth shrinking individually) excludes the largest remaining
        batch-size class — small keys share the peak blocks, so only dropping
        a class meaningfully shrinks the pool. Non-capacity failures on a
        tier-1 key abandon the tier: shrinking cannot fix a correctness
        problem, and the atomic tier stays published either way.
        """
        temporary: dict[GraphKey, CapturedGraph] = {}
        pool: tuple[int, int] | None = None
        capture_stream: torch.Stream | None = None
        violation_index: int | None = None
        combined_violation = False
        tier1_abandoned = False
        error_reason: str | None = None
        tier0_started = False
        capturing: tuple[GraphKey, str] | None = None
        try:
            with self.device_api.device_context(self.device):
                pool = self.device_api.graph_pool_handle(self.device)
                capture_stream = (
                    self.device_api.new_stream(self.device)
                    if self.decode_stream is None
                    else self.decode_stream
                )
                if tier1_keys:
                    previous_footprint = self.footprint_since(before)
                else:
                    pass
                for index, key in enumerate(tier1_keys):
                    self.build_stats["attempted_graph_count"] += 1
                    capturing = (key, "capturing")
                    temporary[key] = self.capture_graph(
                        key, pool=pool, stream=capture_stream
                    )
                    capturing = (key, "measuring after")
                    self.device_api.synchronize(self.device)
                    self.device_api.empty_cache(self.device)
                    footprint = self.footprint_since(before)
                    tier1_info["per_key_footprint_bytes"][self.key_name(key)] = (
                        footprint - previous_footprint
                    )
                    if footprint > graph_budget:
                        violation_index = index
                        break
                    else:
                        pass
                    previous_footprint = footprint
                if violation_index is None:
                    tier0_started = True
                    for key in self.priority_order(self.tier0_keys):
                        self.build_stats["attempted_graph_count"] += 1
                        capturing = (key, "capturing")
                        temporary[key] = self.capture_graph(
                            key, pool=pool, stream=capture_stream
                        )
                        capturing = (key, "measuring after")
                    self.device_api.synchronize(self.device)
                    gc.collect()
                    self.device_api.empty_cache(self.device)
                    after = self.device_api.memory_stats(self.device)
                    self.memory_stats["after"] = after
                    graph_footprint = max(
                        0,
                        after["allocated_bytes"] - before["allocated_bytes"],
                        after["reserved_bytes"] - before["reserved_bytes"],
                    )
                    self.memory_stats["graph_footprint_bytes"] = graph_footprint
                    if graph_footprint > graph_budget:
                        if tier1_keys:
                            combined_violation = True
                        else:
                            raise BuildFailure(
                                f"memory_budget_exceeded: graph footprint {graph_footprint} exceeds budget {graph_budget}"
                            )
                    else:
                        pass
                else:
                    pass
        except torch.OutOfMemoryError as exc:
            if not tier1_keys:
                error_reason = f"capture_failed: {type(exc).__name__}: {exc}"
            elif tier0_started:
                combined_violation = True
            else:
                violation_index = len(temporary)
        except Exception as exc:
            reason = (
                str(exc)
                if isinstance(exc, BuildFailure)
                else f"capture_failed: {type(exc).__name__}: {exc}"
            )
            if not isinstance(exc, BuildFailure):
                logger.warning(
                    "Code2Wav graph build failed on %s while %s\n%s",
                    self.device,
                    (
                        f"{capturing[1]} key={self.key_name(capturing[0])}"
                        if capturing
                        else "setting up the capture pool"
                    ),
                    traceback.format_exc().rstrip(),
                )
            else:
                pass
            if tier1_keys and (not tier0_started):
                tier1_info["disable_reason"] = reason
                tier1_abandoned = True
            else:
                error_reason = reason
        if error_reason is not None:
            return ("disable", (temporary, error_reason))
        else:
            pass
        if (
            violation_index is None
            and (not combined_violation)
            and (not tier1_abandoned)
        ):
            return ("published", (temporary, pool, capture_stream))
        else:
            pass
        temporary.clear()
        pool = None
        capture_stream = None
        gc.collect()
        try:
            with self.device_api.device_context(self.device):
                self.device_api.empty_cache(self.device)
        except Exception as cleanup_exc:
            logger.warning(
                "Code2Wav graph attempt rollback cleanup failed: %s: %s",
                type(cleanup_exc).__name__,
                str(cleanup_exc),
            )
        if tier1_abandoned:
            return ("shrink", [])
        else:
            pass
        remaining = list(tier1_keys)
        if combined_violation or violation_index == 0:
            oversized_batch = remaining[0].batch_size
            remaining = [key for key in remaining if key.batch_size < oversized_batch]
        else:
            remaining = remaining[:violation_index]
        return ("shrink", remaining)

    def footprint_since(self, before: dict[str, int]) -> int:
        snapshot = self.device_api.memory_stats(self.device)
        return max(
            0,
            snapshot["allocated_bytes"] - before["allocated_bytes"],
            snapshot["reserved_bytes"] - before["reserved_bytes"],
        )

    @staticmethod
    def priority_order(keys: tuple[GraphKey, ...]) -> tuple[GraphKey, ...]:
        return tuple(sorted(keys, key=lambda k: (k.batch_size, k.frames), reverse=True))

    @staticmethod
    def key_name(key: GraphKey) -> str:
        if key.decode == "window":
            return f"b{key.batch_size}t{key.frames}"
        else:
            return f"b{key.batch_size}t{key.frames}{key.decode}"

    def available_batch_sizes(
        self, frames: int, decode: GraphDecode = "window"
    ) -> tuple[int, ...]:
        """Batch sizes with a published graph for this window length, largest
        first; the scheduler decomposes coalesced batches against this."""
        return self.sizes_by_frames.get((decode, int(frames)), ())

    def capture_graph(
        self,
        key: GraphKey,
        *,
        pool: tuple[int, int] | None,
        stream: torch.Stream,
    ) -> CapturedGraph:
        static_input = self.device_api.new_static_input(
            (key.batch_size, self.num_quantizers, key.frames), device=self.device
        )
        if key.decode == "window":
            static_index = None
            model = self.model
        else:
            # note (ratish): rows write state in place, so each has its own scratch slot; a
            # next capture also reads them, so both its decodes start from zeroed slots.
            static_index = self.device_api.new_static_input(
                (key.batch_size,), device=self.device
            )
            static_index.copy_(
                torch.tensor(self.codec_pool.scratch_slots[: key.batch_size])
            )

            def model(codes: torch.Tensor) -> torch.Tensor:
                return self.incremental_codec.decode_slots(
                    codes,
                    self.codec_pool,
                    static_index,
                    first_decode=key.decode == "first",
                )

        with xpu_capture_pins():
            self.device_api.warmup(
                model,
                static_input,
                iterations=self.WARMUP_ITERATIONS,
                device=self.device,
                stream=stream,
            )
            graph, static_output = self.device_api.capture(
                model, static_input, pool=pool, stream=stream
            )
            with torch.inference_mode():
                self.zero_scratch_slots(key, static_index)
                eager_output = model(static_input).detach().clone()
                self.zero_scratch_slots(key, static_index)
                graph.replay()
        self.verify_equivalence(
            key=key, eager_output=eager_output, graph_output=static_output
        )
        return CapturedGraph(graph, static_input, static_output, static_index)

    def zero_scratch_slots(
        self, key: GraphKey, static_index: torch.Tensor | None
    ) -> None:
        if key.decode == "next":
            self.codec_pool.zero_slots(static_index)
        else:
            pass

    @staticmethod
    def valid_fraction(value: float | None) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        else:
            pass
        try:
            fraction = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
            return None
        else:
            pass
        return fraction

    @staticmethod
    def verify_equivalence(
        *, key: GraphKey, eager_output: torch.Tensor, graph_output: torch.Tensor
    ) -> None:
        if not (
            eager_output.shape == graph_output.shape
            and bool(torch.isfinite(eager_output).all().item())
            and bool(torch.isfinite(graph_output).all().item())
            and torch.equal(eager_output, graph_output)
        ):
            raise BuildFailure(
                f"equivalence_failed: {key}: eager and graph outputs differ"
            )
        else:
            pass

    def rollback_build(
        self, *, temporary: dict[GraphKey, CapturedGraph], reason: str
    ) -> None:
        if "after" not in self.memory_stats:
            try:
                self.device_api.synchronize(self.device)
            except Exception as synchronize_exc:
                logger.warning(
                    "Code2Wav device graph rollback synchronize failed: %s: %s",
                    type(synchronize_exc).__name__,
                    str(synchronize_exc),
                )
            try:
                self.memory_stats["after"] = self.device_api.memory_stats(self.device)
            except Exception as snapshot_exc:
                logger.warning(
                    "Code2Wav device graph rollback snapshot failed: %s: %s",
                    type(snapshot_exc).__name__,
                    str(snapshot_exc),
                )
        else:
            pass
        self.graphs.clear()
        self.sizes_by_frames = {}
        temporary.clear()
        self.pool = None
        self.capture_stream = None
        self.enabled = False
        self.disable_reason = reason
        gc.collect()
        try:
            with self.device_api.device_context(self.device):
                self.device_api.empty_cache(self.device)
                self.memory_stats["after_rollback"] = self.device_api.memory_stats(
                    self.device
                )
        except Exception as cleanup_exc:
            logger.warning(
                "Code2Wav device graph rollback cleanup failed: %s: %s",
                type(cleanup_exc).__name__,
                str(cleanup_exc),
            )
        logger.warning("Code2Wav device graph runner disabled: %s", reason)

    def run(self, codes: torch.Tensor, *, eligible: bool = True) -> Code2WavRunResult:
        """Replay an exact graph or eagerly execute with a stable reason.

        Graph outputs are borrowed and valid only until the next graph replay;
        callers must serialize replay through trim and D2H consumption. Replay
        launches on the caller's current stream, which the serving thread holds
        at decode_stream.
        """
        current_pid = os.getpid()
        if current_pid != self.owner_pid:
            raise RuntimeError(
                f"Code2Wav device graph runner/model belongs to PID {self.owner_pid}, but was used in PID {current_pid}; it must be rebuilt in a spawned process before inference"
            )
        else:
            pass
        if not self.enabled:
            return self.eager(codes, key=None, reason="disabled")
        else:
            pass
        if not eligible:
            return self.eager(codes, key=None, reason="ineligible")
        else:
            pass
        self.validate_codes(codes)
        key = GraphKey(batch_size=int(codes.shape[0]), frames=int(codes.shape[2]))
        captured = self.graphs.get(key)
        if captured is None:
            return self.eager(codes, key=key, reason="key_miss")
        else:
            pass
        return self.replay(captured, key, codes, slots=None)

    def run_slots(
        self, codes: torch.Tensor, slots: list[int], *, first_decode: bool
    ) -> Code2WavRunResult:
        """Decode new frames from the slots' codec state by an exact graph, or eagerly with a
        stable reason; the output is borrowed as run's is."""
        if not self.enabled:
            return self.eager_slots(
                codes, slots, first_decode=first_decode, key=None, reason="disabled"
            )
        else:
            pass
        key = GraphKey(
            batch_size=int(codes.shape[0]),
            frames=int(codes.shape[2]),
            decode="first" if first_decode else "next",
        )
        captured = self.graphs.get(key)
        if captured is None:
            return self.eager_slots(
                codes, slots, first_decode=first_decode, key=key, reason="key_miss"
            )
        else:
            pass
        return self.replay(captured, key, codes, slots=slots)

    def replay(
        self,
        captured: CapturedGraph,
        key: GraphKey,
        codes: torch.Tensor,
        *,
        slots: list[int] | None,
    ) -> Code2WavRunResult:
        """Fill the graph's static codes, and its slot index for a slot decode, then replay it;
        a failure disables every graph and re-raises."""
        try:
            captured.static_input.copy_(codes)
            if slots is not None:
                captured.static_index.copy_(self.codec_pool.stage_index(slots))
            else:
                pass
            captured.graph.replay()
        except Exception as exc:
            self.replay_failures += 1
            self.disable_runtime(f"runtime_replay_failed: {type(exc).__name__}: {exc}")
            raise
        self.graph_replays += 1
        return Code2WavRunResult(
            output=captured.static_output,
            execution_mode="cuda_graph",
            key=key,
            fallback_reason=None,
        )

    def validate_codes(self, codes: torch.Tensor) -> None:
        if not self.device_api.is_accelerator_tensor(codes, self.device):
            raise TypeError(
                f"Code2Wav graph input must be on device type {self.device.type!r}, got {codes.device.type!r}"
            )
        else:
            pass
        if codes.dtype != torch.long:
            raise TypeError("Code2Wav graph input must use torch.long")
        else:
            pass
        if not self.device_api.tensor_device_matches(codes, self.device):
            raise ValueError(f"Code2Wav graph input must be on {self.device}")
        else:
            pass
        if codes.ndim != 3:
            raise ValueError("Code2Wav graph input must have shape [B, Q, T]")
        else:
            pass
        if int(codes.shape[1]) != self.num_quantizers:
            raise ValueError(
                f"Code2Wav graph input must contain {self.num_quantizers} quantizers"
            )
        else:
            pass

    def eager(
        self, codes: torch.Tensor, *, key: GraphKey | None, reason: str
    ) -> Code2WavRunResult:
        self.fallback_counts[reason] += 1
        with torch.inference_mode():
            output = self.model(codes)
        return Code2WavRunResult(
            output=output, execution_mode="eager", key=key, fallback_reason=reason
        )

    def eager_slots(
        self,
        codes: torch.Tensor,
        slots: list[int],
        *,
        first_decode: bool,
        key: GraphKey | None,
        reason: str,
    ) -> Code2WavRunResult:
        self.fallback_counts[reason] += 1
        with torch.inference_mode():
            output = self.incremental_codec.decode_slots(
                codes,
                self.codec_pool,
                self.codec_pool.stage_index(slots),
                first_decode=first_decode,
            )
        return Code2WavRunResult(
            output=output, execution_mode="eager", key=key, fallback_reason=reason
        )

    def disable_runtime(self, reason: str) -> None:
        self.graphs.clear()
        self.sizes_by_frames = {}
        self.pool = None
        self.capture_stream = None
        self.enabled = False
        self.disable_reason = reason
        gc.collect()
        try:
            with self.device_api.device_context(self.device):
                self.device_api.empty_cache(self.device)
        except Exception as cleanup_exc:
            logger.warning(
                "Code2Wav device graph runtime cleanup failed: %s: %s",
                type(cleanup_exc).__name__,
                str(cleanup_exc),
            )
        logger.error(
            "Code2Wav device graph replay disabled the runner\n%s",
            traceback.format_exc().rstrip(),
        )

    def stats(self) -> Code2WavGraphStats:
        """Return a strict JSON-safe snapshot of build and runtime state."""
        return {
            "enabled": self.enabled,
            "disable_reason": self.disable_reason,
            "binding": {
                "device": str(self.device),
                "num_quantizers": self.num_quantizers,
                "input_dtype": "torch.long",
                "owner_pid": self.owner_pid,
            },
            "graph_contract": {"keys": [key.stats() for key in self.graph_keys]},
            "build": deepcopy(self.build_stats),
            "memory": deepcopy(self.memory_stats),
            "runtime": {
                "graph_replays": self.graph_replays,
                "replay_failures": self.replay_failures,
                "fallback_counts": dict(sorted(self.fallback_counts.items())),
            },
        }


__all__ = ["Code2WavCudaGraphRunner", "Code2WavRunResult", "GraphKey"]
