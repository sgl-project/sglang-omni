"""Configuration schema for pipeline wiring."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.main import IncEx
from typing_extensions import Unpack

from sglang_omni.proto.session import (
    DEFAULT_IDLE_TIMEOUT_S,
    DEFAULT_MAX_OUTPUT_LEAD_MS,
    DEFAULT_SESSION_UPDATE_TIMEOUT_S,
    ControlEdge,
    DataEdge,
    SessionGraph,
    SessionNode,
    TentativeBargeInSourcesResolver,
)
from sglang_omni.speculative.draft_registry import DRAFT_REGISTRY

if TYPE_CHECKING:
    from sglang_omni.serve.realtime.transcription_session import StreamingASRStrategy
else:
    pass
REPLICA_SEPARATOR = "@r"


@dataclass(frozen=True, slots=True)
class RealtimeTranscriptionConfig:
    """Pipeline-owned declaration for live ASR over /v1/realtime."""

    strategy_cls: type[StreamingASRStrategy]
    decode_interval_ms: int = 2000
    server_vad: bool = False
    max_segment_s: float | None = None

    def __post_init__(self) -> None:
        if self.decode_interval_ms <= 0:
            raise ValueError("realtime transcription decode interval must be positive")
        else:
            pass
        if self.max_segment_s is not None and self.max_segment_s <= 0:
            raise ValueError("realtime transcription max_segment_s must be positive")
        else:
            pass


def replica_instance_name(logical_name: str, replica_id: int) -> str:
    return f"{logical_name}{REPLICA_SEPARATOR}{replica_id}"


def parse_replica_instance_name(name: str) -> tuple[str, int | None]:
    """Split stage@rN into (stage, N); plain names get None."""
    logical, sep, suffix = name.rpartition(REPLICA_SEPARATOR)
    if not sep or not suffix.isdigit():
        return (name, None)
    else:
        pass
    return (logical, int(suffix))


def stage_process_name(stage: "StageConfig") -> str:
    """Process Name that owns *stage*.

    Non-TP stages declare it explicitly. A TP stage owns its process outright,
    so it falls back to the stage name when no process is declared.
    """
    if stage.tp_size > 1:
        return stage.process or stage.name
    else:
        pass
    if not stage.process:
        raise ValueError(f"Stage {stage.name!r} must declare process")
    else:
        pass
    return stage.process


logger = logging.getLogger(__name__)
PLACEMENT_OWNED_FACTORY_KWARGS = frozenset(
    {"gpu_id", "total_gpu_memory_fraction", "process_total_gpu_memory_fraction"}
)
MAX_SPEECH_INPUT_CHARS: int = 4096
WORKER_ENV_DEFAULTS: dict[str, str] = {
    # note (ratish): the ring reserves the whole draft window for every running request, tens of GiB on the ASR drafts.
    "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING": "0",
    # note (ratish): the second NCCL backend registers a graph segment that two graphs share twice.
    "TORCH_DIST_USE_NCCL2": "0",
    # note (ratish): the graph captures expect one cuBLAS workspace per stream, not scratch memory from every matrix product.
    "TORCH_CUBLAS_WORKSPACE_CACHE": "1",
}


def parse_memory_bytes(field_name: str, value: int | str | None) -> int | None:
    """Parse a byte count given as an int or an exact binary-size string."""
    format_error = f"{field_name} must be a positive integer byte count or an exact binary-size string ending in KiB, MiB, GiB, or TiB"
    if value is None:
        return None
    else:
        pass
    if isinstance(value, bool):
        raise ValueError(format_error)
    else:
        pass
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{field_name} must be positive")
        else:
            pass
        return value
    else:
        pass
    if not isinstance(value, str):
        raise ValueError(format_error)
    else:
        pass
    match = re.fullmatch("([0-9]+)(KiB|MiB|GiB|TiB)", value)
    if match is None:
        raise ValueError(format_error)
    else:
        pass
    quantity = int(match.group(1))
    if quantity <= 0:
        raise ValueError(f"{field_name} must be positive")
    else:
        pass
    unit_multipliers = {"KiB": 1024, "MiB": 1024**2, "GiB": 1024**3, "TiB": 1024**4}
    return quantity * unit_multipliers[match.group(2)]


LEVEL_ZERO_IPC_SLOT_SIZE_KB = 64
# note (siju): the pool only stages payloads in flight; 64 MB is unseen on 24 GB.
LEVEL_ZERO_IPC_POOL_SIZE_MB = 64
# note (siju): below 1 MiB shm is as fast, and small chunks were slower over L0.
LEVEL_ZERO_IPC_MIN_TRANSFER_KB = 1024


def check_level_zero_ipc_sizes(
    *, slot_size_kb: int, pool_size_mb: int, min_transfer_kb: int
) -> None:
    """Refuse Level-Zero sizes the router could not route by."""
    if slot_size_kb <= 0:
        raise ValueError(
            f"level_zero_ipc_slot_size_kb must be positive, got {slot_size_kb}"
        )
    elif pool_size_mb <= 0:
        raise ValueError(
            f"level_zero_ipc_pool_size_mb must be positive, got {pool_size_mb}"
        )
    elif min_transfer_kb < 0:
        raise ValueError(
            f"level_zero_ipc_min_transfer_kb must not be negative, got "
            f"{min_transfer_kb}"
        )
    elif pool_size_mb * 1024 < slot_size_kb:
        raise ValueError(
            f"level_zero_ipc_pool_size_mb ({pool_size_mb}) must hold at least one "
            f"level_zero_ipc_slot_size_kb ({slot_size_kb}) slot"
        )
    else:
        pass


class CommConfig(BaseModel):
    """Per-stage communication buffer and Mooncake options.

    Transport selection is owned by CommRouter from stage locality and
    placement. This config only tunes buffer pools and backend-specific
    connection options for transports the router selects.
    """

    model_config = ConfigDict(extra="forbid")
    slot_size_mb: int = 512
    credits: int = 2
    cuda_ipc_slot_size_kb: int = 64
    cuda_ipc_pool_size_mb: int | None = None
    level_zero_ipc_slot_size_kb: int = Field(default=LEVEL_ZERO_IPC_SLOT_SIZE_KB, gt=0)
    level_zero_ipc_pool_size_mb: int = Field(default=LEVEL_ZERO_IPC_POOL_SIZE_MB, gt=0)
    level_zero_ipc_min_transfer_kb: int = Field(
        default=LEVEL_ZERO_IPC_MIN_TRANSFER_KB, ge=0
    )
    mooncake_protocol: str = "rdma"
    mooncake_hostname: str | None = None
    mooncake_device_name: str = ""

    @model_validator(mode="after")
    def check_level_zero_ipc_pool_holds_a_slot(self) -> CommConfig:
        check_level_zero_ipc_sizes(
            slot_size_kb=self.level_zero_ipc_slot_size_kb,
            pool_size_mb=self.level_zero_ipc_pool_size_mb,
            min_transfer_kb=self.level_zero_ipc_min_transfer_kb,
        )
        return self


class EndpointsConfig(BaseModel):
    """Endpoint allocation settings."""

    model_config = ConfigDict(extra="forbid")
    base_path: str = "/tmp/sglang_omni"


class EngineArgs(BaseModel):
    """SGLang ServerArgs overrides for one engine stage.

    The commonly tuned keys are declared so they validate and show up in path
    enumeration; every other ServerArgs key passes through as a free-form
    entry. The block only exists on engine stages -- stage types that drive an
    SGLang engine declare engine_stage = True on their StageConfig
    subclass, and writing engine.* on any other stage is a path error.
    """

    model_config = ConfigDict(extra="allow")
    mem_fraction_static: float | None = Field(default=None, gt=0, lt=1)
    max_running_requests: int | None = Field(default=None, ge=1)
    max_total_tokens: int | None = Field(default=None, ge=1)
    cuda_graph_max_bs: int | None = Field(default=None, ge=1)
    disable_cuda_graph: bool | None = None
    enable_torch_compile: bool | None = None
    torch_compile_max_bs: int | None = Field(default=None, ge=1)
    cpu_offload_gb: int | None = Field(default=None, ge=0)
    quantization: str | None = Field(default=None, min_length=1)
    disable_custom_all_reduce: bool | None = None
    ep_size: int | None = Field(
        default=None,
        ge=1,
        description="Expert parallel size forwarded to SGLang ServerArgs ep_size; values above 1 require stage tp_size above 1.",
    )
    kv_cache_bytes: int | None = Field(
        default=None,
        description="Authoritative KV pool size in bytes, per rank; accepts an int or an exact binary-size string such as 2GiB. Consumed by the omni KV configurator, never forwarded to SGLang ServerArgs.",
    )
    disable_speculative_decoding: bool | None = Field(
        default=None,
        description="When true, every speculative_* key in this block is left out of server_args_overrides, so the stage runs without the draft set by the model defaults or a config file. Never forwarded to SGLang ServerArgs.",
    )
    NON_SERVER_KEYS: ClassVar[frozenset[str]] = frozenset(
        {"kv_cache_bytes", "disable_speculative_decoding"}
    )

    @field_validator("kv_cache_bytes", mode="before")
    @classmethod
    def parse_kv_cache_bytes(cls, value: int | str | None) -> int | None:
        return parse_memory_bytes("engine.kv_cache_bytes", value)

    def model_post_init(self, __context: object = None) -> None:
        if self.quantization is not None and (not self.quantization.strip()):
            raise ValueError("engine.quantization must not be empty")
        else:
            pass
        if self.kv_cache_bytes is not None and self.mem_fraction_static is not None:
            raise ValueError(
                "engine.kv_cache_bytes cannot be set together with engine.mem_fraction_static; keep exactly one (set the other to null on the same stage if it comes from the pipeline's built-in defaults)"
            )
        else:
            pass
        if self.kv_cache_bytes is not None and self.max_total_tokens is not None:
            raise ValueError(
                "engine.kv_cache_bytes cannot be set together with engine.max_total_tokens; both pin the generation stage's KV capacity, and the lower token cap silently shrinks the byte-derived pool; keep exactly one (set the other to null on the same stage if it comes from the pipeline's built-in defaults)"
            )
        else:
            pass

    def overrides(self) -> dict[str, object]:
        """Return the server args this block sends, declared and free-form alike.

        A declared key left at None means "not set" and is omitted, so
        SGLang's own defaults stay in charge; free-form keys are always
        included because writing one is itself the intent. With
        disable_speculative_decoding set, the speculative_* keys are left out
        whichever source wrote them. A separate draft pinned in the draft registry gets
        its pinned revision when this block has no speculative_draft_model_revision
        key, so a revision the block sets, None included, still wins.
        """
        extra = self.model_extra or {}
        overrides = {
            key: value
            for key, value in self.model_dump().items()
            if (value is not None or key in extra)
            and key not in self.NON_SERVER_KEYS
            and not (
                self.disable_speculative_decoding and key.startswith("speculative_")
            )
        }
        draft_model_path = overrides.get("speculative_draft_model_path")
        pinned_revision = next(
            (
                draft.draft_model_revision
                for draft in DRAFT_REGISTRY
                if draft.draft_model_path == draft_model_path
                and draft.draft_model_path != draft.model_path
            ),
            None,
        )
        if (
            pinned_revision is not None
            and "speculative_draft_model_revision" not in overrides
        ):
            overrides["speculative_draft_model_revision"] = pinned_revision
        else:
            pass
        return overrides


class FactoryArgs(BaseModel):
    """Constructor kwargs for one stage's factory.

    Every declared field defaults to None, meaning "use the factory's
    default"; a set field is passed to the stage factory under its own name.
    The declared fields are the commonly tuned ones and validate eagerly; any
    other key passes through untouched -- whether the factory accepts it is
    the factory's own call, made where the kwargs are applied.
    """

    model_config = ConfigDict(extra="allow")
    device: str | None = None
    dtype: str | None = None
    max_seq_len: int | None = Field(default=None, gt=0)
    video_fps: float | None = Field(default=None, gt=0)
    max_new_tokens: int | None = Field(default=None, gt=0)
    context_length: int | None = Field(default=None, gt=0)
    max_concurrency: int | None = Field(default=None, ge=1)
    max_batch_size: int | None = Field(default=None, ge=1)
    max_batch_wait_ms: float | None = Field(default=None, ge=0)
    enable_async_decode: bool | None = None
    enable_plain_fallback: bool | None = None
    async_decode_min_batch_size: int | None = Field(default=None, ge=1)
    prefill_drain_below_batch_size: int | None = Field(default=None, ge=0)
    prefill_coalesce_requests: int | None = Field(default=None, ge=0)
    prefill_coalesce_wait_ms: float | None = Field(default=None, gt=0)
    prefill_coalesce_when_idle: bool | None = None
    prefill_coalesce_requires_pending_builds: bool | None = None
    prefill_coalesce_after_builds_during_decode: bool | None = None
    request_build_max_workers: int | None = Field(default=None, ge=1)
    request_build_max_pending: int | None = Field(default=None, ge=1)
    early_request_builds: bool | None = None
    encoder_mem_reserve: float | None = Field(default=None, ge=0, lt=1)
    enable_partial_start: bool | None = None
    partial_start_min_chunks: int | None = Field(default=None, ge=1)

    def model_post_init(self, __context: object = None) -> None:
        if self.prefill_coalesce_requests == 1:
            logger.warning(
                "prefill_coalesce_requests=1 disables coalescing: the admission gate only engages at >= 2 (a batch of one has nothing to coalesce with). Use 0 to disable explicitly, or >= 2 to enable."
            )
        else:
            pass


class ServiceConfig(BaseModel):
    """A service the pipeline talks to, started before it when its port does not answer."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    command: list[str] = Field(min_length=1)
    port: int = Field(gt=0, lt=65536)
    env: dict[str, str] = Field(default_factory=dict)


class PlacementConfig(BaseModel):
    """Pipeline-level placement planning limits."""

    model_config = ConfigDict(extra="forbid")
    max_total_gpu_memory_fraction_per_gpu: float = Field(default=1.0, gt=0, le=1)
    require_memory_fraction_for_colocation: bool = True


class ProcessConfig(BaseModel):
    """Replica policy for one logical process.

    Keyed by Process Name in PipelineConfig.processes. Member stages come
    from StageConfig.process, so this never repeats them.
    """

    model_config = ConfigDict(extra="forbid")
    num_replicas: int = 1
    replica_devices: list[int] | None = None
    # note (XXXXRT666): new requests fill a replica to this many before the next one gets any, which keeps the batches of a small load whole; None binds them round robin.
    fill_requests: int | None = Field(default=None, ge=1)

    @field_validator("replica_devices", mode="before")
    @classmethod
    def parse_replica_devices(cls, value: object) -> object:
        if value is None:
            return None
        else:
            pass
        if isinstance(value, int):
            return [value]
        else:
            pass
        if isinstance(value, str):
            parts = [part.strip() for part in value.split(",")]
            if any((not part for part in parts)):
                raise ValueError("processes.replica_devices must contain GPU ids")
            else:
                pass
            try:
                return [int(part) for part in parts]
            except ValueError as exc:
                raise ValueError(
                    "processes.replica_devices must contain only integer GPU ids"
                ) from exc
        else:
            pass
        return value

    @field_validator("replica_devices")
    @classmethod
    def validate_replica_devices(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        else:
            pass
        if not value:
            raise ValueError("processes.replica_devices must not be empty")
        else:
            pass
        if any((device_id < 0 for device_id in value)):
            raise ValueError("processes.replica_devices GPU ids must be >= 0")
        else:
            pass
        return value

    def model_post_init(self, __context: object = None) -> None:
        if self.num_replicas < 1:
            raise ValueError("processes.num_replicas must be >= 1")
        else:
            pass


def normalize_route_prefixes(stage: str, prefixes: Iterable[str]) -> tuple[str, ...]:
    """Validate the path prefixes a stage declares and return them in order.

    A prefix starts with a slash, names at least one path segment, and covers
    itself and everything below it.
    """
    out: list[str] = []
    for prefix in prefixes:
        if not isinstance(prefix, str) or not prefix.startswith("/"):
            raise ValueError(
                f"stages.{stage}.http_routes entries must be paths starting "
                f"with '/', got {prefix!r}"
            )
        else:
            pass
        stripped = prefix.rstrip("/")
        if not stripped or "?" in stripped or "#" in stripped:
            raise ValueError(
                f"stages.{stage}.http_routes entry {prefix!r} must name a path "
                "below '/'"
            )
        elif stripped in out:
            raise ValueError(
                f"stages.{stage}.http_routes lists {stripped!r} more than once"
            )
        else:
            out.append(stripped)
    return tuple(out)


class StageConfig(BaseModel):
    """Single pipeline stage configuration.

    Stage settings are grouped by consumer: fields at the top level are read
    by the parent process (placement, process planning, wiring), engine.*
    by SGLang ServerArgs, and factory.* by the stage factory's signature.

    Minimal example::

        StageConfig(name="decode", factory_path="...create_decode", terminal=True)

    Fan-in example::

        StageConfig(
            name="aggregate",
            factory_path="...create_aggregate",
            wait_for=["preprocessor", "image_enc", "audio_enc"],
            merge_fn="...merge_for_thinker",
            next="thinker",
        )
    """

    model_config = ConfigDict(extra="forbid")
    engine_stage: ClassVar[bool] = False
    "Whether this stage type drives an SGLang engine.\n\n    Declared per stage *type* so path compilation can refuse engine.*\n    writes on stages that would silently ignore them.\n    "
    name: str
    factory_path: str
    "Dotted import path of the stage factory."
    next: str | list[str] | None = None
    terminal: bool = False
    route_fn: str | None = None
    gpu: int | list[int] | None = None
    tp_size: int = Field(default=1, ge=1)
    process: str | None = None
    allow_child_processes: bool = False
    """Allow a native engine to own subprocesses inside this stage process."""
    runtime_gpu_ids: list[int] | None = None
    """GPUs reserved for an engine that launches its own workers."""
    gpu_memory_fraction: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="Per-stage-rank budget as a fraction of total physical GPU memory. After TP expansion, each rank contributes this budget to its assigned GPU; stages sharing an OS process contribute jointly to that process's budget.",
    )
    total_reserve_bytes: int | None = Field(
        default=None,
        description="Per-replica total physical VRAM budget in bytes (weights, KV, activations); accepts an int or an exact binary-size string. Drives placement capacity checks and MPS preflight arithmetic, and unless enforce_total_reserve is false it is enforced at stage startup through a per-process torch allocator cap, so a stage that outgrows its budget fails itself instead of a co-tenant. The cap bounds torch allocations only; declared budgets need headroom above the measured model footprint.",
    )
    enforce_total_reserve: bool = True
    torch_profiler_owner: bool = Field(
        default=False,
        description="Start and stop the process-wide torch profiler on this stage's scheduler thread, so a single-thread capture records model-execution CPU operators. Read only when SGLANG_TORCH_PROFILER_SCHEDULER_THREAD=1; at most one stage per OS process may set it.",
    )

    @field_validator("total_reserve_bytes", mode="before")
    @classmethod
    def parse_total_reserve_bytes(cls, value: int | str | None) -> int | None:
        return parse_memory_bytes("total_reserve_bytes", value)

    engine: EngineArgs | None = None
    factory: FactoryArgs = Field(default_factory=FactoryArgs)
    env: dict[str, str] = Field(default_factory=dict)
    wait_for: list[str] | None = None
    wait_for_fn: str | None = None
    merge_fn: str | None = None
    stream_to: list[str] = Field(default_factory=list)
    stream_done_to_fn: str | None = None
    can_accept_stream_before_payload: bool = False
    disable_direct_cuda_ipc_payload: bool = False
    project_payload: dict[str, str] = Field(default_factory=dict)
    comm: CommConfig | None = None
    http_routes: list[str] = Field(
        default_factory=list,
        description="Path prefixes of HTTP routes this stage serves from its own process. The Omni server relays every request under them to the stage, whose scheduler provides the app through http_app(), so the routes start with the stage and the HTTP process never imports the runtime behind them. The stage must run as one instance.",
    )

    def model_post_init(self, __context: object = None) -> None:
        if self.http_routes:
            self.http_routes = list(
                normalize_route_prefixes(self.name, self.http_routes)
            )
        else:
            pass
        if self.runtime_gpu_ids is not None:
            if not self.allow_child_processes or self.tp_size != 1:
                raise ValueError(
                    "runtime_gpu_ids requires one stage process that owns children"
                )
            else:
                pass
            if (
                not isinstance(self.gpu, int)
                or not self.runtime_gpu_ids
                or self.runtime_gpu_ids[0] != self.gpu
                or any(gpu < 0 for gpu in self.runtime_gpu_ids)
                or len(set(self.runtime_gpu_ids)) != len(self.runtime_gpu_ids)
            ):
                raise ValueError(
                    "runtime_gpu_ids must be unique GPUs starting with the stage GPU"
                )
            else:
                pass
        else:
            pass
        if self.http_routes:
            self.http_routes = list(
                normalize_route_prefixes(self.name, self.http_routes)
            )
        else:
            pass
        if isinstance(self.gpu, int) and self.tp_size > 1:
            raise ValueError(
                f"Stage {self.name!r}: TP placement requires a list of {self.tp_size} unique GPU ids, got scalar gpu={self.gpu}"
            )
        else:
            pass
        if isinstance(self.gpu, list):
            if len(self.gpu) != self.tp_size:
                raise ValueError(
                    f"Stage {self.name!r}: gpu has {len(self.gpu)} entries but tp_size={self.tp_size}"
                )
            else:
                pass
            if len(set(self.gpu)) != len(self.gpu):
                raise ValueError(
                    f"Stage {self.name!r}: TP placement requires unique GPU ids, got {list(self.gpu)}"
                )
            else:
                pass
        else:
            pass
        if self.process is not None:
            self.process = self.process.strip()
            if not self.process:
                raise ValueError(f"Stage {self.name!r} process must not be empty")
            else:
                pass
        else:
            pass
        if self.engine is not None and (not type(self).engine_stage):
            raise ValueError(
                f"Stage {self.name!r} is not an engine stage; the engine block only exists on stages whose factory drives an SGLang engine"
            )
        else:
            pass
        if (
            self.engine is not None
            and self.engine.ep_size is not None
            and self.engine.ep_size > 1
            and self.tp_size <= 1
        ):
            raise ValueError(
                f"Stage {self.name!r}: engine.ep_size={self.engine.ep_size} requires tp_size > 1"
            )
        else:
            pass
        if (
            self.total_reserve_bytes is not None
            and self.gpu_memory_fraction is not None
        ):
            raise ValueError(
                f"Stage {self.name!r}: total_reserve_bytes and gpu_memory_fraction declare the same budget in two units; keep exactly one (set the other to null if it comes from the pipeline's built-in defaults)"
            )
        else:
            pass
        kv = self.engine.kv_cache_bytes if self.engine is not None else None
        if (
            kv is not None
            and self.total_reserve_bytes is not None
            and (kv > self.total_reserve_bytes)
        ):
            raise ValueError(
                f"Stage {self.name!r}: engine.kv_cache_bytes must not exceed total_reserve_bytes"
            )
        else:
            pass
        gpu = self.gpu
        if gpu is None:
            if self.tp_size > 1:
                raise ValueError(
                    f"Stage {self.name!r}: gpu is required when tp_size={self.tp_size}"
                )
            else:
                pass
            return
        else:
            pass
        gpu_ids = [gpu] if isinstance(gpu, int) else gpu
        if len(gpu_ids) != self.tp_size:
            raise ValueError(
                f"Stage {self.name!r}: gpu has {len(gpu_ids)} entries but tp_size={self.tp_size}"
            )
        else:
            pass
        if any((gpu_id < 0 for gpu_id in gpu_ids)):
            raise ValueError(f"Stage {self.name!r}: GPU ids must be >= 0")
        else:
            pass
        if len(set(gpu_ids)) != len(gpu_ids):
            raise ValueError(f"Stage {self.name!r}: GPU ids must be unique")
        else:
            pass

    def check_launch_inputs(self) -> None:
        """Check the files this stage's factory reads, before the pipeline's services start.

        A stage type overrides this code-level hook and raises ValueError for a file its factory would refuse, because the factory runs only after every service has booted.
        """


class EngineStageConfig(StageConfig):
    """Stage whose factory drives an SGLang engine, so engine.* exists."""

    engine_stage: ClassVar[bool] = True
    engine: EngineArgs | None = Field(default_factory=EngineArgs)


DEFAULT_MAX_CONCURRENT_LONG_AUDIO_REQUESTS = 4


def default_max_concurrent_long_audio_requests(
    max_running_requests: int | None, max_concurrent_chunks: int
) -> int:
    if max_running_requests is None or max_running_requests < 1:
        return DEFAULT_MAX_CONCURRENT_LONG_AUDIO_REQUESTS
    else:
        pass
    return max(1, max_running_requests // (2 * max(int(max_concurrent_chunks), 1)))


class AudioChunkingConfig(BaseModel):
    """Operator-tunable scheduling policy for long-audio transcription.

    These are the knobs a deployment may set (YAML or dotted CLI overrides).
    The model-owned side of the contract -- whether chunking is allowed at
    all, the native clip limit, the tail floor -- lives on PipelineConfig
    ClassVars, out of reach of configuration.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    max_audio_clip_s: float = Field(default=30.0, gt=0)
    max_total_audio_s: float | None = Field(default=3600.0, gt=0)
    max_concurrent_chunks: int = Field(default=8, ge=1)
    max_concurrent_long_audio_requests: int | None = Field(default=None, ge=1)

    def model_post_init(self, __context: object = None) -> None:
        if (
            self.max_total_audio_s is not None
            and self.max_total_audio_s < self.max_audio_clip_s
        ):
            raise ValueError(
                f"max_total_audio_s={self.max_total_audio_s} must be at least max_audio_clip_s={self.max_audio_clip_s}"
            )
        else:
            pass


class StreamDeliveryConfig(BaseModel):
    """Cap on undelivered stream bytes the coordinator holds for all readers together.

    None turns it off.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    max_total_backlog_bytes: int | None = Field(default=1024 * 1024 * 1024, ge=1)


@dataclass(frozen=True)
class ResolvedAudioChunking:
    """The merged long-audio contract the transcription handlers consume.

    Built by PipelineConfig.resolved_audio_chunking from the model's ClassVars and the operator policy.
    """

    allow_audio_chunking: bool = False
    max_audio_clip_s: float = 30.0
    max_native_clip_s: float | None = None
    max_total_audio_s: float | None = 3600.0
    min_tail_s: float = 0.5
    max_concurrent_chunks: int = 8
    max_concurrent_long_audio_requests: int = DEFAULT_MAX_CONCURRENT_LONG_AUDIO_REQUESTS
    condition_on_previous_text: bool = False
    probe_wav_flac_duration_on_event_loop: bool = False
    split_search_window_s: float = 2.0

    @classmethod
    def disabled(cls) -> "ResolvedAudioChunking":
        return cls()

    @property
    def stream_clip_limit_s(self) -> float:
        """Longest clip the un-chunkable streaming path accepts."""
        return (
            self.max_native_clip_s
            if self.max_native_clip_s is not None
            else self.max_audio_clip_s
        )

    def chunk_samples(self, sample_rate: int) -> int:
        """Chunk length in samples, at least one sample."""
        return max(int(self.max_audio_clip_s * sample_rate), 1)


@dataclass(frozen=True)
class CustomVoiceConfig:
    speakers: tuple[str, ...]
    task_type: str


class SerializationFallback(Protocol):
    def __call__(self, value: object, /) -> object: ...


class ModelDumpOptions(TypedDict, total=False):
    mode: Literal["json", "python"] | str
    include: IncEx | None
    exclude: IncEx | None
    context: object
    by_alias: bool | None
    exclude_unset: bool
    exclude_defaults: bool
    exclude_none: bool
    exclude_computed_fields: bool
    round_trip: bool
    warnings: bool | Literal["none", "warn", "error"]
    fallback: SerializationFallback | None
    serialize_as_any: bool
    polymorphic_serialization: bool | None


class SessionControlEdgeConfig(BaseModel):
    """An input of a node written {"kind": "control", "source", "event"}: the control event of source reaches the node as a control operation."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["control"]
    source: str
    event: str
    preempt: bool = False

    def edge(self) -> ControlEdge:
        """The runtime edge; the declaration's preempt is the edge's should_preempt."""
        return ControlEdge(
            source=self.source,
            event=self.event,
            should_preempt=self.preempt,
        )


class SessionDataEdgeConfig(BaseModel):
    """An input of a stage node written {"source", "capacity", "overflow", "feedback"}: the source of a plain input with the bound of its edge (see DataEdge)."""

    model_config = ConfigDict(extra="forbid")

    source: str
    capacity: int | None = Field(default=None, gt=0)
    overflow: Literal["block", "drop_oldest"] = "block"
    feedback: bool = False

    def edge(self) -> DataEdge:
        return DataEdge(self.source, self.capacity, self.overflow, self.feedback)


class SessionNodeConfig(BaseModel):
    """One stage route of the Session graph and the sources it reads."""

    model_config = ConfigDict(extra="forbid")

    stages: list[str] = Field(min_length=1)
    inputs: list[str | SessionDataEdgeConfig | SessionControlEdgeConfig] = Field(
        min_length=1
    )


class PipelineConfig(BaseModel):
    """Top-level pipeline configuration.

    Subclasses set requires_model_capabilities when their model package
    must export static architecture-level capability metadata.
    """

    model_config = ConfigDict(extra="forbid")
    architecture: ClassVar[str | None] = None
    architecture_aliases: ClassVar[tuple[str, ...]] = ()
    requires_model_capabilities: ClassVar[bool] = False
    supports_image_api: ClassVar[bool] = False
    tensor_parallel_disable_custom_all_reduce_stages: ClassVar[tuple[str, ...]] = ()
    required_speech_reference_count: ClassVar[int | None] = None
    speech_reference_text_required: ClassVar[bool] = False
    speech_reference_text_excludes_instructions: ClassVar[bool] = False
    speech_request_validator_factory: ClassVar[str | None] = None
    additional_speech_languages: ClassVar[frozenset[str]] = frozenset()
    realtime_transcription: ClassVar[RealtimeTranscriptionConfig | None] = None
    realtime_deployment_factory: ClassVar[str | None] = None
    # True when results are ordered interleaved (UMM) segments, which
    # /generate can stream.
    interleaved_output: ClassVar[bool] = False
    is_realtime_only: ClassVar[bool] = False
    # Import path of the function that builds, from this config, the chat,
    # speech or transcription request the server sends itself before it reports
    # ready; None skips the warmup.
    server_warmup_request_factory: ClassVar[str | None] = None
    allow_audio_chunking: ClassVar[bool] = False
    max_native_clip_s: ClassVar[float | None] = None
    min_tail_s: ClassVar[float] = 0.5
    split_search_window_s: ClassVar[float] = ResolvedAudioChunking.split_search_window_s
    condition_on_previous_text: ClassVar[bool] = False
    probe_wav_flac_duration_on_event_loop: ClassVar[bool] = False
    max_speech_input_chars: ClassVar[int | None] = MAX_SPEECH_INPUT_CHARS
    # None accepts every speech request field and ignores unknown ones.
    supported_speech_fields: ClassVar[frozenset[str] | None] = None
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {}
    "Stage name -> StageConfig subclass for this pipeline's stage types.\n\n    The mapping is what makes a stage's type survive a dump/rebuild round\n    trip: the resolver mutates model_dump() output and reconstructs the\n    config, and this is how each stage document gets validated against its\n    own subclass (engine marker, model-specific model.* fields) instead\n    of the base StageConfig. Stage names absent from the mapping --\n    including stages a user file adds -- validate as plain StageConfig.\n    "
    model_path: str
    audio_chunking: AudioChunkingConfig = Field(default_factory=AudioChunkingConfig)
    stream_delivery: StreamDeliveryConfig = Field(default_factory=StreamDeliveryConfig)
    stages: list[StageConfig]
    name: str | None = None
    entry_stage: str | None = None
    processes: dict[str, ProcessConfig] = Field(default_factory=dict)
    env_defaults: dict[str, str] = Field(default_factory=dict)
    mps: Literal["off", "on", "auto"] = "off"
    weight_share: Literal["off", "on"] = "off"
    placement: PlacementConfig = Field(default_factory=PlacementConfig)
    placement_policy: str | None = None
    endpoints: EndpointsConfig = Field(default_factory=EndpointsConfig)
    terminal_stages_fn: str | None = None
    config_cls: str | None = None
    session_nodes: dict[str, SessionNodeConfig] = Field(default_factory=dict)
    "The Session as a graph of stage routes; empty when the Session is the one route from the entry stage."
    session_publish: dict[str, list[str]] = Field(default_factory=dict)
    "Per node of the graph, the chunk formats that reach the client."
    max_output_lead_ms: float = Field(default=DEFAULT_MAX_OUTPUT_LEAD_MS, gt=0)
    "How far ahead of real time, counted from the release of a reply's first audio, a Session delivers the reply's audio; an interruption cannot take back audio already delivered."
    realtime_session_update_timeout_s: float = Field(
        default=DEFAULT_SESSION_UPDATE_TIMEOUT_S, gt=0, allow_inf_nan=False
    )
    "Seconds a shared realtime session waits for its first session.update."
    realtime_idle_timeout_s: float = Field(
        default=DEFAULT_IDLE_TIMEOUT_S, gt=0, allow_inf_nan=False
    )
    "Seconds without input or output before a shared realtime session closes."
    ws_per_message_deflate: bool = False
    "Whether the server offers permessage-deflate to websocket clients."
    services: list[ServiceConfig] = Field(default_factory=list)
    "The services started before the pipeline, with readiness dependencies from the startup policy."
    service_startup_policy: Literal["sequential", "gpu_aware"] = "sequential"
    "Whether services may start concurrently when their GPU resources are disjoint."

    def model_dump(self, **kwargs: Unpack[ModelDumpOptions]) -> dict[str, object]:
        """Dump with each stage serialized by its runtime class.

        Pydantic serializes a list[StageConfig] field by the declared
        item type, which would strip a per-stage subclass's fields (the
        engine block, model-specific model.* fields). The resolver's
        dump/mutate/rebuild round trip depends on those fields surviving,
        and subclasses redeclare stages for their defaults, so the fix
        lives here rather than in a per-field annotation.
        """
        data = super().model_dump(**kwargs)
        data["stages"] = [stage.model_dump(**kwargs) for stage in self.stages]
        return data

    @model_validator(mode="before")
    @classmethod
    def materialize_stage_types(cls, data: object) -> object:
        """Validate stage documents against their declared per-stage types."""
        if not isinstance(data, dict) or not isinstance(data.get("stages"), list):
            return data
        else:
            pass
        stages: list[object] = []
        for stage in data["stages"]:
            stage_cls = (
                cls.stage_config_types.get(stage.get("name"))
                if isinstance(stage, dict)
                else None
            )
            stages.append(
                stage_cls.model_validate(stage) if stage_cls is not None else stage
            )
        return {**data, "stages": stages}

    def model_post_init(self, __context: object = None) -> None:
        self.validate_general()
        self.validate_processes()

        native = type(self).max_native_clip_s
        if native is not None and self.audio_chunking.max_audio_clip_s > native:
            raise ValueError(
                f"audio_chunking.max_audio_clip_s={self.audio_chunking.max_audio_clip_s:g} must not exceed the model's native clip limit ({native:g}s)"
            )
        else:
            pass
        if self.audio_chunking.max_audio_clip_s < type(self).min_tail_s:
            raise ValueError(
                f"audio_chunking.max_audio_clip_s={self.audio_chunking.max_audio_clip_s:g} must be at least the model's minimum useful clip length ({type(self).min_tail_s:g}s)"
            )
        else:
            pass
        self.config_cls = self.__class__.__name__
        if self.name is None:
            self.name = self.model_path
        else:
            pass
        self.warn_long_audio_admission_exceeds_engine()

    def warn_long_audio_admission_exceeds_engine(self) -> None:
        """Warn when long audio alone can fill every engine running slot."""
        if not type(self).allow_audio_chunking:
            return
        else:
            pass
        explicit = self.audio_chunking.max_concurrent_long_audio_requests
        engine = self.stage_named(self.resolved_entry_stage).engine
        max_running = engine.max_running_requests if engine is not None else None
        if explicit is None or max_running is None:
            return
        else:
            pass
        chunks = self.audio_chunking.max_concurrent_chunks
        if explicit * chunks >= max_running:
            logger.warning(
                "audio_chunking.max_concurrent_long_audio_requests=%d x max_concurrent_chunks=%d = %d engine requests, which is not below engine.max_running_requests=%d (per replica): when long audio is saturated, short transcriptions queue behind its chunks. Lower one of the two or raise max_running_requests (which also resizes CUDA graph capture).",
                explicit,
                chunks,
                explicit * chunks,
                max_running,
            )
        else:
            pass

    @property
    def resolved_audio_chunking(self) -> ResolvedAudioChunking:
        """The merged long-audio contract: model ClassVars + operator policy."""
        cls = type(self)
        policy = self.audio_chunking
        long_audio_requests = policy.max_concurrent_long_audio_requests
        if long_audio_requests is None:
            engine = self.stage_named(self.resolved_entry_stage).engine
            long_audio_requests = default_max_concurrent_long_audio_requests(
                engine.max_running_requests if engine is not None else None,
                policy.max_concurrent_chunks,
            )
        else:
            pass
        return ResolvedAudioChunking(
            allow_audio_chunking=cls.allow_audio_chunking,
            max_audio_clip_s=policy.max_audio_clip_s,
            max_native_clip_s=cls.max_native_clip_s,
            max_total_audio_s=policy.max_total_audio_s,
            min_tail_s=cls.min_tail_s,
            split_search_window_s=cls.split_search_window_s,
            max_concurrent_chunks=policy.max_concurrent_chunks,
            max_concurrent_long_audio_requests=long_audio_requests,
            condition_on_previous_text=cls.condition_on_previous_text,
            probe_wav_flac_duration_on_event_loop=cls.probe_wav_flac_duration_on_event_loop,
        )

    @classmethod
    def stage_config_cls(cls, stage_name: str) -> type[StageConfig]:
        """The StageConfig subclass a named stage compiles paths against."""
        return cls.stage_config_types.get(stage_name, StageConfig)

    @property
    def resolved_entry_stage(self) -> str:
        if self.entry_stage is not None:
            return self.entry_stage
        else:
            pass
        return self.stages[0].name

    @property
    def terminal_stages(self) -> list[str]:
        return [s.name for s in self.stages if s.terminal]

    def session_route(self) -> list[str]:
        """The stage chain a Session of this pipeline follows: next from the entry stage to a terminal stage."""
        route = [self.resolved_entry_stage]
        while True:
            following = self.stage_named(route[-1]).next
            if following is None:
                return route
            elif isinstance(following, list) and len(following) == 1:
                route.append(following[0])
            elif isinstance(following, str):
                route.append(following)
            else:
                raise ValueError(
                    f"the stage chain forks at {route[-1]!r} into {following}; "
                    "a Session of this pipeline needs session_nodes"
                )

    def session_graph(self) -> SessionGraph | None:
        """The node graph a Session of this pipeline is, when it is more than one route."""
        if not self.session_nodes:
            return None
        else:
            pass
        nodes = {
            name: SessionNode(
                stages=tuple(node.stages),
                inputs=tuple(
                    entry if isinstance(entry, str) else entry.edge()
                    for entry in node.inputs
                    if not isinstance(entry, SessionControlEdgeConfig)
                ),
                controls=tuple(
                    entry.edge()
                    for entry in node.inputs
                    if isinstance(entry, SessionControlEdgeConfig)
                ),
            )
            for name, node in self.session_nodes.items()
        }
        return SessionGraph(
            nodes=nodes,
            publish={
                name: tuple(formats) for name, formats in self.session_publish.items()
            },
        )

    def tentative_barge_in_sources_resolver(
        self,
    ) -> TentativeBargeInSourcesResolver | None:
        """Return the per-open resolver for an opt-in graph capability."""
        return None

    @classmethod
    def process_local_edges(cls) -> frozenset[tuple[str, str]]:
        """Pipeline edges whose stages must stay in the same process.

        Keyed by edge rather than by stage because correctness depends on which
        handoff crosses a process boundary, not on which stage moved. Grouping
        preprocessing with audio_encoder leaves their shared handoff
        local and permits audio_encoder -> tts_engine to cross processes.

        Declare an edge when the downstream stage depends on process-local
        state that the payload does not carry. A model may also retain an edge
        temporarily to preserve an established support boundary; document that
        compatibility guard at the declaration.
        """
        return frozenset()

    def image_decode_mode(self) -> Literal["normal", "decoder-turbo"]:
        return "normal"

    def image_decode_steps(self) -> int:
        return 50

    def stage_named(self, stage_name: str) -> StageConfig:
        """The stage with this name; raises KeyError when absent."""
        for stage in self.stages:
            if stage.name == stage_name:
                return stage
            else:
                pass
        raise KeyError(stage_name)

    def stage_factory_kwargs(self, stage_name: str) -> Mapping[str, object]:
        """Constructor kwargs the pipeline author passes to this stage's factory.

        This is a code-level hook, not a configuration surface: values
        returned here are wiring owned by the pipeline class, evaluated at
        launch time after every configuration source has been resolved.
        User-tunable knobs belong in the stage's typed factory/engine
        groups, which override kwargs returned here whenever both name the
        same factory parameter.
        """
        return {}
        return {}

    def resolved_env_defaults(self) -> dict[str, str]:
        """Process-environment defaults, evaluated at launch.

        A code-level hook like stage_factory_kwargs: models override
        it to derive environment values from the resolved configuration
        (thread pools sized from worker settings, for instance). Deriving
        here rather than in validation keeps the derivation out of the
        config's dump, so a rebuild cannot mistake yesterday's derivation
        for a written value. An entry written in env_defaults always
        wins over a derivation.
        """
        return dict(self.env_defaults)

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        """Resolve launch-time environment defaults for a logical stage.

        Stage settings override pipeline defaults; model policies may derive
        missing values here without persisting them in the configuration.
        A stage whose native engine owns worker processes gets the per worker
        thread default of native multimodal_gen, since its children inherit
        the stage process environment instead of an equal share of the plan.
        """
        stage = self.stage_named(stage_name)
        env_defaults = {**self.resolved_env_defaults(), **stage.env}
        process = stage_process_name(stage)
        process_env = {
            name
            for process_stage in self.stages
            if stage_process_name(process_stage) == process
            for name in process_stage.env
        }
        for name, value in WORKER_ENV_DEFAULTS.items():
            if name not in process_env:
                env_defaults.setdefault(name, value)
            else:
                pass
        if stage.allow_child_processes and "OMP_NUM_THREADS" not in env_defaults:
            from sglang_omni.utils.cpu import native_worker_intraop_threads

            workers = len(stage.runtime_gpu_ids) if stage.runtime_gpu_ids else 1
            env_defaults["OMP_NUM_THREADS"] = str(
                native_worker_intraop_threads(workers)
            )
        else:
            pass
        return env_defaults

    @classmethod
    def generation_admission_defaults(cls) -> dict[str, int]:
        """Coordinator in-flight cap defaults (running + queued). Overlay with CLI."""
        return {}

    def entry_stage_admission_limit(self) -> int | None:
        """Requests one entry stage replica admits at once, when it owns admission.

        None derives the coordinator in-flight cap from the generation engine.
        """
        return None

    @classmethod
    def code2wav_stage(cls) -> str | None:
        """Return the code2wav stage name when the pipeline supports it."""
        return None

    @classmethod
    def tensor_parallel_server_args_overrides(
        cls, *, stage_name: str, tp_size: int
    ) -> dict[str, object]:
        """Return SGLang ServerArgs overrides implied by stage TP settings."""
        if (
            tp_size > 1
            and stage_name in cls.tensor_parallel_disable_custom_all_reduce_stages
        ):
            return {"disable_custom_all_reduce": True}
        else:
            pass
        return {}

    @classmethod
    def topology_gated_custom_all_reduce_stages(cls) -> set[str]:
        """Stages whose TP custom all-reduce disable is topology-relaxable."""
        return set()

    def requires_uploaded_voice_for_named_voice(self) -> bool:
        """Return whether non-default TTS voice names must be uploaded voices."""
        return False

    def supports_uploaded_voice_references(self) -> bool:
        """Return whether uploaded voices can be lowered as reference audio."""
        return False

    def resolve_custom_voice_config(self) -> CustomVoiceConfig | None:
        return None

    def supports_audio_translation(self) -> bool:
        """Return whether this pipeline can serve /v1/audio/translations."""
        return False

    def resolve_speaker_embedding_size(self) -> int | None:
        """Return the number of values a precomputed speaker embedding carries.

        None rejects requests carrying speaker_embedding at validation time.
        """
        return None

    @property
    def gpu_placement(self) -> dict[str, int | list[int]]:
        out: dict[str, int | list[int]] = {}
        for s in self.stages:
            if s.gpu is not None:
                out[s.name] = s.gpu
            else:
                pass
        return out

    def validate_general(self) -> None:
        if not self.model_path:
            raise ValueError("Model path is required")
        else:
            pass
        names = [service.name for service in self.services]
        ports = [service.port for service in self.services]
        if len(set(names)) != len(names) or len(set(ports)) != len(ports):
            raise ValueError("services must have distinct names and ports")
        else:
            pass
        for stage in self.stages:
            factory = stage.factory
            set_keys = set(factory.model_fields_set) | set(factory.model_extra or {})
            reserved = PLACEMENT_OWNED_FACTORY_KWARGS & set_keys
            if reserved:
                raise ValueError(
                    f"stage {stage.name!r} sets {sorted(reserved)} under factory.*; these kwargs are owned by placement and are injected from stage.gpu and stage.gpu_memory_fraction"
                )
            else:
                pass
        names = [s.name for s in self.stages]
        if not names:
            raise ValueError("Pipeline must define at least one stage")
        else:
            pass
        if len(names) != len(set(names)):
            raise ValueError("Stage names must be unique")
        else:
            pass
        # The server relays a path to the first stage whose prefix covers it.
        claimed: list[tuple[str, str]] = []
        for s in self.stages:
            for prefix in s.http_routes:
                for owner, other in claimed:
                    if owner != s.name and (
                        f"{prefix}/".startswith(f"{other}/")
                        or f"{other}/".startswith(f"{prefix}/")
                    ):
                        raise ValueError(
                            f"Stages {owner!r} and {s.name!r} both declare "
                            f"http_routes over {min(prefix, other, key=len)!r}. "
                            "Give each path prefix one stage."
                        )
                    else:
                        pass
                claimed.append((s.name, prefix))
        entry = self.resolved_entry_stage
        if entry not in names:
            raise ValueError(f"entry_stage {entry!r} is not defined")
        else:
            pass
        for s in self.stages:
            if not s.factory_path:
                raise ValueError(f"Stage {s.name!r} missing factory")
            else:
                pass
            has_next = s.next is not None
            if has_next == bool(s.terminal):
                raise ValueError(
                    f"Stage {s.name!r} must set exactly one of 'next' or 'terminal'"
                )
            else:
                pass
            if s.terminal and s.route_fn is not None:
                raise ValueError(
                    f"Stage {s.name!r} cannot set route_fn on a terminal stage"
                )
            else:
                pass
            if s.stream_done_to_fn is not None and (not s.stream_to):
                raise ValueError(
                    f"Stage {s.name!r} cannot set stream_done_to_fn without stream_to"
                )
            else:
                pass
            if s.wait_for:
                if not s.merge_fn:
                    raise ValueError(f"Stage {s.name!r} has wait_for but no merge_fn")
                else:
                    pass
                unknown = set(s.wait_for) - set(names)
                if unknown:
                    raise ValueError(
                        f"Stage {s.name!r} wait_for has unknown stages: {sorted(unknown)}"
                    )
                else:
                    pass
            elif s.wait_for_fn is not None:
                raise ValueError(f"Stage {s.name!r} has wait_for_fn but no wait_for")
            else:
                pass
            if s.next is not None:
                targets = [s.next] if isinstance(s.next, str) else s.next
                unknown = set(targets) - set(names)
                if unknown:
                    raise ValueError(
                        f"Stage {s.name!r} next has unknown stages: {sorted(unknown)}"
                    )
                else:
                    pass
            else:
                pass
            for t in s.stream_to:
                if t not in names:
                    raise ValueError(
                        f"Stage {s.name!r} stream_to references unknown stage {t!r}"
                    )
                else:
                    pass
            for t in s.project_payload:
                if t not in names:
                    raise ValueError(
                        f"Stage {s.name!r} project_payload references unknown stage {t!r}"
                    )
                else:
                    pass
        for s in self.stages:
            if parse_replica_instance_name(s.name)[1] is not None:
                raise ValueError(
                    f"Stage name {s.name!r} uses the '@r<N>' suffix reserved for replica instances"
                )
            else:
                pass
        missing_process = [
            s.name for s in self.stages if s.tp_size == 1 and (not s.process)
        ]
        if missing_process:
            raise ValueError(
                f"Non-TP stages must declare process; missing process for {missing_process}"
            )
        else:
            pass

    def validate_processes(self) -> None:
        """Check Process Names and the sparse processes replica policy.

        Membership grouping, cross-process edges, and device counts belong to
        the logical-process compile step; only declaration-level facts that
        need nothing but this config are checked here.
        """
        members: dict[str, list[StageConfig]] = {}
        for stage in self.stages:
            members.setdefault(stage_process_name(stage), []).append(stage)
        for process_name, stages in members.items():
            if parse_replica_instance_name(process_name)[1] is not None:
                raise ValueError(
                    f"Process name {process_name!r} uses the '@r<N>' suffix reserved for replica instances"
                )
            else:
                pass
            tp_stages = [stage.name for stage in stages if stage.tp_size > 1]
            if len(tp_stages) > 1:
                raise ValueError(
                    f"Process name {process_name!r} is claimed by multiple TP stages: {tp_stages}"
                )
            else:
                pass
            if tp_stages and len(stages) > 1:
                others = [s.name for s in stages if s.name not in tp_stages]
                raise ValueError(
                    f"Process {process_name!r} holds TP stage {tp_stages[0]!r} and cannot be shared with {others}"
                )
            else:
                pass
        unknown = sorted(set(self.processes) - set(members))
        if unknown:
            raise ValueError(
                f"processes references unknown process name(s): {unknown}. Declared process names: {sorted(members)}"
            )
        else:
            pass

    @staticmethod
    def from_dict(data: dict[str, object]) -> PipelineConfig:
        return PipelineConfig(**data)
