# SPDX-License-Identifier: Apache-2.0
"""AmphionLive Thinker engine construction and warmup."""

from __future__ import annotations

from typing import ClassVar

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.server_args import ServerArgs
from transformers import PreTrainedTokenizerBase

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.amphionlive.config import (
    DEFAULT_COALESCE_MS,
    DEFAULT_ENABLE_CUDA_GRAPH,
    DEFAULT_IDLE_PAUSE,
    DEFAULT_MAX_SESSIONS,
    EXTRA_THINKER_REQUEST_SLOTS,
    QuantizationKind,
    thinker_server_defaults,
)
from sglang_omni.models.amphionlive.fusion import DuplexHeads
from sglang_omni.models.amphionlive.session_adapters import AmphionLiveThinkerAdapter
from sglang_omni.models.amphionlive.spec import (
    FRAME_DURATION_MS,
    AmphionLiveSpec,
    SessionPromptLayout,
)
from sglang_omni.models.amphionlive.thinker import (
    AMPHIONLIVE_QWEN3_ARCH,
    AMPHIONLIVE_QWEN35_ARCH,
    HYBRID_DECODE_GRAPH_BUFFER_SLOTS,
    AmphionLiveBackboneModel,
    AmphionLiveThinkerRunner,
    DecodeEmbeddingBufferMixin,
    register_amphionlive_models,
)
from sglang_omni.models.amphionlive.thinker_state import (
    RECENT_USER_HISTORY_FRAMES,
    AmphionLiveSessionState,
    AmphionLiveUnitRequestData,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, SessionOperation, TimedChunk
from sglang_omni.scheduling.engine_factory import SGLangGenerationEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    get_decode_cuda_graph_max_bs,
    validate_generation_batch_policy,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.utils.device import resolve_concrete_device

DEFAULT_CONTEXT_LENGTH = 16384
DEFAULT_OPENING_SYSTEM_TOKENS = 24
EngineOverrideValue = str | int | float | bool | list[int] | list[str] | None


def capped_buckets(candidates: tuple[int, ...], capacity: int) -> list[int]:
    return [size for size in candidates if size < capacity] + [capacity]


def build_prefill_token_buckets(max_open_sessions: int) -> list[int]:
    """Cover continuation batches and one or two concurrent opening prefills."""
    target_cap = max(1, int(max_open_sessions))
    candidates = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
    buckets = capped_buckets(candidates, target_cap)
    opening_positions = DEFAULT_OPENING_SYSTEM_TOKENS + 1
    return sorted(
        set(buckets) | {opening_positions * n for n in range(1, min(2, target_cap) + 1)}
    )


def build_hybrid_decode_cuda_graph_bs(max_batch_size: int) -> list[int]:
    """Build decode graph buckets up to the maximum batch size."""
    target_cap = max(1, int(max_batch_size))
    candidates = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    return capped_buckets(candidates, target_cap)


class AmphionLiveThinkerEngineBuilder(SGLangGenerationEngineBuilder):
    """Build the SGLang-Omni Stage 1 Thinker scheduler for Qwen3.5 9B and Qwen3 4B/1.7B."""

    model_name: str = "AmphionLive Thinker"
    context_length: int = DEFAULT_CONTEXT_LENGTH
    supports_context_length_override: ClassVar[bool] = True
    supports_breakable_prefill_cuda_graph: bool = True
    supports_full_prefill_cuda_graph: bool = True
    tokenizer: PreTrainedTokenizerBase
    layout: SessionPromptLayout
    heads: DuplexHeads
    runner: AmphionLiveThinkerRunner
    adapter: AmphionLiveThinkerAdapter

    def __init__(
        self,
        spec: AmphionLiveSpec,
        *,
        max_open_sessions: int = DEFAULT_MAX_SESSIONS,
        idle_pause: bool = DEFAULT_IDLE_PAUSE,
        quantization: QuantizationKind | None = None,
        enable_prefill_cuda_graph: bool = DEFAULT_ENABLE_CUDA_GRAPH,
        prefill_coalesce_wait_ms: float = DEFAULT_COALESCE_MS,
    ) -> None:
        self.spec: AmphionLiveSpec = spec
        self.max_open_sessions: int = max(1, int(max_open_sessions))
        self.idle_pause: bool = bool(idle_pause)
        self.quantization: QuantizationKind | None = quantization
        self.enable_prefill_cuda_graph: bool = bool(enable_prefill_cuda_graph)
        self.prefill_coalesce_wait_ms: float = max(0.0, float(prefill_coalesce_wait_ms))
        if spec.is_hybrid_backbone:
            self.model_arch_override = AMPHIONLIVE_QWEN35_ARCH
        else:
            self.model_arch_override = AMPHIONLIVE_QWEN3_ARCH

    def generation_defaults(
        self, *, dtype: str
    ) -> dict[str, str | int | float | bool | list[int]]:
        # note (yutong): Colocated Perception and Talker stages share the GPU memory budget.
        kv_token_budget = max(self.context_length, self.max_open_sessions * 4096)
        use_prefill_graph = (
            self.enable_prefill_cuda_graph and not self.spec.is_hybrid_backbone
        )
        defaults: dict[str, str | int | float | bool | list[int]] = {
            **thinker_server_defaults(self.max_open_sessions, self.quantization),
            "max_total_tokens": kv_token_budget,
            "dtype": dtype,
            "disable_cuda_graph": not self.enable_prefill_cuda_graph,
            "sampling_backend": "pytorch",
            "trust_remote_code": False,
            "enable_torch_compile": False,
        }
        if use_prefill_graph:
            defaults["cuda_graph_backend_prefill"] = CudaGraphBackend.BREAKABLE
            defaults["cuda_graph_bs_prefill"] = build_prefill_token_buckets(
                self.max_open_sessions
            )
        else:
            defaults["cuda_graph_backend_prefill"] = CudaGraphBackend.DISABLED
        return defaults

    def adjust_overrides(self, overrides: dict[str, EngineOverrideValue]) -> None:
        if (
            self.spec.is_hybrid_backbone
            and not bool(overrides.get("disable_cuda_graph"))
            and "cuda_graph_bs" not in self.server_args_overrides
        ):
            overrides["cuda_graph_bs"] = build_hybrid_decode_cuda_graph_bs(
                int(overrides["cuda_graph_max_bs"])
            )
        else:
            pass

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        validate_generation_batch_policy(
            model_name=self.model_name,
            server_args=server_args,
            allowed_prefill_backends=self.allowed_prefill_cuda_graph_backends(),
        )

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        model = model_worker.model_runner.model
        server_config = resolved_view(server_args)
        maximum_decode_batch_size = get_decode_cuda_graph_max_bs(server_args)
        target_slots = max(
            HYBRID_DECODE_GRAPH_BUFFER_SLOTS,
            int(server_config.max_running_requests or 1),
            int(maximum_decode_batch_size or 1),
        )
        assert isinstance(model, DecodeEmbeddingBufferMixin)
        model.ensure_decode_embeds_buffer(target_slots)

    def validate_after_model_setup(
        self, model: torch.nn.Module, server_args: ServerArgs
    ) -> None:
        assert isinstance(model, DecodeEmbeddingBufferMixin)
        buffer = model.decode_embeds_buffer
        model_buffer_batch_size = int(buffer.shape[0]) if buffer is not None else None
        validate_generation_batch_policy(
            model_name=self.model_name,
            server_args=server_args,
            model_buffer_bs=model_buffer_batch_size,
            allowed_prefill_backends=self.allowed_prefill_cuda_graph_backends(),
        )

    def customize_server_args(self, server_args: ServerArgs) -> None:
        server_config = resolved_view(server_args)
        if (
            server_config.cuda_graph_config.prefill.backend == CudaGraphBackend.FULL
            and server_config.cuda_graph_config.prefill.full_prefill_max_req is None
        ):
            server_config.cuda_graph_config.prefill.full_prefill_max_req = (
                self.max_open_sessions + EXTRA_THINKER_REQUEST_SLOTS
            )
        else:
            pass

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_amphionlive_models()
        self.tokenizer = get_tokenizer(checkpoint_dir)
        self.layout = SessionPromptLayout.from_spec(self.tokenizer, self.spec)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> AmphionLiveThinkerRunner:
        self.runner = AmphionLiveThinkerRunner(
            model_worker,
            output_proc,
            spec=self.spec,
            heads=self.heads,
            layout=self.layout,
            tokenizer=self.tokenizer,
        )
        return self.runner

    def make_adapters(self, model: AmphionLiveBackboneModel) -> tuple[None, None]:
        if int(model.config.hidden_size) != self.spec.hidden_size:
            raise ValueError(
                "Thinker hidden_size differs from amphionlive.json: "
                f"{model.config.hidden_size} != {self.spec.hidden_size}"
            )
        else:
            pass
        device = model.get_input_embeddings().weight.device
        self.heads = DuplexHeads.from_spec(self.spec, device=device)
        self.adapter = AmphionLiveThinkerAdapter(
            model,
            self.heads,
            spec=self.spec,
            layout=self.layout,
            tokenizer=self.tokenizer,
            context_length=self.context_length,
            default_idle_pause=self.idle_pause,
            prefill_coalesce_wait_ms=self.prefill_coalesce_wait_ms,
        )
        return None, None

    def extra_scheduler_kwargs(
        self,
    ) -> dict[str, AmphionLiveThinkerAdapter | int | float | bool]:
        return {
            "session_adapter": self.adapter,
            "request_build_max_workers": 1,
            "prefill_coalesce_requests": 0,
            "prefill_coalesce_wait_ms": self.prefill_coalesce_wait_ms,
            "prefill_coalesce_when_idle": self.prefill_coalesce_wait_ms > 0.0,
        }

    def post_scheduler_setup(
        self,
        scheduler: OmniScheduler[AmphionLiveUnitRequestData],
        model_runner: ModelRunner[AmphionLiveUnitRequestData],
    ) -> None:
        self.adapter.bind_scheduler(scheduler)
        if scheduler.server_args.skip_server_warmup:
            return
        else:
            if not resolved_view(scheduler.server_args).disable_cuda_graph:
                self.runner.capture_header_fusion()
            else:
                pass
            self.warm_up_sessions(scheduler)

    def prepare_warmup_replay(
        self,
        state: AmphionLiveSessionState,
        replay_frames: int,
        max_input_tokens: int,
    ) -> bool:
        """Stop before the next replay exceeds the session context or scheduler KV limit."""
        frame_tokens, burst_tokens = self.adapter.next_frame_token_counts(state)
        positions = state.position_count + replay_frames + frame_tokens
        if (
            positions + burst_tokens > self.adapter.context_length
            or positions >= max_input_tokens
        ):
            return False
        else:
            _, embedding, _ = state.recent_users[-1]
            state.pending_replay_users = [embedding] * replay_frames
            return True

    @torch.inference_mode()
    def warm_up_sessions(
        self, scheduler: OmniScheduler[AmphionLiveUnitRequestData]
    ) -> None:
        bridge = scheduler.session_bridge
        assert bridge is not None
        frame = torch.zeros(self.spec.encoder_dim)
        for batch_size in range(1, min(2, self.max_open_sessions) + 1):
            identities = [
                SessionIdentity(f"thinker-warmup-{batch_size}-{row}")
                for row in range(batch_size)
            ]
            request = OmniRequest(
                inputs=None,
                params={
                    "system_ids": [self.spec.pad_token_id]
                    * DEFAULT_OPENING_SYSTEM_TOKENS
                },
            )
            try:
                for identity in identities:
                    bridge.apply_operation(
                        StagePayload(identity.id, request, None),
                        SessionOperation("open", identity, ("thinker",)),
                    )
                warm_replay = self.spec.is_hybrid_backbone and batch_size == 1
                # note (yutong): Replay can include the entire history plus the yield slot before the current frame.
                warmup_frames = RECENT_USER_HISTORY_FRAMES + 2 if warm_replay else 2
                for sequence in range(
                    -1 if self.spec.is_hybrid_backbone else 0, warmup_frames
                ):
                    if sequence >= 2 and not self.prepare_warmup_replay(
                        self.adapter.states[identities[0]],
                        sequence,
                        scheduler.max_req_input_len,
                    ):
                        break
                    else:
                        pass
                    chunk = TimedChunk(
                        "audio",
                        sequence * FRAME_DURATION_MS,
                        FRAME_DURATION_MS,
                        sequence,
                        b"",
                        "pcm16",
                    )
                    for identity in identities:
                        payload = StagePayload(
                            f"{identity.id}-{sequence}",
                            request,
                            {"encoder_frame": frame},
                        )
                        if sequence < 0:
                            payload.request_id = identity.id
                            opening_unit = bridge.units_by_request_id[identity.id]
                            unit_request = self.adapter.build(
                                identity, opening_unit.chunk, payload
                            )
                            scheduler.enqueue_built_request(
                                payload, False, unit_request
                            )
                            continue
                        else:
                            pass
                        unit = bridge.accept(
                            payload,
                            SessionOperation("append", identity, ("thinker",), chunk),
                        )
                        bridge.prepare_unit(unit, payload)
                        unit_request = self.adapter.build(identity, chunk, payload)
                        unit_request.req.sampling_params.max_new_tokens = 1
                        scheduler.enqueue_built_request(payload, False, unit_request)
                    batch = scheduler.get_next_batch_to_run()
                    if batch is None or len(batch.reqs) != batch_size:
                        raise RuntimeError(
                            f"Thinker warmup could not schedule batch of {batch_size}"
                        )
                    else:
                        scheduler.cur_batch = batch
                    result = scheduler.run_batch(batch)
                    if not isinstance(result, GenerationBatchResult):
                        raise RuntimeError("Thinker warmup forward failed")
                    else:
                        scheduler.process_batch_result(batch, result)
                    scheduler.last_batch = batch
                    completed = set()
                    while not scheduler.outbox.empty():
                        message = scheduler.outbox.get_nowait()
                        if message.type == "error":
                            raise RuntimeError(f"Thinker warmup failed: {message.data}")
                        elif message.type == "result":
                            completed.add(message.request_id)
                        else:
                            pass
                    if completed != {
                        (identity.id if sequence < 0 else f"{identity.id}-{sequence}")
                        for identity in identities
                    }:
                        raise RuntimeError(
                            "Thinker warmup did not finish all session units"
                        )
                    else:
                        for request_id in completed:
                            scheduler.completed_request_ids.pop(request_id, None)
                if scheduler.get_next_batch_to_run() is not None:
                    raise RuntimeError("Unexpected pending batch after Thinker warmup")
                else:
                    scheduler.last_batch = scheduler.cur_batch = None
            finally:
                bridge.close_open_sessions()

    def build_runtime(
        self,
        *,
        model_worker: ModelWorker,
        model: AmphionLiveBackboneModel,
        output_proc: SGLangOutputProcessor,
        tree_cache: BasePrefixCache,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        server_args: ServerArgs,
        model_config: ModelConfig,
    ) -> tuple[OmniScheduler[AmphionLiveUnitRequestData], AmphionLiveThinkerRunner]:
        hidden_output_proc = SGLangOutputProcessor(capture_hidden=True)
        return super().build_runtime(
            model_worker=model_worker,
            model=model,
            output_proc=hidden_output_proc,
            tree_cache=tree_cache,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            server_args=server_args,
            model_config=model_config,
        )


def create_thinker_scheduler(
    model_path: str,
    *,
    dtype: str = "bfloat16",
    device: str | None = None,
    gpu_id: int | None = None,
    max_open_sessions: int = DEFAULT_MAX_SESSIONS,
    idle_pause: bool = DEFAULT_IDLE_PAUSE,
    quantization: QuantizationKind | None = None,
    enable_prefill_cuda_graph: bool = DEFAULT_ENABLE_CUDA_GRAPH,
    prefill_coalesce_wait_ms: float = DEFAULT_COALESCE_MS,
    server_args_overrides: dict[str, EngineOverrideValue] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler[AmphionLiveUnitRequestData]:
    """Create the SGLang-Omni Stage 1 Thinker scheduler for an exported AmphionLive model."""
    resolved_device = resolve_concrete_device(device, gpu_id)
    spec = AmphionLiveSpec.from_model_dir(model_path)
    builder = AmphionLiveThinkerEngineBuilder(
        spec,
        max_open_sessions=max_open_sessions,
        idle_pause=idle_pause,
        quantization=quantization,
        enable_prefill_cuda_graph=enable_prefill_cuda_graph,
        prefill_coalesce_wait_ms=prefill_coalesce_wait_ms,
    )
    return builder.build(
        model_path,
        dtype=dtype,
        device=resolved_device.type,
        gpu_id=resolved_device.index,
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )
