# SPDX-License-Identifier: Apache-2.0
"""AmphionLive Thinker engine construction."""

from __future__ import annotations

from typing import ClassVar, Literal

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.server_args import ServerArgs
from transformers import PreTrainedTokenizerBase

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.amphionlive.config import (
    EXTRA_THINKER_REQUEST_SLOTS,
    AmphionLiveWindow,
    QuantizationKind,
    thinker_server_defaults,
)
from sglang_omni.models.amphionlive.fusion import DuplexHeads
from sglang_omni.models.amphionlive.prefill_fusion import AmphionLiveUnitRequestData
from sglang_omni.models.amphionlive.prompt_layout import SessionPromptLayout
from sglang_omni.models.amphionlive.session_adapters import AmphionLiveThinkerAdapter
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.models.amphionlive.thinker import AmphionLiveThinkerRunner
from sglang_omni.models.amphionlive.thinker_backbone import (
    AMPHIONLIVE_QWEN3_ARCH,
    AMPHIONLIVE_QWEN35_ARCH,
    HYBRID_DECODE_GRAPH_BUFFER_SLOTS,
    AmphionLiveBackboneModel,
    DecodeEmbeddingBufferMixin,
    register_amphionlive_models,
)
from sglang_omni.models.amphionlive.thinker_state import frame_decode_budget
from sglang_omni.models.amphionlive.user_fusion import AudioWindowGraph
from sglang_omni.scheduling.engine_factory import SGLangGenerationEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import (
    get_decode_cuda_graph_max_bs,
    validate_generation_batch_policy,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.history_cut import attention_kv_cache
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.utils.device import resolve_concrete_device

DEFAULT_CONTEXT_LENGTH = 16384
DEFAULT_OPENING_SYSTEM_TOKENS = 24
# note (bianyutong): Cover 25 replay frames plus yield and the current frame.
PREFILL_TOKENS_PER_SESSION = 28
KV_TOKENS_PER_SESSION = 4096
# note (wangzihao): SGLang charges a rounding page and needs strictly more than one spare token for ignore_eos.
WINDOW_ADMISSION_TOKENS = 3
EngineOverrideValue = str | int | float | bool | list[int] | list[str] | None


def capped_buckets(candidates: tuple[int, ...], capacity: int) -> list[int]:
    return [size for size in candidates if size < capacity] + [capacity]


def build_prefill_token_buckets(max_open_sessions: int) -> list[int]:
    """Cover continuation batches and one or two concurrent opening prefills."""
    session_count = max(1, max_open_sessions)
    token_cap = PREFILL_TOKENS_PER_SESSION * session_count
    candidates = tuple(1 << i for i in range(token_cap.bit_length()))
    buckets = capped_buckets(candidates, token_cap)
    opening_positions = DEFAULT_OPENING_SYSTEM_TOKENS + 1
    return sorted(
        set(buckets)
        | {opening_positions * n for n in range(1, min(2, session_count) + 1)}
    )


def build_hybrid_decode_cuda_graph_batch_sizes(max_batch_size: int) -> list[int]:
    """Build decode graph buckets up to the maximum batch size."""
    target_cap = max(1, int(max_batch_size))
    candidates = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    return capped_buckets(candidates, target_cap)


def window_rotary_cache(
    model: AmphionLiveBackboneModel, required_tokens: int
) -> torch.Tensor:
    embeddings = [
        layer for layer in model.modules() if isinstance(layer, RotaryEmbedding)
    ]
    if not embeddings:
        raise ValueError("AmphionLive window requires rotary embeddings")
    else:
        cache = embeddings[0].cos_sin_cache
    for layer in embeddings:
        if (
            not layer.is_neox_style
            or layer.position_start != 0
            or not 0 < layer.rotary_dim <= layer.head_size
            or layer.rotary_dim % 2
            or layer.rotary_dim != cache.shape[1]
            or cache.shape[0] < required_tokens
            or (
                layer.cos_sin_cache is not cache
                and not torch.equal(layer.cos_sin_cache, cache)
            )
        ):
            raise ValueError(
                "AmphionLive window requires a shared, zero-based Neox rotary cache"
            )
        else:
            pass
    return cache


class AmphionLiveThinkerEngineBuilder(SGLangGenerationEngineBuilder):
    """Build the SGLang-Omni Stage 1 Thinker scheduler for Qwen3.5 9B and Qwen3 4B/1.7B."""

    model_name: str = "AmphionLive Thinker"
    context_length: int = DEFAULT_CONTEXT_LENGTH
    supports_context_length_override: ClassVar[bool] = True
    supports_breakable_prefill_cuda_graph: bool = False
    supports_full_prefill_cuda_graph: bool = False
    tokenizer: PreTrainedTokenizerBase
    layout: SessionPromptLayout
    heads: DuplexHeads
    runner: AmphionLiveThinkerRunner
    adapter: AmphionLiveThinkerAdapter

    def __init__(
        self,
        spec: AmphionLiveSpec,
        *,
        max_open_sessions: int,
        quantization: QuantizationKind | None,
        enable_prefill_cuda_graph: bool,
        prefill_coalesce_wait_ms: float,
        window: AmphionLiveWindow,
    ) -> None:
        if window.sliding_window_mode == "basic" and not spec.is_hybrid_backbone:
            raise ValueError("AmphionLive window requires the 9B hybrid Thinker")
        else:
            self.window: AmphionLiveWindow = window
        self.spec: AmphionLiveSpec = spec
        self.max_open_sessions: int = max(1, int(max_open_sessions))
        self.quantization: QuantizationKind | None = quantization
        self.enable_prefill_cuda_graph: bool = enable_prefill_cuda_graph
        self.prefill_coalesce_wait_ms: float = max(0.0, float(prefill_coalesce_wait_ms))
        self.supports_breakable_prefill_cuda_graph = not spec.is_hybrid_backbone
        self.supports_full_prefill_cuda_graph = not spec.is_hybrid_backbone
        if spec.is_hybrid_backbone:
            self.model_arch_override = AMPHIONLIVE_QWEN35_ARCH
        else:
            self.model_arch_override = AMPHIONLIVE_QWEN3_ARCH

    def required_window_tokens(self) -> int:
        peak_tokens = self.window.window_high_tokens + frame_decode_budget(
            len(self.layout.header_ids)
        )
        if peak_tokens > self.context_length:
            raise ValueError(
                f"AmphionLive window and decode burst need {peak_tokens} tokens per session, "
                f"exceeding context length {self.context_length}"
            )
        else:
            return (peak_tokens + WINDOW_ADMISSION_TOKENS) * self.max_open_sessions

    def generation_defaults(
        self, *, dtype: str
    ) -> dict[str, str | int | float | bool | list[int]]:
        # note (bianyutong): Perception and Talker run on the same GPU, so the KV pool is capped by tokens.
        if self.window.sliding_window_mode == "basic":
            kv_token_budget = max(self.context_length, self.required_window_tokens())
        else:
            kv_token_budget = max(
                self.context_length, self.max_open_sessions * KV_TOKENS_PER_SESSION
            )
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
            overrides["cuda_graph_bs"] = build_hybrid_decode_cuda_graph_batch_sizes(
                int(overrides["cuda_graph_max_bs"])
            )
        else:
            pass

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        server_config = resolved_view(server_args)
        if self.window.sliding_window_mode == "basic" and (
            server_config.page_size != 1
            or (server_config.chunked_prefill_size or 0) > 0
        ):
            raise ValueError(
                "AmphionLive window requires page_size=1 and unchunked frame prefill"
            )
        else:
            pass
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
        model.ensure_decode_embeddings_buffer(target_slots)

    def validate_after_model_setup(
        self, model: torch.nn.Module, server_args: ServerArgs
    ) -> None:
        assert isinstance(model, DecodeEmbeddingBufferMixin)
        decode_embedding_buffer = model.decode_embeddings_buffer
        model_buffer_batch_size = (
            int(decode_embedding_buffer.shape[0])
            if decode_embedding_buffer is not None
            else None
        )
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
            window=self.window,
            cos_sin_cache=(
                window_rotary_cache(model, self.context_length)
                if self.window.sliding_window_mode == "basic"
                else None
            ),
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
        if not resolved_view(scheduler.server_args).disable_cuda_graph:
            self.runner.capture_header_fusion()
            if (
                self.window.sliding_window_mode == "basic"
                and self.max_open_sessions > 1
            ):
                self.capture_audio_windows()
            else:
                pass
        else:
            pass

    def capture_audio_windows(self) -> None:
        fusion = self.heads.fusion
        head = self.heads.audio_yield_head
        device = fusion.window_pad.device
        if device.type != "cuda":
            return
        else:
            pass
        # note (wangzihao): Capture exact batch sizes to preserve BF16 rounding without padding small batches.
        for size in range(1, min(self.max_open_sessions, 8) + 1):
            fusion.window_graphs[size] = AudioWindowGraph.capture(
                torch.zeros(
                    (size, fusion.window_frames, fusion.fusion_hidden_size),
                    device=device,
                    dtype=torch.bfloat16,
                ),
                lambda frames: fusion.run_window(
                    frames, output_tokens=1, left_pad_frames=0
                ),
            )
            if head is not None and head.banded:
                head.window_graphs[size] = AudioWindowGraph.capture(
                    torch.zeros(
                        (size, head.window_frames, head.audio_proj[1].out_features),
                        device=device,
                        dtype=torch.bfloat16,
                    ),
                    lambda frames: head.run_audio_layers(frames, frame_count=1),
                )
            else:
                pass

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
        if self.window.sliding_window_mode == "basic":
            cache = attention_kv_cache(token_to_kv_pool_allocator.get_kvcache())
            if (
                type(cache) is not MHATokenToKVPool
                or cache.is_quantized_kv_cache
                or cache.kv_cache_layout != "nhd"
            ):
                raise ValueError(
                    "AmphionLive window requires an NHD full-attention KV pool"
                )
            else:
                required = self.required_window_tokens()
            if token_to_kv_pool_allocator.size < required:
                raise ValueError(
                    f"AmphionLive window requires {required} KV slots for "
                    f"{self.max_open_sessions} sessions, got {token_to_kv_pool_allocator.size}"
                )
            else:
                pass
        else:
            pass
        hidden_output_processor = SGLangOutputProcessor(capture_hidden=True)
        return super().build_runtime(
            model_worker=model_worker,
            model=model,
            output_proc=hidden_output_processor,
            tree_cache=tree_cache,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            server_args=server_args,
            model_config=model_config,
        )


def create_thinker_scheduler(
    model_path: str,
    *,
    dtype: str,
    device: str | None = None,
    gpu_id: int | None = None,
    max_open_sessions: int,
    quantization: QuantizationKind | None,
    enable_prefill_cuda_graph: bool,
    prefill_coalesce_wait_ms: float,
    sliding_window_mode: Literal["off", "basic"],
    window_high_tokens: int,
    window_low_tokens: int,
    server_args_overrides: dict[str, EngineOverrideValue] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler[AmphionLiveUnitRequestData]:
    """Create the SGLang-Omni Stage 1 Thinker scheduler for an exported AmphionLive model."""
    resolved_device = resolve_concrete_device(device, gpu_id)
    spec = AmphionLiveSpec.from_model_dir(model_path)
    builder = AmphionLiveThinkerEngineBuilder(
        spec,
        max_open_sessions=max_open_sessions,
        quantization=quantization,
        enable_prefill_cuda_graph=enable_prefill_cuda_graph,
        prefill_coalesce_wait_ms=prefill_coalesce_wait_ms,
        window=AmphionLiveWindow(
            sliding_window_mode=sliding_window_mode,
            window_high_tokens=window_high_tokens,
            window_low_tokens=window_low_tokens,
        ),
    )
    return builder.build(
        model_path,
        dtype=dtype,
        device=resolved_device.type,
        gpu_id=resolved_device.index,
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )
