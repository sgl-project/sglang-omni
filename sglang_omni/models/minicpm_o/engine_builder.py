# SPDX-License-Identifier: Apache-2.0
"""Build the native duplex thinker on the shared generation engine."""

import logging
from typing import ClassVar

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    KVCache,
    MHATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import ServerArgs
from transformers import PreTrainedTokenizerBase

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.minicpm_o.components.sglang_thinker import (
    MiniCPMOThinkerForCausalLM,
)
from sglang_omni.models.minicpm_o.hf_config import (
    checkpoint_uses_hybrid_backbone,
    is_qwen3_5_moe_backbone,
    register_minicpm_o_hf_config,
)
from sglang_omni.models.minicpm_o.native_config import (
    DEFAULT_WINDOW_SETTINGS,
    DUPLEX_PREFILL_CUDA_GRAPH_MAX_TOKENS,
    SILENCE_HYPOTHESIS_ALGORITHM,
    THINKER_CONTEXT_LENGTH,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.native_thinker_model_runner import (
    MiniCPMOThinkerModelRunner,
)
from sglang_omni.models.minicpm_o.session_adapters import ThinkerAdapter
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import SGLangGenerationEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_default_prefill_cuda_graph_bs,
    validate_generation_batch_policy,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.history_cut import is_npu_mha_kv_pool
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor

logger = logging.getLogger(__name__)


def check_window_kv_cache(window: MiniCPMODuplexWindow, kv_cache: KVCache) -> None:
    """Refuse a thinker window over a KV cache whose token rows a cut cannot move in place."""
    # note (0xtoward): A quantized KV recipe reads back a dequantized copy, and other layouts or pools hold no token rows to move.
    # note (MayDomine): A hybrid pool holds its full-attention KV rows in full_kv_pool; replay cuts release the session instead, so they move no rows.
    if window.sliding_window_mode == "off" or (
        isinstance(kv_cache, HybridLinearKVPool) and window.cut_strategy == "replay"
    ):
        return
    else:
        pass
    checked = (
        kv_cache.full_kv_pool if isinstance(kv_cache, HybridLinearKVPool) else kv_cache
    )
    is_npu_pool = isinstance(checked, MHATokenToKVPool) and is_npu_mha_kv_pool(checked)
    is_supported_mha_pool = type(checked) is MHATokenToKVPool or is_npu_pool
    # is_modelslim_mxfp8 exists only on NPUMHATokenToKVPool and keeps separate scale buffers.
    has_npu_mxfp8_scales = is_npu_pool and bool(
        getattr(checked, "is_modelslim_mxfp8", False)
    )
    if (
        not is_supported_mha_pool
        or checked.is_quantized_kv_cache
        or has_npu_mxfp8_scales
        or checked.kv_cache_layout != "nhd"
    ):
        raise ValueError(
            f"window.sliding_window_mode {window.sliding_window_mode} moves retained thinker KV "
            "in place, which needs a bf16 or fp8 KV cache in the NHD layout; got "
            f"{type(kv_cache).__name__}. Serve this cache with --window.sliding_window_mode off "
            "or --window.cut_strategy replay on a hybrid backbone."
        )
    else:
        pass


class MiniCPMOThinkerEngineBuilder(SGLangGenerationEngineBuilder):
    model_name: str = "MiniCPM-o thinker"
    model_arch_override: str = "MiniCPMO"
    context_length: int = THINKER_CONTEXT_LENGTH
    supports_context_length_override: ClassVar[bool] = True
    supports_breakable_prefill_cuda_graph = True
    tokenizer: PreTrainedTokenizerBase
    adapter: ThinkerAdapter
    window: MiniCPMODuplexWindow
    random_seed: int
    is_draft_enabled: bool

    def __init__(
        self,
        *,
        window: MiniCPMODuplexWindow = DEFAULT_WINDOW_SETTINGS,
        tp_rank: int = 0,
        tp_size: int = 1,
        nccl_port: int | None = None,
    ) -> None:
        if tp_size < 1:
            raise ValueError(f"MiniCPM-o thinker tp_size must be >= 1, got {tp_size}")
        else:
            pass
        if not 0 <= tp_rank < tp_size:
            raise ValueError(
                f"MiniCPM-o thinker tp_rank must be in [0, {tp_size}), got {tp_rank}"
            )
        else:
            pass
        self.window = window
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.nccl_port = nccl_port
        self.is_draft_enabled = False
        self.hybrid_backbone = False

    def infra_kwargs(self) -> InfrastructureOptions:
        return {"tp_rank": self.tp_rank, "nccl_port": self.nccl_port}

    def generation_defaults(
        self, *, dtype: str
    ) -> dict[str, str | int | float | bool | list[int]]:
        defaults: dict[str, str | int | float | bool | list[int]] = dict(
            max_running_requests=4,
            dtype=dtype,
            enable_streaming_session=True,
            disable_overlap_schedule=True,
            chunked_prefill_size=-1,
            enable_return_hidden_states=True,
            sampling_backend="pytorch",
            trust_remote_code=False,
            # note (Chenyang): CI serves MiniCPM-o with SGLang torch compile off.
            enable_torch_compile=False,
            cuda_graph_backend_prefill=(
                CudaGraphBackend.BREAKABLE
                if current_platform.is_cuda()
                else CudaGraphBackend.DISABLED
            ),
            cuda_graph_bs_prefill=build_default_prefill_cuda_graph_bs(
                DUPLEX_PREFILL_CUDA_GRAPH_MAX_TOKENS
            ),
        )
        if self.hybrid_backbone:
            # note (MayDomine): SGLang's radix cache restores attention KV but not the
            # hybrid linear-attention state, so a hybrid backbone must serve without it.
            defaults["disable_radix_cache"] = True
        else:
            pass
        return defaults

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        requested_tp_size = overrides.get("tp_size")
        if requested_tp_size is not None and int(requested_tp_size) != self.tp_size:
            raise ValueError(
                f"MiniCPM-o thinker engine.tp_size={requested_tp_size} conflicts with "
                f"stage tp_size={self.tp_size}; set tp_size on the stage"
            )
        else:
            pass
        overrides["tp_size"] = self.tp_size
        ep_size = overrides.get("ep_size", 1)
        if isinstance(ep_size, bool) or not isinstance(ep_size, int) or ep_size < 1:
            raise ValueError(
                f"MiniCPM-o thinker ep_size must be a positive integer, got {ep_size!r}"
            )
        elif ep_size > 1:
            if self.tp_size <= 1:
                raise ValueError(
                    "MiniCPM-o thinker expert parallelism requires tp_size > 1, "
                    f"got ep_size={ep_size} with tp_size={self.tp_size}"
                )
            elif ep_size > self.tp_size or self.tp_size % ep_size != 0:
                raise ValueError(
                    f"MiniCPM-o thinker ep_size={ep_size} must divide "
                    f"tp_size={self.tp_size}"
                )
            else:
                pass
        else:
            pass
        # note (bianyutong): the thinker drafts in its own code, so its algorithm leaves before SGLang's server args.
        if overrides.get("speculative_algorithm") == SILENCE_HYPOTHESIS_ALGORITHM:
            overrides.pop("speculative_algorithm")
            self.is_draft_enabled = True
        else:
            self.is_draft_enabled = False
        if self.is_draft_enabled and self.hybrid_backbone:
            raise ValueError(
                "MiniCPM-o unit onset drafting (SILENCE_HYPOTHESIS) does not support a "
                "hybrid linear-attention backbone: draft rejection cannot roll back "
                "the linear-attention recurrent state; serve a dense checkpoint or "
                "leave the thinker draft off"
            )
        else:
            pass
        if self.hybrid_backbone:
            if overrides.get("disable_radix_cache") is False:
                raise ValueError(
                    "MiniCPM-o hybrid backbone needs disable_radix_cache=True: "
                    "SGLang's radix cache restores attention KV but not linear-attention state"
                )
            else:
                pass
            overrides["disable_radix_cache"] = True
            logger.info(
                "MiniCPM-o thinker: hybrid linear-attention backbone detected; "
                "setting disable_radix_cache=True because radix cache cannot restore "
                "linear-attention state"
            )
        else:
            pass

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        """With drafts on, refuse a chunked prefill, which would split a unit's prefill, before loading weights."""
        validate_generation_batch_policy(
            model_name=self.model_name,
            server_args=server_args,
            allowed_prefill_backends=self.allowed_prefill_cuda_graph_backends(),
        )
        chunked_prefill_size = resolved_view(server_args).chunked_prefill_size
        if self.is_draft_enabled and chunked_prefill_size > 0:
            raise ValueError(
                "MiniCPM-o draft verification needs the whole unit in one prefill; "
                "set thinker.engine.chunked_prefill_size=-1 "
                f"(got {chunked_prefill_size})"
            )
        else:
            pass

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_minicpm_o_hf_config()
        ModelRegistry.models["MiniCPMO"] = MiniCPMOThinkerForCausalLM
        self.hybrid_backbone = checkpoint_uses_hybrid_backbone(checkpoint_dir)
        self.tokenizer = get_tokenizer(checkpoint_dir, trust_remote_code=True)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> MiniCPMOThinkerModelRunner:
        return MiniCPMOThinkerModelRunner(model_worker, output_proc)

    def make_adapters(self, model: MiniCPMOThinkerForCausalLM) -> tuple[None, None]:
        hybrid = is_qwen3_5_moe_backbone(model.root_config)
        if hybrid:
            # note (MayDomine): a hybrid backbone's full-attention layers own the RoPE
            # embeddings; the first one is shared by every full-attention layer.
            rotary_embedding = next(
                (
                    layer.rotary_emb
                    for layer in model.model.layers
                    if getattr(layer, "rotary_emb", None) is not None
                ),
                None,
            )
            if (
                rotary_embedding is None
                and self.window.sliding_window_mode != "off"
                and self.window.cut_strategy == "kv_only"
            ):
                raise ValueError(
                    "MiniCPM-o hybrid thinker window needs a full-attention layer's "
                    "RoPE embedding to shift retained keys"
                )
            else:
                pass
        else:
            rotary_embedding = model.model.layers[0].self_attn.rotary_emb
        self.adapter = ThinkerAdapter(
            self.tokenizer,
            model.config.vocab_size,
            window=self.window,
            rotary_embedding=rotary_embedding,
            random_seed=self.random_seed,
            is_draft_enabled=self.is_draft_enabled,
            canvas_mrope=hybrid,
        )
        return None, None

    def extra_scheduler_kwargs(self) -> dict[str, ThinkerAdapter | int]:
        return dict(session_adapter=self.adapter, request_build_max_workers=1)

    def build_runtime(
        self,
        *,
        model_worker: ModelWorker,
        model: MiniCPMOThinkerForCausalLM,
        output_proc: SGLangOutputProcessor,
        tree_cache: BasePrefixCache,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        server_args: ServerArgs,
        model_config: ModelConfig,
    ) -> tuple[OmniScheduler, MiniCPMOThinkerModelRunner]:
        self.random_seed = resolved_view(server_args).random_seed
        # note (MayDomine): A hybrid cache carries recurrent state beside attention KV,
        # and the window's in-place cut moves only the backing full-attention KV rows;
        # the check looks at that backing pool.
        check_window_kv_cache(self.window, token_to_kv_pool_allocator.get_kvcache())
        output_proc = SGLangOutputProcessor(capture_hidden=True)
        return super().build_runtime(
            model_worker=model_worker,
            model=model,
            output_proc=output_proc,
            tree_cache=tree_cache,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            server_args=server_args,
            model_config=model_config,
        )
