# SPDX-License-Identifier: Apache-2.0
"""Build the native duplex thinker on the shared generation engine."""

from typing import ClassVar

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import KVCache, MHATokenToKVPool, ReqToTokenPool
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.hf_transformers_utils import get_tokenizer
from transformers import PreTrainedTokenizerBase

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.minicpm_o.components.sglang_thinker import (
    MiniCPMOThinkerForCausalLM,
)
from sglang_omni.models.minicpm_o.hf_config import register_minicpm_o_hf_config
from sglang_omni.models.minicpm_o.native_config import (
    DEFAULT_WINDOW_SETTINGS,
    DUPLEX_PREFILL_CUDA_GRAPH_MAX_TOKENS,
    THINKER_CONTEXT_LENGTH,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.native_thinker_model_runner import (
    MiniCPMOThinkerModelRunner,
)
from sglang_omni.models.minicpm_o.session_adapters import ThinkerAdapter
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.engine_factory import SGLangGenerationEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_default_prefill_cuda_graph_bs,
    validate_generation_batch_policy,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor


def check_window_kv_cache(window: MiniCPMODuplexWindow, kv_cache: KVCache) -> None:
    """Refuse a thinker window over a KV cache whose token rows a cut cannot move in place."""
    # note (0xtoward): A quantized KV recipe reads back a dequantized copy, and other layouts or pools hold no token rows to move.
    if window.sliding_window_mode != "off" and (
        type(kv_cache) is not MHATokenToKVPool
        or kv_cache.is_quantized_kv_cache
        or kv_cache.kv_cache_layout != "nhd"
    ):
        raise ValueError(
            f"window.sliding_window_mode {window.sliding_window_mode} moves retained thinker KV "
            "in place, which needs a bf16 or fp8 KV cache in the NHD layout; got "
            f"{type(kv_cache).__name__}. Serve this cache with --window.sliding_window_mode off."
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
        self, *, window: MiniCPMODuplexWindow = DEFAULT_WINDOW_SETTINGS
    ) -> None:
        self.window = window
        self.is_draft_enabled = False

    def generation_defaults(
        self, *, dtype: str
    ) -> dict[str, str | int | float | bool | list[int]]:
        return dict(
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

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        # note (bianyutong): The thinker drafts in its own code, so the key leaves before SGLang's server args; engine.disable_speculative_decoding drops the key, so an absent key means off.
        is_draft_enabled = overrides.pop("speculative_next_unit_draft", False)
        if not isinstance(is_draft_enabled, bool):
            raise ValueError(
                "thinker.engine.speculative_next_unit_draft must be true or false "
                f"(got {is_draft_enabled!r})"
            )
        else:
            self.is_draft_enabled = is_draft_enabled

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        """With drafts on, refuse settings that would split a unit's prefill or add a draft worker, before loading weights."""
        validate_generation_batch_policy(
            model_name=self.model_name,
            server_args=server_args,
            allowed_prefill_backends=self.allowed_prefill_cuda_graph_backends(),
        )
        server_settings = resolved_view(server_args)
        if not self.is_draft_enabled:
            pass
        elif server_settings.chunked_prefill_size > 0:
            raise ValueError(
                "MiniCPM-o draft verification needs the whole unit in one prefill; "
                "set thinker.engine.chunked_prefill_size=-1 "
                f"(got {server_settings.chunked_prefill_size})"
            )
        elif not SpeculativeAlgorithm.from_string(
            server_settings.speculative_algorithm
        ).is_none():
            raise ValueError(
                "the MiniCPM-o session thinker verifies its own drafts and takes "
                "no speculative draft worker; "
                f"got speculative_algorithm={server_settings.speculative_algorithm}"
            )
        else:
            pass

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_minicpm_o_hf_config()
        ModelRegistry.models["MiniCPMO"] = MiniCPMOThinkerForCausalLM
        self.tokenizer = get_tokenizer(checkpoint_dir, trust_remote_code=True)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> MiniCPMOThinkerModelRunner:
        return MiniCPMOThinkerModelRunner(model_worker, output_proc)

    def make_adapters(self, model: MiniCPMOThinkerForCausalLM) -> tuple[None, None]:
        self.adapter = ThinkerAdapter(
            self.tokenizer,
            model.config.vocab_size,
            window=self.window,
            rotary_embedding=model.model.layers[0].self_attn.rotary_emb,
            random_seed=self.random_seed,
            is_draft_enabled=self.is_draft_enabled,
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
