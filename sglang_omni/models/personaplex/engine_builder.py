# SPDX-License-Identifier: Apache-2.0
"""Starts the SGLang engine for PersonaPlex from a Llama-shaped shim checkpoint."""

from __future__ import annotations

import atexit
import json
import logging
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import torch
from sentencepiece import SentencePieceProcessor
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import cpu_has_amx_support

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.personaplex import CAPABILITIES
from sglang_omni.models.personaplex.architecture import MOSHI_WEIGHTS_NAME, TEXT_CARD
from sglang_omni.models.personaplex.components.depformer_cuda_graph import (
    DepformerCudaGraphRunner,
)
from sglang_omni.models.personaplex.config import DEFAULT_LM_MAX_RUNNING_REQUESTS
from sglang_omni.models.personaplex.hf_config import (
    DEFAULT_CONTEXT_LENGTH,
    PERSONAPLEX_ARCH,
    build_backbone_config,
)
from sglang_omni.models.personaplex.lm_session import PersonaPlexSessionAdapter
from sglang_omni.models.personaplex.model_runner import PersonaPlexModelRunner
from sglang_omni.models.personaplex.request_builders import (
    apply_lm_result,
    build_lm_request,
    lm_stream_output_builder,
)
from sglang_omni.models.personaplex.sampling import AudioSampling
from sglang_omni.models.personaplex.sglang_model import PersonaPlexForCausalLM
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import (
    GenerationDefaults,
    SchedulerExtras,
    TtsEngineBuilder,
)
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    nested_prefill_overrides,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.stage_kv_budget import peek_stage_kv_cache_bytes
from sglang_omni.vendor.sglang.server_args import override_server_args

logger = logging.getLogger(__name__)


class LMRequestBuilder(Protocol):
    def __call__(self, payload: StagePayload) -> SGLangARRequestData: ...


class LMResultBuilder(Protocol):
    def __call__(self, data: SGLangARRequestData) -> StagePayload: ...


def shim_checkpoint_dir(source: Path, *, context_length: int) -> Path:
    """A directory SGLang can load: the LM weights and a Llama config.

    Only model.safetensors is linked. The Mimi weights sit next to it in
    the checkpoint and SGLang would otherwise sweep them into the LM.
    """
    source = source.resolve()
    weights = source / MOSHI_WEIGHTS_NAME
    if not weights.is_file():
        raise FileNotFoundError(f"PersonaPlex LM weights missing: {weights}")
    else:
        pass
    shim = Path(tempfile.mkdtemp(prefix="sglang-omni-personaplex-"))
    atexit.register(shutil.rmtree, shim, ignore_errors=True)
    (shim / MOSHI_WEIGHTS_NAME).symlink_to(weights)
    (shim / "config.json").write_text(
        json.dumps(build_backbone_config(context_length=context_length), indent=2)
    )
    return shim


class PersonaPlexEngineBuilder(TtsEngineBuilder[SGLangARRequestData]):
    model_name = "personaplex"
    context_length = DEFAULT_CONTEXT_LENGTH
    supports_context_length_override = True
    supports_breakable_prefill_cuda_graph = (
        CAPABILITIES.supports_breakable_prefill_cuda_graph
    )
    supports_full_prefill_cuda_graph = CAPABILITIES.supports_full_prefill_cuda_graph

    def __init__(
        self,
        *,
        enable_async_decode: bool,
        depformer_cuda_graph_batch_sizes: list[int],
        depformer_cuda_graph_sampling: AudioSampling,
        max_running_requests: int = DEFAULT_LM_MAX_RUNNING_REQUESTS,
        context_length: int | None = None,
    ) -> None:
        self.max_running_requests = max_running_requests
        self.enable_async_decode = enable_async_decode
        self.depformer_cuda_graph_batch_sizes: tuple[int, ...] = tuple(
            depformer_cuda_graph_batch_sizes
        )
        self.depformer_cuda_graph_sampling = depformer_cuda_graph_sampling
        self.model_arch_override = PERSONAPLEX_ARCH
        if context_length is not None:
            self.context_length = int(context_length)
        else:
            pass

    def resolve_checkpoint(self, model_path: str) -> str:
        source = Path(resolve_model_path(model_path))
        return str(shim_checkpoint_dir(source, context_length=self.context_length))

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            # note (wilsonzheng0327): The decode step reads its row from fusion_buffer
            # and leaves its hidden state in hidden_out, so SGLang can replay it.
            # Other platforms keep the eager path they were validated on.
            "disable_cuda_graph": not (
                current_platform.is_cuda() or current_platform.is_xpu()
            ),
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_torch_compile": False,
            "max_running_requests": self.max_running_requests,
            "chunked_prefill_size": -1,
            "dtype": dtype,
            "trust_remote_code": False,
            # Note (wilsonzheng0327): Seeded top-k sampling needs the torch sampler.
            "sampling_backend": "pytorch",
        }

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if (
            current_platform.is_cpu()
            and overrides.get("max_total_tokens") is None
            and peek_stage_kv_cache_bytes() is None
        ):
            overrides["max_total_tokens"] = (
                int(overrides["max_running_requests"]) * self.context_length
            )
        else:
            pass

    def customize_server_args(self, server_args: ServerArgs) -> None:
        config = resolved_view(server_args)
        if (
            current_platform.is_cuda()
            and config.device == "cuda"
            and config.page_size == 1
        ):
            pass
        else:
            override_server_args(
                server_args,
                "sglang_omni.personaplex.window_kv",
                disable_hybrid_swa_memory=True,
            )
            logger.info(
                f"PersonaPlex uses the full KV pool on device={config.device}, "
                f"platform={current_platform.device_type} "
                f"with page_size={config.page_size}; "
                "window KV requires CUDA and page_size=1"
            )

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        if not resolved_view(server_args).disable_radix_cache:
            raise ValueError(
                "PersonaPlex needs disable_radix_cache=True: its prompt ids do not "
                "identify the voice, so a radix hit would reuse another voice's "
                "prompt KV"
            )
        elif not current_platform.is_cpu():
            return
        elif not cpu_has_amx_support():
            raise ValueError(
                "PersonaPlex on CPU requires an Intel Xeon with AMX: its Depformer "
                "and INT8 weights run on SGLang's AMX kernels."
            )
        elif resolved_view(server_args).dtype != "bfloat16":
            raise ValueError(
                "PersonaPlex on CPU requires a bfloat16 LM because SGLang's CPU "
                "RMSNorm kernel has no float32 path. Set dtype=bfloat16."
            )
        else:
            pass

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str | torch.device,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        """Warm the Depformer pointwise kernels before accepting requests."""
        model = model_worker.model_runner.model
        assert isinstance(model, PersonaPlexForCausalLM)
        model.depformer.warmup_pointwise()

    def make_model_runner(
        self,
        model_worker: ModelWorker,
        output_proc: SGLangOutputProcessor,
    ) -> PersonaPlexModelRunner:
        runner = PersonaPlexModelRunner(model_worker, output_proc)
        server_args = model_worker.server_args
        if (
            (current_platform.is_cuda() or current_platform.is_xpu())
            and not server_args.disable_cuda_graph
            and self.depformer_cuda_graph_batch_sizes
        ):
            graph_runner = DepformerCudaGraphRunner(
                runner.model.depformer, self.depformer_cuda_graph_batch_sizes
            )
            graph_runner.capture_graphs(
                self.depformer_cuda_graph_sampling,
                max_batch_size=server_args.max_running_requests,
            )
            runner.depformer_cuda_graph = graph_runner
        else:
            pass
        runner.replays_session_extend_as_decode = (
            current_platform.is_xpu() and not server_args.disable_cuda_graph
        )
        return runner

    def make_adapters(self, model: PersonaPlexForCausalLM) -> tuple[
        LMRequestBuilder,
        LMResultBuilder,
    ]:
        vocab_size = int(model.config.vocab_size)

        def build(payload: StagePayload) -> SGLangARRequestData:
            return build_lm_request(
                payload, vocab_size=vocab_size, context_length=self.context_length
            )

        return build, apply_lm_result

    def extra_scheduler_kwargs(self) -> SchedulerExtras[SGLangARRequestData]:
        return {
            "stream_output_builder": lm_stream_output_builder,
            "async_decode_resolve_before_prefill": True,
            "enable_async_decode": self.enable_async_decode
            and current_platform.is_cuda(),
        }


class PersonaPlexSessionEngineBuilder(PersonaPlexEngineBuilder):
    """The LM of full-duplex sessions: one SGLang streaming session each."""

    def __init__(
        self,
        *,
        tokenizer: SentencePieceProcessor,
        enable_async_decode: bool,
        depformer_cuda_graph_batch_sizes: list[int],
        depformer_cuda_graph_sampling: AudioSampling,
        context_length: int | None = None,
    ) -> None:
        super().__init__(
            enable_async_decode=enable_async_decode,
            depformer_cuda_graph_batch_sizes=depformer_cuda_graph_batch_sizes,
            depformer_cuda_graph_sampling=depformer_cuda_graph_sampling,
            context_length=context_length,
        )
        self.tokenizer = tokenizer

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        defaults = {
            **super().generation_defaults(dtype=dtype),
            "enable_streaming_session": True,
        }
        if current_platform.is_cuda():
            defaults["cuda_graph_backend_prefill"] = CudaGraphBackend.FULL
        else:
            pass
        return defaults

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        backend = overrides.get("cuda_graph_backend_prefill")
        if (
            not current_platform.is_cuda()
            or bool(overrides.get("disable_cuda_graph"))
            or backend not in (CudaGraphBackend.BREAKABLE, CudaGraphBackend.FULL)
        ):
            return
        else:
            pass

        max_running_requests = int(overrides["max_running_requests"])
        graph_config = overrides.get("cuda_graph_config", {})
        if isinstance(graph_config, CudaGraphConfig):
            graph_config = graph_config.to_dict()
        elif not isinstance(graph_config, Mapping):
            raise ValueError("PersonaPlex cuda_graph_config must be a mapping")
        else:
            pass
        prefill_config = graph_config.get("prefill", {})
        if not isinstance(prefill_config, Mapping):
            raise ValueError("PersonaPlex cuda_graph_config.prefill must be a mapping")
        else:
            pass
        overrides["cuda_graph_config"] = {
            **graph_config,
            "prefill": {
                "full_prefill_max_req": max_running_requests,
                **prefill_config,
            },
        }

        operator_prefill = nested_prefill_overrides(self.server_args_overrides)
        if (
            "cuda_graph_bs_prefill" in self.server_args_overrides
            or "bs" in operator_prefill
        ):
            return
        else:
            pass
        declared_max_tokens = overrides.get("cuda_graph_max_bs_prefill")
        max_tokens = (
            max_running_requests
            if declared_max_tokens is None
            else int(declared_max_tokens)
        )
        overrides["cuda_graph_bs_prefill"] = list(range(1, max_tokens + 1))
        overrides["cuda_graph_max_bs_prefill"] = max_tokens

    def extra_scheduler_kwargs(self) -> dict[str, PersonaPlexSessionAdapter]:
        # Note (wilsonzheng0327): The shim config's vocabulary is TEXT_CARD.
        return {
            "session_adapter": PersonaPlexSessionAdapter(
                vocab_size=TEXT_CARD,
                context_length=self.context_length,
                tokenizer=self.tokenizer,
            )
        }
