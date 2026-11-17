# SPDX-License-Identifier: Apache-2.0
"""Bootstrap helpers for LLaDA2-Uni scheduler."""

from __future__ import annotations

import torch
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.dllm.algorithm import algo_name_to_cls
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.environ import envs
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.server_args import ServerArgs

from sglang_omni.models.llada2_uni.offload_scheduler import SerialOffloadDllmScheduler
from sglang_omni.models.llada2_uni.request_builders import (
    make_dllm_thinker_scheduler_adapters,
)
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.bootstrap import create_sglang_infrastructure
from sglang_omni.scheduling.dllm_scheduler import DllmScheduler
from sglang_omni.vendor.sglang.server_args import override_server_args

ASCEND_ATTENTION_BACKEND = "ascend"


def _cfg_backends() -> tuple[str, str]:
    """FlashInfer and Triton backend names, imported only off Ascend.

    Both modules pull in a CUDA-only attention stack at import time, so the
    NPU build can never reach them.
    """
    from sglang_omni.models.llada2_uni.cfg_attention_backend import (
        CFG_ATTENTION_BACKEND,
    )
    from sglang_omni.models.llada2_uni.cfg_attention_backend_triton import (
        TRITON_CFG_ATTENTION_BACKEND,
    )

    return CFG_ATTENTION_BACKEND, TRITON_CFG_ATTENTION_BACKEND


def register_llada2_uni_cfg() -> None:
    """Call before build_server_args for the omni LowConfidenceCFG variant.

    The text-only LowConfidence variant does not need this registration.
    """
    from sglang_omni.models.llada2_uni.low_confidence_cfg import LowConfidenceCFG

    algo_name_to_cls["LowConfidenceCFG"] = LowConfidenceCFG
    if current_platform.is_npu():
        # The ascend attention backend is frozen by NPU argument resolution;
        # the CFG variant is injected by wrapping its factory instead.
        from sglang_omni.models.llada2_uni.cfg_attention_ascend import (
            register_llada2_cfg_ascend_backend,
        )

        register_llada2_cfg_ascend_backend()
        return
    else:
        pass
    from sglang_omni.models.llada2_uni.cfg_attention_backend import (
        register_llada2_cfg_flashinfer_backend,
    )
    from sglang_omni.models.llada2_uni.cfg_attention_backend_triton import (
        register_llada2_cfg_triton_backend,
    )

    register_llada2_cfg_flashinfer_backend()
    register_llada2_cfg_triton_backend()


def cfg_attention_backend_name(device_type: str | None = None) -> str:
    """Attention backend that satisfies the LowConfidenceCFG contract."""
    if current_platform.is_npu():
        return ASCEND_ATTENTION_BACKEND
    else:
        pass
    flashinfer_backend, triton_backend = _cfg_backends()

    return triton_backend if device_type == "xpu" else flashinfer_backend


def validate_cfg(server_args: ServerArgs) -> None:
    cfg = resolved_view(server_args)
    if cfg.dllm_algorithm != "LowConfidenceCFG":
        return
    else:
        pass
    register_llada2_uni_cfg()
    allowed = {cfg_attention_backend_name()}
    if not current_platform.is_npu():
        allowed.add(_cfg_backends()[1])
    else:
        pass
    unexpected = sorted(set(attention_backends_of(cfg)) - allowed)
    if unexpected:
        raise ValueError(
            f"LowConfidenceCFG requires {' or '.join(sorted(allowed))}, "
            f"not {', '.join(unexpected)}"
        )
    else:
        pass
    if cfg.dllm_fdfo:
        raise ValueError("LowConfidenceCFG requires synchronous DLLM, not FDFO")
    else:
        pass
    if (
        not current_platform.is_npu()
        and _cfg_backends()[1] in attention_backends_of(cfg)
        and cfg.cuda_graph_config.decode.backend != CudaGraphBackend.DISABLED
    ):
        raise ValueError(
            f"{_cfg_backends()[1]} masks CFG padding only in eager "
            "mode; set disable_cuda_graph=true"
        )
    else:
        pass
    if (
        envs.SGLANG_FLASHINFER_USE_PAGED.get()
        and cfg.cuda_graph_config.decode.backend != CudaGraphBackend.DISABLED
    ):
        raise ValueError(
            "LowConfidenceCFG decode CUDA graphs do not support "
            "SGLANG_FLASHINFER_USE_PAGED=1; unset it or set "
            "cuda_graph_backend_decode=disabled"
        )
    else:
        pass


def create_dllm_thinker_scheduler(
    server_args: ServerArgs,
    gpu_id: int = 0,
    *,
    tp_rank: int = 0,
    nccl_port: int | None = None,
    enable_serial_offload: bool = False,
) -> DllmScheduler:
    """Create an DllmScheduler for the LLaDA2-Uni thinker.

    Returns a DllmScheduler with dllm_config set, ready to be
    driven by a Stage.
    """
    validate_cfg(server_args)
    dllm_config = DllmConfig.from_server_args(server_args)

    # sglang supports radix cache with dLLM, but Omni's dLLM staging
    # path has only been validated without it; keep it disabled deliberately.
    override_server_args(
        server_args,
        "sglang_omni.llada2_uni.disable_radix_cache",
        disable_radix_cache=True,
    )

    (
        model_worker,
        tree_cache,
        req_to_token_pool,
        token_to_kv_pool_allocator,
        model_config,
    ) = create_sglang_infrastructure(
        server_args,
        gpu_id,
        tp_rank=tp_rank,
        nccl_port=nccl_port,
        model_arch_override="LLaDA2MoeModelLM",
    )

    tokenizer = get_tokenizer(model_config.model_path, trust_remote_code=True)

    request_builder, result_adapter = make_dllm_thinker_scheduler_adapters(
        tokenizer=tokenizer,
        vocab_size=model_config.vocab_size,
        dllm_config=dllm_config,
    )

    scheduler_class = (
        SerialOffloadDllmScheduler if enable_serial_offload else DllmScheduler
    )
    scheduler = scheduler_class(
        tp_worker=model_worker,
        tree_cache=tree_cache,
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        server_args=server_args,
        model_config=model_config,
        dllm_config=dllm_config,
        request_builder=request_builder,
        result_adapter=result_adapter,
    )
    if isinstance(scheduler, SerialOffloadDllmScheduler):
        scheduler.configure_offload(torch.device("cuda", gpu_id))
    else:
        pass
    return scheduler
