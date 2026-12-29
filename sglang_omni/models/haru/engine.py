# SPDX-License-Identifier: Apache-2.0
"""Build the native accelerator stage for Haru realtime sessions."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

from haru.config import HaruConfig
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import ServerArgs
from torch import nn

from sglang_omni.admission import REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.haru.config import (
    ARCHITECTURE,
    INPUT_FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
)
from sglang_omni.models.haru.runner import HaruModelRunner, HaruSessionAdapter
from sglang_omni.models.haru.sglang_model import HaruSGLangModel
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.npu import validate_npu_graph_environment
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import GenerationDefaults, TtsEngineBuilder
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData

DEFAULT_CONTEXT_LENGTH = 32_768
# Note (Junnan Li): The realtime route caps a voice reference at 30 seconds, 225 positions, and the character card takes the rest; a longer prompt runs eagerly.
PROMPT_CUDA_GRAPH_MAX_POSITIONS = 2048
# Measured on an Arc Pro B60: 9.92 GiB of weights on a 23.91 GiB card, where SGLang's automatic fraction scales its activation reserve from max_prefill_tokens, resolves to -0.128 and leaves the KV cache nothing. A stage default, so a configured fraction still replaces it.
XPU_MEM_FRACTION_STATIC = 0.85
# The Haru-4B bfloat16 checkpoint is 10.6 GB on a 64 GB NPU card; the same 0.85 static share as XPU and H100 leaves about 9 GB for activations and graphs.
NPU_MEM_FRACTION_STATIC = 0.85


class HaruEngineBuilder(TtsEngineBuilder[SGLangARRequestData]):
    model_name = "Haru"
    model_arch_override = ARCHITECTURE
    supports_context_length_override = True
    supports_breakable_prefill_cuda_graph = True
    context_length = DEFAULT_CONTEXT_LENGTH

    def __init__(
        self,
        *,
        max_sessions: int,
        codec_backend: Literal["torch", "triton", "auto"],
        reference_cache_bytes: int,
        tp_rank: int = 0,
        tp_size: int = 1,
        nccl_port: int | None = None,
    ) -> None:
        self.reference_cache_bytes = reference_cache_bytes
        self.max_sessions: int = max_sessions
        self.codec_backend: Literal["torch", "triton", "auto"] = codec_backend
        self.tp_rank: int = tp_rank
        self.tp_size: int = tp_size
        self.nccl_port: int | None = nccl_port
        self.source_directory: Path
        self.runner: HaruModelRunner
        self.session_adapter: HaruSessionAdapter

    def resolve_checkpoint(self, model_path: str) -> str:
        self.source_directory = Path(super().resolve_checkpoint(model_path)).resolve()
        haru_config = json.loads((self.source_directory / "config.json").read_text())
        audio_config = HaruConfig.from_dict(haru_config)
        if (
            audio_config.sample_rate != SAMPLE_RATE_HZ
            or audio_config.frame_samples != INPUT_FRAME_SAMPLES
        ):
            raise ValueError(
                f"Haru realtime requires {INPUT_FRAME_SAMPLES} samples per frame "
                f"at {SAMPLE_RATE_HZ} Hz, but the checkpoint declares "
                f"{audio_config.frame_samples} samples at {audio_config.sample_rate} Hz"
            )
        else:
            pass
        # note (BeiningWu): The SGLang config loader selects the hybrid cache from the Qwen3.5 text config class.
        backbone_config = {
            **haru_config["lm"],
            "architectures": [ARCHITECTURE],
            "dtype": haru_config["dtype"],
            "haru_config": haru_config,
        }
        shim = Path(tempfile.mkdtemp(prefix="sglang-omni-haru-"))
        atexit.register(shutil.rmtree, shim, ignore_errors=True)
        index_file = self.source_directory / "model.safetensors.index.json"
        if index_file.is_file():
            weight_files = {
                index_file.name,
                *json.loads(index_file.read_text())["weight_map"].values(),
            }
        else:
            weight_files = {"model.safetensors"}
        for filename in (*sorted(weight_files), "tokenizer.json"):
            checkpoint_file = self.source_directory / filename
            if not checkpoint_file.is_file():
                raise FileNotFoundError(f"Haru checkpoint is missing {checkpoint_file}")
            else:
                (shim / filename).symlink_to(checkpoint_file)
        (shim / "config.json").write_text(json.dumps(backbone_config))
        return str(shim)

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        ModelRegistry.models[ARCHITECTURE] = HaruSGLangModel

    def infra_kwargs(self) -> InfrastructureOptions:
        return {"tp_rank": self.tp_rank, "nccl_port": self.nccl_port}

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        overrides.setdefault("tp_size", self.tp_size)

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        mem_fraction_static: float | None = None
        if current_platform.is_xpu():
            mem_fraction_static = XPU_MEM_FRACTION_STATIC
        elif current_platform.is_npu():
            mem_fraction_static = NPU_MEM_FRACTION_STATIC
        else:
            pass
        defaults: GenerationDefaults = {
            "chunked_prefill_size": -1,
            "cuda_graph_backend_prefill": CudaGraphBackend.BREAKABLE,
            "cuda_graph_max_bs_prefill": PROMPT_CUDA_GRAPH_MAX_POSITIONS,
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "dtype": dtype,
            "enable_return_hidden_states": True,
            "enable_streaming_session": True,
            "enable_torch_compile": False,
            # Note (Junnan Li): haru_vllm keeps the Gated DeltaNet state in bfloat16. With the float32 state the checkpoint declares, a long conversation falls into sustained noise far more often.
            "mamba_ssm_dtype": "bfloat16",
            "max_running_requests": (
                self.max_sessions + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
            ),
            "max_total_tokens": self.max_sessions * self.context_length,
            "mem_fraction_static": mem_fraction_static,
            "sampling_backend": "pytorch",
            "skip_tokenizer_init": True,
            "trust_remote_code": False,
        }
        if current_platform.is_npu():
            defaults["attention_backend"] = "ascend"
            # Ascend's FIA kernel requires a block size that is a multiple of 16 in
            # [16, 512]. Haru replays its embeddings and recurrent snapshot across
            # page-aligned prefixes, so the smallest legal page keeps the replay short.
            defaults["page_size"] = 16
        else:
            pass
        return defaults

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        config = resolved_view(server_args)
        if (
            config.device not in {"cuda", "xpu", "npu"}
            or config.pp_size != 1
            or config.ep_size != 1
        ):
            raise ValueError(
                "Haru realtime requires CUDA, XPU, or NPU without pipeline or expert "
                "parallelism"
            )
        elif config.tp_size != self.tp_size:
            raise ValueError(
                f"Haru runs on the haru stage's {self.tp_size} tensor-parallel ranks; "
                f"got tp_size={config.tp_size}; set --haru.tp_size for tensor parallelism"
            )
        elif not config.enable_streaming_session or not config.disable_radix_cache:
            raise ValueError(
                "Haru requires streaming sessions with radix cache disabled"
            )
        elif not config.disable_overlap_schedule:
            raise ValueError("Haru requires synchronous inference")
        elif config.max_running_requests < (
            self.max_sessions + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
        ):
            raise ValueError(
                "Haru needs a free request slot alongside its retained sessions"
            )
        else:
            # NPU hosts must match the queue mode each graph shape supports; a mismatch stalls or crashes capture.
            if current_platform.is_npu() and not getattr(
                config, "disable_cuda_graph", False
            ):
                if config.tp_size > 1:
                    # TP graphs capture HCCL allreduce, which corrupts the CANN 9.2.0 host heap under per-stream queues.
                    if (
                        os.environ.get("PER_STREAM_QUEUE", "0") != "0"
                        or os.environ.get("TASK_QUEUE_ENABLE", "1") != "1"
                        or os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1"
                    ):
                        raise ValueError(
                            f"{self.model_name} TP>1 NPU graphs require "
                            "PER_STREAM_QUEUE unset or 0, TASK_QUEUE_ENABLE unset "
                            "or 1, and ASCEND_LAUNCH_BLOCKING unset or 0 before "
                            "starting the server"
                        )
                    else:
                        pass
                else:
                    validate_npu_graph_environment(self.model_name)
            else:
                pass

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
        assert isinstance(model, HaruSGLangModel)
        assert isinstance(
            model_worker.model_runner.req_to_token_pool, HybridReqToTokenPool
        )

    def make_adapters(self, model: nn.Module) -> tuple[None, None]:
        return None, None

    def make_model_runner(
        self,
        model_worker: ModelWorker,
        output_proc: SGLangOutputProcessor,
    ) -> HaruModelRunner:
        self.runner = HaruModelRunner(model_worker, output_proc)
        return self.runner

    def extra_scheduler_kwargs(self) -> dict[str, HaruSessionAdapter]:
        self.session_adapter = HaruSessionAdapter(
            self.runner,
            model_path=str(self.source_directory),
            context_length=self.context_length,
            codec_backend=self.codec_backend,
            max_sessions=self.max_sessions,
            reference_cache_bytes=self.reference_cache_bytes,
        )
        return {"session_adapter": self.session_adapter}

    def extra_scheduler_callbacks(self) -> dict[str, Callable[[], None]]:
        return {"shutdown_callback": self.session_adapter.prompt_builder.shutdown}


def create_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    dtype: str = "bfloat16",
    max_sessions: int = 1,
    reference_cache_bytes: int,
    codec_backend: Literal["torch", "triton", "auto"] = "auto",
    server_args_overrides: Mapping[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler[SGLangARRequestData]:
    builder = HaruEngineBuilder(
        max_sessions=max_sessions,
        reference_cache_bytes=reference_cache_bytes,
        codec_backend=codec_backend,
        tp_rank=tp_rank,
        tp_size=tp_size,
        nccl_port=nccl_port,
    )
    return builder.build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )
