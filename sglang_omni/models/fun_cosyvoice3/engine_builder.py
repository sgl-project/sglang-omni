# SPDX-License-Identifier: Apache-2.0
"""Fun-CosyVoice3 SGLang engine builder."""

from __future__ import annotations

import importlib
import logging
import os
import sys
from collections.abc import Callable
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import torch
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.model_executor.cuda_graph_config import Phase, with_phase
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.fun_cosyvoice3 import CAPABILITIES, request_builders
from sglang_omni.models.fun_cosyvoice3.request_builders import (
    CosyVoice3SGLangRequestData,
)
from sglang_omni.models.fun_cosyvoice3.streaming import TOKEN_HOP_LEN
from sglang_omni.models.fun_cosyvoice3.utils import (
    MAX_REFERENCE_SAMPLES,
    CosyVoice3Tokenizer,
    SpeakerEncoder,
    SpeechTokenizerV3,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.npu import validate_npu_graph_environment
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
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
from sglang_omni.scheduling.stage_kv_budget import peek_stage_kv_cache_bytes
from sglang_omni.utils.checkpoint import resolve_checkpoint as _resolve_checkpoint
from sglang_omni.vendor.sglang.server_args import override_server_args

if TYPE_CHECKING:

    from sglang_omni.models.fun_cosyvoice3.model_runner import FunCosyVoice3ModelRunner
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler
else:
    pass

logger = logging.getLogger(__name__)

_ENGINE_HEADROOM_BYTES = 0


def engine_headroom_bytes() -> int:
    """The memory the engine keeps free beside its static pools; 0 when this process
    runs no engine."""
    return _ENGINE_HEADROOM_BYTES


def decodes_from_fa3_graphs(server_args: ServerArgs) -> bool:
    """Whether every decode batch replays an FA3 graph, which async decode chains."""
    cfg = resolved_view(server_args)
    decode = cfg.cuda_graph_config.decode
    _, decode_attention_backend = attention_backends_of(cfg)
    return (
        decode_attention_backend == "fa3"
        and decode.backend != CudaGraphBackend.DISABLED
        and int(decode.max_bs or 0) >= cfg.max_running_requests
    )


class FunCosyVoice3EngineBuilder(TtsEngineBuilder[CosyVoice3SGLangRequestData]):
    model_name = "Fun-CosyVoice3"
    context_length = 4096
    mem_fraction_static = 0.85
    model_arch_override = "FunCosyVoice3SGLangModel"
    supports_full_prefill_cuda_graph = CAPABILITIES.supports_full_prefill_cuda_graph

    def __init__(
        self,
        *,
        token_hop_len: int = TOKEN_HOP_LEN,
        onnx_intra_op_threads: int = 16,
        enable_async_decode: bool = True,
    ) -> None:
        super().__init__()
        self.enable_async_decode = enable_async_decode
        hop = int(token_hop_len)
        if hop <= 0:
            raise ValueError(f"token_hop_len must be positive, got {token_hop_len}")
        else:
            pass
        self.token_hop_len = hop
        self.checkpoint_root: str | None = None
        self.device: str | None = None
        self.has_draft_model: bool = False
        self.draft_checkpoint: TemporaryDirectory[str] | None = None

        # note (Dayuxiaoshui): both ONNX sessions get a pool of this size, so
        # cap it at the host core count instead of trusting the default of 16.
        self.onnx_intra_op_threads = max(
            1, min(int(onnx_intra_op_threads), os.cpu_count() or 1)
        )

    def blanken_dir(self) -> str:
        assert self.checkpoint_root is not None, "checkpoint_root not set"
        return os.path.join(self.checkpoint_root, "CosyVoice-BlankEN")

    def resolve_checkpoint(self, model_path: str) -> str:
        resolved = _resolve_checkpoint(model_path)
        self.checkpoint_root = resolved
        # SGLang needs CosyVoice-BlankEN/ which has config.json (model_type: qwen2)
        return self.blanken_dir()

    def uses_torch_mps(self) -> bool:
        return self.device is not None and torch.device(self.device).type == "mps"

    def generation_defaults(
        self,
        *,
        dtype: str,
    ) -> GenerationDefaults:
        if self.uses_torch_mps():
            return {
                "max_running_requests": 1,
                "disable_cuda_graph": True,
                "disable_overlap_schedule": True,
                "disable_radix_cache": True,
                "enable_torch_compile": False,
                "max_prefill_tokens": self.context_length,
                "max_total_tokens": self.context_length,
                "chunked_prefill_size": -1,
                "dtype": dtype,
                "attention_backend": "torch_native",
                "sampling_backend": "pytorch",
            }
        else:
            pass
        return {
            "max_running_requests": 32,
            "cuda_graph_max_bs": 32,
            "torch_compile_max_bs": 32,
            "dtype": dtype,
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "enable_torch_compile": False,
            "mem_fraction_static": self.mem_fraction_static,
            "max_prefill_tokens": 4096,
            # note (ratish): SGLang raises max_prefill_tokens to a larger chunk size, and its default chunk on an 80 GB card is 8192.
            "chunked_prefill_size": 4096,
            "sampling_backend": (
                "flashinfer" if current_platform.is_cuda() else "pytorch"
            ),
            # note (ratish): run eagerly, a prefill launches about 320 kernels for 2 ms of
            # device work while every running row waits for it.
            "cuda_graph_backend_prefill": (
                CudaGraphBackend.FULL
                if current_platform.is_cuda()
                else CudaGraphBackend.DISABLED
            ),
            "trust_remote_code": True,
        }

    def customize_server_args(self, server_args: ServerArgs) -> None:
        resolved = resolved_view(server_args)
        graph_config = resolved.cuda_graph_config
        prefill = graph_config.prefill
        if (
            prefill.backend == CudaGraphBackend.FULL
            and prefill.bs
            and prefill.bs[0] != 1
            and self.server_args_overrides.get("cuda_graph_bs_prefill") is None
            and "bs" not in nested_prefill_overrides(self.server_args_overrides)
        ):
            # note (ratish): a prompt the radix cache holds re-prefills only its last
            # token, which the ladder's first bucket of 4 pads past twice its size and
            # runs eagerly; every eager prefill measured at c16 and c64 was one.
            override_server_args(
                server_args,
                "fun_cosyvoice3.prefill_cuda_graph_shape",
                cuda_graph_config=with_phase(
                    graph_config, Phase.PREFILL, bs=[1, *prefill.bs]
                ),
            )
        else:
            pass

    def adjust_overrides(self, overrides: dict[str, Any]) -> None:
        draft_model_path = overrides.get("speculative_draft_model_path")
        speculative_algorithm = SpeculativeAlgorithm.from_string(
            overrides.get("speculative_algorithm")
        )
        speculative_reserve_tokens = 0
        if draft_model_path is None:
            if not speculative_algorithm.is_none():
                raise ValueError(
                    "Fun-CosyVoice3 speculative decoding needs "
                    "speculative_draft_model_path"
                )
            else:
                pass
        elif not (speculative_algorithm.is_none() or speculative_algorithm.is_dspark()):
            raise ValueError("Fun-CosyVoice3 speculative decoding supports DSPARK")
        else:
            # note (wilsonzheng0327): the draft modules import Triton kernels, which
            # a Torch MPS host of this builder cannot load.
            from sglang_omni.models.fun_cosyvoice3.dspark_draft import (
                DECODE_BURST_ROUNDS,
                DRAFT_TOKENS_PER_STEP,
                VERIFY_TOKENS_PER_STEP,
                materialize_draft_checkpoint,
            )

            if overrides.get("speculative_dspark_block_size") not in (
                None,
                DRAFT_TOKENS_PER_STEP,
            ):
                raise ValueError(
                    f"the published draft proposes {DRAFT_TOKENS_PER_STEP} tokens per step"
                )
            else:
                pass
            # note (wilsonzheng0327): SGLang reads the draft config while resolving
            # the server args, so the stage-vocabulary copy must exist before that.
            overrides["speculative_algorithm"] = SpeculativeAlgorithm.DSPARK.name
            self.draft_checkpoint = materialize_draft_checkpoint(
                draft_model_path, overrides.get("speculative_draft_model_revision")
            )
            overrides["speculative_draft_model_path"] = self.draft_checkpoint.name
            overrides["speculative_draft_model_revision"] = None
            overrides["speculative_dspark_block_size"] = DRAFT_TOKENS_PER_STEP
            # note (wilsonzheng0327): matches the scheduler's per-decode reservation,
            # two verify windows past each request's tokens, or two bursts of them,
            # which the server args cannot report before they are resolved.
            speculative_reserve_tokens = 2 * VERIFY_TOKENS_PER_STEP
            if current_platform.is_cuda():
                speculative_reserve_tokens *= DECODE_BURST_ROUNDS
            else:
                pass
            self.has_draft_model = True
        # Note (Jiaxin Deng): the fraction alone sized a 62 GB pool on an
        # H100 that the running requests can never fill; the vocoder shares
        # the GPU and was left about 10 GB of dynamic-shape headroom.
        if (
            overrides.get("max_total_tokens") is None
            and peek_stage_kv_cache_bytes() is None
        ):
            overrides["max_total_tokens"] = overrides["max_running_requests"] * (
                self.context_length + speculative_reserve_tokens
            )
        else:
            pass

    def before_memory_pool(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        # note(ratish): the fine-tuned weights and the reference encoders live for
        # the whole process, so they are built before sglang reads free memory
        # for the KV pool.
        del checkpoint_dir, gpu_id, server_args
        root = self.checkpoint_root
        assert root is not None, "checkpoint_root not set"
        from sglang_omni.models.fun_cosyvoice3.sglang_model import TOTAL_VOCAB_SIZE

        model_worker.model_runner.model_config.vocab_size = TOTAL_VOCAB_SIZE
        model_worker.model_runner.model_config.token_id_vocab_size = TOTAL_VOCAB_SIZE

        model = model_worker.model_runner.model
        if current_platform.is_cpu():
            # FunCosyVoice3SGLangModel.load_weights reads llm.pt with the backbone.
            pass
        else:
            llm_pt_path = os.path.join(root, "llm.pt")
            logger.info("Loading CosyVoice3 fine-tuned weights from %s", llm_pt_path)
            state_dict = torch.load(llm_pt_path, map_location="cpu", weights_only=True)
            model.load_weights(list(state_dict.items()))
            logger.info("CosyVoice3 weights loaded")

        tokenizer_path = os.path.join(root, "CosyVoice-BlankEN")
        speech_tokenizer_path = os.path.join(root, "speech_tokenizer_v3.onnx")
        campplus_path = os.path.join(root, "campplus.onnx")

        tokenizer = CosyVoice3Tokenizer(tokenizer_path)
        speech_tokenizer = SpeechTokenizerV3(
            speech_tokenizer_path,
            device=device,
            intra_op_threads=self.onnx_intra_op_threads,
        )
        # Warm the longest reference before sizing either pool from free memory.
        speech_tokenizer.extract_speech_token(
            np.zeros((1, MAX_REFERENCE_SAMPLES), dtype=np.float32)
        )
        speaker_encoder = SpeakerEncoder(
            campplus_path,
            device=device,
            intra_op_threads=self.onnx_intra_op_threads,
        )

        request_builders.set_cosyvoice3_preprocessing_context(
            model=model,
            tokenizer=tokenizer,
            speech_tokenizer=speech_tokenizer,
            speaker_encoder=speaker_encoder,
            device=torch.device(device),
            model_revision=root,
        )
        global _ENGINE_HEADROOM_BYTES
        model_runner = model_worker.model_runner
        # note (ratish): the vocoder in this process sizes its Flow prefix pool after the
        # engine, so it leaves the share of pre-load memory the engine keeps free for its
        # activations; a declared budget bounds only the engine's KV pool.
        _ENGINE_HEADROOM_BYTES = int(
            model_runner.pre_model_load_memory
            * (1 - model_runner.mem_fraction_static)
            * 2**30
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
        from sglang_omni.models.fun_cosyvoice3.metadata_graph import (
            patch_metadata_capture,
        )

        if torch.device(device).type == "cuda":
            patch_metadata_capture(
                model_worker.model_runner.prefill_attention_backend_str,
                model_worker.model_runner.decode_attention_backend_str,
            )

    def make_model_runner(
        self,
        model_worker: ModelWorker,
        output_proc: SGLangOutputProcessor,
    ) -> FunCosyVoice3ModelRunner:
        model_runner_mod = importlib.import_module(
            "sglang_omni.models.fun_cosyvoice3.model_runner"
        )
        return model_runner_mod.FunCosyVoice3ModelRunner(
            model_worker,
            output_proc,
            token_hop_len=self.token_hop_len,
        )

    def validate_before_infrastructure(self, server_args: ServerArgs | None) -> None:
        if self.uses_torch_mps() and server_args.max_running_requests != 1:
            raise ValueError(
                "Fun-CosyVoice3 Torch MPS currently requires max_running_requests=1"
            )
        else:
            pass
        if current_platform.is_npu() and server_args is not None:
            cfg = resolved_view(server_args)
            decode = cfg.cuda_graph_config.decode
            # A shared Host task queue lets a multi-row decode replay overlap
            # the graph update that rebinds KV lengths; the scheduler then
            # waits on both until the request times out. Fail at startup
            # instead of stalling after the first batch.
            if (
                decode.backend != CudaGraphBackend.DISABLED
                and int(decode.max_bs or 0) > 1
            ):
                if os.environ.get("PER_STREAM_QUEUE") != "1":
                    raise ValueError(
                        "Fun-CosyVoice3 needs PER_STREAM_QUEUE=1 before starting the "
                        "server when NPU decode graphs run with cuda_graph_max_bs > 1; "
                        "with a shared Host queue a graph update that rebinds KV lengths "
                        "overlaps a replay and deadlocks the scheduler"
                    )
                else:
                    pass
                # TASK_QUEUE_ENABLE=2, queue level 0 and blocking launch switch
                # the per-stream queue off as well, so the capture fails even
                # when PER_STREAM_QUEUE itself is set.
                validate_npu_graph_environment(self.model_name)
            else:
                pass
        else:
            pass
        self.enable_async_decode = (
            self.enable_async_decode
            and self.has_draft_model
            and current_platform.is_cuda()
            and server_args is not None
            and decodes_from_fa3_graphs(server_args)
        )

    def make_adapters(self, model: torch.nn.Module) -> tuple[
        Callable[[StagePayload], CosyVoice3SGLangRequestData],
        Callable[[CosyVoice3SGLangRequestData], StagePayload],
    ]:
        return request_builders.make_cosyvoice3_scheduler_adapters(model=model)

    def extra_scheduler_kwargs(self) -> SchedulerExtras[CosyVoice3SGLangRequestData]:
        # note (ratish): the vocoder shares this process and card on its own stream, and
        # at equal priority the AR's decode replays wait behind its kernels.
        return {
            "should_run_top_priority_stream": current_platform.is_cuda(),
            "enable_async_decode": self.enable_async_decode,
            # note (XXXXRT): processing a prefill moves the request onto the prompt pages the radix cache already holds. A decode launched before that reads its own last page, which rounds differently from batch to batch, so a seeded request stops repeating.
            "prefill_drain_below_batch_size": sys.maxsize,
        }

    def infra_kwargs(self) -> InfrastructureOptions:
        if not self.has_draft_model:
            return {}
        else:
            pass
        from sglang_omni.models.fun_cosyvoice3.dspark_worker import (
            FunCosyVoice3DSparkWorker,
        )

        return {
            "supports_speculative_decoding": True,
            "speculative_worker_class": FunCosyVoice3DSparkWorker,
            "enable_async_decode": self.enable_async_decode,
            "should_run_top_priority_stream": current_platform.is_cuda(),
        }

    def make_abort_callback(self) -> Callable[[str], None]:
        return request_builders.cleanup_prepared_cosyvoice3_request

    def post_scheduler_setup(
        self,
        scheduler: OmniScheduler[CosyVoice3SGLangRequestData],
        model_runner: FunCosyVoice3ModelRunner,
    ) -> None:
        model_runner.set_stream_outbox(scheduler.outbox)
        if self.has_draft_model:
            scheduler.draft_worker.capture_decode_bursts(scheduler.metrics_reporter)
        else:
            pass
