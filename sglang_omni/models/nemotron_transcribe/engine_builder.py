# SPDX-License-Identifier: Apache-2.0
"""SGLang engine builder for Nemotron Transcribe."""

from __future__ import annotations

import atexit
import json
import logging
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from sglang.kernels.ops.mamba.triton_ops import (
    initialize_mamba_selective_state_update_backend,
)
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import cpu_has_amx_support
from torch import nn
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.nemotron_transcribe.config import (
    DEFAULT_MAX_RUNNING_REQUESTS,
    EncoderCompileMode,
)
from sglang_omni.models.nemotron_transcribe.encoder_service import (
    NemotronTranscribePreLMEncoderService,
    build_cache_namespace,
)
from sglang_omni.models.nemotron_transcribe.fp8_linear import (
    Fp8Linear,
    dequantize_fp8_linears,
    fp8_gemm_supported,
)
from sglang_omni.models.nemotron_transcribe.hf_config import (
    MODEL_ARCH_OVERRIDE,
    NemotronTranscribeConfig,
    register_nemotron_transcribe_hf_config,
)
from sglang_omni.models.nemotron_transcribe.model_runner import (
    NemotronTranscribeModelRunner,
)
from sglang_omni.models.nemotron_transcribe.mtp_draft import NemotronTranscribeMTPDraft
from sglang_omni.models.nemotron_transcribe.request_builders import (
    NemotronTranscribeRequestData,
    RequestBuilder,
    ResultAdapter,
    make_scheduler_adapters,
    make_stream_output_builder,
)
from sglang_omni.models.nemotron_transcribe.sglang_model import (
    NemotronTranscribeForConditionalGeneration,
)
from sglang_omni.models.nemotron_transcribe.speech_transformer import (
    SpeechTransformerEncoder,
)
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.stage_kv_budget import peek_stage_kv_cache_bytes

if current_platform.is_cpu():
    from sglang_omni.kernels.cpu_mamba2 import CPUMamba2Backend
else:
    pass

logger = logging.getLogger(__name__)

MTP_DEFAULT_NUM_STEPS = 3
# note (scatyf3): SGLang resolves NEXTN to EAGLE, so both names select the same chain drafter.
MTP_ALGORITHMS = ("EAGLE", "NEXTN")
# note (siju-samuel): One hour, the longest accepted upload, encodes to 234 MiB of bf16 embeddings on this checkpoint.
MULTI_RANK_EMBEDDING_CACHE_BYTES = 512 * 1024**2


def create_checkpoint_shim(checkpoint_directory: Path) -> Path:
    checkpoint_directory = checkpoint_directory.resolve()
    shim_directory = Path(tempfile.mkdtemp(prefix="sglang-omni-nemotron-transcribe-"))
    atexit.register(shutil.rmtree, shim_directory, ignore_errors=True)
    for checkpoint_file in checkpoint_directory.iterdir():
        if checkpoint_file.name != "config.json":
            (shim_directory / checkpoint_file.name).symlink_to(checkpoint_file)
        else:
            pass
    return shim_directory


class NemotronTranscribeEngineBuilder(AsrEngineBuilder[NemotronTranscribeRequestData]):
    model_name = "Nemotron-Transcribe"
    model_arch_override = MODEL_ARCH_OVERRIDE
    supports_context_length_override = True

    def __init__(
        self,
        *,
        max_new_tokens: int,
        context_length: int,
        max_audio_seconds: float | None,
        mem_fraction_static: float | None,
        checkpoint_revision: str | None,
        mm_embedding_cache_size_bytes: int | None,
        chunked_prefill_size: int,
        encoder_max_batch_size: int,
        enable_pre_lm_encoder: bool,
        pre_lm_cache_max_entries: int,
        pre_lm_cache_size_bytes: int,
        pre_lm_max_batch_wait_ms: int,
        request_build_max_workers: int,
        request_build_max_pending: int | None,
        stream_emit_interval_s: float,
        compile_perception: bool,
        perception_cuda_graphs: bool,
        perception_compile_mode: EncoderCompileMode,
        perception_fp8: bool,
        tp_rank: int,
        tp_size: int,
        nccl_port: int | None,
    ) -> None:
        if perception_cuda_graphs and not compile_perception:
            raise ValueError("perception_cuda_graphs requires compile_perception=true")
        else:
            pass
        self.max_new_tokens = max_new_tokens
        self.context_length = context_length
        self.max_audio_seconds = max_audio_seconds
        self.mem_fraction_static = mem_fraction_static
        self.checkpoint_revision = checkpoint_revision
        self.mm_embedding_cache_size_bytes = mm_embedding_cache_size_bytes
        self.chunked_prefill_size = chunked_prefill_size
        self.encoder_max_batch_size = encoder_max_batch_size
        self.enable_pre_lm_encoder = bool(enable_pre_lm_encoder)
        self.pre_lm_cache_max_entries = int(pre_lm_cache_max_entries)
        self.pre_lm_cache_size_bytes = int(pre_lm_cache_size_bytes)
        self.pre_lm_max_batch_wait_ms = int(pre_lm_max_batch_wait_ms)
        self.request_build_max_workers = request_build_max_workers
        self.request_build_max_pending = request_build_max_pending
        self.stream_emit_interval_s = stream_emit_interval_s
        self.compile_perception = compile_perception
        self.perception_cuda_graphs = perception_cuda_graphs
        self.perception_compile_mode = perception_compile_mode
        self.perception_fp8 = bool(perception_fp8)
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.nccl_port = nccl_port
        self.tokenizer: PreTrainedTokenizerBase | None = None
        self.hf_config: NemotronTranscribeConfig | None = None
        self.audio_encoder_service: NemotronTranscribePreLMEncoderService | None = None
        self.should_wait_for_encode_fn: Callable[[], bool] | None = None
        self.enable_mtp_draft = False

    def drops_pre_lm_encoder(self) -> bool:
        # note (siju-samuel): Deferred admission is rank-local, so above one rank the ranks deadlock.
        return self.enable_pre_lm_encoder and self.tp_size > 1

    def resolve_checkpoint(self, model_path: str) -> str:
        register_nemotron_transcribe_hf_config()
        checkpoint_directory = Path(
            resolve_model_path(model_path, revision=self.checkpoint_revision)
        )
        checkpoint_config = json.loads(
            (checkpoint_directory / "config.json").read_text()
        )
        if checkpoint_config.get("model_type") == "nemotron_transcribe":
            self.hf_config = NemotronTranscribeConfig.from_dict(checkpoint_config)
            return str(checkpoint_directory)
        else:
            self.hf_config = NemotronTranscribeConfig.from_nemo_dict(checkpoint_config)
            shim_directory = create_checkpoint_shim(checkpoint_directory)
            (shim_directory / "config.json").write_text(self.hf_config.to_json_string())
            return str(shim_directory)

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            "max_running_requests": DEFAULT_MAX_RUNNING_REQUESTS,
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_torch_compile": False,
            "mem_fraction_static": self.mem_fraction_static,
            "max_prefill_tokens": self.chunked_prefill_size,
            "chunked_prefill_size": self.chunked_prefill_size,
            "sampling_backend": "pytorch",
            "dtype": dtype,
            "cuda_graph_backend_prefill": CudaGraphBackend.DISABLED,
        }

    def make_model_runner(
        self,
        model_worker: ModelWorker,
        output_proc: SGLangOutputProcessor,
    ) -> NemotronTranscribeModelRunner:
        return NemotronTranscribeModelRunner(model_worker, output_proc)

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        if current_platform.is_cpu():
            # SGLang 1.0.0 ships no CPU kernels for the Mamba2 layers.
            model_runner = model_worker.model_runner
            mamba_backend = CPUMamba2Backend(model_runner)
            model_runner.attn_backend.linear_attn_backend = mamba_backend
            model_runner.attn_backend.attn_backend_list[1] = mamba_backend
        else:
            pass

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        algorithm = overrides.get("speculative_algorithm")
        if algorithm is None:
            if (
                current_platform.is_cpu()
                and overrides.get("max_total_tokens") is None
                and peek_stage_kv_cache_bytes() is None
            ):
                # The CPU KV pool is otherwise sized from host RAM.
                overrides["max_total_tokens"] = (
                    overrides["max_running_requests"] * self.context_length
                )
            else:
                pass
            return
        elif not isinstance(algorithm, str) or algorithm.upper() not in MTP_ALGORITHMS:
            raise ValueError(
                "Nemotron Transcribe speculative decoding serves the checkpoint's "
                f"native MTP layer; set speculative_algorithm NEXTN, not {algorithm}"
            )
        else:
            pass
        num_steps = overrides.get("speculative_num_steps")
        if num_steps is None:
            num_steps = MTP_DEFAULT_NUM_STEPS
        elif (
            isinstance(num_steps, bool)
            or not isinstance(num_steps, int)
            or num_steps < 1
        ):
            raise ValueError(
                "Nemotron Transcribe MTP needs speculative_num_steps to be a positive "
                f"integer, got {num_steps}"
            )
        else:
            pass
        num_draft_tokens = overrides.get("speculative_num_draft_tokens")
        if num_draft_tokens is None:
            num_draft_tokens = num_steps + 1
        elif num_draft_tokens != num_steps + 1:
            raise ValueError(
                "Nemotron Transcribe MTP verifies its draft chain plus one bonus token; "
                f"speculative_num_draft_tokens must be {num_steps + 1} for "
                f"speculative_num_steps {num_steps}, got {num_draft_tokens}"
            )
        else:
            pass
        if overrides.get("speculative_draft_model_path") not in (
            None,
            self.checkpoint_dir,
        ):
            raise ValueError(
                "the Nemotron Transcribe MTP draft lives in the target checkpoint; "
                "leave speculative_draft_model_path unset"
            )
        elif overrides.get("speculative_draft_model_revision") not in (
            None,
            overrides.get("revision"),
        ):
            raise ValueError(
                "the Nemotron Transcribe MTP draft loads from the target checkpoint "
                "revision; set revision instead of speculative_draft_model_revision"
            )
        elif overrides.get("speculative_eagle_topk") not in (None, 1):
            raise ValueError(
                "Nemotron Transcribe MTP drafts a single token chain; "
                "speculative_eagle_topk must be 1, got "
                f"{overrides['speculative_eagle_topk']}"
            )
        elif overrides.get("enable_multi_layer_eagle"):
            raise ValueError(
                "the Nemotron Transcribe checkpoint has one MTP step; "
                "enable_multi_layer_eagle is unsupported"
            )
        elif overrides.get("enable_mixed_chunk"):
            raise ValueError("Nemotron Transcribe MTP requires enable_mixed_chunk off")
        else:
            pass
        overrides.update(
            speculative_draft_model_path=self.checkpoint_dir,
            speculative_draft_model_revision=None,
            speculative_eagle_topk=1,
            speculative_num_steps=num_steps,
            speculative_num_draft_tokens=num_draft_tokens,
            enable_mixed_chunk=False,
        )
        ModelRegistry.models["NemotronHForCausalLMMTP"] = NemotronTranscribeMTPDraft
        self.enable_mtp_draft = True

    def infra_kwargs(self) -> InfrastructureOptions:
        options: InfrastructureOptions = {
            "tp_rank": self.tp_rank,
            "nccl_port": self.nccl_port,
        }
        if self.enable_mtp_draft:
            options["supports_speculative_decoding"] = True
        else:
            pass
        return options

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        if not current_platform.is_cpu():
            pass
        elif not cpu_has_amx_support():
            raise ValueError(
                "Nemotron Transcribe on CPU requires an Intel Xeon with AMX: SGLang's CPU convolution reads weights that only AMX loading packs."
            )
        elif resolved_view(server_args).dtype != "bfloat16":
            raise ValueError(
                "Nemotron Transcribe on CPU requires dtype=bfloat16 because SGLang's CPU convolution kernels take no other dtype."
            )
        elif self.tp_size > 1:
            raise ValueError(
                f"Nemotron Transcribe on CPU serves one rank; set tp_size 1, not {self.tp_size}."
            )
        elif server_args.speculative_algorithm is not None:
            raise ValueError(
                "Nemotron Transcribe on CPU cannot verify the MTP draft; leave speculative_algorithm unset."
            )
        elif server_args.enable_mixed_chunk:
            raise ValueError(
                "Nemotron Transcribe on CPU does not support mixed prefill and decode batches; leave enable_mixed_chunk off."
            )
        else:
            pass
        super().validate_before_infrastructure(server_args)

    def customize_server_args(self, server_args: ServerArgs) -> None:
        if server_args.enable_torch_compile:
            raise ValueError(
                "Nemotron Transcribe decoder compilation is unsupported; use "
                "--asr.factory.compile_perception true to compile the encoder"
            )
        else:
            pass
        self.context_length = int(server_args.context_length)
        initialize_mamba_selective_state_update_backend(server_args)

    def setup_model_resources(
        self,
        model: NemotronTranscribeForConditionalGeneration,
        server_args: ServerArgs,
        *,
        generation_cuda_graph_enabled: bool,
    ) -> None:
        """The builder interface invokes this after decoder graph capture."""
        model.encoder_max_batch_size = self.encoder_max_batch_size
        if self.mm_embedding_cache_size_bytes is not None:
            init_mm_embedding_cache(self.mm_embedding_cache_size_bytes)
        elif self.drops_pre_lm_encoder():
            init_mm_embedding_cache(MULTI_RANK_EMBEDDING_CACHE_BYTES)
        else:
            init_mm_embedding_cache(0)
        self.select_fp8_perception(model.perception)
        if self.compile_perception:
            device = next(model.perception.parameters()).device
            model.perception.to(device=device)
            for module in model.perception.modules():
                if isinstance(module, SpeechTransformerEncoder):
                    module.compile_layers(
                        self.perception_compile_mode,
                        cuda_graphs=self.perception_cuda_graphs,
                        dynamic=server_args.max_running_requests > 1,
                    )
                else:
                    pass
        else:
            pass

    def select_fp8_perception(self, perception: nn.Module) -> None:
        perception.dequantize_fp8_on_load = True
        fp8_linears = sum(
            isinstance(child, Fp8Linear) for child in perception.modules()
        )
        if not fp8_linears:
            return
        else:
            pass
        device = next(perception.parameters()).device
        if self.perception_fp8 and fp8_gemm_supported(device):
            perception._derived_weight_cache_error = (  # noqa: leading-underscore - SGLang contract
                "Online weight updates are unsupported while the Nemotron "
                "Transcribe encoder runs FP8 GEMMs. Restart the server to load "
                "new weights, or serve with --asr.factory.perception_fp8 false "
                "to keep online updates."
            )
            logger.info(
                f"Nemotron Transcribe encoder runs {fp8_linears} linears with FP8 GEMMs"
            )
        else:
            dequantize_fp8_linears(perception)
            logger.info(
                f"Nemotron Transcribe encoder dequantized {fp8_linears} FP8 linears "
                f"(perception_fp8={self.perception_fp8}, device={device})"
            )

    def setup_runtime_resources(
        self,
        model: NemotronTranscribeForConditionalGeneration,
        server_args: ServerArgs,
    ) -> None:
        """Start perception encode after decoder graphs and encoder compile."""
        del server_args
        if self.drops_pre_lm_encoder():
            logger.info(
                f"Nemotron Transcribe pre-LM encoder dropped for tp_size="
                f"{self.tp_size}; audio encodes in the forward"
            )
            return
        elif not self.enable_pre_lm_encoder:
            return
        else:
            pass
        self.audio_encoder_service = NemotronTranscribePreLMEncoderService(
            model,
            cache_namespace=build_cache_namespace(
                model, model_path=self.checkpoint_dir
            ),
            cache_max_entries=self.pre_lm_cache_max_entries,
            cache_max_bytes=self.pre_lm_cache_size_bytes,
            max_batch_size=self.encoder_max_batch_size,
            max_batch_wait_ms=self.pre_lm_max_batch_wait_ms,
        )
        logger.info(
            "Nemotron Transcribe pre-LM encoder enabled (max_batch=%d, "
            "cache entries=%d, cache bytes=%d, batch wait=%dms)",
            self.encoder_max_batch_size,
            self.pre_lm_cache_max_entries,
            self.pre_lm_cache_size_bytes,
            self.pre_lm_max_batch_wait_ms,
        )

    def should_wait_for_encode(self) -> bool:
        if self.should_wait_for_encode_fn is None:
            return False
        else:
            return self.should_wait_for_encode_fn()

    def make_adapters(
        self,
        model: NemotronTranscribeForConditionalGeneration,
    ) -> tuple[RequestBuilder, ResultAdapter]:
        """The builder interface supplies the model; requests use its resolved config."""
        assert self.tokenizer is not None and self.hf_config is not None
        return make_scheduler_adapters(
            tokenizer=self.tokenizer,
            max_new_tokens=self.max_new_tokens,
            audio_token_estimator=self.hf_config.audio_token_estimator,
            audio_token_id=self.hf_config.audio_token_id,
            eos_token_id=self.hf_config.eos_token_id,
            max_audio_seconds=self.max_audio_seconds,
            vocab_size=self.hf_config.vocab_size,
            audio_encoder_service=self.audio_encoder_service,
            should_wait_for_encode=self.should_wait_for_encode,
        )

    def extra_scheduler_kwargs(self) -> SchedulerExtras[NemotronTranscribeRequestData]:
        assert self.tokenizer is not None and self.hf_config is not None
        return {
            "stream_output_builder": make_stream_output_builder(
                tokenizer=self.tokenizer,
                min_emit_interval_s=self.stream_emit_interval_s,
                eos_token_id=self.hf_config.eos_token_id,
            ),
            "request_build_max_workers": self.request_build_max_workers,
            "request_build_max_pending": self.request_build_max_pending,
        }

    def post_scheduler_setup(self, scheduler: object, model_runner: object) -> None:
        del model_runner
        self.should_wait_for_encode_fn = scheduler.request_build_queue_fits_workers

    def extra_scheduler_callbacks(self) -> dict[str, Callable[[], None]]:
        if self.audio_encoder_service is None:
            return {}
        else:
            pass
        return {"shutdown_callback": self.audio_encoder_service.close}

    def cleanup_build_failure(self) -> None:
        if self.audio_encoder_service is not None:
            self.audio_encoder_service.close()
            self.audio_encoder_service = None
        else:
            pass
