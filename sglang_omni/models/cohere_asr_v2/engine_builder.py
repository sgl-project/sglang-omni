# SPDX-License-Identifier: Apache-2.0
"""SGLang engine builder for Cohere ASR v2."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
from sglang.srt.server_args import ServerArgs
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    CohereAsrFeatureExtractor,
)

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.decode_attention_metadata import (
    install_decode_host_lengths,
)
from sglang_omni.model_runner.decode_graph_indices import (
    DecodeGraphIndices,
    install_decode_graph_indices,
)
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    register_cohere_asr_v2_hf_config,
)
from sglang_omni.models.cohere_asr_v2.decode_greedy_graph import (
    CohereAsrV2GreedyGraphIds,
    CohereAsrV2ModelRunner,
    install_cohere_asr_v2_greedy_graph_ids,
)
from sglang_omni.models.cohere_asr_v2.decode_replay_fill import (
    install_cohere_asr_v2_decode_replay_fill,
)
from sglang_omni.models.cohere_asr_v2.encoder import encoder_output_lengths
from sglang_omni.models.cohere_asr_v2.encoder_cuda_graph import (
    MEL_FRAME_BUCKET,
    CohereAsrV2EncoderCudaGraphRunner,
)
from sglang_omni.models.cohere_asr_v2.encoder_service import (
    CohereAsrV2PreLMEncoderService,
)
from sglang_omni.models.cohere_asr_v2.mel_features import (
    CohereAsrV2MelFrontend,
    batch_invariant_dtype,
)
from sglang_omni.models.cohere_asr_v2.prefill_cuda_graph import (
    CohereAsrV2PrefillCudaGraphRunner,
    prefill_graph_attention_layers,
)
from sglang_omni.models.cohere_asr_v2.request_builders import (
    DECODER_PROMPT_LENGTH,
    CohereAsrV2RequestData,
    CohereAsrV2StreamOutputBuilder,
    make_cohere_asr_v2_scheduler_adapters,
)
from sglang_omni.models.cohere_asr_v2.resample import CohereAsrV2Resampler
from sglang_omni.models.cohere_asr_v2.sglang_model import (
    CohereAsrV2ForConditionalGeneration,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    get_prefill_cuda_graph_backend,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import DeferredAdmission

logger = logging.getLogger(__name__)


def prefill_cuda_graph_token_buckets(
    *, max_running_requests: int, max_prefill_tokens: int | None
) -> list[int]:
    """One prefill graph per admissible request count.

    Every request prefills the same fixed-length decoder prompt, so a prefill
    holds a whole multiple of that length and replays its own captured shape
    without padding.
    """
    max_requests = (
        max_running_requests
        if max_prefill_tokens is None
        else min(max_running_requests, max_prefill_tokens // DECODER_PROMPT_LENGTH)
    )
    return [
        DECODER_PROMPT_LENGTH * request_count
        for request_count in range(1, max(max_requests, 1) + 1)
    ]


class CohereAsrV2EngineBuilder(AsrEngineBuilder[CohereAsrV2RequestData]):
    model_name = "Cohere ASR v2"
    model_arch_override = "CohereAsrV2ForConditionalGeneration"
    supports_breakable_prefill_cuda_graph = True

    def __init__(
        self,
        *,
        max_running_requests: int,
        stream_emit_interval_s: float,
        enable_pre_lm_encoder: bool,
        pre_lm_max_batch_size: int,
        pre_lm_max_batch_wait_ms: float,
        enable_encoder_cuda_graph: bool,
        encoder_exact_fusions: bool = False,
        wake_on_admission_ready: bool = False,
        enable_prefill_cuda_graph: bool = False,
        reuse_decode_cross_attention_plan: bool = False,
        fast_decode_replay_fill: bool = False,
        decode_in_graph_metadata: bool = False,
        request_build_max_workers: int = 1,
        request_build_max_pending: int | None = None,
        early_request_builds: bool = False,
        enable_async_decode: bool = False,
        async_decode_min_batch_size: int = 1,
        prefill_drain_below_batch_size: int | None = None,
        async_decode_resolve_before_prefill: bool = False,
        prefill_coalesce_requests: int = 0,
        prefill_coalesce_wait_ms: float = 60.0,
        prefill_coalesce_when_idle: bool = False,
        prefill_coalesce_requires_pending_builds: bool = False,
        prefill_coalesce_after_builds_during_decode: bool = False,
        enable_device_mel_features: bool = False,
        enable_device_resample: bool = False,
        encoder_graph_mel_frontend: bool = False,
        mixed_prefill_decode: bool = False,
        skip_prefill_batch_log: bool = False,
    ) -> None:
        self.max_running_requests = max_running_requests
        self.stream_emit_interval_s = stream_emit_interval_s
        self.enable_pre_lm_encoder = enable_pre_lm_encoder
        self.pre_lm_max_batch_size = pre_lm_max_batch_size
        self.pre_lm_max_batch_wait_ms = pre_lm_max_batch_wait_ms
        self.enable_encoder_cuda_graph = enable_encoder_cuda_graph
        self.encoder_exact_fusions = encoder_exact_fusions
        self.wake_on_admission_ready = wake_on_admission_ready
        self.enable_prefill_cuda_graph = enable_prefill_cuda_graph
        self.reuse_decode_cross_attention_plan = reuse_decode_cross_attention_plan
        self.fast_decode_replay_fill = fast_decode_replay_fill
        # Decode graphs build the self-attention indices (keeping plans that cover
        # the rows) and record the greedy argmax the model runner then reads.
        self.decode_in_graph_metadata = decode_in_graph_metadata
        self.decode_graph_indices: DecodeGraphIndices | None = None
        self.greedy_graph_ids: CohereAsrV2GreedyGraphIds | None = None
        # Request builds (audio decode, plus resampling and log-mel features where
        # the encoder does not compute them on its device) run on the scheduler
        # thread unless request_build_max_workers > 1 gives them a pool.
        self.request_build_max_workers = request_build_max_workers
        self.request_build_max_pending = request_build_max_pending
        self.early_request_builds = early_request_builds
        self.enable_async_decode = enable_async_decode
        self.async_decode_min_batch_size = async_decode_min_batch_size
        self.prefill_drain_below_batch_size = prefill_drain_below_batch_size
        self.async_decode_resolve_before_prefill = async_decode_resolve_before_prefill
        self.prefill_coalesce_requests = prefill_coalesce_requests
        self.prefill_coalesce_wait_ms = prefill_coalesce_wait_ms
        self.prefill_coalesce_when_idle = prefill_coalesce_when_idle
        self.prefill_coalesce_requires_pending_builds = (
            prefill_coalesce_requires_pending_builds
        )
        self.prefill_coalesce_after_builds_during_decode = (
            prefill_coalesce_after_builds_during_decode
        )
        self.enable_device_mel_features = enable_device_mel_features
        if enable_device_resample and not enable_device_mel_features:
            logger.info(
                f"{self.model_name} resamples audio on the request build threads: "
                "device log-mel features, which device resampling feeds, are off"
            )
            self.enable_device_resample = False
        elif (
            enable_device_resample
            and not current_platform.supports_torchaudio_resample()
        ):
            # note (0xjeffro): the device resampler reproduces torchaudio's, so it would not match this platform's host resampling.
            logger.info(
                f"{self.model_name} resamples audio on the request build threads: "
                "this platform's audio loader does not resample with torchaudio"
            )
            self.enable_device_resample = False
        else:
            self.enable_device_resample = enable_device_resample
        if encoder_graph_mel_frontend and not enable_device_mel_features:
            logger.info(
                f"{self.model_name} keeps the log-mel frontend out of the encoder "
                "graphs: device log-mel features are off"
            )
            self.encoder_graph_mel_frontend = False
        elif encoder_graph_mel_frontend and not enable_encoder_cuda_graph:
            logger.info(
                f"{self.model_name} keeps the log-mel frontend out of the encoder "
                "graphs: encoder graphs are off"
            )
            self.encoder_graph_mel_frontend = False
        else:
            self.encoder_graph_mel_frontend = encoder_graph_mel_frontend
        if mixed_prefill_decode and current_platform.is_npu():
            # note: NPU mixed prefill/decode needs the SGLang encoder-decoder paged
            # KV allocation and NPU varlen extend KV range fixes. Keep it off until
            # those fixes are available; then this guard can be removed and the
            # configured max_running_requests=64 and mixed_prefill_decode=True used.
            logger.info(
                f"{self.model_name} keeps prefills in their own batches until the "
                "SGLang encoder-decoder paged KV allocation and NPU varlen extend "
                "fixes are available"
            )
            mixed_prefill_decode = False
        else:
            pass
        self.mixed_prefill_decode = mixed_prefill_decode
        self.skip_prefill_batch_log = skip_prefill_batch_log
        self.audio_encoder_service: CohereAsrV2PreLMEncoderService | None = None
        self.context_length = 0

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_cohere_asr_v2_hf_config()
        self.hf_config = AutoConfig.from_pretrained(checkpoint_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        self.feature_extractor = CohereAsrFeatureExtractor.from_pretrained(
            checkpoint_dir
        )
        self.decoder_max_length = int(
            GenerationConfig.from_pretrained(checkpoint_dir).max_length
        )
        feature_extractor = self.feature_extractor
        self.longest_chunk_mel_frames = (
            int(feature_extractor.max_audio_clip_s * feature_extractor.sampling_rate)
            // feature_extractor.hop_length
            + 1
        )
        longest_chunk_encoder_frames = int(
            encoder_output_lengths(
                self.hf_config.encoder_config,
                torch.tensor([self.longest_chunk_mel_frames]),
            )[0]
        )
        self.context_length = longest_chunk_encoder_frames + self.decoder_max_length

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        defaults: GenerationDefaults = {
            "max_running_requests": self.max_running_requests,
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "enable_torch_compile": False,
            "chunked_prefill_size": 0,
            # note (0xjeffro): without chunking SGLang sizes its activation reserve
            # from this cap
            "max_prefill_tokens": 6144,
            "disable_radix_cache": True,
            "sampling_backend": "pytorch",
            "dtype": dtype,
            "cuda_graph_backend_prefill": (
                CudaGraphBackend.BREAKABLE
                if self.enable_prefill_cuda_graph
                else CudaGraphBackend.DISABLED
            ),
        }
        attention_backend = current_platform.get_encoder_decoder_attention_backend()
        if attention_backend is not None:
            defaults["attention_backend"] = attention_backend
        elif current_platform.is_cuda():
            defaults["attention_backend"] = "flashinfer"
        else:
            pass
        return defaults

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if current_platform.is_npu():
            # The Ascend attention backend replays decode graphs without a
            # cross-attention path, so the decoder decodes eagerly; prefill and
            # encoder graphs keep running.
            overrides.setdefault("disable_decode_cuda_graph", True)
            # Batched decoding on NPU needs the SGLang encoder-decoder paged KV
            # allocation and NPU varlen extend KV range fixes. Until they are
            # available, serialize requests; then this override can be removed and
            # the configured max_running_requests=64 used with mixed prefill/decode.
            if int(overrides.get("max_running_requests") or 0) != 1:
                logger.warning(
                    "%s serializes requests on this platform until the SGLang "
                    "encoder-decoder paged KV allocation and NPU varlen extend "
                    "fixes are available; max_running_requests is forced to 1.",
                    self.model_name,
                )
            else:
                pass
            overrides["max_running_requests"] = 1
        else:
            pass
        if int(overrides.get("chunked_prefill_size") or 0) > 0:
            raise ValueError(
                f"{self.model_name} requires chunked_prefill_size=0 because each "
                "request's encoder frames must be admitted in one prefill"
            )
        else:
            pass
        if (
            overrides.get("cuda_graph_backend_prefill") != CudaGraphBackend.BREAKABLE
            or "cuda_graph_bs_prefill" in overrides
        ):
            return
        else:
            pass
        max_prefill_tokens = overrides.get("max_prefill_tokens")
        buckets = prefill_cuda_graph_token_buckets(
            max_running_requests=int(overrides["max_running_requests"]),
            max_prefill_tokens=(
                None if max_prefill_tokens is None else int(max_prefill_tokens)
            ),
        )
        overrides["cuda_graph_bs_prefill"] = buckets
        overrides["cuda_graph_max_bs_prefill"] = buckets[-1]

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        """Register the decode graph work and the breakable prefill graphs' attention layers and runner, before any graph capture."""
        del checkpoint_dir, device, gpu_id
        sglang_runner = model_worker.model_runner
        if not self.decode_in_graph_metadata:
            pass
        elif (
            sglang_runner.req_to_token_pool.req_to_token.device.type != "cuda"
            or torch.version.hip is not None
        ):
            logger.info(f"{self.model_name} decode graph work needs CUDA; it stays off")
        elif not sglang_runner.spec_algorithm.is_none():
            logger.info(
                f"{self.model_name} decode graph work does not cover speculative "
                "decoding; it stays off"
            )
        else:
            if self.reuse_decode_cross_attention_plan:
                self.decode_graph_indices = install_decode_graph_indices(
                    sglang_runner, model_name=self.model_name
                )
            else:
                # Only the cross-attention plan updater skips the out-of-graph build the graph head replaces.
                logger.info(
                    f"{self.model_name} decode self-attention indices stay out of "
                    "the graph: decode cross-attention plan reuse is off"
                )
            self.greedy_graph_ids = install_cohere_asr_v2_greedy_graph_ids(
                sglang_runner,
                model_name=self.model_name,
                graph_indices=self.decode_graph_indices,
            )
        if get_prefill_cuda_graph_backend(server_args) != CudaGraphBackend.BREAKABLE:
            return
        else:
            pass
        sglang_runner.extra_prefill_graph_attention_layers = (
            prefill_graph_attention_layers(sglang_runner.model)
        )
        sglang_runner.prefill_graph_runner_class = CohereAsrV2PrefillCudaGraphRunner

    def setup_model_resources(
        self,
        model: CohereAsrV2ForConditionalGeneration,
        server_args: ServerArgs,
        *,
        generation_cuda_graph_enabled: bool,
    ) -> None:
        device = model.encoder_bridge.weight.device
        if (
            self.enable_device_mel_features
            and batch_invariant_dtype(device) != torch.float64
        ):
            # note (0xjeffro): in float32 the frontend's sums over the padded batch would move a clip's features with the rest of its encoder batch.
            logger.info(
                f"{self.model_name} computes log-mel features on the request build "
                f"threads: {device.type} has no float64 for the device frontend"
            )
            self.enable_device_mel_features = False
            self.enable_device_resample = False
            self.encoder_graph_mel_frontend = False
        elif self.enable_device_mel_features:
            model.mel_frontend = CohereAsrV2MelFrontend(self.feature_extractor, device)
            model.resampler = CohereAsrV2Resampler(
                device, int(self.feature_extractor.sampling_rate)
            )
            logger.info(
                f"{self.model_name} computes log-mel features on {device}"
                f" (resampling there: {self.enable_device_resample})"
            )
        else:
            pass
        if self.encoder_exact_fusions:
            # Encoder graph buckets pad the longest chunk by less than one mel bucket.
            longest_bucket_encoder_frames = encoder_output_lengths(
                self.hf_config.encoder_config,
                torch.tensor([self.longest_chunk_mel_frames + MEL_FRAME_BUCKET - 1]),
            )
            use_rotary_kernel = model.encoder.enable_exact_fusions(
                max_encoder_frames=int(longest_bucket_encoder_frames[0])
            )
            rotary_path = (
                "one Triton launch per layer" if use_rotary_kernel else "eager"
            )
            logger.info(
                f"{self.model_name} encoder exact fusions enabled: "
                f"rotary {rotary_path}, macaron scale folded into the down "
                "projections, masks and rotary tables built once per forward"
            )
        else:
            pass
        if not self.enable_encoder_cuda_graph:
            return
        else:
            pass
        if (
            self.encoder_graph_mel_frontend
            and self.feature_extractor.preemphasis is None
        ):
            logger.info(
                f"{self.model_name} keeps the log-mel frontend out of the encoder "
                "graphs: they mask padded samples after preemphasis, which this "
                "feature extractor does not apply"
            )
            self.encoder_graph_mel_frontend = False
        else:
            pass
        graph_backend = current_platform.get_device_graph_backend(device)
        if graph_backend is None:
            logger.info(f"{self.model_name} encoder graphs are unavailable on {device}")
        else:
            model.encoder_graph_runner = CohereAsrV2EncoderCudaGraphRunner(
                model.encoder,
                model.encoder_bridge,
                graph_backend=graph_backend,
                max_batch_size=self.pre_lm_max_batch_size,
                max_mel_frames=self.longest_chunk_mel_frames,
                mel_frontend=(
                    model.mel_frontend if self.encoder_graph_mel_frontend else None
                ),
            )
            logger.info(
                f"{self.model_name} encoder graphs enabled (captured per batch and "
                f"length bucket on first use, max_batch={self.pre_lm_max_batch_size}, "
                f"log-mel frontend inside: {self.encoder_graph_mel_frontend})"
            )

    def setup_runtime_resources(
        self, model: CohereAsrV2ForConditionalGeneration, server_args: ServerArgs
    ) -> None:
        if self.enable_pre_lm_encoder:
            self.audio_encoder_service = CohereAsrV2PreLMEncoderService(
                model,
                max_batch_size=self.pre_lm_max_batch_size,
                max_batch_wait_ms=self.pre_lm_max_batch_wait_ms,
            )
            logger.info(
                f"{self.model_name} pre-LM encoder enabled "
                f"(max_batch={self.pre_lm_max_batch_size}, "
                f"max_batch_wait_ms={self.pre_lm_max_batch_wait_ms})"
            )
        else:
            pass

    def make_adapters(self, model: CohereAsrV2ForConditionalGeneration) -> tuple[
        Callable[
            [StagePayload],
            CohereAsrV2RequestData | DeferredAdmission[CohereAsrV2RequestData],
        ],
        Callable[[CohereAsrV2RequestData], StagePayload],
    ]:
        return make_cohere_asr_v2_scheduler_adapters(
            tokenizer=self.tokenizer,
            feature_extractor=self.feature_extractor,
            hf_config=model.config,
            decoder_max_length=self.decoder_max_length,
            audio_encoder_service=self.audio_encoder_service,
            device_mel_features=self.enable_device_mel_features,
            device_resample=self.enable_device_resample,
        )

    def make_model_runner(
        self,
        model_worker: ModelWorker,
        output_proc: SGLangOutputProcessor,
    ) -> ModelRunner[CohereAsrV2RequestData]:
        if self.greedy_graph_ids is None:
            return super().make_model_runner(model_worker, output_proc)
        else:
            return CohereAsrV2ModelRunner(
                model_worker, output_proc, self.greedy_graph_ids
            )

    def post_scheduler_setup(
        self,
        scheduler: OmniScheduler[CohereAsrV2RequestData],
        model_runner: ModelRunner[CohereAsrV2RequestData],
    ) -> None:
        """Install the decode graph fast paths the factory enables.

        The fast replay fill installs first, so the plan reuse's eager load_batch
        wrapper calls the fill's: an eager load drops both what the fill knows
        and the host encoder lengths.
        """
        del scheduler
        sglang_runner = model_runner.tp_worker.model_runner
        if self.fast_decode_replay_fill:
            install_cohere_asr_v2_decode_replay_fill(sglang_runner)
        else:
            pass
        if self.reuse_decode_cross_attention_plan:
            install_decode_host_lengths(
                sglang_runner,
                reuse_cross_attention_plan=True,
                graph_indices=self.decode_graph_indices,
            )
        else:
            pass

    def extra_scheduler_callbacks(self) -> dict[str, Callable[[], None]]:
        if self.audio_encoder_service is None:
            return {}
        else:
            return {"shutdown_callback": self.audio_encoder_service.close}

    def cleanup_build_failure(self) -> None:
        if self.audio_encoder_service is not None:
            self.audio_encoder_service.close()
            self.audio_encoder_service = None
        else:
            pass

    def extra_scheduler_kwargs(self) -> SchedulerExtras[CohereAsrV2RequestData]:
        return {
            "stream_output_builder": CohereAsrV2StreamOutputBuilder(
                self.tokenizer, self.stream_emit_interval_s
            ),
            "wake_on_admission_ready": self.wake_on_admission_ready,
            # The lookahead is the scheduler's own; SGLang's
            # overlap schedule stays off, as for Whisper.
            "enable_async_decode": self.enable_async_decode
            and not current_platform.is_cpu(),
            "async_decode_min_batch_size": self.async_decode_min_batch_size,
            "prefill_drain_below_batch_size": self.prefill_drain_below_batch_size,
            "async_decode_resolve_before_prefill": (
                self.async_decode_resolve_before_prefill
            ),
            "request_build_max_workers": self.request_build_max_workers,
            "request_build_max_pending": self.request_build_max_pending,
            "early_request_builds": self.early_request_builds,
            "prefill_coalesce_requests": self.prefill_coalesce_requests,
            "prefill_coalesce_wait_ms": self.prefill_coalesce_wait_ms,
            "prefill_coalesce_when_idle": self.prefill_coalesce_when_idle,
            "prefill_coalesce_requires_pending_builds": (
                self.prefill_coalesce_requires_pending_builds
            ),
            "prefill_coalesce_after_builds_during_decode": (
                self.prefill_coalesce_after_builds_during_decode
            ),
            "mixed_prefill_decode": self.mixed_prefill_decode,
            "skip_prefill_batch_log": self.skip_prefill_batch_log,
        }
