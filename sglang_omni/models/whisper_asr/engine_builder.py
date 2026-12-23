# SPDX-License-Identifier: Apache-2.0
"""Whisper ASR SGLang engine builder."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_flashinfer_available
from transformers import GenerationConfig, WhisperProcessor, WhisperTokenizer

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner
from sglang_omni.model_runner.whisper_prefill_cuda_graph_runner import (
    WhisperPrefillCudaGraphRunner,
)
from sglang_omni.models.whisper_asr import request_builders
from sglang_omni.models.whisper_asr.dense_prefill import WhisperDensePrefillRunner
from sglang_omni.models.whisper_asr.encoder_service import (
    WhisperPreLMEncoderService,
    build_cache_namespace,
)
from sglang_omni.models.whisper_asr.request_builders import (
    MAX_PREV_CONTEXT_TOKENS,
    WhisperASRRequestData,
)
from sglang_omni.models.whisper_asr.shared_cross_attention import (
    WhisperSharedCrossAttentionController,
    WhisperSharedCrossAttentionModelRunner,
)
from sglang_omni.models.whisper_asr.shared_cross_attention_descriptors import (
    unsupported_shared_cross_attention_reason,
)
from sglang_omni.models.whisper_asr.start_of_transcript import WhisperStartOfTranscript
from sglang_omni.models.whisper_asr.text_streaming import (
    ExactWhisperStreamOutputBuilder,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling import types as scheduling_types
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_default_prefill_cuda_graph_bs,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.utils.cpu import effective_cpu_count

if is_flashinfer_available():
    from sglang.srt.environ import envs

    from sglang_omni.model_runner.decode_attention_metadata import (
        install_decode_host_lengths,
    )
else:
    pass

if TYPE_CHECKING:

    from sglang_omni.models.whisper_asr.sglang_model import (
        WhisperForConditionalGeneration,
    )
else:
    pass

# note (zhumengzhiren): CPU and NPU installations may omit openai-whisper.
try:
    from sglang_omni.models.whisper_asr.word_timestamps import prepare_beam_alignment
except request_builders.WordAlignmentUnavailable:
    prepare_beam_alignment = None

logger = logging.getLogger(__name__)

_DEFAULT_ENCODER_GRAPH_BATCH_BUCKETS = (1, 2, 4, 8, 12, 16)
WHISPER_DENSE_PREFILL_PROMPT_LENGTH = 4


_TASK_PREFIX_SLACK_TOKENS = 8
_DECODER_PREFILL_TOKENS_PER_REQUEST = (
    MAX_PREV_CONTEXT_TOKENS + _TASK_PREFIX_SLACK_TOKENS
)


def max_reachable_decoder_prefill_tokens(
    *,
    budget: int,
    encoder_token_count: int,
    request_limit: int,
) -> int:
    """Return the largest decoder-token batch allowed by atomic admission."""
    max_request_tokens = encoder_token_count + _DECODER_PREFILL_TOKENS_PER_REQUEST
    lower_request_count = min(
        request_limit,
        max(1, budget // max_request_tokens),
    )
    upper_request_count = min(
        request_limit,
        max(1, (budget + max_request_tokens - 1) // max_request_tokens),
    )

    # note (xuanyili): This is the O(1) equivalent of enumerating request_count
    # and maximizing min(request_count * decoder_tokens,
    # budget - request_count * encoder_tokens). The lower envelope of those
    # increasing and decreasing lines peaks next to their intersection.
    lower_cap = min(
        lower_request_count * _DECODER_PREFILL_TOKENS_PER_REQUEST,
        max(0, budget - lower_request_count * encoder_token_count),
    )
    upper_cap = min(
        upper_request_count * _DECODER_PREFILL_TOKENS_PER_REQUEST,
        max(0, budget - upper_request_count * encoder_token_count),
    )
    # The scheduler always admits the first whole request.
    return max(_DECODER_PREFILL_TOKENS_PER_REQUEST, lower_cap, upper_cap)


def reachable_prefill_cuda_graph_max_bs(
    overrides: dict[str, object],
    *,
    encoder_token_count: int,
    max_running_requests: int | None,
) -> int | None:
    """Cap the prefill graph ladder at the largest decoder batch admission can form.

    Admission charges each request its encoder placeholders as well, while the
    graph sees only the admitted requests' decoder tokens.
    """
    max_prefill_tokens = overrides.get("max_prefill_tokens")
    if encoder_token_count < 1 or not max_prefill_tokens or int(max_prefill_tokens) < 1:
        return None
    else:
        pass
    budget = int(max_prefill_tokens)
    request_limit = max(1, budget // encoder_token_count)
    if max_running_requests is not None and int(max_running_requests) >= 1:
        request_limit = min(request_limit, int(max_running_requests))
    else:
        pass

    caps = [
        max_reachable_decoder_prefill_tokens(
            budget=budget,
            encoder_token_count=encoder_token_count,
            request_limit=request_limit,
        )
    ]
    for key in ("cuda_graph_max_bs_prefill", "max_prefill_tokens", "max_total_tokens"):
        value = overrides.get(key)
        if value is not None and int(value) > 0:
            caps.append(int(value))
        else:
            pass
    cap = min(caps)
    overrides["cuda_graph_max_bs_prefill"] = cap
    return cap


def normalize_encoder_graph_buckets(buckets: list[int] | None) -> tuple[int, ...]:
    values = _DEFAULT_ENCODER_GRAPH_BATCH_BUCKETS if buckets is None else buckets
    normalized = {int(value) for value in values}
    return tuple(sorted(value for value in normalized if value >= 1))


def resolve_encoder_graph_buckets(
    buckets: tuple[int, ...],
    *,
    enable_pre_lm_encoder: bool,
    pre_lm_max_batch_size: int,
    max_prefill_tokens: int,
    encoder_token_count: int,
    max_running_requests: int | None,
) -> tuple[int, ...]:
    # note (guozhihao-224): pre-LM encoding is no longer limited by atomic prefill
    # admission, so capture against pre_lm_max_batch_size. Keep
    # max_prefill_tokens // encoder_token_count only for encoder-in-prefill.
    if enable_pre_lm_encoder:
        capture_limit = pre_lm_max_batch_size
    else:
        if max_prefill_tokens < 1:
            raise ValueError(
                f"max_prefill_tokens must be >= 1, got {max_prefill_tokens}"
            )
        else:
            pass
        if encoder_token_count < 1:
            raise ValueError(
                f"encoder_token_count must be >= 1, got {encoder_token_count}"
            )
        else:
            pass
        capture_limit = max_prefill_tokens // encoder_token_count
    if max_running_requests is not None:
        if max_running_requests < 1:
            raise ValueError(
                f"max_running_requests must be >= 1, got {max_running_requests}"
            )
        else:
            pass
        capture_limit = min(capture_limit, max_running_requests)
    else:
        pass
    resolved = {bucket for bucket in buckets if bucket <= capture_limit}
    if max_running_requests is not None and capture_limit >= 1:
        resolved.add(capture_limit)
    else:
        pass
    return tuple(sorted(resolved))


class WhisperASREngineBuilder(AsrEngineBuilder[WhisperASRRequestData]):
    model_name = "Whisper ASR"
    model_arch_override = "WhisperForConditionalGeneration"
    supports_breakable_prefill_cuda_graph = True

    def __init__(
        self,
        *,
        encoder_attention_backend: Literal["auto", "sdpa", "fa4", "intel_amx"],
        max_running_requests: int,
        max_new_tokens: int,
        stream_emit_interval_s: float = 0.05,
        mem_fraction_static: float,
        enable_encoder_cuda_graph: bool = False,
        enable_dense_prefill_cuda_graph: bool = False,
        enable_shared_beam_cross_attention: bool = False,
        cpu_intra_op_threads: int | None = None,
        encoder_graph_batch_buckets: list[int] | None = None,
        request_build_max_workers: int = 8,
        enable_async_decode: bool = True,
        async_decode_min_batch_size: int = 1,
        request_build_max_pending: int | None = 16,
        prefill_coalesce_requests: int = 2,
        prefill_coalesce_wait_ms: float = 6.0,
        prefill_coalesce_when_idle: bool = True,
        prefill_coalesce_requires_pending_builds: bool = True,
        prefill_coalesce_after_builds_during_decode: bool = False,
        pre_lm_pipeline_batches: bool = False,
        enable_pre_lm_encoder: bool = True,
        pre_lm_cache_max_entries: int = 1024,
        pre_lm_cache_size_bytes: int | None = None,
        pre_lm_max_batch_size: int = 8,
        pre_lm_max_batch_wait_ms: int = 0,
        pre_lm_cache_pin_host_memory: bool = True,
    ) -> None:
        if encoder_attention_backend not in ("auto", "sdpa", "fa4", "intel_amx"):
            raise ValueError(
                f"Unknown Whisper encoder attention backend: {encoder_attention_backend}"
            )
        else:
            self.encoder_attention_backend = encoder_attention_backend
        if pre_lm_max_batch_size < 1:
            raise ValueError(
                f"pre_lm_max_batch_size must be >= 1, got {pre_lm_max_batch_size}"
            )
        else:
            pass
        if pre_lm_max_batch_wait_ms < 0:
            raise ValueError(
                f"pre_lm_max_batch_wait_ms must be >= 0, got {pre_lm_max_batch_wait_ms}"
            )
        else:
            pass
        self.max_running_requests = max_running_requests
        self.max_new_tokens = max_new_tokens
        self.stream_emit_interval_s = stream_emit_interval_s
        self.mem_fraction_static = mem_fraction_static
        self.enable_encoder_cuda_graph = bool(enable_encoder_cuda_graph)
        self.enable_dense_prefill_cuda_graph = bool(enable_dense_prefill_cuda_graph)
        self.enable_shared_beam_cross_attention = bool(
            enable_shared_beam_cross_attention
        )
        self.cpu_intra_op_threads: int | None = cpu_intra_op_threads
        if cpu_intra_op_threads is not None and cpu_intra_op_threads < 1:
            raise ValueError("cpu_intra_op_threads must be positive")
        else:
            pass
        self.using_default_encoder_graph_buckets = encoder_graph_batch_buckets is None
        self.encoder_graph_batch_buckets = normalize_encoder_graph_buckets(
            encoder_graph_batch_buckets
        )
        self.enable_async_decode = enable_async_decode
        self.async_decode_min_batch_size = async_decode_min_batch_size
        self.request_build_max_workers = request_build_max_workers
        self.request_build_max_pending = request_build_max_pending
        self.prefill_coalesce_requests = prefill_coalesce_requests
        self.prefill_coalesce_wait_ms = prefill_coalesce_wait_ms
        self.prefill_coalesce_when_idle = prefill_coalesce_when_idle
        self.prefill_coalesce_requires_pending_builds = (
            prefill_coalesce_requires_pending_builds
        )
        self.prefill_coalesce_after_builds_during_decode = (
            prefill_coalesce_after_builds_during_decode
        )
        self.pre_lm_pipeline_batches = pre_lm_pipeline_batches
        self.enable_pre_lm_encoder = bool(enable_pre_lm_encoder)
        self.pre_lm_cache_max_entries = int(pre_lm_cache_max_entries)
        # None: derive the byte budget from the entry count (see encoder_service).
        self.pre_lm_cache_size_bytes = (
            None if pre_lm_cache_size_bytes is None else int(pre_lm_cache_size_bytes)
        )
        self.pre_lm_max_batch_size = int(pre_lm_max_batch_size)
        self.pre_lm_max_batch_wait_ms = int(pre_lm_max_batch_wait_ms)
        self.pre_lm_cache_pin_host_memory = bool(pre_lm_cache_pin_host_memory)
        self.processor: WhisperProcessor | None = None
        self.tokenizer: WhisperTokenizer | None = None
        self.generation_config: GenerationConfig | None = None
        self.encoder_token_count = 0
        self.context_length = 0
        self.decoder_context_len = 0
        self.audio_encoder_service: WhisperPreLMEncoderService | None = None
        self.sglang_runner: SGLModelRunner | None = None
        self.start_of_transcript: WhisperStartOfTranscript | None = None
        self.shared_cross_attention: WhisperSharedCrossAttentionController | None = None
        self.draft_checkpoint: TemporaryDirectory[str] | None = None
        self.speculative_num_steps = 0

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        from transformers import AutoConfig, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(checkpoint_dir)
        self.tokenizer = self.processor.tokenizer
        self.generation_config = GenerationConfig.from_pretrained(checkpoint_dir)
        self.encoder_token_count = int(
            self.processor.feature_extractor.nb_max_frames // 2
        )
        self.context_length = (
            self.encoder_token_count
            + MAX_PREV_CONTEXT_TOKENS
            + self.max_new_tokens
            + _TASK_PREFIX_SLACK_TOKENS
        )
        self.decoder_context_len = int(
            AutoConfig.from_pretrained(checkpoint_dir).max_target_positions or 448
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
        """Retain the model runner for post-capture resource setup, and score <|startoftranscript|> in its prefills."""
        self.sglang_runner = model_worker.model_runner
        model = model_worker.model_runner.model
        lang_to_id = getattr(self.generation_config, "lang_to_id", None) or {}
        self.start_of_transcript = WhisperStartOfTranscript(
            # note (zhumengzhiren): the no-speech token precedes <|notimestamps|>, as transformers' WhisperNoSpeechDetection takes it.
            no_speech_token_id=int(self.generation_config.no_timestamps_token_id) - 1,
            language_token_ids=list(lang_to_id.values()),
            device=model.model.decoder.embed_tokens.weight.device,
        )
        model.start_of_transcript = self.start_of_transcript
        if self.enable_shared_beam_cross_attention:
            sglang_runner = model_worker.model_runner
            num_heads = int(model.config.decoder_attention_heads)
            head_dim = int(model.config.d_model) // num_heads
            cross_attention_layers = [
                layer.encoder_attn.attn for layer in model.model.decoder.layers
            ]
            reason = unsupported_shared_cross_attention_reason(
                sglang_runner,
                num_heads=num_heads,
                head_dim=head_dim,
                cross_attention_layers=cross_attention_layers,
                has_draft_model=self.draft_checkpoint is not None,
                enable_torch_compile=bool(server_args.enable_torch_compile),
            )
            if reason is not None:
                logger.warning(
                    f"enable_shared_beam_cross_attention is set but unsupported "
                    f"({reason}); falling back to standard cross-attention."
                )
            else:
                resolved_server_args = resolved_view(server_args)
                decode_max_batch_size = (
                    resolved_server_args.cuda_graph_config.decode.max_bs or 0
                )
                resolved_max_running_requests = (
                    resolved_server_args.max_running_requests or 0
                )
                max_groups = max(
                    self.max_running_requests,
                    int(resolved_max_running_requests),
                    int(sglang_runner.req_to_token_pool.size),
                    int(decode_max_batch_size),
                )
                controller = WhisperSharedCrossAttentionController(
                    req_to_token=sglang_runner.req_to_token_pool.req_to_token,
                    token_to_kv_pool=sglang_runner.token_to_kv_pool,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    max_groups=max_groups,
                    device=model.model.decoder.embed_tokens.weight.device,
                )
                controller.install_flashinfer_hooks(
                    sglang_runner, sglang_runner.attn_backend
                )
                model.set_shared_cross_attention(controller)
                self.shared_cross_attention = controller
                logger.info(
                    f"Installed Whisper shared beam cross-attention "
                    f"(num_heads={num_heads}, head_dim={head_dim}, "
                    f"max_groups={max_groups})."
                )
        else:
            pass

    def post_cuda_graph_setup(
        self,
        model: torch.nn.Module,
        server_args: ServerArgs,
    ) -> None:
        del model, server_args
        if self.shared_cross_attention is not None:
            assert self.sglang_runner is not None
            self.shared_cross_attention.finish_capture()
            self.shared_cross_attention.install_decode_graph_gate(self.sglang_runner)
        else:
            pass

    def make_model_runner(
        self,
        model_worker: ModelWorker,
        output_proc: SGLangOutputProcessor,
    ) -> ModelRunner[WhisperASRRequestData]:
        if self.shared_cross_attention is not None:
            return WhisperSharedCrossAttentionModelRunner(
                model_worker,
                output_proc,
                shared_cross_attention=self.shared_cross_attention,
            )
        else:
            return super().make_model_runner(model_worker, output_proc)

    def setup_model_resources(
        self,
        model: WhisperForConditionalGeneration | None,
        server_args: object,
        *,
        generation_cuda_graph_enabled: bool,
    ) -> None:
        if (
            generation_cuda_graph_enabled
            and self.sglang_runner is not None
            and not self.speculative_num_steps
            and is_flashinfer_available()
            and not envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH.get()
        ):
            # note (zhumengzhiren): Beam members can change KV rows while the leader request ids stay the same.
            install_decode_host_lengths(
                self.sglang_runner, reuse_cross_attention_plan=False
            )
        else:
            pass

        if not generation_cuda_graph_enabled or (
            not self.enable_encoder_cuda_graph
            and not (
                self.enable_dense_prefill_cuda_graph and self.enable_pre_lm_encoder
            )
        ):
            return
        else:
            pass
        from sglang.srt.runtime_context import get_schedule

        max_prefill_tokens = int(get_schedule().max_prefill_tokens)
        max_running_requests = int(get_schedule().max_running_requests)
        if (
            self.enable_dense_prefill_cuda_graph
            and self.enable_pre_lm_encoder
            and self.sglang_runner is not None
            and max_prefill_tokens
            >= self.encoder_token_count + WHISPER_DENSE_PREFILL_PROMPT_LENGTH
        ):
            prefill_graph_runner = self.sglang_runner.prefill_cuda_graph_runner
            if (
                isinstance(prefill_graph_runner, WhisperPrefillCudaGraphRunner)
                and model.model.decoder.embed_tokens.weight.device.type == "cuda"
            ):
                dense_prefill_runner = WhisperDensePrefillRunner(
                    model,
                    self.sglang_runner.token_to_kv_pool,
                    encoder_token_count=self.encoder_token_count,
                    max_requests=min(
                        max_running_requests,
                        max_prefill_tokens
                        // (
                            self.encoder_token_count
                            + WHISPER_DENSE_PREFILL_PROMPT_LENGTH
                        ),
                    ),
                    prompt_lengths=(WHISPER_DENSE_PREFILL_PROMPT_LENGTH,),
                )
                dense_prefill_runner.capture()
                prefill_graph_runner.dense_prefill_runner = dense_prefill_runner
            else:
                pass
        else:
            pass
        if not self.enable_encoder_cuda_graph:
            return
        else:
            pass
        resolved_buckets = resolve_encoder_graph_buckets(
            self.encoder_graph_batch_buckets,
            enable_pre_lm_encoder=self.enable_pre_lm_encoder,
            pre_lm_max_batch_size=self.pre_lm_max_batch_size,
            max_prefill_tokens=max_prefill_tokens,
            encoder_token_count=self.encoder_token_count,
            max_running_requests=(
                max_running_requests
                if self.using_default_encoder_graph_buckets
                else None
            ),
        )
        logger.info(
            "Resolved Whisper encoder CUDA graph buckets configured=%s "
            "reachable=%s pre_lm=%s max_prefill_tokens=%d "
            "encoder_token_count=%d max_running_requests=%d",
            self.encoder_graph_batch_buckets,
            resolved_buckets,
            self.enable_pre_lm_encoder,
            max_prefill_tokens,
            self.encoder_token_count,
            max_running_requests,
        )
        model.init_encoder_graphs(
            resolved_buckets,
            int(self.processor.feature_extractor.nb_max_frames),
        )

    def setup_runtime_resources(
        self, model: WhisperForConditionalGeneration | None, server_args: object
    ) -> None:
        del server_args
        if self.cpu_intra_op_threads is not None:
            torch.set_num_threads(min(self.cpu_intra_op_threads, effective_cpu_count()))
        else:
            pass
        if not self.enable_pre_lm_encoder:
            return
        else:
            pass

        self.audio_encoder_service = WhisperPreLMEncoderService(
            model,
            cache_namespace=build_cache_namespace(
                model,
                model_path=self.checkpoint_dir,
                feature_extractor=self.processor.feature_extractor,
            ),
            encoder_token_count=self.encoder_token_count,
            cache_max_entries=self.pre_lm_cache_max_entries,
            cache_max_bytes=self.pre_lm_cache_size_bytes,
            max_batch_size=self.pre_lm_max_batch_size,
            max_batch_wait_ms=self.pre_lm_max_batch_wait_ms,
            pin_host_memory=self.pre_lm_cache_pin_host_memory,
            pipeline_batches=self.pre_lm_pipeline_batches,
        )
        service = self.audio_encoder_service
        logger.info(
            "Whisper pre-LM encoder enabled (max_batch=%d, cache capacity=%d "
            "entries x %.2f MB = %.2f GB, configured entries=%d, byte cap=%s, "
            "pinned host memory=%s)",
            self.pre_lm_max_batch_size,
            service.cache_capacity_entries,
            service.entry_bytes / 1e6,
            service.cache_max_bytes / 1e9,
            self.pre_lm_cache_max_entries,
            self.pre_lm_cache_size_bytes,
            service.pin_host_memory,
        )

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if current_platform.is_npu():
            overrides.setdefault("disable_decode_cuda_graph", True)
        else:
            pass
        algorithm = overrides.get("speculative_algorithm")
        if algorithm is None:
            pass
        elif algorithm != "STANDALONE":
            raise ValueError(
                "Whisper speculative decoding supports STANDALONE, with a Whisper "
                "draft decoder that shares the target's encoder"
            )
        elif (
            not (current_platform.is_cuda() or current_platform.is_cpu())
            or overrides.get("tp_size", 1) != 1
        ):
            raise ValueError(
                "Whisper speculative decoding requires one CUDA GPU or CPU (tp_size=1)"
            )
        else:
            if current_platform.is_cpu():
                for key in (
                    "attention_backend",
                    "prefill_attention_backend",
                    "decode_attention_backend",
                ):
                    backend = overrides.get(key)
                    if backend is not None and backend != "intel_amx":
                        raise ValueError(
                            "Whisper speculative decoding on CPU requires the "
                            f"intel_amx attention backend, got {key}={backend!r}"
                        )
                    else:
                        pass
                overrides["enable_torch_compile"] = False
            else:
                pass
            from sglang_omni.models.whisper_asr.speculative import (
                materialize_draft_checkpoint,
            )

            draft_model_path = overrides.get("speculative_draft_model_path")
            draft_revision = overrides.get("speculative_draft_model_revision")
            if not isinstance(draft_model_path, str) or not draft_model_path:
                raise ValueError(
                    "Whisper speculative decoding requires speculative_draft_model_path"
                )
            else:
                pass
            self.draft_checkpoint = materialize_draft_checkpoint(
                draft_model_path, draft_revision
            )
            overrides["speculative_draft_model_path"] = self.draft_checkpoint.name
            overrides["speculative_draft_model_revision"] = None
            overrides.setdefault("speculative_eagle_topk", 1)
            self.speculative_num_steps = int(
                overrides.setdefault("speculative_num_steps", 7)
            )
            overrides.setdefault(
                "speculative_num_draft_tokens", self.speculative_num_steps + 1
            )
            overrides["disable_overlap_schedule"] = True
            overrides["enable_mixed_chunk"] = False
            self.enable_async_decode = False
        model_overrides = json.loads(overrides.get("json_model_override_args") or "{}")
        model_overrides["encoder_attention_backend"] = self.encoder_attention_backend
        overrides["json_model_override_args"] = json.dumps(model_overrides)
        if int(overrides.get("chunked_prefill_size") or 0) > 0:
            raise ValueError(
                "Whisper ASR requires chunked_prefill_size=0 because its encoder "
                "prefix must be admitted atomically"
            )
        else:
            pass
        overrides["chunked_prefill_size"] = 0
        # Note (Akazaakane): Timestamped Whisper requests install an internal
        # per-request processor; this flag permits SGLang to execute it.
        overrides["enable_custom_logit_processor"] = True
        if (
            overrides.get("cuda_graph_backend_prefill") == CudaGraphBackend.DISABLED
            or "cuda_graph_bs_prefill" in overrides
        ):
            return
        else:
            pass

        cap = reachable_prefill_cuda_graph_max_bs(
            overrides,
            encoder_token_count=self.encoder_token_count,
            max_running_requests=overrides.get("max_running_requests"),
        )
        if cap is None:
            return
        else:
            pass
        overrides["cuda_graph_bs_prefill"] = build_default_prefill_cuda_graph_bs(cap)

    def infra_kwargs(self) -> InfrastructureOptions:
        if self.draft_checkpoint is None:
            return {}
        else:
            from sglang_omni.models.whisper_asr.speculative import (
                WhisperSpeculativeWorker,
            )

            return {
                "supports_speculative_decoding": True,
                "speculative_worker_class": WhisperSpeculativeWorker,
            }

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        defaults: GenerationDefaults = {
            "max_running_requests": self.max_running_requests,
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "enable_torch_compile": False,
            "mem_fraction_static": self.mem_fraction_static,
            "max_prefill_tokens": 6144,
            "chunked_prefill_size": 0,
            "sampling_backend": "pytorch",
            "dtype": dtype,
            "cuda_graph_backend_prefill": CudaGraphBackend.BREAKABLE,
        }
        attention_backend = current_platform.get_encoder_decoder_attention_backend()
        if attention_backend is not None:
            defaults["attention_backend"] = attention_backend
        else:
            pass
        return defaults

    def make_adapters(self, model: WhisperForConditionalGeneration) -> tuple[
        Callable[[StagePayload], WhisperASRRequestData],
        Callable[
            [WhisperASRRequestData], StagePayload | scheduling_types.DeferredResult
        ],
    ]:
        alignment_heads = getattr(self.generation_config, "alignment_heads", None)

        # note (zhumengzhiren): A pruned decoder can retain the original checkpoint's head indices.
        valid_heads = (
            isinstance(alignment_heads, (list, tuple))
            and bool(alignment_heads)
            and all(
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and type(pair[0]) is int
                and type(pair[1]) is int
                and 0 <= pair[0] < len(model.model.decoder.layers)
                and 0
                <= pair[1]
                < model.model.decoder.layers[pair[0]].encoder_attn.num_heads
                for pair in alignment_heads
            )
        )

        def align_words(
            data: WhisperASRRequestData, result: StagePayload
        ) -> scheduling_types.PreparedResult:
            assert (
                data.prompt_token_ids is not None and data.beam_hypotheses is not None
            )
            assert data.alignment_encoder_states is not None and alignment_heads
            assert data.start_of_transcript_prompt is not None
            assert prepare_beam_alignment is not None
            alignment = prepare_beam_alignment(
                result=result,
                engine_start_s=data.engine_start_s,
                decoder=model.model.decoder,
                encoder_states=data.alignment_encoder_states,
                tokenizer=self.tokenizer,
                prompt_token_ids=data.prompt_token_ids,
                start_of_transcript_position=data.start_of_transcript_prompt.decoder_position,
                hypotheses=data.beam_hypotheses,
                language=data.language,
                audio_duration_s=data.audio_duration_s,
                alignment_heads=alignment_heads,
                median_filter_width=model.config.median_filter_width,
            )
            return scheduling_types.PreparedResult(
                wait_for_copy=alignment.wait_for_copy, finish=alignment.finish
            )

        return request_builders.make_whisper_scheduler_adapters(
            has_alignment_heads=valid_heads,
            word_aligner=align_words if prepare_beam_alignment is not None else None,
            processor=self.processor,
            tokenizer=self.tokenizer,
            generation_config=self.generation_config,
            encoder_token_count=self.encoder_token_count,
            max_new_tokens=self.max_new_tokens,
            decoder_context_len=self.decoder_context_len,
            audio_encoder_service=self.audio_encoder_service,
            speculative_num_steps=self.speculative_num_steps,
            start_of_transcript=self.start_of_transcript,
        )

    def extra_scheduler_kwargs(self) -> SchedulerExtras[WhisperASRRequestData]:
        return {
            "stream_output_builder": ExactWhisperStreamOutputBuilder(
                self.tokenizer, self.stream_emit_interval_s
            ),
            "enable_async_decode": self.enable_async_decode
            and not current_platform.is_cpu(),
            "async_decode_min_batch_size": self.async_decode_min_batch_size,
            "request_build_max_workers": self.request_build_max_workers,
            "request_build_max_pending": self.request_build_max_pending,
            "prefill_coalesce_requests": self.prefill_coalesce_requests,
            "prefill_coalesce_wait_ms": self.prefill_coalesce_wait_ms,
            "prefill_coalesce_when_idle": self.prefill_coalesce_when_idle,
            "prefill_coalesce_requires_pending_builds": (
                self.prefill_coalesce_requires_pending_builds
            ),
            "prefill_coalesce_after_builds_during_decode": (
                self.prefill_coalesce_after_builds_during_decode
            ),
        }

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
