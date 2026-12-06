# SPDX-License-Identifier: Apache-2.0
"""Stage factories for Ming 3 ASR."""

from __future__ import annotations

import json
import logging
from contextlib import ExitStack
from pathlib import Path
from typing import ClassVar

import torch
from pydantic import JsonValue
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from transformers import AutoConfig, PreTrainedTokenizerFast
from transformers.utils.hub import cached_file

from sglang_omni.models.ming3_asr.encoder_service import Ming3ASRPreLMEncoderService
from sglang_omni.models.ming3_asr.mtp import Ming3ASRMTP
from sglang_omni.models.ming3_asr.preprocessing import (
    Ming3ASRPreprocessor,
    TranscriptionState,
    extract_transcript,
)
from sglang_omni.models.ming3_asr.text_streaming import (
    Ming3ASRRequestData,
    Ming3ASRStreamOutputBuilder,
)
from sglang_omni.modules.ming_audio.audio_encoder import (
    AudioEncoderConfig,
    Ming3AudioEncoder,
)
from sglang_omni.modules.ming_audio.hf_config import Ming3AudioConfig
from sglang_omni.modules.ming_audio.thinker import (
    Ming3AudioModelRunner,
    Ming3AudioMTP,
    Ming3AudioThinker,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.npu import validate_npu_graph_environment
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.bootstrap import create_sglang_infrastructure
from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.server_args_builder import (
    build_sglang_server_args,
)
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.speculative.dspark_checkpoint import materialize_draft_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)


class Ming3ASRConfig(Ming3AudioConfig):
    model_type: ClassVar[str] = "ming_v3_asr"

    # note (Codex): transformers replaces the constructor of a config subclass
    # that does not define one, which would skip flattening text_config.
    def __init__(
        self,
        text_config: dict[str, JsonValue] | None = None,
        **kwargs: JsonValue,
    ) -> None:
        fields = dict(text_config or {})
        # note (wirybeaver): ASR normalizes selected expert probabilities even when the checkpoint omits this flag.
        fields.setdefault("norm_topk_prob", True)
        super().__init__(fields, **kwargs)
        self.architectures = ["BailingMoeV3ForCausalLM"]


def load_checkpoint_config(model_path: str) -> dict[str, JsonValue]:
    return json.loads(Path(cached_file(model_path, "config.json")).read_text())


def create_preprocessing_executor(model_path: str) -> SimpleScheduler:
    configuration = load_checkpoint_config(model_path)
    # note (Codex): the checkpoint's tokenizer class only adds chat helpers
    # to the fast tokenizer, so the fast tokenizer encodes identically.
    preprocessor = Ming3ASRPreprocessor(
        PreTrainedTokenizerFast.from_pretrained(model_path),
        AudioEncoderConfig.model_validate(configuration["audio_config"]),
        configuration["text_config"]["hidden_size"],
    )
    return SimpleScheduler(preprocessor)


def create_thinker_executor(
    model_path: str,
    *,
    max_seq_len: int,
    max_new_tokens: int,
    stream_emit_interval_seconds: float,
    pre_lm_max_batch_size: int,
    pre_lm_max_batch_wait_ms: int,
    request_build_max_workers: int,
    request_build_max_pending: int,
    device: str | None = None,
    gpu_id: int | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    server_args_overrides: dict[str, JsonValue] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler[Ming3ASRRequestData]:
    if tp_size != 1:
        raise ValueError(f"Ming ASR thinker supports tp_size 1, got {tp_size}")
    else:
        pass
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
    overrides = dict(server_args_overrides or {})
    if current_platform.is_npu():
        if overrides.get("enable_torch_compile") is True:
            logger.warning(
                "Ming 3 ASR: torch.compile is disabled on NPU because the fused "
                "QKV path aborts decode graph capture"
            )
        else:
            pass
        overrides["enable_torch_compile"] = False
    else:
        pass
    speculative_algorithm = SpeculativeAlgorithm.from_string(
        overrides.get("speculative_algorithm")
    )
    resolved_device = resolve_concrete_device(device, gpu_id)
    with ExitStack() as resources:
        draft_checkpoint = None
        if speculative_algorithm == SpeculativeAlgorithm.DSPARK:
            draft_checkpoint = materialize_draft_checkpoint(
                overrides["speculative_draft_model_path"],
                overrides.get("speculative_draft_model_revision"),
            )
            resources.enter_context(draft_checkpoint)
            overrides.update(
                speculative_draft_model_path=draft_checkpoint.name,
                speculative_draft_model_revision=None,
                disable_overlap_schedule=True,
                enable_mixed_chunk=False,
            )
        elif speculative_algorithm == SpeculativeAlgorithm.EAGLE:
            draft_path = overrides.get("speculative_draft_model_path")
            draft_revision = overrides.get("speculative_draft_model_revision")
            use_bundled_mtp = draft_path in (None, model_path)
            model_overrides = json.loads(
                overrides.get("json_model_override_args") or "{}"
            )
            if not isinstance(model_overrides, dict):
                raise ValueError("json_model_override_args must be a JSON object")
            else:
                pass

            model_rules = {
                "model_type": lambda value: value == "bailing_hybrid",
                "architectures": lambda value: value == ["BailingMoeV3ForCausalLM"],
            }
            engine_rules = {
                "speculative_eagle_topk": lambda value: value in (None, 1),
                "enable_multi_layer_eagle": lambda value: not value,
                "enable_mixed_chunk": lambda value: not value,
                "speculative_draft_model_revision": lambda value: not use_bundled_mtp
                or value in (None, overrides.get("revision")),
            }
            for settings, rules in (
                (model_overrides, model_rules),
                (overrides, engine_rules),
            ):
                for field, is_valid in rules.items():
                    if field in settings and not is_valid(settings[field]):
                        raise ValueError(
                            f"Unsupported Ming ASR MTP setting: {field}={settings[field]!r}"
                        )
                    else:
                        pass

            model_overrides["model_type"] = "bailing_hybrid"
            if use_bundled_mtp:
                draft_model = Ming3AudioMTP
            else:
                model_overrides.update(
                    mtp_weights_path=draft_path, mtp_weights_revision=draft_revision
                )
                draft_model = Ming3ASRMTP
            # note (wirybeaver): Both drafts read shared embeddings and the LM head from the target checkpoint.
            overrides.update(
                json_model_override_args=json.dumps(model_overrides),
                speculative_draft_model_path=model_path,
                speculative_draft_model_revision=overrides.get("revision"),
                speculative_num_steps=overrides.get("speculative_num_steps", 3),
                speculative_eagle_topk=1,
                enable_mixed_chunk=False,
            )
            ModelRegistry.models["BailingMoeForCausalLMNextN"] = draft_model
        elif speculative_algorithm.is_some():
            raise ValueError(
                "Ming ASR supports speculative algorithms DSPARK and NEXTN (EAGLE)"
            )
        elif overrides.get("speculative_draft_model_path") is not None:
            raise ValueError(
                "speculative_draft_model_path needs speculative_algorithm DSPARK or NEXTN"
            )
        else:
            pass
        configuration = load_checkpoint_config(model_path)
        encoder = Ming3AudioEncoder(
            AudioEncoderConfig.model_validate(configuration["audio_config"]),
            configuration["text_config"]["hidden_size"],
            should_upcast_layer_norm=True,
            should_batch_chunks=False,
        )
        encoder.load_checkpoint(model_path)
        encoder = encoder.eval().to(resolved_device, dtype=torch.bfloat16)
        AutoConfig.register(Ming3ASRConfig.model_type, Ming3ASRConfig, exist_ok=True)
        ModelRegistry.models["BailingMoeV3ForCausalLM"] = Ming3AudioThinker
        overrides.update(
            tp_size=tp_size,
            trust_remote_code=False,
            skip_tokenizer_init=True,
            disable_radix_cache=True,
            chunked_prefill_size=-1,
        )
        server_args = build_sglang_server_args(
            model_path, context_length=max_seq_len, **overrides
        )
        if current_platform.is_npu():
            graph_config = resolved_view(server_args).cuda_graph_config
            if (
                graph_config.decode.backend != CudaGraphBackend.DISABLED
                or graph_config.prefill.backend != CudaGraphBackend.DISABLED
            ):
                validate_npu_graph_environment("Ming 3 ASR")
            else:
                pass
        else:
            pass
        worker, tree_cache, request_pool, token_pool, model_config = (
            create_sglang_infrastructure(
                server_args,
                resolved_device.index or 0,
                tp_rank=tp_rank,
                nccl_port=nccl_port,
                total_gpu_memory_fraction=total_gpu_memory_fraction,
                supports_speculative_decoding=speculative_algorithm.is_some(),
            )
        )
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
        end_token_id = configuration["text_config"]["eos_token_id"]
        encoder_service = Ming3ASRPreLMEncoderService(
            encoder,
            max_batch_size=pre_lm_max_batch_size,
            max_batch_wait_ms=pre_lm_max_batch_wait_ms,
        )

        resources.callback(encoder_service.close)

        def build_request(payload: StagePayload) -> Ming3ASRRequestData:
            parameters = payload.request.params
            sampling = SamplingParams(
                temperature=parameters.get("temperature", 0.0),
                max_new_tokens=parameters.get("max_new_tokens", max_new_tokens),
                top_p=parameters.get("top_p", 1.0),
                top_k=parameters.get("top_k", -1),
                repetition_penalty=parameters.get("repetition_penalty", 1.0),
                sampling_seed=parameters.get("seed"),
            )
            sampling.normalize(tokenizer)
            try:
                sampling.verify(model_config.vocab_size)
            except ValueError as error:
                raise ValueError(f"Ming 3 ASR request: {error}") from error
            state: TranscriptionState = payload.data
            if state["features"]:
                state["audio_embeddings"] = encoder_service.encode(state["features"])
                state["features"] = []
            else:
                pass
            request = Req(
                rid=payload.request_id,
                origin_input_text="",
                origin_input_ids=state["input_ids"].tolist(),
                sampling_params=sampling,
                vocab_size=model_config.vocab_size,
                eos_token_ids={end_token_id},
            )
            return Ming3ASRRequestData(
                input_ids=state["input_ids"],
                req=request,
                model_inputs={
                    "audio_positions": state["audio_positions"],
                    "audio_embeddings": state["audio_embeddings"],
                },
                max_new_tokens=sampling.max_new_tokens,
                temperature=sampling.temperature,
                output_ids=request.output_ids,
                stage_payload=payload,
                language=parameters.get("language"),
            )

        def build_result(request: Ming3ASRRequestData) -> StagePayload:
            payload = request.stage_payload
            generated_text = tokenizer.decode(
                request.output_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            payload.data = {
                "text": extract_transcript(generated_text, language=request.language),
                "finish_reason": request.finish_reason,
                "spec_tokens_details": request.spec_tokens_details,
                "usage": {
                    "prompt_tokens": len(request.input_ids),
                    "completion_tokens": len(request.output_ids),
                },
            }
            return payload

        model_runner = Ming3AudioModelRunner(worker, SGLangOutputProcessor())
        if draft_checkpoint is not None:
            # note (wilsonzheng0327): SGLang's DSpark verify never applies repetition_penalty, so the shared verify rows apply it exactly.
            model_runner.speculative_repetition_penalty_owner = "verify_logits"
        else:
            pass
        scheduler = OmniScheduler(
            tp_worker=worker,
            tree_cache=tree_cache,
            req_to_token_pool=request_pool,
            token_to_kv_pool_allocator=token_pool,
            server_args=server_args,
            model_config=model_config,
            model_runner=model_runner,
            request_builder=build_request,
            result_adapter=build_result,
            request_build_max_workers=request_build_max_workers,
            request_build_max_pending=request_build_max_pending,
            stream_output_builder=Ming3ASRStreamOutputBuilder(
                tokenizer, interval_seconds=stream_emit_interval_seconds
            ),
        )
        scheduler.shutdown_callback = resources.pop_all().close
        return scheduler
