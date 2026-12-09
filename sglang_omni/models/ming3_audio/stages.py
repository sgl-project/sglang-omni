# SPDX-License-Identifier: Apache-2.0
"""Stage factories for Ming 3 audio understanding."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from pydantic import JsonValue
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from transformers import AutoConfig

from sglang_omni.models.ming3_audio.preprocessing import (
    AudioPipelineState,
    Ming3AudioPreprocessor,
    separate_asr_language_prefix,
)
from sglang_omni.models.ming3_audio.talker import Ming3SpeechGenerator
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
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.bootstrap import create_sglang_infrastructure
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.sglang_backend.server_args_builder import (
    build_sglang_server_args,
)
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.speculative.dflash_draft import (
    ReducedVocabularyDFlashWorker,
    materialize_draft_checkpoint,
)
from sglang_omni.utils.audio import decode_audio_data_uri
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.device import resolve_concrete_device


def create_decode_executor(model_path: str) -> SimpleScheduler:
    """Publish thinker text; model_path follows the stage factory interface."""

    def decode(payload: StagePayload) -> StagePayload:
        return payload

    return SimpleScheduler(decode)


def create_talker_executor(
    model_path: str,
    *,
    max_decode_steps: int,
    seed: int,
    enable_cuda_graph: bool,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SimpleScheduler:
    speech = Ming3SpeechGenerator(
        model_path,
        resolve_concrete_device(device, gpu_id),
        max_decode_steps,
        enable_cuda_graph,
    )

    def synthesize(payload: StagePayload) -> StagePayload:
        speech_parameters = payload.request.metadata.get(
            "tts_params", payload.request.metadata.get("audio_config", {})
        )
        reference_source = speech_parameters.get("ref_audio")
        reference_text = speech_parameters.get("ref_text", "")
        inputs = payload.request.inputs
        if isinstance(inputs, dict) and inputs.get("references"):
            reference_descriptor = inputs["references"][0]
            reference_source = reference_descriptor
            reference_text = reference_descriptor.get("text", reference_text)
        else:
            pass
        if isinstance(reference_source, dict):
            if "data" in reference_source:
                reference_audio = base64.b64decode(
                    reference_source["data"], validate=True
                )
            else:
                reference_audio = Path(reference_source["audio_path"]).read_bytes()
        elif isinstance(reference_source, str):
            reference_audio = decode_audio_data_uri(reference_source)
            if reference_audio is None:
                reference_audio = Path(reference_source).read_bytes()
            else:
                pass
        elif isinstance(reference_source, bytes):
            reference_audio = reference_source
        else:
            reference_audio = None
        request_seed = speech_parameters.get("seed", payload.request.params.get("seed"))
        waveform = speech.synthesize(
            payload.data["text"],
            reference_audio,
            reference_text,
            seed if request_seed is None else request_seed,
        )
        payload.data.update(
            audio_waveform_payload(waveform, sample_rate=speech.sample_rate)
        )
        return payload

    return SimpleScheduler(synthesize)


def create_preprocessing_executor(model_path: str) -> SimpleScheduler:
    return SimpleScheduler(Ming3AudioPreprocessor(model_path))


def create_audio_encoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SimpleScheduler:
    resolved_device = resolve_concrete_device(device, gpu_id)
    configuration = json.loads((Path(model_path) / "config.json").read_text())
    encoder = Ming3AudioEncoder(
        AudioEncoderConfig.model_validate(configuration["audio_config"]),
        configuration["text_config"]["hidden_size"],
        should_upcast_layer_norm=False,
        should_batch_chunks=True,
    )
    encoder.load_checkpoint(model_path)
    encoder = encoder.eval().to(resolved_device, dtype=torch.bfloat16)

    @torch.inference_mode()
    def encode(payload: StagePayload) -> StagePayload:
        state: AudioPipelineState = payload.data
        if state["features"]:
            state["audio_embeddings"] = encoder(state["features"]).cpu()
        else:
            pass
        state["features"] = []
        return payload

    return SimpleScheduler(encode)


def prepare_draft_checkpoint(
    overrides: dict[str, JsonValue],
) -> TemporaryDirectory[str]:
    """Point the engine at a loadable copy of a DFlash draft; the caller removes it once loaded."""
    draft_model_path = overrides.get("speculative_draft_model_path")
    if not isinstance(draft_model_path, str) or not draft_model_path:
        raise ValueError(
            "speculative_algorithm DFLASH needs speculative_draft_model_path"
        )
    else:
        pass
    revision = overrides.get("speculative_draft_model_revision")
    draft_checkpoint = materialize_draft_checkpoint(
        draft_model_path, None if revision is None else str(revision)
    )
    # note (evanderfff123-boop): fold accepted KDA inputs from a power-of-two ring holding one verify window, folded at every commit, instead of keeping per-draft-token state snapshots.
    if overrides.setdefault("enable_linear_replayssm_spec", True):
        dflash_block_size = overrides.get("speculative_dflash_block_size")
        num_draft_tokens = overrides.get("speculative_num_draft_tokens")
        # note (evanderfff123-boop): SGLang verifies speculative_dflash_block_size tokens per step, else speculative_num_draft_tokens, else the draft's block size.
        if dflash_block_size is not None:
            draft_width = int(dflash_block_size)
        elif num_draft_tokens is not None:
            draft_width = int(num_draft_tokens)
        else:
            draft_config = json.loads(
                (Path(draft_checkpoint.name) / "config.json").read_text()
            )
            draft_width = int(draft_config["dflash_config"]["block_size"])
        overrides.setdefault(
            "linear_replayssm_cache_len", 2 ** (draft_width - 1).bit_length()
        )
    else:
        pass
    overrides.update(
        speculative_draft_model_path=draft_checkpoint.name,
        speculative_draft_model_revision=None,
        disable_overlap_schedule=True,
        enable_mixed_chunk=False,
    )
    return draft_checkpoint


def create_thinker_executor(
    model_path: str,
    *,
    max_seq_len: int,
    enable_async_decode: bool,
    async_decode_min_batch_size: int = 1,
    device: str | None = None,
    gpu_id: int | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    server_args_overrides: dict[str, JsonValue] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler:
    resolved_device = resolve_concrete_device(device, gpu_id)
    AutoConfig.register(Ming3AudioConfig.model_type, Ming3AudioConfig, exist_ok=True)
    ModelRegistry.models["BailingMoeV3ForCausalLM"] = Ming3AudioThinker
    overrides = dict(server_args_overrides or {})
    speculative_algorithm = SpeculativeAlgorithm.from_string(
        overrides.get("speculative_algorithm")
    )
    model_overrides: dict[str, JsonValue] = {
        "architectures": ["BailingMoeV3ForCausalLM"]
    }
    draft_checkpoint: TemporaryDirectory[str] | None = None
    speculative_worker_class: type[BaseSpecWorker] | None = None
    if speculative_algorithm.is_none():
        if overrides.get("speculative_draft_model_path") is not None:
            raise ValueError("speculative_draft_model_path needs speculative_algorithm")
        else:
            pass
    elif speculative_algorithm.is_dflash():
        draft_checkpoint = prepare_draft_checkpoint(overrides)
        speculative_worker_class = ReducedVocabularyDFlashWorker
        # note (wilsonzheng0327): SGLang also applies json_model_override_args to the draft's
        # config, so the thinker's architecture comes from Ming3AudioConfig instead.
        model_overrides = {}
    elif speculative_algorithm != SpeculativeAlgorithm.EAGLE:
        raise ValueError(
            "Ming3 audio supports NEXTN (EAGLE) with its bundled MTP, or a DFLASH draft"
        )
    else:
        if overrides.get("speculative_draft_model_path") not in (None, model_path):
            raise ValueError("Ming3 audio MTP must use the thinker's checkpoint")
        elif overrides.get("speculative_draft_model_revision") not in (
            None,
            overrides.get("revision"),
        ):
            raise ValueError("Ming3 audio MTP must use the thinker's revision")
        elif overrides.get("speculative_eagle_topk") not in (None, 1):
            raise ValueError(
                "Ming3 audio KDA verification requires speculative_eagle_topk=1"
            )
        elif overrides.get("enable_multi_layer_eagle"):
            raise ValueError(
                "Ming3 audio has one MTP layer; enable_multi_layer_eagle is unsupported"
            )
        elif overrides.get("enable_mixed_chunk"):
            raise ValueError("Ming3 audio MTP requires enable_mixed_chunk off")
        else:
            pass
        configuration = Ming3AudioConfig.from_pretrained(
            model_path, revision=overrides.get("revision")
        )
        if (
            not configuration.use_kda
            or configuration.num_nextn_predict_layers != 1
            or configuration.mtp_use_kda
        ):
            raise ValueError(
                "Ming3 audio MTP requires a KDA thinker with one MLA MTP layer"
            )
        else:
            pass
        # note (YzXiao): NextN selects its V3 decoder and weight loader from the flattened text model type.
        model_overrides["model_type"] = "bailing_hybrid"
        overrides.update(
            speculative_draft_model_path=model_path,
            speculative_draft_model_revision=overrides.get("revision"),
            enable_mixed_chunk=False,
        )
        ModelRegistry.models["BailingMoeForCausalLMNextN"] = Ming3AudioMTP
    overrides.update(
        tp_size=tp_size,
        trust_remote_code=False,
        disable_radix_cache=True,
        chunked_prefill_size=-1,
    )
    if current_platform.is_cpu():
        # The stage default asks for a decode graph that a CPU engine cannot
        # record, and capture is where that would otherwise surface.
        overrides["disable_cuda_graph"] = True
        # A CPU engine sizes its KV pool from the host RAM that happens to be
        # free, which reserves hundreds of gigabytes for a stage that can never
        # admit more tokens than the budget below. engine.kv_cache_bytes is not
        # an option: the KV configurator refuses a byte budget for a hybrid
        # linear-attention model.
        concurrency = overrides.get("max_running_requests") or 1
        overrides.setdefault("max_total_tokens", max_seq_len * concurrency)
    else:
        pass
    if model_overrides:
        overrides["json_model_override_args"] = json.dumps(model_overrides)
    else:
        pass
    try:
        server_args = build_sglang_server_args(
            model_path, context_length=max_seq_len, **overrides
        )
        worker, tree_cache, request_pool, token_pool, model_config = (
            create_sglang_infrastructure(
                server_args,
                resolved_device.index or 0,
                tp_rank=tp_rank,
                nccl_port=nccl_port,
                total_gpu_memory_fraction=total_gpu_memory_fraction,
                supports_speculative_decoding=True,
                speculative_worker_class=speculative_worker_class,
                enable_async_decode=enable_async_decode,
            )
        )
    finally:
        if draft_checkpoint is not None:
            draft_checkpoint.cleanup()
        else:
            pass
    tokenizer = get_tokenizer(
        model_path, trust_remote_code=False, revision=overrides.get("revision")
    )

    def build_request(payload: StagePayload) -> SGLangARRequestData:
        state: AudioPipelineState = payload.data
        parameters = payload.request.params
        sampling = SamplingParams(
            temperature=parameters.get("temperature", 0.0),
            max_new_tokens=parameters.get("max_new_tokens", 512),
            top_p=parameters.get("top_p", 1.0),
            top_k=parameters.get("top_k", -1),
            repetition_penalty=parameters.get("repetition_penalty", 1.0),
            sampling_seed=parameters.get("seed"),
        )
        sampling.normalize(tokenizer)
        sampling.verify(model_config.vocab_size)
        request = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=state["input_ids"].tolist(),
            sampling_params=sampling,
            vocab_size=model_config.vocab_size,
            eos_token_ids={tokenizer.eos_token_id},
        )
        request.tokenizer = tokenizer
        return SGLangARRequestData(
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
        )

    def build_result(request: SGLangARRequestData) -> StagePayload:
        payload = request.stage_payload
        text = tokenizer.decode(request.output_ids, skip_special_tokens=True).strip()
        if payload.request.metadata.get("task") == "asr":
            text = separate_asr_language_prefix(text)
        else:
            pass
        payload.data = {
            "text": text,
            "spec_tokens_details": request.spec_tokens_details,
            "usage": {
                "prompt_tokens": len(request.input_ids),
                "completion_tokens": len(request.output_ids),
            },
        }
        return payload

    processor = SGLangOutputProcessor()
    model_runner = Ming3AudioModelRunner(worker, processor)
    if (
        speculative_algorithm == SpeculativeAlgorithm.EAGLE
        or speculative_algorithm.is_dflash()
    ) and current_platform.is_cuda():
        # note (wilsonzheng0327, 330205812): MTP verifies one topk-1 chain and DFlash verifies one linear block per request, so the shared verify penalty applies exactly.
        model_runner.speculative_repetition_penalty_owner = "verify_logits"
    else:
        pass
    return OmniScheduler(
        tp_worker=worker,
        tree_cache=tree_cache,
        req_to_token_pool=request_pool,
        token_to_kv_pool_allocator=token_pool,
        server_args=server_args,
        model_config=model_config,
        model_runner=model_runner,
        request_builder=build_request,
        result_adapter=build_result,
        enable_async_decode=enable_async_decode,
        async_decode_min_batch_size=async_decode_min_batch_size,
    )
