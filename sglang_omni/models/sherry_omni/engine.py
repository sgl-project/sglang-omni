# SPDX-License-Identifier: Apache-2.0
"""Scheduled Qwen4 generation from tokenized SherryOmni speech turns."""

import json
import tempfile
from pathlib import Path

import torch
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.qwen3_omni.request_builders import resolve_seed
from sglang_omni.models.sherry_omni.thinker import (
    SherryThinker,
    build_request,
    thinker_config,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import SGLangGenerationEngineBuilder
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData


class SherryEngine(SGLangGenerationEngineBuilder[SGLangARRequestData]):
    model_name = "SherryOmni 1.0"
    context_length = 32768

    def resolve_checkpoint(self, model_path: str) -> str:
        root = Path(model_path).resolve()
        config = thinker_config(json.loads((root / "config.json").read_text()))
        index = "model.safetensors.index.json"
        weights = json.loads((root / index).read_text())["weight_map"]
        language = {
            key: name
            for key, name in weights.items()
            if key.startswith(("model.", "lm_head."))
        }
        files = set(language.values())
        if any(name in files and key not in language for key, name in weights.items()):
            raise ValueError("Expected separate speech and language shards")
        else:
            pass
        for key in ("model.embed_tokens.weight", "lm_head.weight"):
            if key not in language:
                raise ValueError(f"Missing language tensor: {key}")
            else:
                pass
        table = [key for key in language if ".ngram_embedding.shard_" in key]
        if len(table) != config.text_config.split_ngram_parts:
            raise ValueError("Incomplete host n-gram table")
        else:
            pass
        for name in files:
            if Path(name).name != name or not (root / name).is_file():
                raise ValueError(f"Invalid language shard: {name}")
            else:
                pass
        self.view = tempfile.TemporaryDirectory(prefix="sherry-thinker-")
        path = Path(self.view.name)
        config.to_json_file(path / "config.json", use_diff=False)
        (path / index).write_text(json.dumps({"weight_map": language}))
        for name in files | {
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "generation_config.json",
            "hf_quant_config.json",
        }:
            if (root / name).is_file():
                (path / name).symlink_to(root / name)
            else:
                pass
        return str(path)

    def cleanup_build_failure(self):
        self.view.cleanup()

    def build(self, model_path, **kwargs):
        arch = "Qwen4ExpForConditionalGeneration"
        previous = ModelRegistry.models[arch]
        try:
            ModelRegistry.models[arch] = SherryThinker
            return super().build(model_path, **kwargs)
        finally:
            ModelRegistry.models[arch] = previous

    def generation_defaults(self, *, dtype):
        return {
            "max_running_requests": 2,
            "disable_cuda_graph": True,
            "enable_torch_compile": False,
            "disable_overlap_schedule": True,
            # Hybrid attention requires restoring recurrent state together with KV.
            "disable_radix_cache": True,
            "enable_mixed_chunk": False,
            "chunked_prefill_size": 2048,
            "max_prefill_tokens": 32768,
            "trust_remote_code": False,
            "dtype": dtype,
        }

    def make_model_runner(self, model_worker, output_proc):
        return ModelRunner(model_worker, output_proc)

    def make_adapters(self, model):
        def build(payload: StagePayload):
            params = payload.request.params
            tokenizer = getattr(self, "tokenizer", None)
            sampling = SamplingParams(
                temperature=float(params.get("temperature", 0.0)),
                max_new_tokens=int(params.get("max_new_tokens", 832)),
                top_p=params.get("top_p", 1.0),
                top_k=params.get("top_k", -1),
                min_p=params.get("min_p", 0.0),
                repetition_penalty=params.get("repetition_penalty", 1.0),
                presence_penalty=params.get("presence_penalty", 0.0),
                sampling_seed=resolve_seed(params),
                stop=params.get("stop"),
                stop_token_ids={248044, 248046, *(params.get("stop_token_ids") or [])},
            )
            sampling.normalize(tokenizer)
            sampling.verify(248320)
            request = build_request(
                payload.request_id,
                payload.data["input_ids"],
                payload.data.get("clips", []),
                sampling,
            )
            request.tokenizer = tokenizer
            return SGLangARRequestData(
                input_ids=torch.tensor(
                    list(request.origin_input_ids), dtype=torch.long
                ),
                req=request,
                stage_payload=payload,
                max_new_tokens=sampling.max_new_tokens,
                temperature=sampling.temperature,
            )

        def finish(data: SGLangARRequestData):
            payload = data.stage_payload
            return StagePayload(
                payload.request_id,
                payload.request,
                {
                    "output_ids": list(data.output_ids),
                    "finish_reason": data.finish_reason,
                },
            )

        return build, finish
