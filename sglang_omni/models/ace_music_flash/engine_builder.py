# SPDX-License-Identifier: Apache-2.0
"""SGLang engine builder for ACE Music's Qwen3.5 language model."""

import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from sglang.srt.server_args import ServerArgs

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.ace_music_flash.constants import MODEL_ARCHITECTURE
from sglang_omni.models.ace_music_flash.loop import (
    LOOP_PHYSICAL_LAYERS,
    expand_layer_types,
    logical_layer_layout,
)
from sglang_omni.models.ace_music_flash.sglang_model import (
    register_ace_music_flash_model,
)
from sglang_omni.models.ace_music_flash.sglang_request_builder import (
    AceMusicFlashARRequestData,
    AceMusicFlashRequestBuilder,
    AceMusicFlashResultAdapter,
)
from sglang_omni.scheduling.engine_factory import GenerationDefaults, TtsEngineBuilder
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.stage_kv_budget import peek_stage_kv_cache_bytes
from sglang_omni.utils.checkpoint import resolve_checkpoint

DEFAULT_MAX_RUNNING_REQUESTS = 1


class CheckpointCleanup(Protocol):
    def __call__(self) -> None: ...


class AceMusicFlashEngineBuilder(TtsEngineBuilder[AceMusicFlashARRequestData]):
    model_name = "ace_music_flash"
    context_length = 32768
    model_arch_override = MODEL_ARCHITECTURE

    def __init__(self) -> None:
        self.checkpoint_overlay: tempfile.TemporaryDirectory[str] | None = None

    def resolve_checkpoint(self, model_path: str) -> str:
        checkpoint = Path(resolve_checkpoint(model_path)).resolve()
        language_model = checkpoint / "lm"
        for name in ("config.json", "loop/config.json", "loop/weights.safetensors"):
            if not (language_model / name).is_file():
                raise FileNotFoundError(
                    f"Missing ACE Music checkpoint file: {language_model / name}"
                )
            else:
                pass
        config_path = language_model / "config.json"
        loop_config_path = language_model / "loop" / "config.json"
        model_config = json.loads(config_path.read_text(encoding="utf-8"))
        loop_config = json.loads(loop_config_path.read_text(encoding="utf-8"))
        text_config = model_config.get("text_config")
        if not isinstance(text_config, dict):
            raise ValueError(f"ACE Music text_config is missing from {config_path}")
        else:
            pass
        depth = int(loop_config["depth"])
        layout = logical_layer_layout(depth)
        layer_types = text_config.get("layer_types")
        if not isinstance(layer_types, list):
            raise ValueError(f"ACE Music layer_types is missing from {config_path}")
        elif len(layer_types) == LOOP_PHYSICAL_LAYERS:
            physical_layer_types = layer_types
        elif len(layer_types) == len(layout):
            physical_layer_types = [
                layer_types[layout.index(index)]
                for index in range(LOOP_PHYSICAL_LAYERS)
            ]
        else:
            raise ValueError(
                f"ACE Music requires {LOOP_PHYSICAL_LAYERS} physical or "
                f"{len(layout)} expanded layer types, got {len(layer_types)}"
            )
        text_config["num_hidden_layers"] = len(layout)
        text_config["layer_types"] = expand_layer_types(physical_layer_types, depth)
        self.checkpoint_overlay = tempfile.TemporaryDirectory(
            prefix="sglang-omni-ace-music-"
        )
        overlay = Path(self.checkpoint_overlay.name) / "lm"
        overlay.mkdir()
        for source in language_model.iterdir():
            if source.name == "config.json":
                pass
            else:
                (overlay / source.name).symlink_to(
                    source, target_is_directory=source.is_dir()
                )
        (overlay / "config.json").write_text(json.dumps(model_config), encoding="utf-8")
        return str(overlay)

    def extra_scheduler_callbacks(self) -> Mapping[str, CheckpointCleanup]:
        return {"shutdown_callback": self.cleanup_checkpoint_overlay}

    def cleanup_checkpoint_overlay(self) -> None:
        if self.checkpoint_overlay is None:
            return
        else:
            self.checkpoint_overlay.cleanup()
            self.checkpoint_overlay = None

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_ace_music_flash_model()

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            "disable_cuda_graph": False,
            "enable_custom_logit_processor": True,
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_torch_compile": False,
            "enable_deterministic_inference": False,
            "max_running_requests": DEFAULT_MAX_RUNNING_REQUESTS,
            "chunked_prefill_size": 0,
            "mem_fraction_static": 0.30,
            "dtype": dtype,
            "trust_remote_code": False,
        }

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if self.device is not None and not self.device.startswith("cuda:"):
            raise ValueError("ACE Music requires a CUDA device")
        elif int(overrides.get("tp_size", 1)) != 1:
            raise ValueError("ACE Music currently requires tp_size=1")
        elif (
            overrides.get("dtype") not in {"bfloat16", "bf16", "auto"}
            or overrides.get("quantization") is not None
        ):
            raise ValueError("ACE Music requires the BF16 language model checkpoint")
        else:
            pass
        max_running_requests = int(
            overrides.get("max_running_requests", DEFAULT_MAX_RUNNING_REQUESTS)
        )
        if max_running_requests <= 0:
            raise ValueError("ACE Music max_running_requests must be positive")
        else:
            pass
        overrides["max_running_requests"] = max_running_requests
        if peek_stage_kv_cache_bytes() is None:
            overrides.setdefault(
                "max_total_tokens", max_running_requests * self.context_length
            )
        else:
            pass
        # The processor consumes committed tokens and the hybrid LM needs its
        # full prompt before decode, so keep overlap scheduling and chunking off.
        overrides["disable_overlap_schedule"] = True
        overrides["enable_custom_logit_processor"] = True
        overrides["disable_radix_cache"] = True
        overrides["chunked_prefill_size"] = 0
        if any(
            overrides.get(name) is not None
            for name in ("speculative_algorithm", "speculative_draft_model_path")
        ):
            raise ValueError("ACE Music does not support speculative decoding yet")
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
        model_worker.model_runner.model.eval()

    def make_model_runner(
        self,
        model_worker: ModelWorker,
        output_proc: SGLangOutputProcessor,
    ) -> ModelRunner[AceMusicFlashARRequestData]:
        return ModelRunner(model_worker, output_proc)

    def make_adapters(
        self,
        model: Qwen3_5ForConditionalGeneration,
    ) -> tuple[AceMusicFlashRequestBuilder, AceMusicFlashResultAdapter]:
        if self.checkpoint_dir is None:
            raise RuntimeError("ACE Music checkpoint path has not been resolved")
        else:
            builder = AceMusicFlashRequestBuilder(
                Path(self.checkpoint_dir),
                context_length=self.context_length,
                vocab_size=int(model.config.vocab_size),
            )
            return builder, builder.result


def create_ar_executor(
    model_path: str,
    *,
    gpu_id: int | None = None,
    device: str | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler:
    builder = AceMusicFlashEngineBuilder()
    try:
        return builder.build(
            model_path,
            device=device,
            gpu_id=gpu_id,
            dtype="bfloat16",
            server_args_overrides=server_args_overrides,
        )
    except BaseException:
        builder.cleanup_checkpoint_overlay()
        raise


__all__ = ["AceMusicFlashEngineBuilder", "create_ar_executor"]
