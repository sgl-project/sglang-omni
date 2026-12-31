# SPDX-License-Identifier: Apache-2.0
"""Index-Translate Omni and Index-Echo speech translation pipelines."""

from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, Literal

from huggingface_hub import is_offline_mode
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sglang_omni.config.schema import (
    AudioChunkingConfig,
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
    stage_process_name,
)
from sglang_omni.models.index_translate import AUDIO_LIMIT_SECONDS, IndexRequestError
from sglang_omni.models.index_translate.package import AUDIO_FILES
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.platforms import current_platform
from sglang_omni.utils.checkpoint import names_hub_repo

PACKAGE = "sglang_omni.models.index_translate.stages"


class TranslationOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: Literal["zh", "en"] | None = None
    task: Literal["translate", "transcribe"] | None = None
    target_language: str | None = None
    context: list[str] = Field(default_factory=list)
    glossary: list[str] = Field(default_factory=list)

    @classmethod
    def from_params(cls, params: Mapping[str, object]) -> "TranslationOptions":
        stages = params.get("stage_params")
        options = stages.get("translate", {}) if isinstance(stages, dict) else {}
        try:
            return cls.model_validate(options)
        except ValidationError as error:
            issue = error.errors(include_input=False)[0]
            raise IndexRequestError(f"Field {issue['loc']} {issue['msg']}") from error


def resolve_index_package(model_path: str, *overrides: Mapping[str, object]) -> Path:
    """All components of one package must come from the same release."""
    if Path(model_path).is_dir():
        return Path(model_path)
    else:
        repository, _, pin = model_path.partition("@")
    revisions = {
        str(settings["revision"]) for settings in overrides if settings.get("revision")
    }
    if pin:
        revisions.add(pin)
    else:
        pass
    if len(revisions) > 1:
        raise ValueError("Index stages must use the same package revision")
    else:
        return resolve_model_path(
            repository,
            revision=next(iter(revisions), None),
            local_files_only=is_offline_mode(),
        )


def echo_checkpoint(pipeline: PipelineConfig) -> Path:
    return resolve_index_package(
        pipeline.model_path,
        *(
            stage.engine.overrides()
            for stage in pipeline.stages
            if stage.engine is not None
        ),
    )


def kv_pool_defaults(stage: StageConfig, tokens: int) -> dict[str, object]:
    # A token cap in the stage declaration would conflict with a byte budget.
    if stage.engine is None or stage.engine.kv_cache_bytes is not None:
        return {}
    else:
        return {"server_args_overrides": {"max_total_tokens": tokens}}


def is_bf16_omni_on_cuda(model_path: str | Path) -> bool:
    # A local BF16 release has release.json. FP8 uses a different manifest.
    return current_platform.is_cuda() and (
        (Path(model_path) / "release.json").is_file()
        or any(
            names_hub_repo(str(model_path), f"IndexTeam/Index-Translate-omni-{scale}")
            for scale in AUDIO_FILES
        )
    )


class IndexTranslatePipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "IndexTranslateOmni"
    allow_audio_chunking: ClassVar[bool] = True
    max_native_clip_s: ClassVar[float] = float(AUDIO_LIMIT_SECONDS)
    min_tail_s: ClassVar[float] = 1.0
    split_search_window_s: ClassVar[float] = 12.0
    audio_chunking: AudioChunkingConfig = AudioChunkingConfig(
        max_audio_clip_s=AUDIO_LIMIT_SECONDS,
        max_total_audio_s=AUDIO_LIMIT_SECONDS,
        max_concurrent_chunks=2,
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "translate": EngineStageConfig
    }

    stages: list[StageConfig] = [
        EngineStageConfig(
            name="translate",
            process="translate",
            factory_path=f"{PACKAGE}.create_executor",
            factory=FactoryArgs(dtype="bfloat16"),
            engine=EngineArgs(max_running_requests=16, context_length=8192),
            gpu=0,
            terminal=True,
        ),
    ]

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, object]:
        return kv_pool_defaults(self.stage_named(stage_name), 131072)

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        defaults = super().resolved_stage_env_defaults(stage_name)
        if is_bf16_omni_on_cuda(self.model_path):
            # Capture GDN inside the prefill graph on supported backends.
            defaults.setdefault("SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND", "1")
        else:
            pass
        if (
            current_platform.is_npu()
            and type(self).stage_config_cls(stage_name).engine_stage
            and self.stage_named(stage_name).tp_size > 1
        ):
            # CANN 9.1 corrupts the host heap when per-stream task queues and
            # HCCL graph capture run together, so TP>1 graphs run without a
            # host task queue.
            process_name = stage_process_name(self.stage_named(stage_name))
            written = {
                key
                for stage in self.stages
                if stage_process_name(stage) == process_name
                for key in stage.env
            }
            if "TASK_QUEUE_ENABLE" not in written:
                defaults.setdefault("TASK_QUEUE_ENABLE", "0")
            else:
                pass
        else:
            pass
        return defaults

    def supports_audio_translation(self) -> bool:
        return True


EntryClass = IndexTranslatePipelineConfig
