# SPDX-License-Identifier: Apache-2.0
"""The Duo full-duplex audio-video pipeline: one stage that owns its Intent, Realization and Codec workers on eight GPUs, and a Qwen3-ASR service.

The model path is the Duo-1.0-distill release, whose Realization adapters run over the models of the release it depends on.
"""

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

from PIL import Image
from pydantic import Field, field_validator, model_validator

from sglang_omni.config.schema import (
    FactoryArgs,
    PipelineConfig,
    ServiceConfig,
    StageConfig,
)

DUO_STAGE = "duo"
DUO_ARCHITECTURE = "DuoForRealtimeAudioVideo"
ASR_SERVICE = "duo-asr"


class DuoFactoryArgs(FactoryArgs):
    """Placement indexes the stage's runtime_gpu_ids. The defaults are the Duo release's eight-GPU profile."""

    intent_gpus: list[int] = Field(default_factory=lambda: [0, 1, 2, 3], min_length=1)
    realization_gpus: list[int] = Field(
        default_factory=lambda: [0, 1, 2, 3, 4, 5, 6, 7], min_length=1
    )
    # Note (Junnan Li): A block's Codec decode overlaps the next block's Intent, so the two do not share GPUs.
    codec_gpus: list[int] = Field(default_factory=lambda: [4, 5, 6, 7], min_length=1)
    height: int = Field(default=768, multiple_of=32, gt=0)
    width: int = Field(default=576, multiple_of=32, gt=0)
    steps: int = Field(default=4, ge=1)
    flow_shift: float = Field(default=5.0, gt=0)
    max_new_tokens: int = Field(default=128, ge=1)
    intent_kv_window_tokens: int = Field(default=32768, ge=1)
    intent_mem_fraction_static: float = Field(default=0.52, gt=0, le=1)
    realization_kv_window_tokens: int = Field(default=65536, ge=1)
    realization_reference_window_chunks: int = Field(
        default=14,
        ge=0,
        description="Blocks of generated media Realization attends to, the current one included; 0 keeps every block the KV window fits.",
    )
    max_blocks: int = Field(default=360, ge=1)
    reference_image: str | None = Field(
        default=None,
        description="A JPEG or PNG of the video size that a session without its own reference_image takes as the agent's portrait.",
    )

    @model_validator(mode="after")
    def reference_image_fits(self) -> "DuoFactoryArgs":
        if self.reference_image is None:
            return self
        else:
            pass
        try:
            with Image.open(self.reference_image) as image:
                image.load()
                size = image.size
        except OSError as exc:
            raise ValueError(
                f"reference_image {self.reference_image} is not a JPEG or PNG that decodes: {exc}"
            ) from exc
        if size != (self.width, self.height):
            raise ValueError(
                f"reference_image {self.reference_image} is {size[0]}x{size[1]}, not {self.width}x{self.height}"
            )
        else:
            return self


class DuoStageConfig(StageConfig):
    factory: DuoFactoryArgs = Field(default_factory=DuoFactoryArgs)


class DuoPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = DUO_ARCHITECTURE
    realtime_deployment_factory: ClassVar[str | None] = (
        "sglang_omni.models.duo.realtime.create_realtime_deployment"
    )
    is_realtime_only: ClassVar[bool] = True
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        DUO_STAGE: DuoStageConfig
    }

    base_model_path: str = Field(
        default="inclusionAI/Duo-1.0-causal-base",
        description="The release Duo-1.0-distill depends on, with Intent and its adapter, the Realization backbone and the Codec.",
    )
    asr_model_path: str = Field(
        default="Qwen/Qwen3-ASR-1.7B",
        description="The speech recognizer; Duo-1.0-causal-base ships the same checkpoint under speech/recognizer.",
    )
    asr_port: int = Field(default=18084, gt=0, lt=65536)
    asr_gpu: int = Field(default=3, ge=0)
    asr_mem_fraction_static: float = Field(default=0.1, gt=0, le=1)
    warmup_sample_directory: str | None = Field(
        default=None,
        description="A directory with frames/*.jpg at 24 FPS and audio.pcm (16 kHz mono PCM16) for the session the server runs before it reports ready; without it that session is silence over a gray frame.",
    )
    warmup_blocks: int = Field(default=40, ge=1)
    stages: list[StageConfig] = Field(
        default_factory=lambda: [
            DuoStageConfig(
                name=DUO_STAGE,
                process=DUO_STAGE,
                factory_path="sglang_omni.models.duo.stages.create_duo_session_scheduler",
                allow_child_processes=True,
                gpu=0,
                runtime_gpu_ids=[0, 1, 2, 3, 4, 5, 6, 7],
                terminal=True,
            )
        ]
    )

    @field_validator("warmup_sample_directory")
    @classmethod
    def has_sample_media(cls, directory: str | None) -> str | None:
        if directory is None:
            return None
        elif not any(Path(directory, "frames").glob("*.jpg")):
            raise ValueError(f"warmup sample {directory} has no frames/*.jpg")
        elif not Path(directory, "audio.pcm").is_file():
            raise ValueError(f"warmup sample {directory} has no audio.pcm")
        else:
            return directory

    def model_post_init(self, __context: object = None) -> None:
        super().model_post_init(__context)
        # Note (Junnan Li): The service follows asr_port and asr_model_path through config overrides; services a deployment names itself are kept.
        if all(service.name == ASR_SERVICE for service in self.services):
            self.services = [
                ServiceConfig(
                    name=ASR_SERVICE,
                    command=[
                        sys.executable,
                        "-m",
                        "sglang_omni.cli",
                        "serve",
                        "--model-path",
                        self.asr_model_path,
                        "--model-name",
                        ASR_SERVICE,
                        "--asr.engine.max_running_requests",
                        "1",
                        "--asr.engine.enable_torch_compile",
                        "false",
                        # Note (Junnan Li): The Duo release serves its recognizer without the draft model this checkpoint gets by default.
                        "--asr.engine.disable_speculative_decoding",
                        "true",
                        "--asr.engine.mem_fraction_static",
                        str(self.asr_mem_fraction_static),
                        "--asr.factory.pre_lm_cache_max_entries",
                        "1",
                        "--asr.factory.prefill_coalesce_wait_ms",
                        "0.01",
                        "--port",
                        str(self.asr_port),
                    ],
                    port=self.asr_port,
                    env={"CUDA_VISIBLE_DEVICES": str(self.asr_gpu)},
                )
            ]
        else:
            pass

    def stage_factory_kwargs(self, stage_name: str) -> Mapping[str, object]:
        return {
            "base_model_path": self.base_model_path,
            "asr_port": self.asr_port,
            "asr_model_name": ASR_SERVICE,
        }


EntryClass = DuoPipelineConfig
