# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for Irodori-TTS v5: preprocessing -> generation -> decoder."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field

from sglang_omni.config.schema import FactoryArgs, PipelineConfig, StageConfig
from sglang_omni.models.irodori_tts.checkpoint import DEFAULT_CODEC_REPO
from sglang_omni.utils.hf import IRODORI_TTS_V5_ARCHITECTURE

PACKAGE = "sglang_omni.models.irodori_tts"
ALLOCATOR_ENV = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
ModelDtype = Literal["float32", "float16", "bfloat16"]
# note (XXXXRT666): the model was trained on clips of up to 60 s, so a text the Duration Predictor places within one clip is generated in one pass, which keeps its rhythm and expression across sentences; only a longer text runs as its chunks
DEFAULT_MAX_ONE_PASS_SECONDS = 60.0


class IrodoriPreprocessingFactoryArgs(FactoryArgs):
    """Text normalization, tokenization and reference audio decoding on the host."""

    max_concurrency: int = Field(default=4, ge=1)
    # note (XXXXRT666): one generation is at most 60 s; a longer text is cut at sentence ends into chunks of at most this many spoken characters (fewer for slower speech), generated side by side and joined. On H200, 100-character chunks of a 1000-character text kept the Whisper error rate of a clone at 4.4%. 0 never splits
    max_chunk_characters: int = Field(default=100, ge=0)
    # note (XXXXRT666): a text that would be split is generated whole when the Duration Predictor places it within this many seconds (at most one 60 s clip); 0 always splits
    max_one_pass_seconds: float = Field(default=DEFAULT_MAX_ONE_PASS_SECONDS, ge=0)


class IrodoriPreprocessingStageConfig(StageConfig):
    factory: IrodoriPreprocessingFactoryArgs = Field(
        default_factory=IrodoriPreprocessingFactoryArgs
    )


class IrodoriGenerationFactoryArgs(FactoryArgs):
    """Condition encoders, Duration Predictor and the flow sampler; requests join and leave the running batch between Euler steps."""

    dtype: ModelDtype = "bfloat16"
    codec_path: str = DEFAULT_CODEC_REPO
    max_running_requests: int = Field(default=32, ge=1)
    max_admit_requests: int = Field(default=16, ge=1)
    # note (XXXXRT666): a step whose row frames (rows x padded frames, all groups) stay at or below this is launch-bound and replays CUDA graphs; 0 disables graphs
    cuda_graph_max_row_frames: int = Field(default=4096, ge=0)
    # note (XXXXRT666): steps of at least this many packed frames run the diffusion transformer's projections in FP8 (activations scaled per row, weights per output channel) on GPUs with FP8 tensor cores; 0 keeps bfloat16, unset means 1024 for rectified-flow checkpoints and 0 for MeanFlow ones. On an H200 they took 0.70 to 0.74 of the bfloat16 time from 4096 rows, 0.86 at 1024 and longer below 1024
    fp8_min_rows: int | None = Field(default=None, ge=0)


class IrodoriGenerationStageConfig(StageConfig):
    factory: IrodoriGenerationFactoryArgs = Field(
        default_factory=IrodoriGenerationFactoryArgs
    )


class IrodoriDecoderFactoryArgs(FactoryArgs):
    """Decoding of generated latents: the fast decoder (the default file) writes 24 kHz audio in float32; the DACVAE file (Aratako/Semantic-DACVAE-Japanese-32dim) selects the DACVAE decoder, which writes 48 kHz audio."""

    # note (XXXXRT666): applies to the DACVAE decoder only: bfloat16 decodes in 2.75 ms per clip against 4.75 ms in float32 on an H200 with the same Whisper error rate; the waveforms differ by a broadband floor about 44 dB below the speech
    dtype: ModelDtype = "bfloat16"
    codec_path: str = DEFAULT_CODEC_REPO
    max_batch_size: int = Field(default=16, ge=1)
    # note (XXXXRT666): a batch's clips decode one after another and return together, so the cap bounds how long the first clip waits; a longer clip decodes alone
    max_batch_frames: int = Field(default=1500, ge=1)


class IrodoriDecoderStageConfig(StageConfig):
    factory: IrodoriDecoderFactoryArgs = Field(
        default_factory=IrodoriDecoderFactoryArgs
    )


class IrodoriPipelineConfig(PipelineConfig):
    """Japanese-first speech from text with optional reference clips, a voice caption and a style caption (instructions)."""

    architecture: ClassVar[str] = IRODORI_TTS_V5_ARCHITECTURE
    speech_request_validator_factory: ClassVar[str | None] = (
        f"{PACKAGE}.request.IrodoriSpeechRequestValidator"
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "preprocessing": IrodoriPreprocessingStageConfig,
        "generation": IrodoriGenerationStageConfig,
        "decoder": IrodoriDecoderStageConfig,
    }

    model_path: str
    stages: list[StageConfig] = [
        IrodoriPreprocessingStageConfig(
            name="preprocessing",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_preprocessing_executor",
            next="generation",
        ),
        IrodoriGenerationStageConfig(
            name="generation",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_generation_executor",
            gpu=0,
            next="decoder",
        ),
        IrodoriDecoderStageConfig(
            name="decoder",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_decoder_executor",
            gpu=0,
            terminal=True,
        ),
    ]

    def supports_uploaded_voice_references(self) -> bool:
        return True

    def resolved_env_defaults(self) -> dict[str, str]:
        # note (XXXXRT666): buffers of ragged lengths fragment the caching allocator; with padded decoder batches on H200, expandable segments halved the peak (69 to 35 GB at 32 concurrent requests) at the same throughput
        return {**ALLOCATOR_ENV, **self.env_defaults}


EntryClass = IrodoriPipelineConfig
