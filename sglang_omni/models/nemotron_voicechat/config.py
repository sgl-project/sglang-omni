from typing import Annotated, ClassVar

from pydantic import Field

from sglang_omni.config import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    PlacementConfig,
    StageConfig,
)
from sglang_omni.models.nemotron_voicechat.duplex_config import (
    STAGES,
    NemotronVoiceChatDuplexPipelineConfig,
    NemotronVoiceChatToolPipelineConfig,
    require_single_rank,
)
from sglang_omni.platforms import current_platform
from sglang_omni.utils.cpu import compute_thread_defaults

# The ckpt is all saved in float32.
MODEL_DTYPE = "float32"
PREPROCESSING_MAX_CONCURRENCY = 4
CODE2WAV_MAX_BATCH_SIZE = 16
# On CPU the engine's token cap sizes the KV pool; a GPU share of host memory leaves the NUMA budget no headroom.
TALKER_MEMORY_FRACTION = None if current_platform.is_cpu() else 0.35

MODEL_STAGES_PREFIX = "sglang_omni.models.nemotron_voicechat.stages"


class Code2WavFactoryArgs(FactoryArgs):
    chunk_frames: tuple[Annotated[int, Field(strict=True, gt=0)], ...] = Field(
        default=(1, 1, 1, 1, 2, 2, 4), min_length=1
    )


class Code2WavStageConfig(StageConfig):
    factory: Code2WavFactoryArgs = Field(default_factory=Code2WavFactoryArgs)


def nemotron_voicechat_stages_factory() -> list[StageConfig]:
    return [
        StageConfig(
            name="preprocessing",
            process="pipeline",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_preprocessing_executor",
            factory=FactoryArgs(max_concurrency=PREPROCESSING_MAX_CONCURRENCY),
            next="perception",
        ),
        StageConfig(
            name="perception",
            process="perception" if current_platform.is_cpu() else "pipeline",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_perception_executor",
            factory=FactoryArgs(dtype=MODEL_DTYPE),
            gpu=0,
            # The talker builds its request by merging this payload
            # (wait_for/merge_fn); nothing fans out to a wait_for consumer on
            # its own, so both destinations are named here.
            next=["thinker", "talker"],
        ),
        EngineStageConfig(
            name="thinker",
            process="pipeline",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_thinker_executor",
            # NemotronH runs under SGLang, whose rmsnorm kernel has no float32
            # path; the rest of the chain keeps the checkpoint's precision.
            factory=FactoryArgs(dtype="bfloat16"),
            gpu=0,
            next="decode",
            stream_to=["talker"],
        ),
        StageConfig(
            name="decode",
            process="pipeline",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_decode_executor",
            terminal=True,
        ),
        EngineStageConfig(
            name="talker",
            process="talker",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_talker_executor",
            # Backbone only: FlashAttention takes fp16/bf16/fp8, and the
            # talker's own layers cast themselves back to float32.
            factory=FactoryArgs(dtype="bfloat16"),
            gpu=0,
            engine=EngineArgs(mem_fraction_static=TALKER_MEMORY_FRACTION),
            wait_for=["perception"],
            merge_fn="sglang_omni.models.nemotron_voicechat.request_builders.merge_for_talker",
            can_accept_stream_before_payload=True,
            next="code2wav",
            stream_to=["code2wav"],
        ),
        Code2WavStageConfig(
            name="code2wav",
            process="codec" if current_platform.is_cpu() else "talker",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_code2wav_executor",
            factory=Code2WavFactoryArgs(
                dtype=MODEL_DTYPE, max_batch_size=CODE2WAV_MAX_BATCH_SIZE
            ),
            gpu=0,
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]


class NemotronVoiceChatPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "NemotronVoiceChatForCausalLM"
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "thinker": EngineStageConfig,
        "talker": EngineStageConfig,
        "code2wav": Code2WavStageConfig,
    }

    model_path: str
    placement: PlacementConfig = Field(
        default_factory=lambda: PlacementConfig(
            require_memory_fraction_for_colocation=False
        )
    )
    stages: list[StageConfig] = Field(default_factory=nemotron_voicechat_stages_factory)

    def model_post_init(self, __context: object = None) -> None:
        super().model_post_init(__context)
        require_single_rank(self.stages)

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        return {
            **compute_thread_defaults(stage_name, STAGES, current_platform),
            **super().resolved_stage_env_defaults(stage_name),
        }


EntryClass = NemotronVoiceChatPipelineConfig
Variants = {
    "session": NemotronVoiceChatDuplexPipelineConfig,
    "tool": NemotronVoiceChatToolPipelineConfig,
}
