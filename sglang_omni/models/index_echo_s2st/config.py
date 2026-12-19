# SPDX-License-Identifier: Apache-2.0
"""Index-Echo speech translation, Hidden2CV projection and CosyVoice3 synthesis."""

from typing import ClassVar

from sglang_omni.config.schema import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    PlacementConfig,
    StageConfig,
)
from sglang_omni.models.index_translate import MAX_DUBBING_SPEECH_TOKENS
from sglang_omni.models.index_translate.config import echo_checkpoint, kv_pool_defaults

DUBBING = "sglang_omni.models.index_translate.dubbing"
VOICE = "sglang_omni.models.fun_cosyvoice3.stages"


class IndexEchoS2STPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "IndexEchoS2ST"
    placement: PlacementConfig = PlacementConfig(
        require_memory_fraction_for_colocation=False
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "translate": EngineStageConfig,
        "tts_engine": EngineStageConfig,
    }

    @classmethod
    def process_local_edges(cls) -> frozenset[tuple[str, str]]:
        return frozenset({("preprocessing", "tts_engine")})

    stages: list[StageConfig] = [
        EngineStageConfig(
            name="translate",
            process="translate",
            factory_path=f"{DUBBING}.create_executor",
            factory=FactoryArgs(dtype="bfloat16"),
            engine=EngineArgs(max_running_requests=16, context_length=4096),
            gpu=0,
            next=["translate", "preprocessing"],
            route_fn=f"{DUBBING}.next_stage",
        ),
        StageConfig(
            name="preprocessing",
            process="voice",
            factory_path=f"{VOICE}.create_preprocessing_executor",
            next="tts_engine",
        ),
        EngineStageConfig(
            name="tts_engine",
            process="voice",
            factory_path=f"{VOICE}.create_sglang_tts_engine_executor",
            engine=EngineArgs(max_running_requests=16),
            gpu=0,
            next="vocoder",
            stream_to=["vocoder"],
        ),
        StageConfig(
            name="vocoder",
            process="voice",
            factory_path=f"{VOICE}.create_vocoder_executor",
            factory=FactoryArgs(
                dtype="bfloat16",
                max_batch_size=8,
                max_new_tokens=MAX_DUBBING_SPEECH_TOKENS,
                load_vocoder_only=True,
                enable_dit_torch_compile=False,
                enable_flow_cuda_graph=False,
                enable_flow_prefix_cuda_graph=True,
                enable_flow_whole_history_cuda_graph=True,
                enable_hift_cuda_graph=False,
                # note (Codex): Each speaker prompt and its continuation need two rows for classifier-free guidance.
                flow_prefix_cache_gb=20,
                # note (Codex): A first hop also solves the prompt frames for each speaker.
                flow_prefix_extra_frames=(2000, 2400, 3200, 4000),
                prioritize_ready_continuations=True,
            ),
            gpu=0,
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, object]:
        if stage_name == "translate":
            path = echo_checkpoint(self)
        elif stage_name in ("tts_engine", "vocoder"):
            path = echo_checkpoint(self) / "cosyvoice3"
        else:
            return {}
        stage = self.stage_named(stage_name)
        limit = stage.factory.max_new_tokens
        if (
            stage_name == "vocoder"
            and limit is not None
            and limit < MAX_DUBBING_SPEECH_TOKENS
        ):
            raise ValueError("Vocoder calibration must cover the dubbing speech budget")
        else:
            pass
        return {
            "model_path": str(path),
            **kv_pool_defaults(stage, 16384),
        }


EntryClass = IndexEchoS2STPipelineConfig
