# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for Fun-CosyVoice3."""

from __future__ import annotations

import os
from typing import ClassVar

from sglang_omni.config import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.config.schema import stage_process_name
from sglang_omni.platforms import current_platform

_PKG = "sglang_omni.models.fun_cosyvoice3"

FUN_COSYVOICE3_DEFAULT_FLOW_CUDA_GRAPH_CAPTURE_SHAPES: tuple[tuple[int, int], ...] = (
    (15, 624),
    (16, 576),
    (16, 560),
    (15, 592),
    (16, 544),
    (15, 576),
    (16, 512),
    (12, 512),
    (10, 608),
    (10, 592),
    (9, 592),
    (9, 576),
    (9, 560),
    (9, 544),
    (9, 528),
    (7, 608),
    (7, 576),
    (7, 560),
    (7, 544),
    (7, 528),
    (6, 608),
    (7, 496),
    (6, 544),
    (5, 640),
    (5, 624),
    (5, 592),
    (6, 480),
    (5, 576),
    (5, 560),
    (6, 464),
    (5, 544),
    (5, 528),
    (4, 640),
    (5, 496),
    (5, 480),
    (4, 512),
    (3, 592),
    (3, 576),
    (3, 560),
    (3, 544),
    (3, 528),
    (3, 512),
    (3, 496),
    (3, 480),
    (3, 464),
    (3, 448),
    (3, 432),
    (1, 608),
    (1, 576),
    (1, 560),
    (1, 544),
    (1, 496),
    (1, 464),
    (1, 432),
    (1, 416),
    # c1-c4 shapes: the ladder was tuned at c16 (rows 5-16, long mels), so rows
    # 1-4 had no short buckets and rows=2 had no shapes at all.
    # rows=1: short buckets and the upper end
    (1, 112),
    (1, 320),
    (1, 336),
    (1, 352),
    (1, 384),
    (1, 512),
    (1, 592),
    (1, 624),
    (1, 672),
    (1, 736),
    (1, 800),
    # rows=2: previously absent entirely
    (2, 112),
    (2, 320),
    (2, 336),
    (2, 352),
    (2, 384),
    (2, 416),
    (2, 432),
    (2, 464),
    (2, 480),
    (2, 496),
    (2, 512),
    (2, 544),
    (2, 560),
    (2, 576),
    (2, 592),
    (2, 608),
    (2, 640),
    (2, 672),
    (2, 736),
    (2, 800),
    # rows=3: short buckets
    (3, 112),
    (3, 320),
    (3, 336),
    (3, 352),
    (3, 384),
    # rows=4: short buckets
    (4, 112),
    (4, 320),
    (4, 336),
    (4, 352),
    (4, 384),
    (4, 416),
)

# Local diagnostic only: on a 6 GB card this 97-shape ladder alone fills VRAM
# and leaves the LLM stage with a zero-memory baseline. SGLANG_OMNI_FLOW_LADDER
# overrides with a smaller set so the engine can still boot.
_LADDER_OVERRIDE = os.environ.get("SGLANG_OMNI_FLOW_LADDER", "").strip()
if _LADDER_OVERRIDE:
    FUN_COSYVOICE3_DEFAULT_FLOW_CUDA_GRAPH_CAPTURE_SHAPES = tuple(
        tuple(int(part) for part in pair.split(":"))
        for pair in _LADDER_OVERRIDE.split(",")
    )
else:
    pass

DIT_ACCELERATOR_CONFLICT = (
    "enable_flow_estimator_trt cannot be combined with "
    "enable_dit_torch_compile or enable_dit_fused_rope"
)


def reject_conflicting_dit_accelerators(
    *,
    enable_dit_torch_compile: bool,
    enable_flow_estimator_trt: bool,
    enable_dit_fused_rope: bool,
) -> None:
    if enable_flow_estimator_trt and (
        enable_dit_torch_compile or enable_dit_fused_rope
    ):
        raise ValueError(DIT_ACCELERATOR_CONFLICT)
    else:
        pass


class FunCosyVoice3PipelineConfig(PipelineConfig):
    """3-stage Fun-CosyVoice3 pipeline: preprocessing -> tts_engine -> vocoder."""

    architecture: ClassVar[str] = "FunCosyVoice3SGLangModel"
    # note (PoTaTo): This checkpoint has no built-in speaker presets, so public requests need
    # one reference clip for speaker conditioning.
    required_speech_reference_count: ClassVar[int | None] = 1
    speech_reference_text_excludes_instructions: ClassVar[bool] = True

    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "tts_engine": EngineStageConfig,
    }

    @classmethod
    def process_local_edges(cls) -> frozenset[tuple[str, str]]:
        return frozenset({("preprocessing", "tts_engine")})

    stages: list[StageConfig] = [
        StageConfig(
            name="preprocessing",
            process="pipeline",
            factory_path=f"{_PKG}.stages.create_preprocessing_executor",
            factory=FactoryArgs(max_concurrency=8),
            next="tts_engine",
        ),
        # note (ratish): stages in one process are built in list order. The engine's KV
        # pool is max_running_requests x context_length tokens, not free memory, so it
        # comes first and the vocoder sizes its Flow prefix pool from what is left.
        EngineStageConfig(
            name="tts_engine",
            process="pipeline",
            factory_path=f"{_PKG}.stages.create_sglang_tts_engine_executor",
            factory=FactoryArgs(
                dtype="bfloat16",
                onnx_intra_op_threads=16,
                token_hop_len=25,
            ),
            gpu=0,
            next="vocoder",
            stream_to=["vocoder"],
        ),
        StageConfig(
            name="vocoder",
            process="pipeline",
            factory_path=f"{_PKG}.stages.create_vocoder_executor",
            factory=FactoryArgs(
                dtype="bfloat16",
                flow_batch_admission_frames=8000,
                flow_merge_max_gap_frames=384,
                flow_merge_pad_budget_percent=25.0,
                # Note (chenyang): Adjacent length-sorted requests may share a Flow solve
                # when their mel-length gap and total added padding stay within these limits.
                max_batch_size=16,
                max_batch_wait_ms=30,
                enable_flow_cuda_graph=True,
                enable_flow_prefix_cuda_graph=True,
                enable_flow_whole_history_cuda_graph=True,
                enable_hift_cuda_graph=True,
                flow_cuda_graph_capture_shapes=FUN_COSYVOICE3_DEFAULT_FLOW_CUDA_GRAPH_CAPTURE_SHAPES,
                # note (guozhihao-224, chenyang):
                # CUDA Graph and DiT torch.compile are on by default. TensorRT stays opt-in;
                # stage_factory_kwargs sets the compile default.
                enable_flow_estimator_trt=False,
                enable_dit_fused_rope=True,
                token_hop_len=25,
                token_max_hop_len=100,
                disable_hop_growth=False,
                flow_prefix_cache_gb=None,
            ),
            gpu=0,
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        env_defaults = super().resolved_stage_env_defaults(stage_name)
        if (
            current_platform.is_npu()
            and type(self).stage_config_cls(stage_name).engine_stage
            and "PER_STREAM_QUEUE" not in env_defaults
        ):
            # torch_npu reads its host task-queue mode once when the stage
            # process starts. Under the shared queue, an AR decode graph
            # replay overlaps the graph update that rebinds the sequence
            # lengths, and a multi-row bucket stalls after its first step.
            process_name = stage_process_name(self.stage_named(stage_name))
            # A value written on any stage of the process wins, so a user who
            # disables the decode graph can turn the per-stream queue off
            # without the colocated stages disagreeing at spawn.
            if not any(
                "PER_STREAM_QUEUE" in stage.env
                for stage in self.stages
                if stage_process_name(stage) == process_name
            ):
                env_defaults["PER_STREAM_QUEUE"] = "1"
            else:
                pass
        else:
            pass
        if (
            type(self).stage_config_cls(stage_name).engine_stage
            and "OMP_NUM_THREADS" not in env_defaults
        ):
            process_name = stage_process_name(self.stage_named(stage_name))
            # note (Richard Wang): a value written on any stage of the process wins.
            if not any(
                "OMP_NUM_THREADS" in stage.env
                for stage in self.stages
                if stage_process_name(stage) == process_name
            ):
                # note(chenye): SGLang pins Torch CPU threads to 1 for its GPU process.
                # Apply the same policy at spawn to every stage colocated with the engine.
                env_defaults["OMP_NUM_THREADS"] = "1"
            else:
                pass
        else:
            pass
        return env_defaults

    def model_post_init(self, __context: object = None) -> None:
        # TODO (chenyang): Indeed, TRT and Torch compile conflicts are pretty
        # common in this repo, so we should make this into config level, not in each model.
        super().model_post_init(__context)
        vocoder = next(stage for stage in self.stages if stage.name == "vocoder")
        extras = vocoder.factory.model_extra
        # note(ratish): only explicit flags reach here;
        # stage_factory_kwargs sets the compile default.
        reject_conflicting_dit_accelerators(
            enable_dit_torch_compile=bool(extras.get("enable_dit_torch_compile")),
            enable_flow_estimator_trt=bool(extras.get("enable_flow_estimator_trt")),
            enable_dit_fused_rope=bool(extras.get("enable_dit_fused_rope", True)),
        )

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, bool | str]:
        if stage_name != "vocoder":
            return {}
        else:
            pass
        vocoder_factory = self.stage_named("vocoder").factory
        # note(ratish): the resolver reads a stage literal back as an explicit choice;
        # a set enable_dit_torch_compile overrides this default.
        kwargs: dict[str, bool | str] = {
            "enable_dit_torch_compile": not bool(
                vocoder_factory.model_extra.get("enable_flow_estimator_trt")
            )
        }
        return kwargs


EntryClass = FunCosyVoice3PipelineConfig
