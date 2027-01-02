# SPDX-License-Identifier: Apache-2.0
"""The PersonaPlex pipelines on one GPU, the LM under SGLang.

The default pipeline answers a whole recording; the session variant holds
full-duplex sessions over /v1/realtime.
"""

from collections.abc import Mapping
from typing import Annotated, ClassVar

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from sglang_omni.admission import REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
from sglang_omni.config.schema import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    PlacementConfig,
    SessionControlEdgeConfig,
    SessionNodeConfig,
    StageConfig,
)
from sglang_omni.models.personaplex.architecture import (
    DEFAULT_AUDIO_TEMPERATURE,
    DEFAULT_AUDIO_TOP_K,
)
from sglang_omni.models.personaplex.hf_config import PERSONAPLEX_ARCH
from sglang_omni.models.personaplex.payload_types import INPUT_END_FORMAT, UNIT_FORMAT
from sglang_omni.models.personaplex.session_hooks import (
    CALLER_FRAMES,
    PERSONAPLEX_REPLY,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto.session import GRAPH_INPUT
from sglang_omni.proto.streams import INTERRUPT, SAY, PluginPort
from sglang_omni.utils.cpu import compute_thread_defaults

MODEL_STAGES_PREFIX = "sglang_omni.models.personaplex.stages"
PREPROCESSING_STAGE = "preprocessing"
MIMI_ENCODE_STAGE = "mimi_encode"
LM_STAGE = "lm"
CODE2WAV_STAGE = "code2wav"
MODEL_STAGES = (MIMI_ENCODE_STAGE, LM_STAGE, CODE2WAV_STAGE)
LISTEN_NODE = "listen"
SPEAK_NODE = "speak"
# The LM's concurrency when lm.engine.max_running_requests is unset.
DEFAULT_LM_MAX_RUNNING_REQUESTS = 1
# On CPU the engine's token cap sizes the KV pool; a share of host memory counts what other processes hold.
LM_MEMORY_FRACTION = None if current_platform.is_cpu() else 0.3
# In the LM's process, Mimi's OpenMP threads would run on the cores of the LM's own.
CODE2WAV_PROCESS = CODE2WAV_STAGE if current_platform.is_cpu() else LM_STAGE
# note (luojiaxuan): The client's text to say reaches the Session node that holds the LM.
SAY_INPUT = SessionControlEdgeConfig(kind="control", source=GRAPH_INPUT, event=SAY)
# note (luojiaxuan): A cancel drops the text that is not spoken yet.
CANCEL_INPUT = SessionControlEdgeConfig(
    kind="control", source=GRAPH_INPUT, event=INTERRUPT
)
# A live unit leaves no time to read the bf16 weights from host memory.
SESSION_LM_QUANTIZATION = "w8a8_int8" if current_platform.is_cpu() else None


class PersonaPlexDepformerFactoryArgs(FactoryArgs):
    depformer_cuda_graph_batch_sizes: list[PositiveInt] = Field(
        default_factory=lambda: [1, 2, 4, 8, 16, 32]
    )


class PersonaPlexLMFactoryArgs(PersonaPlexDepformerFactoryArgs):
    enable_async_decode: bool = False


class PersonaPlexLMStageConfig(EngineStageConfig):
    factory: PersonaPlexLMFactoryArgs = Field(default_factory=PersonaPlexLMFactoryArgs)


class PersonaPlexSessionLMStageConfig(EngineStageConfig):
    factory: PersonaPlexDepformerFactoryArgs = Field(
        default_factory=PersonaPlexDepformerFactoryArgs
    )


class PersonaPlexCode2WavFactoryArgs(FactoryArgs):
    """Streaming decode: num_decode_slots streams resident at once, up to
    max_batch_size of them per step, device graphs for chunks of up to
    max_graph_frames frames (0 turns the graphs off).

    num_decode_slots is derived from the LM's concurrency unless set.
    """

    num_decode_slots: int | None = Field(default=None, ge=1)
    max_batch_size: int = Field(default=8, ge=1)
    max_graph_frames: int | None = Field(default=None, ge=0)
    chunk_ramp_frames: list[Annotated[PositiveInt, Field(strict=True)]] = Field(
        default_factory=lambda: [1, 4], min_length=1
    )


class PersonaPlexCode2WavStageConfig(StageConfig):
    factory: PersonaPlexCode2WavFactoryArgs = Field(
        default_factory=PersonaPlexCode2WavFactoryArgs
    )


def personaplex_stages_factory() -> list[StageConfig]:
    return [
        StageConfig(
            name=PREPROCESSING_STAGE,
            process="pipeline",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_preprocessing_executor",
            next=MIMI_ENCODE_STAGE,
        ),
        StageConfig(
            name=MIMI_ENCODE_STAGE,
            process="pipeline",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_mimi_encode_executor",
            gpu=0,
            next=LM_STAGE,
        ),
        PersonaPlexLMStageConfig(
            name=LM_STAGE,
            process="lm",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_lm_executor",
            factory=PersonaPlexLMFactoryArgs(dtype="bfloat16"),
            gpu=0,
            engine=EngineArgs(mem_fraction_static=LM_MEMORY_FRACTION),
            next=["decode", CODE2WAV_STAGE],
            stream_to=[CODE2WAV_STAGE],
        ),
        StageConfig(
            name="decode",
            process="pipeline",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_decode_executor",
            terminal=True,
        ),
        PersonaPlexCode2WavStageConfig(
            name=CODE2WAV_STAGE,
            process=CODE2WAV_PROCESS,
            factory_path=f"{MODEL_STAGES_PREFIX}.create_code2wav_executor",
            factory=PersonaPlexCode2WavFactoryArgs(),
            gpu=0,
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]


def personaplex_session_stages_factory(
    *, overlaps_units: bool = False, ends_at_encode: bool = False
) -> list[StageConfig]:
    """One linear route, or with overlaps_units one route per Session node, or with
    ends_at_encode two that meet in the Session graph between Mimi encode and the LM."""

    def hand_off(next_stage: str, *, ends_route: bool) -> dict[str, str | bool]:
        return {"terminal": True} if ends_route else {"next": next_stage}

    return [
        StageConfig(
            name=PREPROCESSING_STAGE,
            process="pipeline",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_session_preprocessing_executor",
            next=MIMI_ENCODE_STAGE,
        ),
        StageConfig(
            name=MIMI_ENCODE_STAGE,
            # The card runs one process at a time, so an encode beside the LM shares its process.
            process="lm" if ends_at_encode else "pipeline",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_session_mimi_encode_executor",
            gpu=0,
            **hand_off(LM_STAGE, ends_route=overlaps_units or ends_at_encode),
        ),
        PersonaPlexSessionLMStageConfig(
            name=LM_STAGE,
            process="lm",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_session_lm_executor",
            factory=PersonaPlexDepformerFactoryArgs(dtype="bfloat16"),
            gpu=0,
            engine=EngineArgs(
                mem_fraction_static=LM_MEMORY_FRACTION,
                quantization=SESSION_LM_QUANTIZATION,
            ),
            **hand_off(CODE2WAV_STAGE, ends_route=overlaps_units),
        ),
        StageConfig(
            name=CODE2WAV_STAGE,
            process=CODE2WAV_PROCESS,
            factory_path=f"{MODEL_STAGES_PREFIX}.create_session_code2wav_executor",
            gpu=0,
            terminal=True,
        ),
    ]


def overlapping_session_nodes() -> dict[str, SessionNodeConfig]:
    """One Session node per model stage, so consecutive units of a conversation overlap across the stages."""
    return {
        MIMI_ENCODE_STAGE: SessionNodeConfig(
            stages=[PREPROCESSING_STAGE, MIMI_ENCODE_STAGE], inputs=[GRAPH_INPUT]
        ),
        LM_STAGE: SessionNodeConfig(
            stages=[LM_STAGE],
            inputs=[f"{MIMI_ENCODE_STAGE}:{UNIT_FORMAT}", SAY_INPUT],
        ),
        CODE2WAV_STAGE: SessionNodeConfig(
            stages=[CODE2WAV_STAGE],
            inputs=[
                f"{LM_STAGE}:{UNIT_FORMAT}",
                f"{MIMI_ENCODE_STAGE}:{INPUT_END_FORMAT}",
            ],
        ),
    }


def personaplex_session_nodes() -> dict[str, SessionNodeConfig]:
    """On Intel XPU a late session encodes its next unit while the LM answers the last one."""
    if current_platform.is_cpu():
        return overlapping_session_nodes()
    elif current_platform.is_xpu():
        return {
            LISTEN_NODE: SessionNodeConfig(
                stages=[PREPROCESSING_STAGE, MIMI_ENCODE_STAGE], inputs=[GRAPH_INPUT]
            ),
            SPEAK_NODE: SessionNodeConfig(
                stages=[LM_STAGE, CODE2WAV_STAGE],
                inputs=[f"{LISTEN_NODE}:{CALLER_FRAMES}", SAY_INPUT, CANCEL_INPUT],
            ),
        }
    else:
        return {}


def personaplex_session_publish() -> dict[str, list[str]]:
    if current_platform.is_cpu():
        return {CODE2WAV_STAGE: [PERSONAPLEX_REPLY]}
    elif current_platform.is_xpu():
        return {SPEAK_NODE: [PERSONAPLEX_REPLY]}
    else:
        return {}


class PersonaPlexPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = PERSONAPLEX_ARCH
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        LM_STAGE: PersonaPlexLMStageConfig,
        CODE2WAV_STAGE: PersonaPlexCode2WavStageConfig,
    }

    model_path: str
    placement: PlacementConfig = Field(
        default_factory=lambda: PlacementConfig(
            require_memory_fraction_for_colocation=False
        )
    )
    stages: list[StageConfig] = Field(default_factory=personaplex_stages_factory)

    def model_post_init(self, __context: object = None) -> None:
        super().model_post_init(__context)
        # Note (nightdecode): An unset num_decode_slots stays unset and is
        # derived at launch in stage_factory_kwargs; writing the derivation
        # back would make it look pinned on the next merge. Only a pinned
        # value is checked, on every rebuild.
        num_decode_slots = self.pinned_num_decode_slots()
        lm_max_running = self.lm_max_running_requests()
        if num_decode_slots is not None and num_decode_slots < lm_max_running:
            raise ValueError(
                f"{CODE2WAV_STAGE}.factory.num_decode_slots={num_decode_slots} is "
                f"below the LM's max_running_requests={lm_max_running}: every "
                "running LM request needs a code2wav decode slot of its own. "
                "Omit num_decode_slots to derive it from the LM."
            )
        else:
            pass

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        return {
            **compute_thread_defaults(stage_name, MODEL_STAGES, current_platform),
            **super().resolved_stage_env_defaults(stage_name),
        }

    def stage_factory_kwargs(self, stage_name: str) -> Mapping[str, object]:
        if stage_name == CODE2WAV_STAGE:
            # Note (nightdecode): Match LM concurrency. Streams whose lifetimes
            # overlap while tail audio drains wait for a decode slot.
            return {
                "num_decode_slots": self.lm_max_running_requests(),
                "max_graph_frames": max(
                    self.stage_named(CODE2WAV_STAGE).factory.chunk_ramp_frames
                ),
            }
        else:
            return super().stage_factory_kwargs(stage_name)

    def pinned_num_decode_slots(self) -> int | None:
        stage = self.stage_or_none(CODE2WAV_STAGE)
        value = (
            getattr(stage.factory, "num_decode_slots", None)
            if stage is not None
            else None
        )
        return int(value) if value is not None else None

    def lm_max_running_requests(self) -> int:
        """The LM's concurrency: its engine setting, else the stage default."""
        stage = self.stage_or_none(LM_STAGE)
        engine = getattr(stage, "engine", None)
        value = engine.max_running_requests if engine is not None else None
        return int(value) if value is not None else DEFAULT_LM_MAX_RUNNING_REQUESTS

    def stage_or_none(self, stage_name: str) -> StageConfig | None:
        return next((stage for stage in self.stages if stage.name == stage_name), None)


class PersonaPlexSessionSampling(BaseModel):
    """Deployment sampling for sessions; unset fields keep the offline defaults,
    and a session may override any field."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0)
    top_k: int | None = Field(default=None, ge=-1)
    top_p: float | None = Field(default=None, gt=0, le=1)
    min_p: float | None = Field(default=None, ge=0, le=1)
    repetition_penalty: float | None = Field(default=None, gt=0)
    audio_temperature: float | None = Field(default=None, ge=0)
    audio_top_k: int | None = Field(default=None, ge=-1)
    seed: int | None = None


class PersonaPlexSessionPipelineConfig(PersonaPlexPipelineConfig):
    realtime_deployment_factory: ClassVar[str | None] = (
        "sglang_omni.models.personaplex.realtime.create_realtime_deployment"
    )
    is_realtime_only: ClassVar[bool] = True
    # Note (wilsonzheng0327): Async LM decode and offline code2wav factory fields
    # have no session counterpart.
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        LM_STAGE: PersonaPlexSessionLMStageConfig
    }

    max_sessions: int = Field(default=1, ge=1)
    # Silent units run through every stage before the server reports ready, on Intel XPU; 0 skips them.
    warmup_units: int = Field(default=4, ge=0)
    # After response.cancel the agent stays silent for at least this many frames and until the caller has spoken, and at most for max_cancel_silence_frames.
    cancel_silence_frames: int = Field(default=12, ge=1)
    max_cancel_silence_frames: int = Field(default=125, ge=1)
    # Note (Junnan Li): None keeps the offline default voice and role prompt.
    voice: str | None = None
    instructions: str | None = None
    sampling: PersonaPlexSessionSampling = Field(
        default_factory=PersonaPlexSessionSampling
    )
    # The stages together take longer than one 80 ms unit on CPU; each alone does not.
    stages: list[StageConfig] = Field(
        default_factory=lambda: personaplex_session_stages_factory(
            overlaps_units=current_platform.is_cpu(),
            ends_at_encode=current_platform.is_xpu(),
        )
    )
    session_nodes: dict[str, SessionNodeConfig] = Field(
        default_factory=personaplex_session_nodes
    )
    session_publish: dict[str, list[str]] = Field(
        default_factory=personaplex_session_publish
    )

    def model_post_init(self, __context: object = None) -> None:
        super().model_post_init(__context)
        lm_max_running = self.lm_max_running_requests()
        if lm_max_running < self.lm_request_slots():
            raise ValueError(
                f"{LM_STAGE}.engine.max_running_requests={lm_max_running} is below "
                f"max_sessions + {REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV}"
                f"={self.lm_request_slots()}: the session bridge admits a session's "
                "first unit only while a slot stays free for sessions holding KV."
            )
        else:
            pass

    def overlaps_units(self) -> bool:
        """Whether the model stages are separate Session nodes."""
        return LM_STAGE in self.session_nodes

    def lm_request_slots(self) -> int:
        return self.max_sessions + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV

    def plugin_output_ports(self) -> tuple[PluginPort, ...]:
        return ()

    def lm_max_running_requests(self) -> int:
        """The LM's concurrency: its engine setting, else the session slots."""
        engine = self.stage_named(LM_STAGE).engine
        value = engine.max_running_requests
        return int(value) if value is not None else self.lm_request_slots()

    def stage_factory_kwargs(self, stage_name: str) -> Mapping[str, object]:
        if stage_name == LM_STAGE:
            return {
                "audio_temperature": (
                    self.sampling.audio_temperature
                    if self.sampling.audio_temperature is not None
                    else DEFAULT_AUDIO_TEMPERATURE
                ),
                "audio_top_k": (
                    self.sampling.audio_top_k
                    if self.sampling.audio_top_k is not None
                    else DEFAULT_AUDIO_TOP_K
                ),
                "server_args_overrides": {
                    "max_running_requests": self.lm_request_slots()
                },
            }
        elif stage_name == MIMI_ENCODE_STAGE and self.overlaps_units():
            return {"max_open_sessions": self.max_sessions, "overlaps_units": True}
        elif stage_name == MIMI_ENCODE_STAGE and LISTEN_NODE in self.session_nodes:
            return {
                "max_open_sessions": self.max_sessions,
                "emits_caller_frames": True,
            }
        else:
            return {"max_open_sessions": self.max_sessions}


EntryClass = PersonaPlexPipelineConfig

Variants = {
    "offline": PersonaPlexPipelineConfig,
    "session": PersonaPlexSessionPipelineConfig,
}
