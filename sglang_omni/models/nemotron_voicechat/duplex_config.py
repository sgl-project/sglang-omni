# SPDX-License-Identifier: Apache-2.0
"""Opt-in configuration: offline VoiceChat keeps its existing topology."""

from collections.abc import Mapping, Sequence
from typing import ClassVar

from pydantic import Field, JsonValue, model_validator

from sglang_omni.admission import REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
from sglang_omni.config.schema import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    PlacementConfig,
    SessionControlEdgeConfig,
    SessionDataEdgeConfig,
    SessionNodeConfig,
    StageConfig,
)
from sglang_omni.config.tools import (
    ToolRegistry,
    tool_definitions,
    tool_implementations,
)
from sglang_omni.models.nemotron_voicechat.payload_types import (
    FRAME_FORMAT,
    INPUT_END_FORMAT,
    VOICECHAT_FORMAT,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto.session import GRAPH_INPUT
from sglang_omni.proto.streams import TOOL_CALL, TOOL_RESPONSE
from sglang_omni.utils.cpu import effective_cpu_count

PREFIX = "sglang_omni.models.nemotron_voicechat.duplex_stages"
STAGES = ["perception", "thinker", "talker", "code2wav"]
TOOL_STAGE = "tool"
VOICECHAT_NODE = "voicechat"
DEFAULT_MAX_SESSIONS = 1
CONTEXT_LENGTH = 6144
# On CPU the token caps size the KV pools; a GPU share of host memory leaves the NUMA budget no headroom.
THINKER_MEMORY_FRACTION = None if current_platform.is_cpu() else 0.40
TALKER_MEMORY_FRACTION = None if current_platform.is_cpu() else 0.25
# BF16 weights take longer to read from CPU memory than one 80 ms frame lasts.
THINKER_QUANTIZATION = "w8a8_int8" if current_platform.is_cpu() else None
# Memory bandwidth limits the thinker, so more threads than this add little.
CPU_STAGE_MAX_THREADS = 32
# libgomp stops spinning at barriers once a process has more OpenMP threads than allowed CPUs, which made small operators 40 times slower. An engine runs two OpenMP pools, and two engines may share a node.
CPU_NODE_POOLS = 4


def hand_off(next_stage: str) -> dict[str, str | bool]:
    """A stage that is a Session node of its own ends its route; the graph feeds the next one."""
    return {"terminal": True} if current_platform.is_cpu() else {"next": next_stage}


def stages() -> list[StageConfig]:
    return [
        StageConfig(
            name="perception",
            process="perception",
            gpu=0,
            factory_path=f"{PREFIX}.create_perception",
            **hand_off("thinker"),
        ),
        EngineStageConfig(
            name="thinker",
            process="thinker",
            gpu=0,
            factory_path=f"{PREFIX}.create_thinker",
            factory=FactoryArgs(dtype="bfloat16"),
            engine=EngineArgs(
                mem_fraction_static=THINKER_MEMORY_FRACTION,
                quantization=THINKER_QUANTIZATION,
            ),
            **hand_off("talker"),
        ),
        EngineStageConfig(
            name="talker",
            process="talker",
            gpu=0,
            factory_path=f"{PREFIX}.create_talker",
            factory=FactoryArgs(dtype="bfloat16"),
            engine=EngineArgs(mem_fraction_static=TALKER_MEMORY_FRACTION),
            **hand_off("code2wav"),
        ),
        StageConfig(
            name="code2wav",
            process="codec",
            gpu=0,
            factory_path=f"{PREFIX}.create_codec",
            terminal=True,
        ),
    ]


def require_single_rank(stages: list[StageConfig]) -> None:
    if any(stage.tp_size > 1 for stage in stages):
        raise ValueError("Nemotron VoiceChat supports tp_size=1 only")
    else:
        pass


def compute_thread_defaults(stage_name: str) -> dict[str, str]:
    """OpenMP default for the model stages on CPU."""
    if current_platform.is_cpu() and stage_name in STAGES:
        node_cores = current_platform.get_process_thread_budget()
        cores = effective_cpu_count()
        if node_cores is not None:
            cores = min(cores, node_cores)
        else:
            pass
        return {
            "OMP_NUM_THREADS": str(
                min(max(cores // CPU_NODE_POOLS, 1), CPU_STAGE_MAX_THREADS)
            )
        }
    else:
        return {}


def stage_nodes(
    audio_input: str | SessionDataEdgeConfig,
    thinker_controls: Sequence[SessionControlEdgeConfig] = (),
) -> dict[str, SessionNodeConfig]:
    """One Session node per model stage, so consecutive frames of a conversation overlap across the stages."""
    return {
        "perception": SessionNodeConfig(stages=["perception"], inputs=[audio_input]),
        "thinker": SessionNodeConfig(
            stages=["thinker"], inputs=[f"perception:{FRAME_FORMAT}", *thinker_controls]
        ),
        "talker": SessionNodeConfig(
            stages=["talker"], inputs=[f"thinker:{FRAME_FORMAT}"]
        ),
        "code2wav": SessionNodeConfig(
            stages=["code2wav"],
            inputs=[f"talker:{FRAME_FORMAT}", f"perception:{INPUT_END_FORMAT}"],
        ),
    }


def duplex_session_nodes() -> dict[str, SessionNodeConfig]:
    # The four stages together take longer than one 80 ms frame on CPU; each alone does not.
    return stage_nodes(GRAPH_INPUT) if current_platform.is_cpu() else {}


def duplex_session_publish() -> dict[str, list[str]]:
    return {"code2wav": [VOICECHAT_FORMAT]} if current_platform.is_cpu() else {}


class NemotronVoiceChatDuplexPipelineConfig(PipelineConfig):
    realtime_deployment_factory: ClassVar[str] = (
        "sglang_omni.models.nemotron_voicechat.realtime.deployment"
    )
    is_realtime_only: ClassVar[bool] = True
    model_path: str
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "thinker": EngineStageConfig,
        "talker": EngineStageConfig,
    }
    max_sessions: int = Field(default=DEFAULT_MAX_SESSIONS, ge=1)
    stages: list[StageConfig] = Field(default_factory=stages)
    session_nodes: dict[str, SessionNodeConfig] = Field(
        default_factory=duplex_session_nodes
    )
    session_publish: dict[str, list[str]] = Field(
        default_factory=duplex_session_publish
    )
    placement: PlacementConfig = Field(
        default_factory=lambda: PlacementConfig(
            require_memory_fraction_for_colocation=False
        )
    )

    def model_post_init(self, __context: object = None) -> None:
        super().model_post_init(__context)
        require_single_rank(self.stages)

    def overlaps_frames(self) -> bool:
        """Whether the model stages are separate Session nodes."""
        return "perception" in self.session_nodes

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        return {
            **compute_thread_defaults(stage_name),
            **super().resolved_stage_env_defaults(stage_name),
        }

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, JsonValue]:
        request_slots = (
            self.max_sessions + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
        )
        if stage_name in {"perception", "code2wav"}:
            return {"max_open_sessions": self.max_sessions}
        elif stage_name in {"thinker", "talker"}:
            engine = self.stage_named(stage_name).engine
            server_args_overrides: dict[str, JsonValue] = {
                "max_running_requests": request_slots
            }
            default_memory_fraction = (
                THINKER_MEMORY_FRACTION
                if stage_name == "thinker"
                else TALKER_MEMORY_FRACTION
            )
            if (
                engine.kv_cache_bytes is None
                and engine.max_total_tokens is None
                and engine.mem_fraction_static == default_memory_fraction
            ):
                server_args_overrides["max_total_tokens"] = (
                    request_slots * CONTEXT_LENGTH
                )
            else:
                pass
            return {"server_args_overrides": server_args_overrides}
        else:
            return dict(super().stage_factory_kwargs(stage_name))


def tool_stages() -> list[StageConfig]:
    """The duplex chain with a CPU tool stage configured at deployment time."""
    return [
        *stages(),
        StageConfig(
            name=TOOL_STAGE,
            process=TOOL_STAGE,
            factory_path="sglang_omni.models.tools.session.create_tool_scheduler",
            terminal=True,
        ),
    ]


def tool_session_nodes() -> dict[str, SessionNodeConfig]:
    # note (Junnan Li): A real-time model has no use for frames that waited behind newer ones.
    audio_input = SessionDataEdgeConfig(source=GRAPH_INPUT, overflow="drop_oldest")
    # note (Junnan Li): A response queued behind the user's audio reaches the model late enough that it calls the tool again.
    tool_response = SessionControlEdgeConfig(
        kind="control",
        source=TOOL_STAGE,
        event=TOOL_RESPONSE,
    )
    if current_platform.is_cpu():
        # The thinker calls and listens directly: a few frames spent in the other stages make it speak before the response.
        nodes, caller = stage_nodes(audio_input, [tool_response]), "thinker"
    else:
        nodes = {
            VOICECHAT_NODE: SessionNodeConfig(
                stages=STAGES, inputs=[audio_input, tool_response]
            )
        }
        caller = VOICECHAT_NODE
    return {
        **nodes,
        TOOL_STAGE: SessionNodeConfig(
            stages=[TOOL_STAGE], inputs=[f"{caller}:{TOOL_CALL}"]
        ),
    }


def tool_session_publish() -> dict[str, list[str]]:
    publisher = "code2wav" if current_platform.is_cpu() else VOICECHAT_NODE
    return {publisher: [VOICECHAT_FORMAT]}


class NemotronVoiceChatToolPipelineConfig(NemotronVoiceChatDuplexPipelineConfig):
    """VoiceChat and a tool stage as one Session graph.

    The thinker's function channel writes a call; the codec stage emits it as
    a tool_call chunk, the tool stage answers with a tool_response chunk on a
    control edge, past the queued audio, and the perception stage hands it to
    the thinker's function channel with the next audio frame. On CPU the
    thinker emits the call and takes the response itself.
    """

    stages: list[StageConfig] = Field(default_factory=tool_stages)
    session_nodes: dict[str, SessionNodeConfig] = Field(
        default_factory=tool_session_nodes
    )
    session_publish: dict[str, list[str]] = Field(default_factory=tool_session_publish)

    tools: ToolRegistry = Field(default_factory=dict)
    tool_names: list[str] | None = None

    @model_validator(mode="after")
    def check_tool_registry(self) -> "NemotronVoiceChatToolPipelineConfig":
        for name in self.tools if self.tool_names is None else self.tool_names:
            if name not in self.tools:
                raise ValueError(f"unknown tool {name!r}")
            else:
                pass
        for stage, argument in (("thinker", "tool_definitions"), (TOOL_STAGE, "tools")):
            if argument in self.stage_named(stage).factory.model_dump():
                raise ValueError(
                    f"declare tools in the pipeline tools registry, not {stage}.factory.{argument}"
                )
            else:
                pass
        return self

    def stage_factory_kwargs(self, stage_name: str) -> Mapping[str, object]:
        kwargs = dict(super().stage_factory_kwargs(stage_name))
        if stage_name == "thinker":
            kwargs["tool_definitions"] = tool_definitions(self.tools, self.tool_names)
        elif stage_name == TOOL_STAGE:
            kwargs["tools"] = tool_implementations(self.tools, self.tool_names)
        else:
            pass
        return kwargs
