# SPDX-License-Identifier: Apache-2.0
"""Cascade components expanded into CPU stages of the coordinator Session graph."""

from collections.abc import Mapping
from dataclasses import replace
from typing import ClassVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializeAsAny,
    model_serializer,
    model_validator,
)

from sglang_omni.config.schema import (
    SessionControlEdgeConfig,
    SessionDataEdgeConfig,
    SessionNodeConfig,
    StageConfig,
)
from sglang_omni.config.session_audio import (
    AudioSessionPipelineConfig,
    StageGroup,
    validate_fused_endpoint_graph,
)
from sglang_omni.models.flashhead.node import (
    FLASHHEAD_STAGE,
    FlashHeadStageConfig,
    flashhead_stage,
)
from sglang_omni.models.liveact.node import (
    LIVEACT_STAGE,
    LiveActStageConfig,
    liveact_stage,
)
from sglang_omni.models.musetalk.node import (
    SPEECH_VIDEO_STAGE,
    SpeechVideoStageConfig,
    speech_video_stage,
)
from sglang_omni.models.nemotron3_5_asr.config import (
    Nemotron3_5ASRPipelineConfig,
    Nemotron3_5ASRStageConfig,
)
from sglang_omni.models.speech_video_common.node import ChunkRendererStageConfig
from sglang_omni.models.streaming_cascade.base import ComponentConfig
from sglang_omni.models.streaming_cascade.components import COMPONENTS
from sglang_omni.models.streaming_cascade.dialog import DialogConfig
from sglang_omni.models.streaming_cascade.generators import OpenAIChatGeneratorConfig
from sglang_omni.models.streaming_cascade.synthesizers import (
    OpenAISpeechSynthesizerConfig,
)
from sglang_omni.models.turn_detection.node import TURN_DETECTION_STAGE
from sglang_omni.models.vad.node import VAD_STAGE
from sglang_omni.proto.session import (
    GRAPH_INPUT,
    ControlEdge,
    DataEdge,
    SessionGraph,
    SessionNode,
    TentativeBargeInSources,
    TentativeBargeInSourcesResolver,
    parse_input,
)
from sglang_omni.proto.streams import (
    AUDIO_FORMATS,
    COMMIT,
    CONFIGURE,
    IMAGE_FRAME,
    INTERRUPT,
    MESSAGES,
    PAUSE_COMPLETE,
    PCM16,
    REPLY_DELIVERED,
    REPLY_PROGRESS,
    SEGMENTATION_MODE,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TEXT_DELTA,
    TOOL_CALL,
    TRANSCRIPT_FORMAT,
    TRUNCATE,
    AudioPort,
    ImagePort,
    SessionPorts,
    published_audio_port,
)
from sglang_omni.scheduling.session import NODE_STAGE_MAX_OPEN_SESSIONS

NAME_PATTERN = r"^[a-z][a-z0-9_]*$"
COMPONENT_STAGE_FACTORY_PATH = (
    "sglang_omni.models.streaming_cascade.session.create_scheduler"
)
NODE_FIELDS = frozenset({"name", "inputs"})
INPUT_FORMATS = frozenset({PCM16, IMAGE_FRAME, SESSION_CONTROL})
INSTRUCTIONS_FIELD = "system_prompt"
SAMPLING_FIELDS = {
    "temperature": "temperature",
    "max_new_tokens_per_unit": "max_tokens",
}
# turn_detection belongs to the VAD node of the Session; the cascade takes the key and changes nothing.
# note (ratish): avatar belongs to the Session's talking-head node, which reads it at open; the cascade takes the key and changes nothing.
UPDATE_KEYS = frozenset(
    {"nodes", "instructions", "sampling", "turn_detection", "avatar"}
)


def component_input_formats(source: str, consumes: frozenset[str]) -> frozenset[str]:
    """The formats a component node takes from source when its input names none."""
    # note (wenyao): Frames are opt-in, so only a profile naming input:image_frame makes the session ask the client for a camera.
    return consumes - {IMAGE_FRAME} if source == GRAPH_INPUT else consumes


class CascadeSessionNodeConfig(SessionNodeConfig):
    """One node of the Session graph and the sources it reads.

    A node is a stage route (stages) or a node of a kind the pipeline's
    CPU stage runs, with that kind's options beside kind.
    """

    model_config = ConfigDict(extra="allow")

    stages: list[str] | None = Field(default=None, min_length=1)
    kind: str | None = None
    inputs: list[str | SessionDataEdgeConfig | SessionControlEdgeConfig] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def check_form(self) -> "CascadeSessionNodeConfig":
        if (self.stages is None) == (self.kind is None):
            raise ValueError("a session node names either stages or a kind")
        elif self.kind is None and self.model_extra:
            raise ValueError(
                f"options {sorted(self.model_extra)} belong to a node of a kind"
            )
        else:
            return self

    @property
    def options(self) -> dict[str, object]:
        """The options of the node's kind."""
        return dict(self.model_extra or {})

    @property
    def sources(self) -> frozenset[str]:
        """The nodes, or input, this node reads data or controls from."""
        return frozenset(
            parse_input(entry if isinstance(entry, str) else entry.source)[0]
            for entry in self.inputs
        )


class NodeSettings(BaseModel):
    """One node: {"name", "inputs", "kind", ...options} in JSON."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=NAME_PATTERN)
    inputs: tuple[str | SessionDataEdgeConfig | SessionControlEdgeConfig, ...] = Field(
        min_length=1
    )
    component: SerializeAsAny[ComponentConfig]

    @model_validator(mode="before")
    @classmethod
    def split_options(cls, data: object) -> object:
        if isinstance(data, dict) and "component" not in data:
            options = {k: v for k, v in data.items() if k not in NODE_FIELDS}
            return {
                **{k: v for k, v in data.items() if k in NODE_FIELDS},
                "component": COMPONENTS.parse(options),
            }
        else:
            return data

    @model_serializer
    def flatten(self) -> dict[str, object]:
        return {
            "name": self.name,
            "inputs": [
                entry if isinstance(entry, str) else entry.model_dump()
                for entry in self.inputs
            ],
            **self.component.model_dump(),
        }

    @property
    def data_inputs(self) -> list[str]:
        return [
            entry if isinstance(entry, str) else entry.source
            for entry in self.inputs
            if not isinstance(entry, SessionControlEdgeConfig)
        ]

    @property
    def sources(self) -> frozenset[str]:
        return frozenset(parse_input(entry)[0] for entry in self.data_inputs) | {
            edge.source for edge in self.controls
        }

    def edges(self) -> dict[str, frozenset[str]]:
        """The formats this node takes from each of its sources."""
        edges: dict[str, frozenset[str]] = {}
        for entry in self.data_inputs:
            source, format = parse_input(entry)
            formats = (
                component_input_formats(source, self.consumes)
                if format is None
                else frozenset({format})
            )
            edges[source] = edges.get(source, frozenset()) | (formats & self.consumes)
        return edges

    @property
    def controls(self) -> tuple[ControlEdge, ...]:
        """The control edges this node takes controls on."""
        return tuple(
            entry.edge()
            for entry in self.inputs
            if isinstance(entry, SessionControlEdgeConfig)
        )

    @property
    def consumes(self) -> frozenset[str]:
        return COMPONENTS.kind(self.component.kind).consumes | {
            SESSION_CONTROL,
            SESSION_CONTROL_INTERNAL,
        }

    @property
    def required(self) -> frozenset[str]:
        """Consumed formats one of the inputs must produce."""
        return COMPONENTS.kind(self.component.kind).required_of(self.component)

    @property
    def produces(self) -> frozenset[str]:
        return COMPONENTS.kind(self.component.kind).produces

    @property
    def opens_turns(self) -> bool:
        return COMPONENTS.kind(self.component.kind).opens_turns

    @property
    def ends_turns(self) -> bool:
        return COMPONENTS.kind(self.component.kind).ends_turns

    def has_option(self, name: str) -> bool:
        return name in type(self.component).model_fields


def unusable_inputs(
    node: NodeSettings, produced: dict[str, frozenset[str]]
) -> list[str]:
    """node:format inputs whose source does not produce or node not consume the format."""
    unusable = []
    for entry in node.data_inputs:
        source, format = parse_input(entry)
        if format is not None and (
            format not in node.consumes
            or format not in produced.get(source, frozenset({format}))
        ):
            unusable.append(entry)
        else:
            pass
    return unusable


def reliable_session_data_route(
    graph: SessionGraph, consumer: str, source: str, format: str
) -> bool:
    node = graph.nodes[consumer]
    edges = node.edges()
    accepted_formats = edges.get(source)
    return (
        source in edges
        and (accepted_formats is None or format in accepted_formats)
        and node.bound(source).overflow == "block"
    )


class ComponentGraphConfig(BaseModel):
    """Component options and format validation; execution belongs to SessionGraphRunner."""

    model_config = ConfigDict(extra="forbid")

    nodes: list[NodeSettings] = Field(min_length=1)
    publish: dict[str, list[str]]

    @model_validator(mode="after")
    def check_graph(self) -> "ComponentGraphConfig":
        self.check_names()
        produced = self.produced_formats()
        self.check_inputs(produced)
        self.check_speech_tool(produced)
        self.check_publish(produced)
        self.check_published_audio()
        self.check_turn_roles()
        self.check_progress()
        self.check_delivery()
        self.check_languages()
        return self

    def check_names(self) -> None:
        if GRAPH_INPUT in {node.name for node in self.nodes}:
            raise ValueError(f"{GRAPH_INPUT!r} names the session input, not a node")
        elif not any(GRAPH_INPUT in node.sources for node in self.nodes):
            raise ValueError(f"no node reads {GRAPH_INPUT!r}")
        else:
            pass

    @property
    def sources(self) -> dict[str, frozenset[str]]:
        """Formats read from native stage nodes."""
        names = {node.name for node in self.nodes} | {GRAPH_INPUT}
        sources: dict[str, frozenset[str]] = {}
        for node in self.nodes:
            for entry in node.data_inputs:
                source, format = parse_input(entry)
                if source not in names:
                    sources[source] = sources.get(source, frozenset()) | (
                        node.consumes if format is None else {format}
                    )
                else:
                    pass
        return sources

    def produced_formats(self) -> dict[str, frozenset[str]]:
        """The formats each source emits, the session input and the Session's other nodes among them."""
        return {
            GRAPH_INPUT: INPUT_FORMATS,
            **self.sources,
            **{node.name: node.produces for node in self.nodes},
        }

    def check_inputs(self, produced: dict[str, frozenset[str]]) -> None:
        for node in self.nodes:
            edges = node.edges()
            unusable = unusable_inputs(node, produced)
            offered = frozenset().union(
                *(formats & produced[name] for name, formats in edges.items())
            )
            missing = (
                node.required
                - offered
                - {
                    SESSION_CONTROL,
                    SESSION_CONTROL_INTERNAL,
                }
            )
            if node.name in node.sources:
                raise ValueError(f"node {node.name!r} reads itself")
            elif unusable:
                raise ValueError(f"node {node.name!r} cannot take {unusable}")
            elif missing:
                raise ValueError(
                    f"no input of node {node.name!r} produces {sorted(missing)}"
                )
            else:
                pass

    def check_publish(self, produced: dict[str, frozenset[str]]) -> None:
        names = {node.name for node in self.nodes}
        for name, formats in self.publish.items():
            if name not in names:
                raise ValueError(f"cannot publish unknown node {name!r}")
            elif not set(formats) <= produced[name]:
                raise ValueError(
                    f"node {name!r} does not produce {sorted(set(formats) - produced[name])}"
                )
            else:
                pass

    def check_published_audio(self) -> None:
        published_audio_port(self.published_audio_ports())

    def published_audio_ports(self) -> list[AudioPort]:
        """The format and rate of each audio format a node publishes."""
        ports = []
        for name, formats in self.publish.items():
            rate = COMPONENTS.kind(self.node(name).component.kind).sample_rate_hz
            audio = sorted(AUDIO_FORMATS & set(formats))
            if audio and rate is None:
                raise ValueError(
                    f"published audio node {name!r} must declare its sample rate"
                )
            else:
                ports.extend(AudioPort(format, rate) for format in audio)
        return ports

    def check_turn_roles(self) -> None:
        enders = sorted(
            name
            for name, formats in self.publish.items()
            if SESSION_CONTROL in formats and self.node(name).ends_turns
        )
        silent_openers = sorted(
            node.name
            for node in self.nodes
            if node.opens_turns
            and SESSION_CONTROL not in self.publish.get(node.name, ())
        )
        if not enders and any(node.opens_turns for node in self.nodes):
            raise ValueError("no published node ends turns")
        elif len(enders) > 1:
            raise ValueError(f"turns end twice: {enders} all publish turn.done")
        elif silent_openers:
            raise ValueError(
                f"nodes {silent_openers} open turns and must publish {SESSION_CONTROL!r}"
            )
        else:
            pass

    def check_progress(self) -> None:
        """One source reports a node's reply progress, and a control edge does not divert an event a node reads as data, since an event a control edge takes skips its source's data readers."""
        diverted = {
            (edge.source, edge.event) for node in self.nodes for edge in node.controls
        }
        for node in self.nodes:
            reporters = sorted(
                {edge.source for edge in node.controls if edge.event == REPLY_PROGRESS}
            )
            lost = sorted(
                f"{source}:{event}"
                for source, formats in node.edges().items()
                if SESSION_CONTROL in formats
                for event in COMPONENTS.kind(node.component.kind).reads_events
                if (source, event) in diverted
            )
            if len(reporters) > 1:
                raise ValueError(
                    f"node {node.name!r} takes {REPLY_PROGRESS} from {reporters}; one source reports it"
                )
            elif lost:
                raise ValueError(
                    f"node {node.name!r} reads {lost} as data, but a control edge takes them"
                )
            else:
                pass

    def check_delivery(self) -> None:
        """A node that opens turns answers after a reply it interrupted only once the graph reports the audio of the reply it delivered, which the graph sends when the interrupt reaches, on a control edge, a node that publishes audio, to the readers of that node's session. A graph without audio whose turn opener interrupts no node is exempt."""
        publishes_audio = bool(self.published_audio_ports())
        for node in self.nodes:
            takers = self.interrupt_takers(node.name)
            if (
                node.opens_turns
                and (takers or publishes_audio)
                and not self.delivery_reporters(node.name)
            ):
                raise ValueError(
                    f"node {node.name!r} waits for {REPLY_DELIVERED} after it interrupts a reply: a node that publishes audio must take its {INTERRUPT} on a control edge, and {node.name!r} must read that node's {SESSION_CONTROL}"
                )
            else:
                pass

    def check_speech_tool(self, produced: dict[str, frozenset[str]]) -> None:
        """The model speaks either through the text its generator writes or through the dialog's speech tool, never both, or a reply would be spoken twice or not at all. A generator's tools need a dialog that answers them, since nothing else does."""
        dialogs = [
            node.name for node in self.nodes if isinstance(node.component, DialogConfig)
        ]
        for node in self.nodes:
            edges = node.edges()
            is_speaker = isinstance(node.component, OpenAISpeechSynthesizerConfig)
            reads_text = any(
                TEXT_DELTA in formats & produced[name]
                for name, formats in edges.items()
            )
            reads_calls = any(TOOL_CALL in edges.get(name, ()) for name in dialogs)
            if is_speaker and not reads_text and not reads_calls:
                raise ValueError(
                    f"no input of node {node.name!r} produces {TEXT_DELTA} or {TOOL_CALL}"
                )
            elif is_speaker and reads_text and reads_calls:
                raise ValueError(
                    f"node {node.name!r} reads both {TEXT_DELTA} and {TOOL_CALL}, so a reply would be spoken twice"
                )
            elif isinstance(node.component, OpenAIChatGeneratorConfig):
                self.check_generator_tools(node)
            elif (
                isinstance(node.component, DialogConfig)
                and node.component.speech_tool is not None
                and not any(
                    isinstance(other.component, OpenAISpeechSynthesizerConfig)
                    and TOOL_CALL in other.edges().get(node.name, ())
                    for other in self.nodes
                )
            ):
                raise ValueError(
                    f"node {node.name!r} speaks through {node.component.speech_tool!r}, but no synthesizer reads {node.name}:{TOOL_CALL}"
                )
            else:
                pass

    def check_generator_tools(self, generator: NodeSettings) -> None:
        """Each dialog that prompts a generator must speak through a tool the generator offers, if either has one, and read the generator's calls and the end of each completion."""
        offered = {tool.name for tool in generator.component.tools}
        for dialog in self.nodes:
            if not isinstance(
                dialog.component, DialogConfig
            ) or MESSAGES not in generator.edges().get(dialog.name, ()):
                pass
            elif not offered and dialog.component.speech_tool is not None:
                raise ValueError(
                    f"node {dialog.name!r} speaks through {dialog.component.speech_tool!r}, which node {generator.name!r} does not offer"
                )
            elif not offered:
                pass
            elif dialog.component.speech_tool not in offered:
                raise ValueError(
                    f"node {generator.name!r} offers {sorted(offered)}, but node {dialog.name!r} does not speak through any of them, so nothing would answer a call"
                )
            elif not {TOOL_CALL, SESSION_CONTROL} <= dialog.edges().get(
                generator.name, frozenset()
            ):
                raise ValueError(
                    f"node {dialog.name!r} must read {generator.name}:{TOOL_CALL} and {generator.name}:{SESSION_CONTROL}"
                )
            else:
                pass

    def interrupt_takers(self, name: str) -> list[NodeSettings]:
        """The nodes that take node name's interrupt on a control edge."""
        return [
            other
            for other in self.nodes
            if any(
                edge.source == name and edge.event == INTERRUPT
                for edge in other.controls
            )
        ]

    def delivery_reporters(self, name: str) -> list[str]:
        """The nodes whose reply.delivered reaches node name after it interrupts a reply: each publishes audio, takes that interrupt on a control edge, and is a node whose session name reads."""
        node = self.node(name)
        return [
            other.name
            for other in self.interrupt_takers(name)
            if AUDIO_FORMATS & set(self.publish.get(other.name, ()))
            and SESSION_CONTROL in node.edges().get(other.name, frozenset())
        ]

    def check_languages(self) -> None:
        """A dialog's language is one every speech node with language="auto" takes, since that node may send it as a sentence's language tag and a tag its service does not take fails the session."""
        for dialog in self.nodes:
            for speaker in self.nodes:
                if (
                    isinstance(dialog.component, DialogConfig)
                    and isinstance(speaker.component, OpenAISpeechSynthesizerConfig)
                    and speaker.component.language == "auto"
                    and dialog.component.language
                    and dialog.component.language
                    not in speaker.component.supported_languages
                ):
                    raise ValueError(
                        f"language {dialog.component.language!r} of node {dialog.name!r} is not one of the supported_languages of node {speaker.name!r}: {list(speaker.component.supported_languages)}"
                    )
                else:
                    pass

    def node(self, name: str) -> NodeSettings:
        return next(node for node in self.nodes if node.name == name)

    def supports_tentative_barge_in_contract(
        self,
        reply_owner: str,
        transcript_source: str,
        reply_admission_target: str | None = None,
    ) -> bool:
        """Whether effective component settings retain admitted recovery roles."""
        dialog = self.node(reply_owner)
        if (
            dialog.component.kind != "dialog"
            or self.node(transcript_source).component.kind != "openai_transcription"
        ):
            return False
        else:
            pass
        return self.transcript_sources(reply_owner) == [transcript_source] and (
            reply_admission_target is None
            or self.node(reply_admission_target).component.kind == "openai_speech"
        )

    def transcript_sources(
        self,
        consumer: str,
        edges: Mapping[str, frozenset[str] | None] | None = None,
    ) -> list[str]:
        """The transcript producers accepted by this consumer's declared edges."""
        consumer_edges = self.node(consumer).edges() if edges is None else edges
        produced = self.produced_formats()
        transcript_sources = [
            source
            for source, accepted in consumer_edges.items()
            if (accepted is None or TRANSCRIPT_FORMAT in accepted)
            and TRANSCRIPT_FORMAT in produced.get(source, frozenset())
        ]
        return transcript_sources

    def apply(self, update: Mapping[str, object]) -> "ComponentGraphConfig":
        """Merge a realtime-standard update into these settings.

        instructions, sampling and turn_detection reach every node with
        the matching option. nodes maps a node name to options: an entry
        without kind, or with the current kind, changes only the listed
        options; a different kind replaces the component. Names and inputs
        cannot change.
        """
        unknown = set(update) - UPDATE_KEYS
        explicit = update.get("nodes") or {}
        if unknown:
            raise ValueError(f"unknown cascade settings {sorted(unknown)}")
        elif not isinstance(explicit, dict):
            raise ValueError("nodes must map node names to options")
        else:
            pass
        components = {node.name: node.component.model_dump() for node in self.nodes}
        for name, options in [*self.standard_options(update), *explicit.items()]:
            current = components.get(name)
            if current is None:
                raise ValueError(f"unknown node {name!r}")
            elif not isinstance(options, dict):
                raise ValueError(f"options of node {name!r} must be an object")
            elif "name" in options or "inputs" in options:
                raise ValueError("an update cannot rename or rewire a node")
            elif options.get("kind", current["kind"]) == current["kind"]:
                components[name] = {**current, **options}
            else:
                components[name] = dict(options)
        return ComponentGraphConfig.model_validate(
            {
                **self.model_dump(),
                "nodes": [
                    {
                        "name": s.name,
                        "inputs": s.model_dump()["inputs"],
                        **components[s.name],
                    }
                    for s in self.nodes
                ],
            }
        )

    def apply_session(self, update: Mapping[str, object]) -> "ComponentGraphConfig":
        """Merge a realtime session's update; a session sets only the options a node's component lists in session_fields."""
        explicit = update.get("nodes") or {}
        if not isinstance(explicit, dict):
            raise ValueError("nodes must map node names to options")
        else:
            pass
        kinds = {node.name: node.component.kind for node in self.nodes}
        for name, options in explicit.items():
            if name not in kinds:
                raise ValueError(f"unknown node {name!r}")
            elif not isinstance(options, dict):
                raise ValueError(f"options of node {name!r} must be an object")
            else:
                allowed = COMPONENTS.kind(kinds[name]).config_cls.session_fields
                refused = sorted(set(options) - allowed)
                if refused:
                    raise ValueError(
                        f"a session cannot set {refused} of node {name!r}; it may set {sorted(allowed)}"
                    )
                else:
                    pass
        return self.apply(update)

    def standard_options(
        self, update: Mapping[str, object]
    ) -> list[tuple[str, dict[str, object]]]:
        instructions = update.get("instructions")
        sampling = update.get("sampling") or {}
        turn_detection = update.get("turn_detection") or {}
        if instructions is not None and not isinstance(instructions, str):
            raise ValueError("instructions must be a string")
        elif not isinstance(sampling, dict) or not isinstance(turn_detection, dict):
            raise ValueError("sampling and turn_detection must be objects")
        elif set(sampling) - set(SAMPLING_FIELDS):
            raise ValueError(
                f"unsupported sampling parameters {sorted(set(sampling) - set(SAMPLING_FIELDS))}"
            )
        else:
            pass
        values: dict[str, object] = {
            SAMPLING_FIELDS[key]: value
            for key, value in sampling.items()
            if value is not None
        }
        if instructions is not None:
            values[INSTRUCTIONS_FIELD] = instructions
        else:
            pass
        options = [
            (node.name, {k: v for k, v in values.items() if node.has_option(k)})
            for node in self.nodes
        ]
        return [(name, changed) for name, changed in options if changed]

    def ports(self, unit_ms: int) -> SessionPorts:
        hot_settings = frozenset(
            setting
            for setting, fields in (
                ("instructions", (INSTRUCTIONS_FIELD,)),
                ("sampling", tuple(SAMPLING_FIELDS.values())),
            )
            if any(node.has_option(f) for node in self.nodes for f in fields)
        )
        # Note (ruoyu): A client interrupt travels the control edges from the input, so a graph without one fails the control; the other controls ride with the appended audio.
        if any(
            edge.source == GRAPH_INPUT and edge.event == INTERRUPT
            for node in self.nodes
            for edge in node.controls
        ):
            controls = frozenset({COMMIT, CONFIGURE, INTERRUPT, TRUNCATE})
        else:
            controls = frozenset({COMMIT, CONFIGURE, TRUNCATE})
        speakers = [
            node.component
            for node in self.nodes
            if isinstance(node.component, OpenAISpeechSynthesizerConfig)
            and AUDIO_FORMATS & set(self.publish.get(node.name, ()))
        ]
        audio_input = AudioPort(PCM16, SESSION_INPUT_SAMPLE_RATE_HZ)
        if any(
            IMAGE_FRAME in node.edges().get(GRAPH_INPUT, frozenset())
            for node in self.nodes
        ):
            inputs = (audio_input, ImagePort(IMAGE_FRAME))
        else:
            inputs = (audio_input,)
        return SessionPorts(
            input=inputs,
            output=published_audio_port(self.published_audio_ports()),
            unit_ms=unit_ms,
            controls=controls,
            hot_settings=hot_settings,
            settings_check=self.apply_session,
            sampling_parameters=(
                tuple(SAMPLING_FIELDS) if "sampling" in hot_settings else ()
            ),
            # note (Haoling Pu): only a speaker whose audio is published reaches the user, and one that says the blocks would leave the client hiding words the user hears, so each of them has to skip the blocks.
            skips_screen_blocks=bool(speakers)
            and all(speaker.skip_screen_blocks for speaker in speakers),
        )


NEMOTRON_ASR_MODEL_PATH = "nvidia/nemotron-3.5-asr-streaming-0.6b"


def nemotron_asr_stages() -> list[StageConfig]:
    return [
        Nemotron3_5ASRStageConfig(
            name="asr",
            process="asr",
            gpu=0,
            terminal=True,
            factory_path="sglang_omni.models.nemotron3_5_asr.stages.create_nemotron3_5_asr_executor",
        )
    ]


class StreamingCascadePipelineConfig(AudioSessionPipelineConfig):
    """Declare cascade components and optional native ASR stages as a Session graph."""

    architecture: ClassVar[str] = "StreamingCascadePipeline"
    session_nodes: dict[str, CascadeSessionNodeConfig]
    stage_groups: ClassVar[tuple[StageGroup, ...]] = (
        *AudioSessionPipelineConfig.stage_groups,
        StageGroup(
            nemotron_asr_stages,
            Nemotron3_5ASRPipelineConfig,
            None,
            NEMOTRON_ASR_MODEL_PATH,
        ),
        StageGroup(lambda: [speech_video_stage()], None, None),
        StageGroup(lambda: [flashhead_stage()], None, None),
        StageGroup(lambda: [liveact_stage()], None, None),
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        **AudioSessionPipelineConfig.stage_config_types,
        **Nemotron3_5ASRPipelineConfig.stage_config_types,
        SPEECH_VIDEO_STAGE: SpeechVideoStageConfig,
        FLASHHEAD_STAGE: FlashHeadStageConfig,
        LIVEACT_STAGE: LiveActStageConfig,
    }
    timeout_s: float = Field(default=120, gt=0, allow_inf_nan=False)
    max_sessions: int = Field(default=NODE_STAGE_MAX_OPEN_SESSIONS, ge=1)
    "Sessions that every component node, the VAD node and the turn detection node hold at once; a session beyond them is refused when it opens."

    @model_validator(mode="before")
    @classmethod
    def add_stages(cls, data: object) -> object:
        """Each component gets one CPU stage; native stage routes keep their stages."""
        if (
            not isinstance(data, dict)
            or "stages" in data
            or "session_nodes" not in data
        ):
            return data
        else:
            pass
        nodes = {
            name: CascadeSessionNodeConfig.model_validate(node)
            for name, node in data["session_nodes"].items()
        }
        assembled = super().add_stages(
            {
                **data,
                "session_nodes": {
                    name: {"stages": node.stages, "inputs": node.inputs}
                    for name, node in nodes.items()
                    if node.kind is None
                },
            }
        )
        assembled["session_nodes"] = data["session_nodes"]
        for name, node in nodes.items():
            if node.kind is not None:
                assembled["stages"].append(
                    StageConfig(
                        name=name,
                        process="cascade",
                        terminal=True,
                        factory_path=COMPONENT_STAGE_FACTORY_PATH,
                    )
                )
            else:
                pass
        assembled["entry_stage"] = (
            data.get("entry_stage") or assembled["stages"][0].name
        )
        return assembled

    @model_validator(mode="after")
    def check_graph(self) -> "StreamingCascadePipelineConfig":
        """Fail at load when the declaration is not a Session graph."""
        if any(node.kind is not None for node in self.session_nodes.values()):
            self.component_graph()
        else:
            pass
        graph = self.session_graph()
        validate_fused_endpoint_graph(graph)
        self.check_pause_marks()
        return self

    def session_append_batching_stage_factories(self) -> Mapping[str, str]:
        return {
            node_name: COMPONENT_STAGE_FACTORY_PATH
            for node_name, node in self.session_nodes.items()
            if node.kind is not None and COMPONENTS.kind(node.kind).should_batch_appends
        }

    def check_pause_marks(self) -> None:
        """A recognizer's turn_end_judge ends a turn early only when a control edge takes its speech.pause.complete to the vad node, and that edge carries nothing without the judge, so a profile with one of them fails at load instead of changing nothing."""
        judges = {
            name
            for name, node in self.session_nodes.items()
            if node.options.get("turn_end_judge") is not None
        }
        marked = {
            entry.source
            for node in self.session_nodes.values()
            if node.stages == [VAD_STAGE]
            for entry in node.inputs
            if isinstance(entry, SessionControlEdgeConfig)
            and entry.event == PAUSE_COMPLETE
        }
        if judges != marked:
            raise ValueError(
                f"nodes {sorted(judges)} set turn_end_judge, but the vad node takes {PAUSE_COMPLETE} on a control edge from {sorted(marked)}; each needs the other"
            )
        else:
            pass

    def session_graph(self) -> SessionGraph:
        """Expand component shorthands without adding another router or host node."""
        nodes = {}
        for name, node in self.session_nodes.items():
            inputs = []
            component_kind = COMPONENTS.kind(node.kind) if node.kind else None
            consumes = (
                component_kind.consumes | {SESSION_CONTROL, SESSION_CONTROL_INTERNAL}
                if component_kind is not None
                else None
            )
            for entry in node.inputs:
                if isinstance(entry, SessionControlEdgeConfig):
                    continue
                else:
                    source, format = parse_input(
                        entry if isinstance(entry, str) else entry.source
                    )
                formats = (
                    (format,)
                    if format
                    else (
                        sorted(component_input_formats(source, consumes))
                        if consumes
                        else (None,)
                    )
                )
                for accepted in formats:
                    selected = source if accepted is None else f"{source}:{accepted}"
                    inputs.append(
                        selected
                        if isinstance(entry, str)
                        else DataEdge(
                            selected,
                            entry.capacity,
                            entry.overflow,
                            entry.feedback,
                        )
                    )
            nodes[name] = SessionNode(
                stages=(name,) if node.kind else tuple(node.stages),
                inputs=tuple(inputs),
                should_batch_appends=(
                    component_kind is not None and component_kind.should_batch_appends
                ),
                controls=tuple(
                    entry.edge()
                    for entry in node.inputs
                    if isinstance(entry, SessionControlEdgeConfig)
                ),
            )
        reply_owners = [
            name
            for name, node in self.session_nodes.items()
            if node.kind and COMPONENTS.kind(node.kind).opens_turns
        ]
        reply_owner = (
            reply_owners[0]
            if len(reply_owners) == 1
            and any(
                AUDIO_FORMATS & set(formats)
                for formats in self.session_publish.values()
            )
            else None
        )
        graph = SessionGraph(
            shared_timeline=True,
            nodes=nodes,
            reply_owner=reply_owner,
            publish={
                name: tuple(formats) for name, formats in self.session_publish.items()
            },
            plugin_streams=frozenset(
                (name, port.format) for name, port in self.published_plugin_ports()
            ),
        )
        return replace(
            graph,
            tentative_barge_in_sources=self.tentative_barge_in_sources(graph),
        )

    def tentative_barge_in_sources(
        self, graph: SessionGraph
    ) -> TentativeBargeInSources | None:
        boundary_sources = [
            name
            for name, node in self.session_nodes.items()
            if node.kind is None
            and {VAD_STAGE, TURN_DETECTION_STAGE}.intersection(node.stages or ())
        ]
        dialog_nodes = [
            name for name, node in self.session_nodes.items() if node.kind == "dialog"
        ]
        audio_sources = {
            name
            for name, formats in graph.publish.items()
            if AUDIO_FORMATS.intersection(formats)
        }
        published_formats = {
            format for formats in graph.publish.values() for format in formats
        }
        supported_published_formats = AUDIO_FORMATS | {
            SESSION_CONTROL,
            TEXT_DELTA,
            TRANSCRIPT_FORMAT,
        }
        if (
            len(boundary_sources) != 1
            or len(dialog_nodes) != 1
            or graph.reply_owner != dialog_nodes[0]
            or not audio_sources
            or graph.plugin_streams
            or not published_formats <= supported_published_formats
        ):
            return None
        else:
            pass
        boundary_source = boundary_sources[0]
        dialog = dialog_nodes[0]
        components = self.component_graph()
        transcript_sources = components.transcript_sources(
            dialog, graph.nodes[dialog].edges()
        )
        if len(transcript_sources) != 1:
            return None
        else:
            pass
        transcript_source = transcript_sources[0]
        transcript_node = self.session_nodes.get(transcript_source)
        required_routes = (
            (transcript_source, boundary_source, SESSION_CONTROL),
            (dialog, boundary_source, SESSION_CONTROL),
            (dialog, transcript_source, TRANSCRIPT_FORMAT),
        )
        diverted_events = (
            (boundary_source, SPEECH_STARTED),
            (boundary_source, SPEECH_STOPPED),
            (transcript_source, TRANSCRIPT_FORMAT),
        )
        if (
            transcript_node is None
            or transcript_node.kind != "openai_transcription"
            or any(
                not reliable_session_data_route(graph, consumer, source, format)
                for consumer, source, format in required_routes
            )
            or any(
                graph.control_targets(source, event)
                for source, event in diverted_events
            )
        ):
            return None
        else:
            pass
        if TURN_DETECTION_STAGE in graph.nodes[boundary_source].stages and (
            not reliable_session_data_route(
                graph, transcript_source, boundary_source, SESSION_CONTROL_INTERNAL
            )
            or graph.control_targets(boundary_source, SEGMENTATION_MODE)
        ):
            return None
        else:
            pass
        interrupt_controls = graph.control_targets(dialog, INTERRUPT)
        interrupt_targets = {target for target, _ in interrupt_controls}
        if not audio_sources <= interrupt_targets:
            return None
        else:
            pass
        chat_sources = {
            name
            for name in graph.reading_nodes(dialog, MESSAGES)
            if self.session_nodes[name].kind == "openai_chat"
        }
        speech_targets = set(graph.reading_nodes(dialog, TOOL_CALL))
        for source in chat_sources:
            speech_targets.update(graph.reading_nodes(source, TEXT_DELTA))
        admission_candidates = [
            name
            for name in audio_sources & speech_targets
            if self.session_nodes[name].kind == "openai_speech"
            and sum(target == name for target, _ in interrupt_controls) == 1
        ]
        admission_target = (
            admission_candidates[0] if len(admission_candidates) == 1 else None
        )
        return TentativeBargeInSources(
            boundary_source, transcript_source, admission_target
        )

    def tentative_barge_in_sources_resolver(
        self,
    ) -> TentativeBargeInSourcesResolver:
        return self.resolve_tentative_barge_in_sources

    def resolve_tentative_barge_in_sources(
        self, graph: SessionGraph, params: Mapping[str, object]
    ) -> TentativeBargeInSources | None:
        """Keep recovery enabled only while its effective ASR and reply owner are supported."""
        sources = graph.tentative_barge_in_sources
        reply_owner = graph.reply_owner
        if sources is None or reply_owner is None:
            return None
        else:
            pass
        settings = self.component_graph().apply(params)
        if not settings.supports_tentative_barge_in_contract(
            reply_owner, sources.transcript_source
        ):
            return None
        else:
            pass
        admission_target = sources.reply_admission_target
        if (
            admission_target is not None
            and settings.node(admission_target).component.kind != "openai_speech"
        ):
            return replace(sources, reply_admission_target=None)
        else:
            return sources

    def component_graph(self) -> ComponentGraphConfig:
        """Validate component options, formats and publication at configuration time."""
        components = {
            name: node
            for name, node in self.session_nodes.items()
            if node.kind is not None
        }
        return ComponentGraphConfig.model_validate(
            {
                "nodes": [
                    {
                        "name": name,
                        "inputs": node.inputs,
                        "kind": node.kind,
                        **node.options,
                    }
                    for name, node in components.items()
                ],
                "publish": {
                    name: formats
                    for name, formats in self.session_publish.items()
                    if name in components
                },
            }
        )

    def stage_factory_kwargs(self, stage_name: str) -> Mapping[str, object]:
        node = self.session_nodes.get(stage_name)
        if node is not None and node.kind is not None:
            return {
                "name": stage_name,
                "settings": self.component_graph().model_dump(mode="json"),
                "timeout_s": self.timeout_s,
                "max_open_sessions": self.max_sessions,
            }
        elif stage_name in {VAD_STAGE, TURN_DETECTION_STAGE}:
            return {"max_open_sessions": self.max_sessions}
        elif isinstance(self.stage_named(stage_name), ChunkRendererStageConfig):
            return {
                "max_output_lead_ms": self.max_output_lead_ms,
            }
        else:
            return super().stage_factory_kwargs(stage_name)

    def node_ports(
        self, name: str, node: CascadeSessionNodeConfig
    ) -> SessionPorts | None:
        if node.kind is not None:
            return self.component_graph().ports(self.unit_ms)
        else:
            # note (ratish): A stage that renders a reply's picture is known by its config's type, so a model that adds one changes no branch here.
            stage = self.stage_named(node.stages[0])
            if isinstance(stage, ChunkRendererStageConfig):
                return stage.session_ports()
            else:
                return super().node_ports(name, node)


EntryClass = StreamingCascadePipelineConfig
