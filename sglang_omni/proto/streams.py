# SPDX-License-Identifier: Apache-2.0
"""Standard stream vocabulary and the ports a Session publishes."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Literal

from sglang_omni.proto.session import OutputChunk, TimedChunk

AUDIO = "audio"
IMAGE = "image"
TEXT = "text"
TRANSCRIPT = "transcript"
CONTROL = "control"
TOOL = "tool"

PCM16 = "pcm16"  # bytes, signed 16-bit little-endian mono at the port's rate
PCM_F32 = "pcm_f32le"  # bytes, float32 little-endian mono at the port's rate
PCM16_STEREO = "pcm16_stereo"  # bytes, interleaved left/right signed 16-bit little-endian at the port's rate
AUDIO_FORMATS = frozenset({PCM16, PCM_F32, PCM16_STEREO})
IMAGE_FRAME = "image_frame"  # bytes, one JPEG or PNG camera frame at its unit's time
PCM16_BYTES_PER_SAMPLE = 2
SESSION_INPUT_SAMPLE_RATE_HZ = 16000
SESSION_UNIT_MS = 200
MAX_HISTORY_CHARS = 64 * 1024
# {"text": str, "language"?: str}, one increment of a reply
TEXT_DELTA = "text_delta"
# {"messages": [{"role", "content"}, ...], "language"?: str, "tool_choice"?: str}
MESSAGES = "messages"
# A snapshot of the conversation before the current utterance has a transcript; it never opens a reply.
HISTORY_PREFIX = "history_prefix"
# {"text": str, "full_text": str, "is_first_output": bool}; an ASR stage's one running text
RUNNING_TEXT = "text"
# {"text": str, "is_final": bool, "language"?: str, "image"?: bytes, "segments"?: [{"speaker": str, "start_ms": float, "end_ms": float, "text": str}, ...]}; a final one may carry its utterance's camera frame; segments are on the session clock
TRANSCRIPT_FORMAT = "transcript"
# {"calls": [{"id": str, "name": str, "arguments": object}, ...], "language"?: str}
TOOL_CALL = "tool_call"
# {"responses": [{"id": str, "name": str, "response": object}, ...]}
TOOL_RESPONSE = "tool_response"
SESSION_CONTROL = "session"  # {"type": <control type>, ...}
SESSION_CONTROL_INTERNAL = (
    "session_internal"  # a control routed between graph nodes, not published
)
SEGMENTATION_MODE = "segmentation.mode"  # set whether speech events gate PCM
# turn_detection.type of a realtime session: speech boundaries end turns, or an end-of-turn model holds a turn across a pause
SERVER_VAD = "server_vad"
SEMANTIC_VAD = "semantic_vad"

COMMIT = "commit"  # the utterance ends here
CONFIGURE = "configure"  # settings change; answered with CONFIGURED
INTERRUPT = "interrupt"  # stop the reply of the chunk's turn, or the open reply
YIELD_OUTPUT = "yield_output"
RESUME_OUTPUT = "resume_output"
REPLY_RETIRED = "reply.retired"
# {"t_ms": float}; the listener heard the interrupted reply up to here
TRUNCATE = "truncate"
SPEECH_STARTED = "speech.started"  # {"t_ms": float}
SPEECH_STOPPED = "speech.stopped"  # {"t_ms": float}
SPEECH_ID = "speech_id"
TENTATIVE_BARGE_IN_SPEECH_IDS = "_omni_tentative_barge_in_speech_ids"
TENTATIVE_BARGE_IN_GROUP_ID = "_omni_tentative_barge_in_group_id"
TENTATIVE_BARGE_IN_GROUP_COMPLETE = "_omni_tentative_barge_in_group_complete"
TENTATIVE_BARGE_IN_REPLY_TURN = "_omni_tentative_barge_in_reply_turn"
TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID = "_omni_tentative_barge_in_origin_group_id"
TENTATIVE_BARGE_IN_INTERNAL_FIELDS = frozenset(
    {
        SPEECH_ID,
        TENTATIVE_BARGE_IN_SPEECH_IDS,
        TENTATIVE_BARGE_IN_GROUP_ID,
        TENTATIVE_BARGE_IN_GROUP_COMPLETE,
        TENTATIVE_BARGE_IN_REPLY_TURN,
        TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID,
    }
)
# {"t_ms": float, "silence_duration_ms": int}, internal: the speech fell silent for the VAD's pause_duration_ms, short of its speech.stopped, which follows after silence_duration_ms of silence unless a mark shortens it
SPEECH_PAUSED = "speech.paused"
# {"t_ms": float}, internal: the speech went on after a speech.paused
SPEECH_RESUMED = "speech.resumed"
# {"t_ms": float, "silence_duration_ms": int}, internal: the utterance up to the speech.paused with this t_ms reads as the user's whole turn, so that pause may end it after silence_duration_ms of silence
PAUSE_COMPLETE = "speech.pause.complete"
# {"text": str, "language"?: str}, internal: the transcript of the utterance up to its speech.paused
EARLY_TRANSCRIPT = "transcript.early"
# internal: the speech went on after the speech.paused whose transcript.early went out, so that text is not the utterance's
EARLY_TRANSCRIPT_WITHDRAWN = "transcript.early.withdrawn"
# {"messages": [...], "language"?: str, "tool_choice"?: str}, internal: the messages chunk the dialog sends if the early transcript is final, so a generator may start it early
PREFETCH = "messages.prefetch"
TURN_QUEUED = "turn.queued"  # an utterance waits for its reply
TURN_STARTED = "turn.started"  # a reply begins
TURN_DONE = "turn.done"  # the reply and its audio are complete
TURN_EMPTY = "turn.empty"  # the utterance carried no words, or its prompt led to no speech; no reply
TURN_INTERRUPTED = "turn.interrupted"  # the reply stopped before its end
# A reply whose generation stopped at the talker's token budget: the talker flags its terminal stream item with this, and the audio owner repeats the flag on the reply's turn.done so the client can report an incomplete response.
REPLY_TRUNCATED = "reply_truncated"
# The error a synthesizer speaking a tool call's text flags on that speech's turn.done, so the model is told instead of the Session failing.
SPEECH_ERROR = "speech_error"
# Beside SPEECH_ERROR: the characters of the speech's text whose sentences the synthesizer had spoken before it failed.
SPOKEN_TEXT_END = "spoken_text_end"
# The speech tool's text field is complete, but the model may still be writing non-spoken arguments.
SPEECH_TEXT_COMPLETE = "speech_text_complete"
CONFIGURED = "configured"  # {"nodes": {name: kind}}
# {"text_end": int, "audio_ms": float}; the reply text's first text_end characters have audio, ending audio_ms after the reply's first sample
REPLY_PROGRESS = "reply.progress"
# A spoken word's reply-relative text and audio interval; paced with the PCM that follows it.
REPLY_WORD_TIMING = "reply.word_timing"
# Diagnostic markers carry host-monotonic time independently of the reply's media clock.
REPLY_TRACE = "reply.trace"
ReplyTraceStage = Literal[
    "llm.start",
    "llm.first_delta",
    "llm.done",
    "speech.span_ready",
    "tts.request",
    "tts.first_pcm",
    "tts.pcm_progress",
    "tts.done",
    "align.start",
    "align.done",
    "tts.emit",
]
# {"audio_ms": float}; an interrupt stopped the reply after audio_ms of its audio reached the client
REPLY_DELIVERED = "reply.delivered"
# {"text_end": int}; after the client's truncate, the history keeps the cut reply's first text_end characters, sent again whenever the cut moves
REPLY_HEARD = "reply.heard"
REPLY_SCREEN = "reply.screen"
# {"language"?: str}; the synthesizer starts the audio of the reply's next sentence, spoken in language when it tags one
REPLY_SENTENCE = "reply.sentence"
# the synthesizer sends no more audio for the turn; a graph that paces that audio holds the turn.done after it until the audio's time has passed
REPLY_SYNTHESIZED = "reply.synthesized"
# Controls between nodes; a graph delivers them to readers and control edges, never to the client.
NODE_CONTROLS = frozenset({REPLY_DELIVERED, REPLY_SENTENCE, REPLY_SYNTHESIZED})
# Reports a node makes on its own output; the client hears a report only from a node whose output no node reads as data, the end of the route that builds it.
REPORT_CONTROLS = frozenset({REPLY_PROGRESS})


def chunk_language(chunk: TimedChunk) -> str | None:
    """The language of the user's speech that a transcript, messages, text delta or tool call chunk carries; None while unknown."""
    return chunk.payload.get("language")


def chunk_style(chunk: TimedChunk) -> str | None:
    """The speaking style a text delta carries, named by the language model's last tag; None before any tag."""
    return chunk.payload.get("style")


def control_type(chunk: TimedChunk | OutputChunk) -> str | None:
    """The control type of a public or internal session control chunk."""
    if (
        chunk.format not in (SESSION_CONTROL, SESSION_CONTROL_INTERNAL)
        or chunk.payload is None
    ):
        return None
    elif isinstance(chunk.payload, dict) and isinstance(chunk.payload.get("type"), str):
        return chunk.payload["type"]
    else:
        raise ValueError(
            f"a session control chunk carries a string type: {chunk!r:.300}"
        )


def is_presentation_chunk(output: OutputChunk) -> bool:
    """Whether a published output carries reply audio or its terminal marker."""
    return (output.kind == "data" and output.format in AUDIO_FORMATS) or (
        control_type(output) == TURN_DONE
    )


def edge_event(chunk: TimedChunk) -> str | None:
    """The event a control edge takes a node's chunk by: the control type of a session control chunk, the format of any other, such as tool_response."""
    if chunk.format in (SESSION_CONTROL, SESSION_CONTROL_INTERNAL):
        return control_type(chunk)
    else:
        return chunk.format


def is_interrupted_reply(chunk: TimedChunk | OutputChunk, turn: int | None) -> bool:
    """A chunk of the interrupted reply other than the controls about the interruption: the interrupt, the turn.interrupted that ends the reply and the reply.delivered that reports its audio."""
    return chunk.turn == turn and control_type(chunk) not in (
        INTERRUPT,
        TURN_INTERRUPTED,
        REPLY_DELIVERED,
    )


def holds_turn_end(
    chunk: TimedChunk | OutputChunk, publishes_audio: bool, is_published: bool
) -> bool:
    """Whether a node's turn.done waits until its published audio reached the client before its readers hear it."""
    return publishes_audio and is_published and control_type(chunk) == TURN_DONE


@dataclass(frozen=True)
class AudioPort:
    format: str
    sample_rate_hz: int


def published_audio_port(ports: Iterable[AudioPort]) -> AudioPort | None:
    """The one port all published audio shares, or None without published audio."""
    distinct = sorted(set(ports), key=lambda port: (port.format, port.sample_rate_hz))
    if len(distinct) > 1:
        raise ValueError(
            "published audio must share one format and rate, got "
            f"{[(port.format, port.sample_rate_hz) for port in distinct]}"
        )
    elif distinct:
        return distinct[0]
    else:
        return None


@dataclass(frozen=True)
class ImagePort:
    format: str


@dataclass(frozen=True)
class PluginPort:
    """A stream of a format neither the framework nor the realtime protocol interprets, such as PluginPort("motion", "smplx_motion", {"fps": 25}); its node stamps the chunks on the Session input timeline, and a client renders the formats it knows by their params."""

    modality: str
    format: str
    # Note (Junnan Li): params hold any JSON value, lists included, so they stay out of the hash; equal ports still have equal params.
    params: dict[str, object] = field(default_factory=dict, hash=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "modality": self.modality,
            "format": self.format,
            "params": dict(self.params),
        }


@dataclass(frozen=True)
class SessionPorts:
    """What a pipeline's Session accepts and produces; input is one audio port and the image ports of the nodes that see; hot_settings are the realtime session fields a CONFIGURE control may change while it is open; turn_detection_types are the turn_detection.type values its nodes implement; skips_screen_blocks says its reply audio never speaks what a reply writes between <screen> and </screen>."""

    input: tuple[AudioPort | ImagePort, ...]
    output: AudioPort | None
    unit_ms: int
    controls: frozenset[str] = frozenset()
    hot_settings: frozenset[str] = frozenset()
    sampling_parameters: tuple[str, ...] = ()
    turn_detection_types: tuple[str, ...] = ()
    skips_screen_blocks: bool = False
    # Note (Junnan Li): Ports of the formats a model package defines and publishes, which the realtime protocol forwards as they are beside its audio.
    plugin_output: tuple[PluginPort, ...] = ()

    def __post_init__(self) -> None:
        audio_ports = [port for port in self.input if isinstance(port, AudioPort)]
        if len(audio_ports) != 1:
            raise ValueError(
                f"a Session takes one audio input port, got {len(audio_ports)}"
            )
        else:
            pass

    @property
    def audio_input(self) -> AudioPort:
        return next(port for port in self.input if isinstance(port, AudioPort))

    @property
    def input_modalities(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                AUDIO if isinstance(port, AudioPort) else IMAGE for port in self.input
            )
        )

    def with_node(self, node: SessionPorts) -> SessionPorts:
        """These ports joined with what another node of the same Session accepts and publishes; the unit stays this one's."""
        if node.audio_input != self.audio_input:
            raise ValueError(
                "the nodes of one Session share its audio input port, got "
                f"{(self.audio_input.format, self.audio_input.sample_rate_hz)} and "
                f"{(node.audio_input.format, node.audio_input.sample_rate_hz)}"
            )
        else:
            pass
        return replace(
            self,
            input=tuple(dict.fromkeys(self.input + node.input)),
            output=published_audio_port(
                port for port in (self.output, node.output) if port is not None
            ),
            controls=self.controls | node.controls,
            hot_settings=self.hot_settings | node.hot_settings,
            sampling_parameters=self.sampling_parameters
            + tuple(
                parameter
                for parameter in node.sampling_parameters
                if parameter not in self.sampling_parameters
            ),
            turn_detection_types=self.turn_detection_types
            + tuple(
                kind
                for kind in node.turn_detection_types
                if kind not in self.turn_detection_types
            ),
            skips_screen_blocks=self.skips_screen_blocks or node.skips_screen_blocks,
        )
