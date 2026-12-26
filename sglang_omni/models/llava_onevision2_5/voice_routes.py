# SPDX-License-Identifier: Apache-2.0
"""The routes between the nodes of a LLaVA-OneVision-2.5 voice session and to its client. Without one of them a conversation stops, or goes on with a part of it missing, and nothing says why."""

from __future__ import annotations

from dataclasses import dataclass

from sglang_omni.models.llava_onevision2_5.voice_config import (
    CANCEL_ANSWER_FORMAT,
    MODEL_EVENT_FORMAT,
    STEP_FORMAT,
)
from sglang_omni.models.streaming_cascade.config import reliable_session_data_route
from sglang_omni.proto.session import GRAPH_INPUT, SessionGraph
from sglang_omni.proto.streams import (
    INTERRUPT,
    PCM16,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    TEXT_DELTA,
    TRANSCRIPT_FORMAT,
)


@dataclass(frozen=True, kw_only=True)
class VoiceNodes:
    """The name of each node of the graph by what it does."""

    detector: str
    recognizer: str
    voice: str
    model: str
    speaker: str


def check_voice_routes(graph: SessionGraph, nodes: VoiceNodes) -> None:
    """What is checked with the components of every cascade is not repeated here, except where another node could take the place of the right one."""
    data_routes = (
        (nodes.detector, GRAPH_INPUT, PCM16),
        (nodes.detector, GRAPH_INPUT, SESSION_CONTROL),
        (nodes.recognizer, nodes.detector, PCM16),
        (nodes.recognizer, nodes.detector, SESSION_CONTROL),
        (nodes.recognizer, nodes.detector, SESSION_CONTROL_INTERNAL),
        # note (Yanchuan): for its end alone, which comes in one order with the controls.
        (nodes.voice, nodes.detector, PCM16),
        (nodes.voice, nodes.detector, SESSION_CONTROL),
        (nodes.voice, nodes.detector, SESSION_CONTROL_INTERNAL),
        (nodes.voice, nodes.recognizer, TRANSCRIPT_FORMAT),
        (nodes.model, nodes.voice, STEP_FORMAT),
        (nodes.speaker, GRAPH_INPUT, SESSION_CONTROL),
        (nodes.speaker, nodes.voice, TEXT_DELTA),
        (nodes.speaker, nodes.voice, SESSION_CONTROL_INTERNAL),
    )
    control_routes = (
        (nodes.voice, GRAPH_INPUT, INTERRUPT, False),
        # note (Yanchuan): without preempt, the cancel waits behind the step that the model is taking.
        (nodes.model, nodes.voice, CANCEL_ANSWER_FORMAT, True),
    )
    publications = (
        (nodes.detector, SESSION_CONTROL),
        (nodes.recognizer, TRANSCRIPT_FORMAT),
        (nodes.voice, TEXT_DELTA),
    )
    # note (Yanchuan): a feedback edge cannot block, so this one is only looked for.
    if nodes.voice in graph.reading_nodes(nodes.model, MODEL_EVENT_FORMAT):
        faults = []
    else:
        faults = [f"node {nodes.voice!r} must read {nodes.model}:{MODEL_EVENT_FORMAT}"]
    faults += [
        *(
            f"node {reader!r} must read {source}:{data_format}, with overflow: block"
            for reader, source, data_format in data_routes
            if not reliable_session_data_route(graph, reader, source, data_format)
        ),
        *(
            f"node {target!r} must take {event} from {source!r} on a control edge{' with preempt: true' if should_preempt else ''}"
            for target, source, event, should_preempt in control_routes
            if not any(
                name == target and (edge.should_preempt or not should_preempt)
                for name, edge in graph.control_targets(source, event)
            )
        ),
        *(
            f"session_publish must send {name}:{data_format} to the client"
            for name, data_format in publications
            if not graph.is_published(name, data_format)
        ),
        *(
            f"session_publish must not send {name}:{SESSION_CONTROL_INTERNAL} to the client"
            for name in graph.publish
            if graph.is_published(name, SESSION_CONTROL_INTERNAL)
        ),
    ]
    if faults:
        raise ValueError("; ".join(faults))
    else:
        pass
