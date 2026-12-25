# SPDX-License-Identifier: Apache-2.0
"""Session graphs: node routes joined by format-typed edges inside the coordinator."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import random
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import replace
from multiprocessing.queues import Queue
from pathlib import Path

import pytest
import yaml

from sglang_omni.admission import QueueFullError
from sglang_omni.client import Client
from sglang_omni.config.schema import SessionControlEdgeConfig
from sglang_omni.models.streaming_cascade.base import (
    messages_chunk,
    text_chunk,
    transcript_chunk,
)
from sglang_omni.models.streaming_cascade.config import StreamingCascadePipelineConfig
from sglang_omni.models.streaming_cascade.recognizers import UtteranceRecognizer
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.session_delivery import DeliveryPacer
from sglang_omni.pipeline.session_graph import SessionGraphRunner
from sglang_omni.pipeline.sessions import (
    CoordinatorSessions,
    NodeInbox,
    PendingSessionChunk,
    Session,
    SessionGraphRuntime,
    output_chunk,
)
from sglang_omni.pipeline.tentative_barge_in import TentativeBargeInPolicy
from sglang_omni.pipeline.types import SessionOutputBudgetError
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.messages import CompleteMessage, SubmitMessage
from sglang_omni.proto.session import (
    TENTATIVE_BARGE_IN_METADATA_KEY,
    ControlEdge,
    DataEdge,
    OutputChunk,
    SessionGraph,
    SessionIdentity,
    SessionLimits,
    SessionNode,
    TentativeBargeInSources,
    TentativeBargeInSourcesResolver,
    TimedChunk,
    find_session_operation,
    wire_size,
)
from sglang_omni.proto.streams import (
    AUDIO,
    COMMIT,
    CONFIGURE,
    CONTROL,
    IMAGE,
    IMAGE_FRAME,
    INTERRUPT,
    MESSAGES,
    PCM16,
    REPLY_DELIVERED,
    REPLY_PROGRESS,
    REPLY_RETIRED,
    RESUME_OUTPUT,
    SESSION_CONTROL,
    SPEECH_ID,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TENTATIVE_BARGE_IN_GROUP_COMPLETE,
    TENTATIVE_BARGE_IN_GROUP_ID,
    TENTATIVE_BARGE_IN_INTERNAL_FIELDS,
    TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID,
    TENTATIVE_BARGE_IN_REPLY_TURN,
    TENTATIVE_BARGE_IN_SPEECH_IDS,
    TEXT_DELTA,
    TRANSCRIPT_FORMAT,
    TURN_DONE,
    TURN_EMPTY,
    TURN_INTERRUPTED,
    TURN_QUEUED,
    TURN_STARTED,
    YIELD_OUTPUT,
    control_type,
)
from sglang_omni.scheduling.session import (
    ChunkEmitter,
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from tests.unit_test.fixtures.cascade_fakes import build, drain
from tests.unit_test.fixtures.pipeline_fakes import RecordingCoordinatorControlPlane
from tests.unit_test.fixtures.session_outputs import control_chunk
from tests.unit_test.fixtures.session_pipeline import (
    VAD_FACTORY,
    StageEvent,
    chunk,
    event_log,
    pipeline,
    wait_until,
)

NODES = ["left", "right"]
OUTPUT_TIMEOUT_S = 5
# The client's unit in the hop test, and how long after its append the upstream node emits.
HOP_UNIT_S = 1.0
HOP_EMIT_AFTER_S = 0.1


def chain_graph() -> SessionGraph:
    return SessionGraph(
        nodes={
            "left": SessionNode(stages=("left",), inputs=("input",)),
            "right": SessionNode(stages=("right",), inputs=("left:text",)),
        },
        publish={"right": ("text",)},
    )


async def collect(outputs, count: int) -> list[OutputChunk]:
    return [
        await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S) for _ in range(count)
    ]


def test_graph_declaration_names_its_sources_and_readers():
    graph = chain_graph()
    assert graph.input_nodes() == ("left",)
    assert graph.reading_nodes("left", "text") == ("right",)
    assert graph.reading_nodes("left", "audio") == ()
    assert graph.reading_nodes("input", None) == ("left",)
    assert graph.is_published("right", "text") and not graph.is_published(
        "left", "text"
    )
    graph = control_graph()
    assert graph.control_targets("left", "interrupt") == (
        ("right", ControlEdge("left", "interrupt", should_preempt=True)),
    )
    assert graph.control_targets("input", "interrupt") == (
        ("right", ControlEdge("input", "interrupt")),
    )
    assert graph.control_targets("left", "turn.done") == ()
    assert graph.reading_nodes("left", "session") == ()


def voicechat_tool(
    *responses: str | DataEdge, controls: tuple[ControlEdge, ...] = ()
) -> dict[str, SessionNode]:
    """A chat node and the tool node it calls, answered on responses or controls."""
    return {
        "voicechat": SessionNode(
            ("voicechat",), ("input", *responses), controls=controls
        ),
        "tool": SessionNode(("tool",), ("voicechat:tool_call",)),
    }


def after_a(
    *inputs: str | DataEdge, controls: tuple[ControlEdge, ...] = ()
) -> dict[str, SessionNode]:
    return {
        "a": SessionNode(("a",), ("input",)),
        "b": SessionNode(("b",), inputs, controls=controls),
    }


def test_a_marked_feedback_edge_or_a_control_edge_closes_a_cycle_without_ordering_it():
    feedback = DataEdge("tool:tool_response", overflow="drop_oldest", feedback=True)
    assert SessionGraph(voicechat_tool(feedback), {}).order() == ("voicechat", "tool")
    controlled = voicechat_tool(controls=(ControlEdge("tool", "tool_response"),))
    assert SessionGraph(controlled, {}).order() == ("voicechat", "tool")


@pytest.mark.parametrize(
    ("nodes", "publish", "message"),
    [
        ({"a": SessionNode(("x",), ("b",))}, {}, "unknown inputs"),
        pytest.param(
            {"a": SessionNode(("x", "y"), ("input",), should_batch_appends=True)},
            {},
            "single stage",
            id="multi-stage-batch",
        ),
        (
            {"a": SessionNode(("x",), ("b",)), "b": SessionNode(("y",), ("a",))},
            {},
            "no node reads",
        ),
        ({"a": SessionNode(("x",), ("input",))}, {"b": ("text",)}, "publish"),
        (after_a(controls=(ControlEdge("c", "interrupt"),)), {}, "unknown inputs"),
        (
            after_a(
                "input", DataEdge("a:text", capacity=2), DataEdge("a:audio", capacity=3)
            ),
            {},
            "bounds its edge from 'a' twice",
        ),
        (after_a("input", DataEdge("a", capacity=0)), {}, "capacity of at least 1"),
        (voicechat_tool("tool:tool_response"), {}, "cycle"),
        (
            voicechat_tool(DataEdge("tool:tool_response", feedback=True)),
            {},
            "must not block",
        ),
    ],
)
def test_graph_rejects_a_miswired_declaration(nodes, publish, message):
    with pytest.raises(ValueError, match=message):
        SessionGraph(nodes, publish)


def control_graph() -> SessionGraph:
    return SessionGraph(
        nodes={
            "left": SessionNode(stages=("left",), inputs=("input",)),
            "right": SessionNode(
                stages=("right",),
                inputs=(),
                controls=(
                    ControlEdge("left", "interrupt", should_preempt=True),
                    ControlEdge("input", "interrupt"),
                ),
            ),
        },
        publish={"left": ("session",)},
    )


@pytest.mark.asyncio
async def test_a_control_edge_delivers_the_event_as_a_control_operation(tmp_path):
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = control_graph()
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_control": "interrupt"})
        )
        outputs = coordinator.session_outputs(identity)
        await coordinator.append_session(identity, chunk(0))
        received = await collect(outputs, 1)
        assert [item.kind for item in received] == ["input_done"]
        await wait_until(
            lambda: ("control", "right", f"{identity.id}:right", "interrupt")
            in event_log(events)
        )
        event = TimedChunk("control", 0, 0, 0, {"type": "interrupt"}, "session")
        await coordinator.control_session(identity, event)
        await wait_until(
            lambda: ("control", "right", f"{identity.id}:right", "interrupt")
            in event_log(events)
        )
        with pytest.raises(ValueError, match="control edges"):
            await coordinator.control_session(identity, event, stages=["right"])
        with pytest.raises(ValueError, match="no node takes"):
            await coordinator.control_session(
                identity, TimedChunk("control", 0, 0, 0, {"type": "nudge"}, "session")
            )
        await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)


def test_a_pipeline_declares_its_session_as_one_route_or_one_graph():
    with pytest.raises(ValueError, match="session_route or session_graph"):
        Coordinator(
            "ipc://done",
            "ipc://abort",
            "left",
            session_route=lambda: NODES,
            session_graph=chain_graph(),
        )


@pytest.mark.asyncio
async def test_edge_chunks_reach_their_reader_and_only_published_data_reaches_the_client(
    tmp_path,
):
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = chain_graph()
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_format": "text"})
        )
        outputs = coordinator.session_outputs(identity)
        for seq in range(3):
            await coordinator.append_session(identity, chunk(seq))
        received = await collect(outputs, 6)
        receipts = [item for item in received if item.kind == "input_done"]
        data = [item for item in received if item.kind == "data"]
        assert [item.input_seq for item in receipts] == [0, 1, 2]
        assert [item.seq for item in received] == list(range(6))
        assert all(item.session_identity == identity for item in received)
        assert [item.payload["stage"] for item in data] == ["right"] * 3
        assert [item.payload["input"]["count"] for item in data] == [1, 2, 3]
        assert [item.payload["input"]["stage"] for item in data] == ["left"] * 3
        await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)
        closes = [event[1] for event in event_log(events) if event[0] == "close"]
        assert closes == ["right", "left"]


def test_graph_outputs_count_against_max_output_bytes_until_the_client_takes_them():
    output = OutputChunk(
        SessionIdentity("graph", 1), 0, 0, "text", 0, 0, bytes(400), "text"
    )
    size = wire_size(output.to_dict())
    graph = SessionGraphRuntime(
        session_identity=SessionIdentity("graph", 1),
        graph=chain_graph(),
        nodes={},
        limits=SessionLimits(max_output_bytes=size * 2 - 1),
        inboxes={},
        outputs=asyncio.Queue(),
    )
    sessions = SessionGraphRunner()
    assert sessions.reserve_graph_output(graph, "right", output) == size
    assert graph.output_bytes == size
    with pytest.raises(
        SessionOutputBudgetError, match="node 'right' exceeds max_output_bytes"
    ):
        sessions.reserve_graph_output(graph, "right", output)


@pytest.mark.asyncio
async def test_input_fans_out_to_every_reader_and_input_done_waits_for_all(tmp_path):
    graph = SessionGraph(
        nodes={name: SessionNode(stages=(name,), inputs=("input",)) for name in NODES},
        publish={name: ("text",) for name in NODES},
    )
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = graph
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_format": "text"})
        )
        outputs = coordinator.session_outputs(identity)
        await coordinator.append_session(identity, chunk(0))
        received = await collect(outputs, 3)
        assert sorted(item.kind for item in received) == ["data", "data", "input_done"]
        assert {item.payload["stage"] for item in received if item.kind == "data"} == {
            "left",
            "right",
        }
        appends = [event for event in event_log(events) if event[0] == "append"]
        assert sorted(event[1] for event in appends) == NODES
        with pytest.raises(ValueError, match="contiguous"):
            await coordinator.append_session(identity, chunk(5))
        await coordinator.close_session(identity)
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)
        with pytest.raises(StopAsyncIteration):
            await anext(outputs)


@pytest.mark.asyncio
async def test_camera_frames_reach_only_the_nodes_that_read_them(tmp_path):
    names = ["vad", "seeing", "cascade"]
    graph = SessionGraph(
        nodes={
            "vad": SessionNode(
                stages=("vad",), inputs=("input:pcm16", "input:session")
            ),
            "seeing": SessionNode(
                stages=("seeing",), inputs=("input:pcm16", "input:image_frame")
            ),
            "cascade": SessionNode(stages=("cascade",), inputs=("input:pcm16",)),
        },
        publish={},
    )
    assert graph.reading_nodes("input", IMAGE_FRAME) == ("seeing",)
    async with pipeline(tmp_path, names=names) as (coordinator, events, _):
        coordinator.session_graph = graph
        identity = await coordinator.open_session(OmniRequest(None, {}))
        outputs = coordinator.session_outputs(identity)
        frame = TimedChunk(IMAGE, 0, 0, 0, b"\xff\xd8frame", format=IMAGE_FRAME)
        audio = TimedChunk(AUDIO, 0, 20, 1, b"pcm", format=PCM16)
        await coordinator.append_session(identity, frame)
        await coordinator.append_session(identity, audio)
        received = await collect(outputs, 2)
        assert [(item.kind, item.input_seq) for item in received] == [
            ("input_done", 0),
            ("input_done", 1),
        ]
        appends = [event for event in event_log(events) if event[0] == "append"]
        assert sorted(event[1] for event in appends) == [
            "cascade",
            "seeing",
            "seeing",
            "vad",
        ]
        await coordinator.close_session(identity)


@pytest.mark.asyncio
async def test_failed_node_open_closes_the_nodes_already_open(tmp_path):
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = chain_graph()
        with pytest.raises(RuntimeError, match="open failed"):
            await coordinator.open_session(OmniRequest(None, {"fail_open": "right"}))
        await wait_until(lambda: not coordinator.sessions)
        assert not coordinator.graphs
        log = event_log(events)
        opened = [event[1] for event in log if event[0] == "open"]
        closed = [event[1] for event in log if event[0] == "close"]
        assert "left" not in opened or "left" in closed


@pytest.mark.asyncio
async def test_a_node_that_ends_fails_the_graph_to_its_reader(tmp_path):
    async with pipeline(tmp_path, names=NODES) as (coordinator, _, _):
        coordinator.session_graph = chain_graph()
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_format": "text"})
        )
        outputs = coordinator.session_outputs(identity)
        await coordinator.append_session(identity, chunk(0))
        await collect(outputs, 2)
        await coordinator.close_session(coordinator.graphs[identity.id].nodes["right"])
        with pytest.raises(RuntimeError, match="session ended"):
            await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S)
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)


@pytest.mark.asyncio
async def test_open_without_a_route_follows_the_pipeline_route(tmp_path):
    async with pipeline(tmp_path) as (coordinator, events, _):
        identity = await coordinator.open_session(OmniRequest(None))
        outputs = coordinator.session_outputs(identity)
        await coordinator.append_session(identity, chunk(0))
        received = await collect(outputs, 2)
        assert {item.kind for item in received} == {"data", "input_done"}
        await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions)
        assert [event[1] for event in event_log(events) if event[0] == "open"] == [
            "source",
            "sink",
        ]
    async with pipeline(tmp_path, names=NODES) as (coordinator, _, _):
        with pytest.raises(ValueError, match="declares no Session"):
            await coordinator.open_session(OmniRequest(None))


def vad_graph() -> SessionGraph:
    return SessionGraph(
        nodes={
            "vad": SessionNode(stages=("vad",), inputs=("input",)),
            "right": SessionNode(stages=("right",), inputs=("input", "vad:session")),
        },
        publish={"vad": ("session",)},
    )


def audio(seq: int, payload: bytes, eos: bool = False) -> TimedChunk:
    return TimedChunk("audio", seq * 100, 100, seq, payload, "pcm16", eos=eos)


@pytest.mark.asyncio
async def test_the_vad_node_publishes_speech_boundaries_that_its_readers_also_take(
    tmp_path,
):
    async with pipeline(
        tmp_path, names=["vad", "right"], factories={"vad": VAD_FACTORY}
    ) as (coordinator, events, _):
        coordinator.session_graph = vad_graph()
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_every": 1000})
        )
        outputs = coordinator.session_outputs(identity)
        await coordinator.append_session(identity, audio(0, bytes(3200)))
        await coordinator.append_session(identity, audio(1, b"\x00\x10" * 1600))
        await coordinator.append_session(identity, audio(2, bytes(3200)))
        received = await collect(outputs, 5)
        boundaries = [
            (item.payload["type"], item.payload["t_ms"], item.t_start_ms)
            for item in received
            if item.kind == "data"
        ]
        assert boundaries == [
            ("speech.started", 100, 100),
            ("speech.stopped", 200, 200),
        ]
        assert [item.input_seq for item in received if item.kind == "input_done"] == [
            0,
            1,
            2,
        ]
        appended: list[int] = []

        def right_took_every_chunk() -> bool:
            appended.extend(
                e[3] for e in event_log(events) if e[:2] == ("append", "right")
            )
            return len(appended) >= 5

        await wait_until(right_took_every_chunk)
        assert sorted(appended) == [0, 1, 2, 3, 4]
        await coordinator.close_session(identity)


def hop_graph() -> SessionGraph:
    return SessionGraph(
        nodes={
            "left": SessionNode(stages=("left",), inputs=("input",)),
            "right": SessionNode(stages=("right",), inputs=("input", "left:session")),
        },
        publish={"left": ("session",)},
    )


@pytest.mark.asyncio
async def test_a_chunk_emitted_between_appends_reaches_the_reader_before_the_next_unit(
    tmp_path,
):
    """A node-to-node hop is not quantized to the client's appends: what a node emits after its append completes is forwarded at once."""
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = hop_graph()
        identity = await coordinator.open_session(
            OmniRequest(
                None,
                {"emit_control": "speech.stopped", "emit_after": HOP_EMIT_AFTER_S},
            )
        )
        outputs = coordinator.session_outputs(identity)
        log: list = []

        def right_appends() -> list[int]:
            log.extend(event_log(events))
            return [
                e[3]
                for e in log
                if e[:3] == ("append", "right", f"{identity.id}:right")
            ]

        await coordinator.append_session(identity, chunk(0))
        await wait_until(lambda: 1 in right_appends(), timeout=HOP_UNIT_S)
        received = await collect(outputs, 2)
        assert [(item.kind, item.input_seq) for item in received] == [
            ("input_done", 0),
            ("data", 0),
        ]
        assert received[1].payload == {"type": "speech.stopped"}
        await coordinator.append_session(identity, chunk(1))
        await wait_until(lambda: 2 in right_appends())
        assert right_appends() == [0, 1, 2]
        await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)


@pytest.mark.asyncio
async def test_a_node_merges_the_clocks_of_its_sources(tmp_path):
    """A control from another node may lie before the client's last control; only the client's own input keeps one timeline."""
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = SessionGraph(
            hop_graph().nodes, {"right": ("text",)}
        )
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_control": "speech.started"})
        )
        outputs = coordinator.session_outputs(identity)
        late = TimedChunk("control", 5000, 0, 0, {"type": "configure"}, "session")
        await coordinator.append_session(identity, late)
        await coordinator.append_session(identity, chunk(1))
        received = await collect(outputs, 2)
        assert [item.kind for item in received] == ["input_done", "input_done"]
        await wait_until(
            lambda: ("append", "right", f"{identity.id}:right", 3) in event_log(events)
        )
        with pytest.raises(ValueError, match="moves backwards"):
            await coordinator.append_session(
                identity,
                TimedChunk("control", 10, 0, 2, {"type": "configure"}, "session"),
            )
        await coordinator.close_session(identity)


@pytest.mark.asyncio
async def test_a_node_control_reaches_its_readers_but_never_the_client(tmp_path):
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = SessionGraph(
            nodes={
                "left": SessionNode(stages=("left",), inputs=("input",)),
                "right": SessionNode(stages=("right",), inputs=("left:session",)),
            },
            publish={"left": ("session",)},
        )
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_control": "reply.progress"})
        )
        outputs = coordinator.session_outputs(identity)
        await coordinator.append_session(identity, chunk(0))
        received = await collect(outputs, 1)
        assert [item.kind for item in received] == ["input_done"]
        await wait_until(
            lambda: ("append", "right", f"{identity.id}:right", 0) in event_log(events)
        )
        await coordinator.close_session(identity)
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)


class NodeOutputsRunner(SessionGraphRunner):
    """Graph routing over one node whose outputs are given; node controls are recorded."""

    def __init__(
        self,
        node_outputs: list[OutputChunk],
        tentative_barge_in_sources_resolver: (
            TentativeBargeInSourcesResolver | None
        ) = None,
    ) -> None:
        super().__init__(
            tentative_barge_in_sources_resolver=tentative_barge_in_sources_resolver
        )
        self.node_outputs = node_outputs
        self.controls: list[TimedChunk] = []
        self.control_calls: list[
            tuple[SessionIdentity, TimedChunk, bool, bool, tuple[str, ...]]
        ] = []

    async def session_outputs(self, session_identity):
        for output in self.node_outputs:
            yield output

    async def control_session(
        self,
        session_identity,
        event,
        *,
        stages=None,
        should_preempt=False,
        is_ordered=True,
        preempted_request_ids=(),
    ):
        self.controls.append(event)
        self.control_calls.append(
            (session_identity, event, should_preempt, is_ordered, preempted_request_ids)
        )


def reply_runtime(sessions: SessionGraphRunner) -> SessionGraphRuntime:
    """A graph of one reply node interrupted by the client, with its node session registered."""
    node = SessionIdentity("graph:reply")
    sessions.sessions[node.id] = Session(
        session_identity=node,
        request=OmniRequest(None),
        stages=("reply",),
        bindings={},
        limits=SessionLimits(),
        is_node=True,
    )
    return SessionGraphRuntime(
        session_identity=SessionIdentity("graph"),
        graph=SessionGraph(
            nodes={
                "reply": SessionNode(
                    ("reply",),
                    ("input",),
                    controls=(ControlEdge("input", "interrupt"),),
                )
            },
            publish={"reply": ("text_delta", "session")},
        ),
        nodes={"reply": node},
        limits=SessionLimits(),
        inboxes={"reply": NodeInbox()},
        outputs=asyncio.Queue(),
        client_sequences={"reply": {}},
    )


def reply_output(output_format: str, payload: dict, turn: int) -> OutputChunk:
    modality = "control" if output_format == "session" else "text"
    return OutputChunk(
        SessionIdentity("graph:reply"),
        0,
        0,
        modality,
        0,
        0,
        payload,
        output_format,
        turn=turn,
    )


@pytest.mark.asyncio
async def test_an_interrupted_node_publishes_only_the_end_of_the_interrupted_turn():
    sessions = NodeOutputsRunner(
        [
            reply_output("text_delta", {"text": "stale"}, 1),
            reply_output("session", {"type": "turn.done"}, 1),
            reply_output("session", {"type": "turn.interrupted"}, 1),
            reply_output("text_delta", {"text": "next"}, 2),
        ]
    )
    graph = reply_runtime(sessions)
    interrupt = TimedChunk("control", 0, 0, 0, {"type": "interrupt"}, "session", turn=1)
    await sessions.control_graph(graph, interrupt, None, False)
    assert sessions.controls == [interrupt]
    await sessions.route_graph_outputs(graph, "reply")
    published = []
    while not graph.outputs.empty():
        published.append(graph.outputs.get_nowait()[0])
    assert [(item.payload, item.turn) for item in published] == [
        ({"type": "turn.interrupted"}, 1),
        ({"text": "next"}, 2),
    ]


def bounded_reader_runtime(sessions: SessionGraphRunner) -> SessionGraphRuntime:
    """A reply node whose text_delta a reader takes over an edge holding one chunk, and then an observer the interrupt does not reach; the client's interrupt reaches the reply and the reader, and no forwarder drains either reader."""
    interrupt = ControlEdge("input", "interrupt")
    nodes = {
        "reply": SessionNode(("reply",), ("input",), controls=(interrupt,)),
        "reader": SessionNode(
            ("reader",),
            (DataEdge("reply:text_delta", capacity=1),),
            controls=(interrupt,),
        ),
        "observer": SessionNode(("observer",), ("reply:text_delta",)),
    }
    identities = {name: SessionIdentity(f"graph:{name}") for name in nodes}
    for name, identity in identities.items():
        sessions.sessions[identity.id] = Session(
            session_identity=identity,
            request=OmniRequest(None),
            stages=(name,),
            bindings={},
            limits=SessionLimits(),
            is_node=True,
        )
    return SessionGraphRuntime(
        session_identity=SessionIdentity("graph"),
        graph=SessionGraph(nodes=nodes, publish={"reply": ("text_delta", "session")}),
        nodes=identities,
        limits=SessionLimits(),
        inboxes={name: NodeInbox() for name in nodes},
        outputs=asyncio.Queue(),
        client_sequences={name: {} for name in nodes},
    )


@pytest.mark.asyncio
async def test_a_producer_held_on_a_full_edge_drops_a_turn_interrupted_meanwhile():
    """A chunk that passed the fence and then waited for room on a reader's edge must reach neither the client nor the readers after that one once its turn was interrupted during the wait."""
    sessions = NodeOutputsRunner(
        [
            reply_output("text_delta", {"text": "first"}, 1),
            reply_output("text_delta", {"text": "second"}, 1),
            reply_output("session", {"type": "turn.interrupted"}, 1),
            reply_output("text_delta", {"text": "next"}, 2),
        ]
    )
    graph = bounded_reader_runtime(sessions)
    routing = asyncio.create_task(sessions.route_graph_outputs(graph, "reply"))
    await wait_until(lambda: graph.outputs.qsize() == 1)
    interrupt = TimedChunk("control", 0, 0, 0, {"type": "interrupt"}, "session", turn=1)
    await sessions.control_graph(graph, interrupt, None, False)
    await asyncio.wait_for(routing, OUTPUT_TIMEOUT_S)
    published = []
    while not graph.outputs.empty():
        published.append(graph.outputs.get_nowait()[0])
    assert [(item.payload, item.turn) for item in published] == [
        ({"text": "first"}, 1),
        ({"type": "turn.interrupted"}, 1),
        ({"text": "next"}, 2),
    ]
    assert [
        (chunk.payload, chunk.turn) for _, chunk, _ in graph.inboxes["observer"].queued
    ] == [({"text": "first"}, 1), ({"text": "next"}, 2)]


def timeline_runtime(
    sessions: SessionGraphRunner,
    publish: tuple[str, ...],
    plugin_streams: frozenset[tuple[str, str]],
) -> SessionGraphRuntime:
    """The reply graph with a shared timeline, publishing publish, after 600 ms of input."""
    graph = reply_runtime(sessions)
    graph.graph = replace(
        graph.graph,
        publish={"reply": publish},
        shared_timeline=True,
        plugin_streams=plugin_streams,
    )
    graph.modality_end_ms[AUDIO] = 600.0
    return graph


def media_output(
    modality: str, output_format: str, duration_ms: float, turn: int
) -> OutputChunk:
    return OutputChunk(
        SessionIdentity("graph:reply"),
        0,
        0,
        modality,
        0,
        duration_ms,
        b"media",
        output_format,
        turn=turn,
    )


def published_timeline(graph: SessionGraphRuntime) -> list[tuple[str, float]]:
    """(label, t_start_ms) of every output waiting for the client."""
    timeline = []
    while not graph.outputs.empty():
        output = graph.outputs.get_nowait()[0]
        timeline.append((control_type(output) or output.format, output.t_start_ms))
    return timeline


def stamped_motion(t_start_ms: float, turn: int | None) -> OutputChunk:
    """An 800 ms block of a continuous motion stream its node stamps on the input timeline, with the reply turn it shows or none while it listens."""
    return OutputChunk(
        SessionIdentity("graph:reply"),
        0,
        0,
        "motion",
        t_start_ms,
        800,
        b"pose",
        "stamped_motion",
        turn=turn,
    )


@pytest.mark.asyncio
async def test_a_stream_on_the_input_timeline_keeps_its_stamps_and_moves_no_reply_clock():
    """A plugin stream keeps its node's input-timeline stamps, so a reply's start neither shifts it nor waits for it, and turn.done never waits for it."""

    def audio(turn: int) -> OutputChunk:
        return media_output(AUDIO, PCM16, 100, turn)

    sessions = NodeOutputsRunner(
        [
            stamped_motion(0.0, None),
            stamped_motion(800.0, None),
            reply_output("session", {"type": "turn.started"}, 1),
            audio(1),
            stamped_motion(1600.0, 1),
            audio(1),
            stamped_motion(2400.0, 1),
            reply_output("session", {"type": "turn.done"}, 1),
        ]
    )
    graph = timeline_runtime(
        sessions,
        (PCM16, "stamped_motion", "session"),
        frozenset({("reply", "stamped_motion")}),
    )
    graph.modality_end_ms[AUDIO] = 1000.0
    await sessions.route_graph_outputs(graph, "reply")
    assert published_timeline(graph) == [
        ("stamped_motion", 0.0),
        ("stamped_motion", 800.0),
        ("turn.started", 1000.0),
        (PCM16, 1000.0),
        ("stamped_motion", 1600.0),
        (PCM16, 1100.0),
        ("stamped_motion", 2400.0),
        ("turn.done", 1200.0),
    ]
    graph.modality_end_ms[AUDIO] = 2000.0
    sessions.node_outputs = [
        reply_output("session", {"type": "turn.started"}, 2),
        audio(2),
        stamped_motion(3200.0, 2),
    ]
    await sessions.route_graph_outputs(graph, "reply")
    assert published_timeline(graph) == [
        ("turn.started", 2000.0),
        (PCM16, 2000.0),
        ("stamped_motion", 3200.0),
    ]


@pytest.mark.asyncio
async def test_an_interrupt_drops_the_interrupted_turn_of_a_stream_on_the_input_timeline():
    sessions = NodeOutputsRunner(
        [
            stamped_motion(1600.0, 1),
            reply_output("session", {"type": "turn.interrupted"}, 1),
            stamped_motion(2400.0, None),
        ]
    )
    graph = timeline_runtime(
        sessions,
        ("stamped_motion", "session"),
        frozenset({("reply", "stamped_motion")}),
    )
    interrupt = TimedChunk("control", 0, 0, 0, {"type": "interrupt"}, "session", turn=1)
    await sessions.control_graph(graph, interrupt, None, False)
    await sessions.route_graph_outputs(graph, "reply")
    assert published_timeline(graph) == [
        ("turn.interrupted", 600.0),
        ("stamped_motion", 2400.0),
    ]


def report_runtime(sessions: SessionGraphRunner) -> SessionGraphRuntime:
    """A tts node whose session output the aligner reads, and a dialog that takes the aligner's progress on a control edge; both publish session."""
    nodes = {
        "tts": SessionNode(("tts",), ("input",)),
        "aligner": SessionNode(("aligner",), ("tts:session",)),
        "dialog": SessionNode(
            ("dialog",),
            ("input",),
            controls=(ControlEdge("aligner", "reply.progress"),),
        ),
    }
    identities = {name: SessionIdentity(f"graph:{name}") for name in nodes}
    for name, identity in identities.items():
        sessions.sessions[identity.id] = Session(
            session_identity=identity,
            request=OmniRequest(None),
            stages=(name,),
            bindings={},
            limits=SessionLimits(),
            is_node=True,
        )
    return SessionGraphRuntime(
        session_identity=SessionIdentity("graph"),
        graph=SessionGraph(
            nodes=nodes, publish={"tts": ("session",), "aligner": ("session",)}
        ),
        nodes=identities,
        limits=SessionLimits(),
        inboxes={name: NodeInbox() for name in nodes},
        outputs=asyncio.Queue(),
        client_sequences={name: {} for name in nodes},
    )


@pytest.mark.asyncio
async def test_a_report_reaches_the_client_only_from_a_node_no_node_reads():
    progress = {"type": "reply.progress", "text_end": 4, "audio_ms": 500.0}
    sessions = NodeOutputsRunner(
        [
            reply_output("session", progress, 1),
            reply_output("session", {"type": "turn.started"}, 1),
        ]
    )
    graph = report_runtime(sessions)
    await sessions.route_graph_outputs(graph, "tts")
    assert graph.outputs.get_nowait()[0].payload == {"type": "turn.started"}
    assert graph.outputs.empty()
    assert [chunk.payload for _, chunk, _ in graph.inboxes["aligner"].queued] == [
        progress,
        {"type": "turn.started"},
    ]
    sessions.node_outputs = [reply_output("session", progress, 1)]
    await sessions.route_graph_outputs(graph, "aligner")
    assert [event.payload for event in sessions.controls] == [progress]
    published = graph.outputs.get_nowait()[0]
    assert (published.payload, published.turn) == (progress, 1)
    assert graph.outputs.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "control",
    [{"type": "reply.sentence", "language": "English"}, {"type": "reply.synthesized"}],
    ids=["sentence", "synthesized"],
)
async def test_what_the_synthesizer_tells_other_nodes_reaches_its_readers_but_never_the_client(
    control,
):
    """reply.sentence and reply.synthesized are only for the nodes that read the speech; as ordinary controls the client would get them as events the realtime API does not define."""
    sessions = NodeOutputsRunner(
        [
            reply_output("session", control, 1),
            reply_output("session", {"type": "turn.started"}, 1),
        ]
    )
    graph = report_runtime(sessions)
    await sessions.route_graph_outputs(graph, "tts")
    assert graph.outputs.get_nowait()[0].payload == {"type": "turn.started"}
    assert graph.outputs.empty()
    assert [chunk.payload for _, chunk, _ in graph.inboxes["aligner"].queued] == [
        control,
        {"type": "turn.started"},
    ]


def input_runtime(
    nodes: dict[str, SessionNode], limits: SessionLimits
) -> SessionGraphRuntime:
    """An open graph of nodes whose tasks are not started, so client input stays in their inboxes."""
    return SessionGraphRuntime(
        session_identity=SessionIdentity("graph"),
        graph=SessionGraph(nodes=nodes, publish={}),
        nodes={name: SessionIdentity(f"graph:{name}") for name in nodes},
        limits=limits,
        inboxes={name: NodeInbox() for name in nodes},
        outputs=asyncio.Queue(maxsize=limits.max_output_chunks),
        client_sequences={name: {} for name in nodes},
    )


def test_a_graph_append_keeps_the_input_contract():
    sessions = SessionGraphRunner()
    graph = input_runtime(
        {"reply": SessionNode(("reply",), ("input",))},
        SessionLimits(max_chunk_bytes=256, max_modalities=2),
    )
    with pytest.raises(ValueError, match="max_chunk_bytes"):
        sessions.append_graph(graph, TimedChunk("audio", 0, 20, 0, bytes(512)))
    payload = {"text": "first"}
    sessions.append_graph(graph, TimedChunk("text", 0, 0, 0, payload, "text_delta"))
    payload["text"] = "edited"
    assert graph.inboxes["reply"].queued[0][1].payload == {"text": "first"}
    sessions.append_graph(graph, TimedChunk("audio", 0, 20, 1, b"pcm", eos=True))
    with pytest.raises(ValueError, match="after EOS"):
        sessions.append_graph(graph, TimedChunk("audio", 20, 20, 2, b"pcm"))
    with pytest.raises(ValueError, match="after EOS"):
        sessions.append_graph(graph, TimedChunk("image", 0, 0, 2, b"png"))
    assert graph.next_input == 2


def test_a_drop_oldest_append_that_cannot_confirm_the_dropped_input_changes_nothing():
    sessions = SessionGraphRunner()
    edge = DataEdge("input", capacity=1, overflow="drop_oldest")
    graph = input_runtime(
        {name: SessionNode((name,), (edge,)) for name in NODES},
        SessionLimits(max_output_chunks=1),
    )
    sessions.append_graph(graph, chunk(0))
    graph.outputs.put_nowait(None)
    with pytest.raises(QueueFullError):
        sessions.append_graph(graph, chunk(1))
    assert graph.next_input == 1
    assert graph.pending_input_done == {0: 2}
    assert [[item[2] for item in graph.inboxes[name].queued] for name in NODES] == [
        [0],
        [0],
    ]
    graph.outputs.get_nowait()
    assert sessions.append_graph(graph, chunk(1)) == 1
    confirmed = graph.outputs.get_nowait()[0]
    assert (confirmed.kind, confirmed.input_seq) == ("input_done", 0)
    assert graph.pending_input_done == {1: 2}


def test_an_input_confirmation_that_finds_the_output_queue_full_exhausts_the_output_budget():
    sessions = SessionGraphRunner()
    graph = input_runtime(
        {name: SessionNode((name,), ("input",)) for name in NODES},
        SessionLimits(max_output_chunks=1),
    )
    graph.outputs.put_nowait(None)
    with pytest.raises(SessionOutputBudgetError, match="confirmed input seq 0"):
        sessions.emit_graph_input_done(graph, "left", chunk(0))
    assert graph.next_output == 0


def test_control_edge_does_not_address_internal_stages():
    with pytest.raises(ValueError, match="target_stages"):
        SessionControlEdgeConfig(
            kind="control",
            source="tool",
            event="tool_response",
            target_stages=["perception"],
        )


@pytest.mark.asyncio
async def test_node_control_broadcast_and_late_tool_reply_fence(tmp_path):
    async with pipeline(tmp_path) as (coordinator, events, _):
        coordinator.session_graph = SessionGraph(
            {"model": SessionNode(("source", "sink"), ("input",))}, {}
        )
        identity = await coordinator.open_session(OmniRequest(None))
        graph = coordinator.graphs[identity.id]
        for event, turns in (("interrupt", (41, 42)), ("tool_response", (41, 42, 43))):
            for turn in turns:
                chunk = replace(
                    control_chunk(event, turn=turn),
                    format="session" if event == "interrupt" else event,
                )
                await coordinator.control_edge(
                    graph,
                    "model",
                    ControlEdge("input", event, should_preempt=True),
                    chunk,
                )
        controls = []

        def received_controls():
            controls.extend(
                event for event in event_log(events) if event[0] == "control"
            )
            return len(controls) == 6

        await wait_until(received_controls)
        assert [(event[1], event[3]) for event in controls] == [
            (stage, event)
            for event in ("interrupt", "interrupt", "tool_response")
            for stage in ("source", "sink")
        ]
        await coordinator.close_session(identity)


@pytest.mark.asyncio
async def test_an_interrupt_drops_released_audio_still_waiting_for_the_client():
    identity = SessionIdentity("graph", 1)
    graph = SessionGraphRuntime(
        session_identity=identity,
        graph=SessionGraph(
            nodes={"speaker": SessionNode(stages=("speaker",), inputs=("input",))},
            publish={"speaker": ("pcm16",)},
        ),
        nodes={"speaker": SessionIdentity("graph:speaker", 1)},
        limits=SessionLimits(max_output_chunks=1),
        inboxes={},
        outputs=asyncio.Queue(maxsize=1),
    )
    pacer = DeliveryPacer(250, asyncio.Event())
    graph.pacers["speaker"] = pacer

    def reply(kind: str | None, turn: int) -> OutputChunk:
        if kind is None:
            return OutputChunk(
                identity, 0, 0, "audio", 0, 100, bytes(3200), "pcm16", turn=turn
            )
        else:
            return OutputChunk(
                identity, 0, 0, "control", 0, 0, {"type": kind}, "session", turn=turn
            )

    filler = reply(None, 0)
    graph.outputs.put_nowait((filler, 0, "speaker"))
    pacer.offer(reply("turn.started", 1), 10)
    pacer.offer(reply(None, 1), 3300)
    graph.output_bytes = 3310
    runner = SessionGraphRunner()
    delivery = asyncio.create_task(runner.deliver_paced_outputs(graph, "speaker"))
    await asyncio.sleep(0.05)
    graph.interrupted_turns["speaker"] = {1}
    graph.output_bytes -= pacer.purge(1)
    assert (await graph.outputs.get())[0] is filler
    graph.output_bytes += 3300
    pacer.offer(reply(None, 1), 3300)
    await asyncio.sleep(0.05)
    assert graph.outputs.empty() and graph.output_bytes == 0
    graph.output_bytes += 10
    graph.output_bytes -= pacer.offer(reply("turn.interrupted", 1), 10)
    delivered = (await asyncio.wait_for(graph.outputs.get(), OUTPUT_TIMEOUT_S))[0]
    await asyncio.sleep(0.05)
    delivery.cancel()
    await asyncio.gather(delivery, return_exceptions=True)
    assert delivered.payload == {"type": "turn.interrupted"}
    assert graph.outputs.empty()
    assert graph.output_bytes == 10


@pytest.mark.asyncio
async def test_an_interrupt_tells_the_paced_node_readers_the_audio_it_delivered():
    identity = SessionIdentity("graph", 1)
    graph = SessionGraphRuntime(
        session_identity=identity,
        graph=SessionGraph(
            nodes={
                "speaker": SessionNode(stages=("speaker",), inputs=("input",)),
                "listener": SessionNode(
                    stages=("listener",), inputs=("speaker:session",)
                ),
            },
            publish={"speaker": ("pcm16",)},
        ),
        nodes={
            "speaker": SessionIdentity("graph:speaker", 1),
            "listener": SessionIdentity("graph:listener", 1),
        },
        limits=SessionLimits(),
        inboxes={"speaker": NodeInbox(), "listener": NodeInbox()},
        outputs=asyncio.Queue(),
    )
    pacer = DeliveryPacer(250, asyncio.Event())
    graph.pacers["speaker"] = pacer
    for turn, t_start_ms in ((1, 0), (2, 0), (2, 100)):
        pacer.offer(
            OutputChunk(
                identity,
                0,
                0,
                "audio",
                t_start_ms,
                100,
                bytes(3200),
                "pcm16",
                turn=turn,
            ),
            0,
        )
    runner = SessionGraphRunner()
    delivery = asyncio.create_task(runner.deliver_paced_outputs(graph, "speaker"))
    outputs = runner.graph_outputs(graph)
    await collect(outputs, 2)
    delivery.cancel()
    await asyncio.gather(delivery, return_exceptions=True)
    # Note (Junnan Li): The pacer joins turn 2's two chunks into one; only the latest turn keeps its count.
    assert (pacer.delivered_ms(1), pacer.delivered_ms(2)) == (0, 200)
    await runner.report_delivered(graph, "speaker", 2)
    await runner.report_delivered(graph, "speaker", None)
    [(source, delivered, _)] = graph.inboxes["listener"].queued
    assert source == "speaker" and delivered.turn == 2
    assert delivered.payload == {"type": REPLY_DELIVERED, "audio_ms": 200}
    await outputs.aclose()


@pytest.mark.asyncio
async def test_an_interrupt_naming_a_turn_keeps_the_reply_delivered_its_target_has_not_taken():
    """A dialog interrupted a reply, and a client interrupt of the same turn then dropped the reply.delivered still queued for the dialog with the turn's other chunks, so a dialog waiting for it never answered again."""
    runner = NodeOutputsRunner([])
    nodes = {
        "speaker": SessionNode(
            ("speaker",), ("input",), controls=(ControlEdge("dialog", INTERRUPT),)
        ),
        "dialog": SessionNode(
            ("dialog",),
            ("input", "speaker:session"),
            controls=(ControlEdge("input", INTERRUPT),),
        ),
    }
    identities = {name: SessionIdentity(f"graph:{name}", 1) for name in nodes}
    for name, identity in identities.items():
        runner.sessions[identity.id] = Session(
            session_identity=identity,
            request=OmniRequest(None),
            stages=(name,),
            bindings={},
            limits=SessionLimits(),
            is_node=True,
        )
    graph = SessionGraphRuntime(
        session_identity=SessionIdentity("graph", 1),
        graph=SessionGraph(nodes=nodes, publish={"speaker": ("pcm16", "session")}),
        nodes=identities,
        limits=SessionLimits(),
        inboxes={name: NodeInbox() for name in nodes},
        outputs=asyncio.Queue(),
        pacers={"speaker": DeliveryPacer(250, asyncio.Event())},
        client_sequences={name: {} for name in nodes},
    )
    interrupt = control_chunk(INTERRUPT, turn=1)
    await runner.put_graph_inbox(
        graph, "dialog", "speaker", control_chunk("turn.done", turn=1)
    )
    [(_, edge)] = graph.graph.control_targets("dialog", INTERRUPT)
    await runner.control_edge(graph, "speaker", edge, interrupt)
    await runner.control_graph(graph, interrupt, None, False)
    assert [
        (source, chunk.payload) for source, chunk, _ in graph.inboxes["dialog"].queued
    ] == [("speaker", {"type": REPLY_DELIVERED, "audio_ms": 0.0})]


def speaker_audio(turn: int, t_start_ms: float) -> OutputChunk:
    return OutputChunk(
        SessionIdentity("graph:speaker", 1),
        0,
        0,
        "audio",
        t_start_ms,
        100,
        bytes(3200),
        "pcm16",
        turn=turn,
    )


def paced_speaker_runtime(
    runner: SessionGraphRunner, *, open_index: int = 1, include_listener: bool = True
) -> SessionGraphRuntime:
    """A paced speaker the client interrupts and a listener reads controls from, beside a dialog; both the speaker and the dialog publish, and the speaker's node session is registered."""
    nodes = {
        "speaker": SessionNode(
            ("speaker",), ("input",), controls=(ControlEdge("input", "interrupt"),)
        ),
        "dialog": SessionNode(("dialog",), ("input",)),
    }
    if include_listener:
        nodes["listener"] = SessionNode(("listener",), ("speaker:session",))
    identities = {name: SessionIdentity(f"graph:{name}", open_index) for name in nodes}
    runner.sessions[identities["speaker"].id] = Session(
        session_identity=identities["speaker"],
        request=OmniRequest(None),
        stages=("speaker",),
        bindings={},
        limits=SessionLimits(),
        is_node=True,
    )
    return SessionGraphRuntime(
        session_identity=SessionIdentity("graph", open_index),
        graph=SessionGraph(
            nodes=nodes,
            publish={
                "speaker": ("pcm16", "session"),
                "dialog": ("text_delta", "session"),
            },
        ),
        nodes=identities,
        limits=SessionLimits(),
        inboxes={name: NodeInbox() for name in nodes},
        outputs=asyncio.Queue(),
        pacers={"speaker": DeliveryPacer(250, asyncio.Event())},
        client_sequences={name: {} for name in nodes},
    )


def output_control_runtime(
    runner: SessionGraphRunner,
    *,
    max_output_chunks: int = 4,
    open_index: int = 1,
    include_listener: bool = True,
) -> tuple[SessionGraphRuntime, Session]:
    graph = paced_speaker_runtime(
        runner, open_index=open_index, include_listener=include_listener
    )
    nodes = dict(graph.graph.nodes)
    nodes["speaker"] = replace(
        nodes["speaker"], controls=(ControlEdge("dialog", INTERRUPT),)
    )
    nodes["dialog"] = replace(
        nodes["dialog"], controls=(ControlEdge("input", INTERRUPT),)
    )
    if include_listener:
        nodes["listener"] = replace(
            nodes["listener"], inputs=("speaker:pcm16", "speaker:session")
        )
    graph.graph = replace(graph.graph, nodes=nodes, reply_owner="dialog")
    graph.outputs = asyncio.Queue(maxsize=max_output_chunks)
    runner.graphs[graph.session_identity.id] = graph
    dialog_identity = graph.nodes["dialog"]
    dialog = Session(
        session_identity=dialog_identity,
        request=OmniRequest(None),
        stages=("dialog",),
        bindings={},
        limits=SessionLimits(),
        is_node=True,
    )
    runner.sessions[dialog_identity.id] = dialog
    runner.graph_node_associations[dialog_identity] = (
        graph.session_identity,
        "dialog",
    )
    return graph, dialog


def attach_tentative_barge_in_sources(
    runner: SessionGraphRunner, graph: SessionGraphRuntime
) -> tuple[Session, Session]:
    graph.graph = replace(
        graph.graph,
        tentative_barge_in_sources=TentativeBargeInSources(
            speech_boundary_source="vad", transcript_source="asr"
        ),
    )
    graph.tentative_barge_in_sources = graph.graph.tentative_barge_in_sources
    graph.tentative_barge_in_policy = TentativeBargeInPolicy()
    sources = []
    for name in ("vad", "asr"):
        identity = SessionIdentity(f"{graph.session_identity.id}:{name}")
        session = Session(
            session_identity=identity,
            request=OmniRequest(None),
            stages=(name,),
            bindings={},
            limits=SessionLimits(),
            is_node=True,
        )
        runner.sessions[identity.id] = session
        runner.graph_node_associations[identity] = (graph.session_identity, name)
        sources.append(session)
    return sources[0], sources[1]


@pytest.mark.asyncio
async def test_empty_commit_without_speech_identity_keeps_ordinary_final():
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner)
    _, transcript = attach_tentative_barge_in_sources(runner, graph)

    notifications: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, notifications.append)

    recognizer = build(
        {
            "kind": "openai_transcription",
            "base_url": "http://127.0.0.1:8002/v1",
            "model": "test-model",
        }
    )
    [final] = await drain(recognizer, [control_chunk(COMMIT)])

    assert final.payload == {
        "text": "",
        "is_final": True,
    }

    runner.emit_session_output(
        transcript,
        "ordinary-final",
        0,
        final,
    )

    [accepted] = [output for output, _ in transcript.outputs]
    assert accepted.payload == final.payload
    assert not notifications

    dialog = build({"kind": "dialog"})
    dialog.tentative_barge_in = True
    outputs = await drain(dialog, [output_chunk(accepted)])

    assert [control_type(output) for output in outputs] == [TURN_QUEUED, TURN_EMPTY]


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", "Follow-up"], ids=["empty", "nonempty"])
async def test_commit_race_keeps_ordinary_final_and_resolves_shared_utterance_ids(
    text: str,
) -> None:
    class CapturingRecognizer(UtteranceRecognizer):
        def __init__(self) -> None:
            super().__init__()
            self.utterances: list[bytes] = []

        async def utterance(
            self, audio: AsyncIterator[TimedChunk]
        ) -> AsyncIterator[TimedChunk]:
            captured = bytearray()
            async for chunk in audio:
                if isinstance(chunk.payload, bytes):
                    captured.extend(chunk.payload)
                else:
                    pass
            self.utterances.append(bytes(captured))
            yield transcript_chunk(text, True, "English")

    recognizer = CapturingRecognizer()

    async def inputs() -> AsyncIterator[TimedChunk]:
        yield control_chunk(COMMIT)
        yield control_chunk(SPEECH_STARTED, t_ms=0, **{SPEECH_ID: 1})
        yield TimedChunk(AUDIO, 0, 20, 0, bytes(640), format=PCM16)
        yield control_chunk(SPEECH_STARTED, t_ms=20, **{SPEECH_ID: 2})
        yield TimedChunk(AUDIO, 20, 20, 1, bytes(640), format=PCM16)
        yield control_chunk(SPEECH_STOPPED, t_ms=40)

    recognized: list[TimedChunk] = []
    await recognizer.process(inputs(), recognized.append)
    assert len(recognizer.utterances) == 1
    assert len(recognizer.utterances[0]) == 1280
    assert len(recognized) == 2
    ordinary_final, automatic_final_chunk = recognized
    assert ordinary_final.payload == {"text": "", "is_final": True}
    assert TENTATIVE_BARGE_IN_SPEECH_IDS not in ordinary_final.payload
    assert automatic_final_chunk.payload[TENTATIVE_BARGE_IN_SPEECH_IDS] == [1, 2]
    assert SPEECH_ID not in automatic_final_chunk.payload

    runner = NodeOutputsRunner([])
    graph, dialog_session = output_control_runtime(runner, max_output_chunks=16)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    notifications: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, notifications.append)
    bind_reply(runner, dialog_session, 1)

    dialog = build({"kind": "dialog"})
    dialog.tentative_barge_in = True
    dialog_inputs = [transcript_chunk("Earlier question", True)]
    runner.emit_session_output(transcript, "ordinary-final", 0, ordinary_final)
    assert notifications == []
    dialog_inputs.append(output_chunk(transcript.outputs[-1][0]))
    delayed_boundary_inputs = []
    for speech_id in (1, 2):
        runner.emit_session_output(
            boundary,
            f"speech-start-{speech_id}",
            speech_id,
            control_chunk(
                SPEECH_STARTED,
                t_ms=(speech_id - 1) * 20,
                **{SPEECH_ID: speech_id},
            ),
        )
        delayed_boundary_inputs.append(output_chunk(boundary.outputs[-1][0]))
    runner.emit_session_output(transcript, "automatic-final", 1, automatic_final_chunk)
    dialog_inputs.append(output_chunk(transcript.outputs[-1][0]))
    dialog_inputs.extend(delayed_boundary_inputs)
    dialog_inputs.append(control_chunk(TURN_DONE, turn=1))

    expected_controls = (
        [YIELD_OUTPUT, RESUME_OUTPUT]
        if not text
        else [
            YIELD_OUTPUT,
            INTERRUPT,
        ]
    )
    assert [control_type(event) for event in notifications] == expected_controls
    assert [event.turn for event in notifications] == [1, 1]
    assert graph.tentative_barge_in_policy.current_group is None
    assert graph.held_turn is None
    assert graph.active_reply_turn == (None if text else 1)

    dialog_outputs = await drain(dialog, dialog_inputs)
    assert dialog.last_consumed_automatic_final_id == 2
    assert dialog.unresolved_automatic_groups == set()
    assert dialog.pending_automatic_input is None
    queued_turns = [
        output.turn for output in dialog_outputs if control_type(output) == TURN_QUEUED
    ]
    assert queued_turns == ([1, 2, 3] if text else [1, 2])

    prompt_turns = [
        output.turn for output in dialog_outputs if output.format == MESSAGES
    ]
    assert prompt_turns == ([1, 3] if text else [1])

    empty_turns = [
        output.turn for output in dialog_outputs if control_type(output) == TURN_EMPTY
    ]
    assert empty_turns == [2]

    interrupted_turns = [
        output.turn for output in dialog_outputs if control_type(output) == INTERRUPT
    ]
    assert interrupted_turns == ([1] if text else [])

    expected_user_texts = [f"Earlier question {text}" if text else "Earlier question"]
    assert [
        message.content for message in dialog.messages if message.role == "user"
    ] == expected_user_texts


@pytest.mark.asyncio
async def test_session_open_resolves_opt_in_and_rejects_unsupported_modes(
    monkeypatch: pytest.MonkeyPatch,
):
    profile = (
        Path(__file__).resolve().parents[3]
        / "examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-vivian/launch.yaml"
    )
    config = StreamingCascadePipelineConfig.model_validate(
        yaml.safe_load(profile.read_text())
    )
    runner = NodeOutputsRunner([], config.tentative_barge_in_sources_resolver())
    eligible_graph = config.session_graph()
    static_sources = eligible_graph.tentative_barge_in_sources
    assert static_sources is not None
    assert static_sources.reply_admission_target == "tts"
    opened_requests: dict[str, OmniRequest] = {}
    recovery_only_graph = replace(
        eligible_graph,
        tentative_barge_in_sources=replace(static_sources, reply_admission_target=None),
    )

    async def open_nodes(request, graph, limits, session_id):
        opened_requests[session_id] = request
        return {name: SessionIdentity(f"{session_id}:{name}") for name in graph.nodes}

    monkeypatch.setattr(runner, "open_graph_nodes", open_nodes)
    monkeypatch.setattr(runner, "start_graph_tasks", lambda graph: None)

    cases = (
        ("default", eligible_graph, OmniRequest(None), False, False, None),
        (
            "manual",
            eligible_graph,
            OmniRequest(None, {"turn_detection": None}),
            True,
            False,
            None,
        ),
        (
            "unsupported",
            replace(eligible_graph, tentative_barge_in_sources=None),
            OmniRequest(None),
            True,
            False,
            None,
        ),
        (
            "enabled",
            eligible_graph,
            OmniRequest(None),
            True,
            True,
            static_sources.reply_admission_target,
        ),
        (
            "supported-override",
            eligible_graph,
            OmniRequest(
                None,
                {"nodes": {"asr": {"language": "en"}}},
                {"client_tag": "preserved"},
            ),
            True,
            True,
            static_sources.reply_admission_target,
        ),
        (
            "recovery-without-admission",
            recovery_only_graph,
            OmniRequest(None),
            True,
            True,
            None,
        ),
        (
            "replacement-recognizer",
            eligible_graph,
            OmniRequest(
                None,
                {
                    "nodes": {
                        "asr": {
                            "kind": "streaming_transcription",
                            "base_url": "wss://127.0.0.1:8002",
                            "model": "test-model",
                        }
                    }
                },
            ),
            True,
            False,
            None,
        ),
    )
    for (
        session_id,
        session_graph,
        request,
        opted_in,
        expected,
        admission_target,
    ) in cases:
        identity = await runner.open_graph(
            request,
            graph=session_graph,
            limits=None,
            session_id=session_id,
            tentative_barge_in=opted_in,
        )
        runtime = runner.graphs[identity.id]
        assert (runtime.tentative_barge_in_policy is not None) is expected
        assert (runtime.tentative_barge_in_sources is not None) is expected
        metadata = opened_requests[session_id].metadata
        assert runtime.reply_admission_target == admission_target
        if session_id == "supported-override":
            assert metadata["client_tag"] == "preserved"
        else:
            pass
        if expected:
            expected_context = {
                "reply_owner": "dialog",
                "transcript_source": "asr",
            }
            if admission_target is not None:
                expected_context["reply_admission_target"] = admission_target
            else:
                pass
            assert metadata[TENTATIVE_BARGE_IN_METADATA_KEY] == expected_context
        else:
            assert TENTATIVE_BARGE_IN_METADATA_KEY not in metadata

    with pytest.raises(ValueError, match="unknown cascade settings"):
        await runner.open_graph(
            OmniRequest(None, {"unsupported_setting": True}),
            graph=eligible_graph,
            limits=None,
            session_id="invalid-settings",
            tentative_barge_in=True,
        )


def automatic_final(
    speech_ids: list[int],
    text: str,
    language: str | None = None,
    *,
    image: bytes | None = None,
) -> TimedChunk:
    chunk = transcript_chunk(text, True, language)
    chunk = replace(
        chunk,
        payload={**chunk.payload, TENTATIVE_BARGE_IN_SPEECH_IDS: speech_ids},
    )
    if image is None:
        return chunk
    else:
        return replace(chunk, payload={**chunk.payload, "image": image})


def bind_reply(runner: SessionGraphRunner, dialog: Session, turn: int) -> None:
    runner.emit_session_output(
        dialog,
        "prompt",
        0,
        messages_chunk([], turn),
    )


def leave_graph_open(
    monkeypatch: pytest.MonkeyPatch, runner: SessionGraphRunner
) -> None:
    async def close_graph(graph: SessionGraphRuntime) -> None:
        return None

    monkeypatch.setattr(runner, "close_graph", close_graph)


async def close_output_stream(
    delivery: asyncio.Task[None], outputs: AsyncGenerator[OutputChunk, None]
) -> None:
    delivery.cancel()
    await asyncio.gather(delivery, return_exceptions=True)
    await outputs.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param("stalled_submission", id="submission-deadline"),
        pytest.param("waiting_for_ack", id="shutdown-withheld-ack"),
        pytest.param("acknowledged", id="shutdown-successful-ack"),
    ],
)
async def test_reply_admission_sender_deadline_and_shutdown_cleanup(
    monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """Closing as TTS acknowledges a hold must release the session on Python 3.11."""
    coordinator = Coordinator("inproc://complete", "inproc://abort", "speaker")
    control_plane = RecordingCoordinatorControlPlane()
    coordinator.control_plane = control_plane
    submission_started = asyncio.Event()
    admission_cancelled = asyncio.Event()

    async def submit_to_stage(
        stage: str, endpoint: str, message: SubmitMessage
    ) -> None:
        control_plane.submitted.append((stage, endpoint, message))
        submission_started.set()
        if scenario == "stalled_submission":
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                admission_cancelled.set()
                raise
        else:
            pass

    monkeypatch.setattr(control_plane, "submit_to_stage", submit_to_stage)
    coordinator.register_stage("speaker", "inproc://speaker")

    graph = paced_speaker_runtime(coordinator)
    coordinator.graphs[graph.session_identity.id] = graph
    graph.tentative_barge_in_sources = TentativeBargeInSources(
        "dialog", "dialog", "speaker"
    )
    graph.reply_admission_queue = asyncio.Queue()
    graph.reply_admission_queue.put_nowait(control_chunk(YIELD_OUTPUT, turn=1))
    session = coordinator.sessions[graph.nodes["speaker"].id]
    if scenario == "stalled_submission":
        session.limits = SessionLimits(operation_timeout_s=0.01)
    else:
        pass
    admission_task = coordinator.graph_task(
        graph, "reply admission sender", coordinator.reply_admission_sender(graph)
    )
    graph.reply_admission_task = admission_task
    graph.tasks.append(admission_task)

    await asyncio.wait_for(submission_started.wait(), OUTPUT_TIMEOUT_S)
    message = control_plane.submitted[-1][2]
    admission_request_id = message.request_id
    admission_future = coordinator.completion_futures[admission_request_id]

    if scenario == "acknowledged":
        await coordinator.handle_completion(
            CompleteMessage(
                request_id=admission_request_id,
                from_stage="speaker",
                success=True,
                result={"applied": True},
            )
        )
    else:
        graph.reply_admission_queue.put_nowait(control_chunk(RESUME_OUTPUT, turn=1))

    if scenario == "stalled_submission":
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(admission_task, OUTPUT_TIMEOUT_S)
    else:
        pass

    await asyncio.wait_for(coordinator.close_graph(graph), OUTPUT_TIMEOUT_S)
    assert admission_cancelled.is_set() is (scenario == "stalled_submission")
    assert isinstance(graph.error, TimeoutError) is (scenario == "stalled_submission")
    if scenario == "acknowledged":
        assert admission_future.result() == {"applied": True}
        assert graph.error is None
    else:
        assert admission_task.cancelled() is (scenario == "waiting_for_ack")
        assert admission_future.cancelled()
    assert graph.reply_admission_queue.empty()
    assert admission_task not in graph.tasks
    assert admission_request_id not in coordinator.requests
    assert admission_request_id not in coordinator.completion_futures
    assert coordinator.sessions == {}


def test_transcript_input_confirmation_does_not_read_its_empty_payload():
    """A transcript input receipt has no payload and must skip transcript inspection."""
    runner = SessionGraphRunner()
    session = Session(
        session_identity=SessionIdentity("transcript-input"),
        request=OmniRequest(None),
        stages=(),
        bindings={},
        limits=SessionLimits(),
        is_node=True,
    )

    runner.emit_session_output(
        session,
        "transcript",
        0,
        TimedChunk("text", 0, 0, 0, None, TRANSCRIPT_FORMAT),
        kind="input_done",
    )

    output = session.outputs[-1][0]
    assert output.kind == "input_done" and output.payload is None


@pytest.mark.asyncio
async def test_automatic_speech_is_observed_at_ingress_with_exact_pending_membership():
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    queue = asyncio.Queue()
    graph.reply_admission_queue = queue
    notifications: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, notifications.append)
    bind_reply(runner, dialog, 1)
    dialog_outputs = len(dialog.outputs)

    for seq, speech_id in enumerate((1, 2, 3)):
        runner.emit_session_output(
            boundary,
            "speech-start",
            seq,
            control_chunk(SPEECH_STARTED, **{SPEECH_ID: speech_id}),
        )
    policy = graph.tentative_barge_in_policy
    assert policy.current_group is not None
    group = policy.current_group
    assert group.pending_speech_ids == {1, 2, 3}
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 1)
    ]
    assert queue.qsize() == 1
    assert graph.held_turn == 1

    runner.emit_session_output(transcript, "final", 0, automatic_final([1, 2], ""))
    first_final = transcript.outputs[-1][0]
    assert first_final.payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE] is False
    assert first_final.payload[TENTATIVE_BARGE_IN_SPEECH_IDS] == [1, 2]
    assert SPEECH_ID not in first_final.payload
    assert policy.current_group is group and group.pending_speech_ids == {3}
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 1)
    ]
    assert queue.qsize() == 1
    accepted_finals = len(transcript.outputs)
    runner.emit_session_output(
        transcript, "duplicate-final", 2, automatic_final([1, 2], "")
    )
    assert len(transcript.outputs) == accepted_finals
    assert queue.qsize() == 1

    runner.emit_session_output(transcript, "final", 3, automatic_final([3], ""))
    assert transcript.outputs[-1][0].payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE] is True
    assert policy.current_group is None
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 1),
        (RESUME_OUTPUT, 1),
    ]
    assert queue.qsize() == 2
    assert graph.held_turn is None and graph.active_reply_turn == 1

    for seq, speech_id in enumerate((4, 5), start=4):
        runner.emit_session_output(
            boundary,
            "speech-start",
            seq,
            control_chunk(SPEECH_STARTED, **{SPEECH_ID: speech_id}),
        )
    confirmed_group = policy.current_group
    assert confirmed_group is not None and confirmed_group.pending_speech_ids == {4, 5}
    assert queue.qsize() == 3
    with pytest.raises(RuntimeError, match="does not match pending speech IDs"):
        runner.emit_session_output(
            transcript, "mixed-stale-final", 6, automatic_final([3, 4], "")
        )
    with pytest.raises(RuntimeError, match="does not match pending speech IDs"):
        runner.emit_session_output(
            transcript, "non-prefix-final", 7, automatic_final([5], "")
        )
    assert policy.current_group is confirmed_group
    assert confirmed_group.pending_speech_ids == {4, 5}
    assert policy.latest_final_speech_id == 3
    assert queue.qsize() == 3
    runner.emit_session_output(transcript, "final", 8, automatic_final([4], "yes"))
    assert confirmed_group.pending_speech_ids == {5}
    assert queue.qsize() == 4
    runner.emit_session_output(transcript, "final", 9, automatic_final([5], ""))
    assert policy.current_group is None
    assert queue.qsize() == 4
    admission_events = [queue.get_nowait() for _ in range(queue.qsize())]
    assert [(control_type(event), event.turn) for event in admission_events] == [
        (YIELD_OUTPUT, 1),
        (RESUME_OUTPUT, 1),
        (YIELD_OUTPUT, 1),
        (INTERRUPT, 1),
    ]
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 1),
        (RESUME_OUTPUT, 1),
        (YIELD_OUTPUT, 1),
        (INTERRUPT, 1),
    ]
    assert graph.active_reply_turn is None and graph.held_turn is None
    assert len(dialog.outputs) == dialog_outputs


@pytest.mark.asyncio
async def test_multiple_confirmed_groups_fence_older_reply_until_newer_origin_opens():
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    notifications: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, notifications.append)

    for speech_id in (1, 2):
        runner.emit_session_output(
            boundary,
            f"speech-start-{speech_id}",
            speech_id,
            control_chunk(SPEECH_STARTED, **{SPEECH_ID: speech_id}),
        )
        runner.emit_session_output(
            transcript,
            f"confirmed-final-{speech_id}",
            speech_id,
            automatic_final([speech_id], f"Question {speech_id}"),
        )
    else:
        pass

    runner.emit_session_output(
        dialog, "delayed-older-reply", 3, messages_chunk([], 1, origin_group_id=1)
    )
    assert [(control_type(event), event.turn) for event in notifications] == [
        (INTERRUPT, 1)
    ]

    runner.emit_session_output(
        dialog, "newer-origin-reply", 4, messages_chunk([], 2, origin_group_id=2)
    )
    assert [(control_type(event), event.turn) for event in notifications] == [
        (INTERRUPT, 1)
    ]
    assert graph.active_reply_turn == 2


@pytest.mark.asyncio
async def test_automatic_speech_recovery_metadata_is_isolated_by_owner():
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    nodes = dict(graph.graph.nodes)
    nodes["vad"] = SessionNode(stages=("vad",), inputs=("input",))
    nodes["asr"] = SessionNode(stages=("asr",), inputs=("vad:session",))
    nodes["dialog"] = replace(
        nodes["dialog"],
        inputs=("input", "vad:session", "asr:transcript"),
    )
    nodes["speaker"] = replace(
        nodes["speaker"],
        inputs=("input", "dialog:messages"),
    )
    nodes["listener"] = replace(
        nodes["listener"],
        inputs=("vad:session", "asr:transcript"),
        controls=(ControlEdge("dialog", TURN_STARTED),),
    )
    graph.graph = replace(
        graph.graph,
        nodes=nodes,
        publish={
            **graph.graph.publish,
            "vad": ("session",),
            "asr": ("transcript",),
        },
    )
    graph.nodes["vad"] = boundary.session_identity
    graph.nodes["asr"] = transcript.session_identity
    graph.inboxes["vad"] = NodeInbox()
    graph.inboxes["asr"] = NodeInbox()

    bind_reply(runner, dialog, 7)
    runner.node_outputs = [dialog.outputs[-1][0]]
    await runner.route_graph_outputs(graph, "dialog")
    initial_dialog_outputs = len(dialog.outputs)
    expected_public = {"type": SPEECH_STARTED, "t_ms": 100}
    expected_internal = {
        **expected_public,
        SPEECH_ID: 1,
        TENTATIVE_BARGE_IN_GROUP_ID: 1,
    }

    runner.emit_session_output(
        boundary,
        "speech-start",
        0,
        control_chunk(SPEECH_STARTED, t_ms=100, **{SPEECH_ID: 1}),
    )
    boundary_output = boundary.outputs[-1][0]
    assert boundary_output.payload == expected_internal
    runner.node_outputs = [boundary_output]
    await runner.route_graph_outputs(graph, "vad")
    assert graph.inboxes["asr"].queued[-1][1].payload == expected_internal
    assert graph.inboxes["dialog"].queued[-1][1].payload == expected_internal

    public_boundary, _, _ = graph.outputs.get_nowait()
    assert public_boundary.payload == expected_public
    assert graph.inboxes["listener"].queued[-1][1].payload == expected_public

    image = b"\xff\xd8 recovery frame"
    final = automatic_final([1], "What is the weather", "English", image=image)
    runner.emit_session_output(transcript, "final", 1, final)
    transcript_output = transcript.outputs[-1][0]
    runner.node_outputs = [transcript_output]
    await runner.route_graph_outputs(graph, "asr")
    dialog_final = graph.inboxes["dialog"].queued[-1][1]
    assert dialog_final.payload == {
        "text": "What is the weather",
        "is_final": True,
        "language": "English",
        "image": image,
        TENTATIVE_BARGE_IN_SPEECH_IDS: [1],
        TENTATIVE_BARGE_IN_GROUP_ID: 1,
        TENTATIVE_BARGE_IN_GROUP_COMPLETE: True,
        TENTATIVE_BARGE_IN_REPLY_TURN: 7,
    }

    public_transcript, _, _ = graph.outputs.get_nowait()
    public_transcript_payload = {
        "text": "What is the weather",
        "is_final": True,
        "language": "English",
        "image": image,
    }
    assert public_transcript.payload == public_transcript_payload
    assert graph.inboxes["listener"].queued[-1][1].payload == public_transcript_payload

    automatic_dialog = build({"kind": "dialog"})
    automatic_dialog.tentative_barge_in = True
    outputs = await drain(
        automatic_dialog,
        [
            graph.inboxes["dialog"].queued[0][1],
            dialog_final,
        ],
    )
    queued, started, prompt = outputs
    assert control_type(queued) == TURN_QUEUED
    assert control_type(started) == TURN_STARTED
    assert prompt.format == MESSAGES
    assert queued.payload[TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID] == 1
    assert started.payload[TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID] == 1
    assert prompt.payload[TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID] == 1

    for seq, event in enumerate(outputs, start=initial_dialog_outputs):
        runner.emit_session_output(dialog, f"dialog-{seq}", seq, event)
    else:
        pass

    runner.node_outputs = [
        output for output, _ in list(dialog.outputs)[initial_dialog_outputs:]
    ]
    await runner.route_graph_outputs(graph, "dialog")

    public_outputs = []
    while not graph.outputs.empty():
        public_outputs.append(graph.outputs.get_nowait()[0])
    assert [control_type(output) for output in public_outputs] == [TURN_QUEUED]
    assert all(
        TENTATIVE_BARGE_IN_INTERNAL_FIELDS.isdisjoint(output.payload)
        for output in public_outputs
    )

    [target, delivered, *_] = runner.control_calls[0]
    assert len(runner.control_calls) == 1
    assert target == graph.nodes["listener"]
    assert delivered.turn == started.turn
    assert delivered.payload == {"type": TURN_STARTED}

    expected_prompt = dict(prompt.payload)
    expected_prompt.pop(TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID)
    image_url = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
    assert expected_prompt["messages"][-1]["image_url"] == image_url
    assert graph.inboxes["speaker"].queued[-1][1].payload == expected_prompt
    assert graph.active_reply_origin_group_id == 1
    assert graph.outputs.empty()


@pytest.mark.asyncio
async def test_disabled_recovery_preserves_plugin_speech_id():
    runner = NodeOutputsRunner([])
    graph = timeline_runtime(
        runner,
        ("plugin_event",),
        frozenset({("reply", "plugin_event")}),
    )
    payload = {
        "type": "plugin.event",
        SPEECH_ID: 19,
        "payload": {"value": "kept"},
    }
    runner.node_outputs = [
        OutputChunk(
            SessionIdentity("graph:reply"),
            0,
            0,
            "motion",
            0,
            0,
            payload,
            "plugin_event",
        )
    ]

    await runner.route_graph_outputs(graph, "reply")
    published, _, _ = graph.outputs.get_nowait()
    assert published.payload == payload


FRAME_A = b"\x89PNG frame A"
FRAME_B = b"\xff\xd8 frame B"
FRAME_A_URL = "data:image/png;base64," + base64.b64encode(FRAME_A).decode("ascii")
FRAME_B_URL = "data:image/jpeg;base64," + base64.b64encode(FRAME_B).decode("ascii")


@pytest.mark.parametrize(
    ("first_final", "second_final", "expected_text", "expected_image_url"),
    [
        pytest.param(
            automatic_final([1], "What is the weather", "English"),
            automatic_final([2], "in Paris?", "English"),
            "What is the weather in Paris?",
            None,
            id="audio-only-continuation",
        ),
        pytest.param(
            automatic_final([1], "What is the weather", "English", image=FRAME_A),
            automatic_final([2], "in Paris?", "English", image=FRAME_B),
            "What is the weather in Paris?",
            FRAME_B_URL,
            id="newer-valid-frame",
        ),
        pytest.param(
            automatic_final([1], "What is the weather", "English", image=FRAME_A),
            automatic_final([2], "in Paris?", "English"),
            "What is the weather in Paris?",
            FRAME_A_URL,
            id="no-newer-frame",
        ),
        pytest.param(
            automatic_final([1], "What is the weather", "English", image=FRAME_A),
            automatic_final([2], "  ", "German", image=FRAME_B),
            "What is the weather",
            FRAME_A_URL,
            id="empty-continuation-keeps-language-and-image",
        ),
        pytest.param(
            automatic_final([1], "  ", "English", image=FRAME_A),
            automatic_final([2], "What is the weather?", "English"),
            "What is the weather?",
            None,
            id="empty-first-frame-is-not-adopted",
        ),
    ],
)
def test_tentative_continuation_finals_join_in_speech_order_after_cross_routing(
    first_final: TimedChunk,
    second_final: TimedChunk,
    expected_text: str,
    expected_image_url: str | None,
) -> None:
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    runner.emit_session_output(
        boundary, "start-1", 0, control_chunk(SPEECH_STARTED, **{SPEECH_ID: 1})
    )
    runner.emit_session_output(boundary, "stop-1", 1, control_chunk(SPEECH_STOPPED))
    runner.emit_session_output(
        boundary, "start-2", 2, control_chunk(SPEECH_STARTED, **{SPEECH_ID: 2})
    )
    runner.emit_session_output(transcript, "final-1", 3, first_final)
    runner.emit_session_output(boundary, "stop-2", 4, control_chunk(SPEECH_STOPPED))
    runner.emit_session_output(transcript, "final-2", 5, second_final)

    group_id = boundary.outputs[0][0].payload[TENTATIVE_BARGE_IN_GROUP_ID]
    assert boundary.outputs[2][0].payload[TENTATIVE_BARGE_IN_GROUP_ID] == group_id
    assert transcript.outputs[0][0].payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE] is False
    assert transcript.outputs[1][0].payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE] is True
    dialog_inputs = [
        boundary.outputs[0][0],
        boundary.outputs[1][0],
        transcript.outputs[0][0],
        boundary.outputs[2][0],
        boundary.outputs[3][0],
        transcript.outputs[1][0],
    ]
    automatic_dialog = build({"kind": "dialog"})
    automatic_dialog.tentative_barge_in = True
    prompt_outputs: list[TimedChunk] = []
    automatic_dialog.emit = prompt_outputs.append
    for dialog_input in dialog_inputs[:3]:
        automatic_dialog.handle(output_chunk(dialog_input))
        automatic_dialog.respond_to_waiting()
    assert not any(
        control_type(output) == TURN_QUEUED or output.format == MESSAGES
        for output in prompt_outputs
    )

    for dialog_input in dialog_inputs[3:]:
        automatic_dialog.handle(output_chunk(dialog_input))
        automatic_dialog.respond_to_waiting()
    assert [control_type(output) for output in prompt_outputs].count(TURN_QUEUED) == 1
    message_prompts = [output for output in prompt_outputs if output.format == MESSAGES]
    assert len(message_prompts) == 1
    assert [
        message.content
        for message in automatic_dialog.messages
        if message.role == "user"
    ] == [expected_text]
    assert message_prompts[0].payload["language"] == "English"
    prompt_user = message_prompts[0].payload["messages"][-1]
    if expected_image_url is None:
        assert "image_url" not in prompt_user
    else:
        assert prompt_user["image_url"] == expected_image_url


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed", [False, True], ids=["unresolved", "confirmed"])
async def test_late_reply_activation_rebinds_only_the_older_input(confirmed: bool):
    """An older reply successor must still be yielded or fenced by the later speech group."""
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    notifications: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, notifications.append)

    def reply_messages(turn: int, origin_group_id: int) -> TimedChunk:
        return messages_chunk([], turn, origin_group_id=origin_group_id)

    runner.emit_session_output(
        boundary,
        "start-while-older-input-waits",
        0,
        control_chunk(SPEECH_STARTED, **{SPEECH_ID: 1}),
    )
    runner.emit_session_output(dialog, "reply-one", 1, reply_messages(1, 0))
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 1)
    ]

    runner.emit_session_output(dialog, "stale-reply", 2, reply_messages(0, 1))
    assert graph.active_reply_turn == 1 and graph.active_reply_origin_group_id == 0
    assert len(notifications) == 1

    if confirmed:
        runner.emit_session_output(
            transcript, "confirm-before-successor", 3, automatic_final([1], "later")
        )
        assert notifications[-1].payload["type"] == INTERRUPT
        runner.emit_session_output(
            dialog, "reply-one-interrupted", 4, control_chunk(TURN_INTERRUPTED, turn=1)
        )
    else:
        runner.emit_session_output(
            dialog, "reply-one-retired", 4, control_chunk(REPLY_RETIRED, turn=1)
        )

    runner.emit_session_output(
        dialog,
        "reply-two-for-same-older-input",
        5,
        reply_messages(2, 0),
    )
    expected = INTERRUPT if confirmed else YIELD_OUTPUT
    assert (control_type(notifications[-1]), notifications[-1].turn) == (expected, 2)
    if not confirmed:
        runner.emit_session_output(
            dialog, "explicit-cancel", 6, control_chunk(INTERRUPT, turn=2)
        )
        runner.emit_session_output(
            dialog, "reply-two-interrupted", 7, control_chunk(TURN_INTERRUPTED, turn=2)
        )
        runner.emit_session_output(
            transcript, "empty-final-after-cancel", 8, automatic_final([1], "")
        )
        assert all(
            not (control_type(event) == RESUME_OUTPUT and event.turn == 2)
            for event in notifications
        )
    else:
        runner.emit_session_output(
            dialog, "reply-two-interrupted", 7, control_chunk(TURN_INTERRUPTED, turn=2)
        )

    before_own_reply = len(notifications)
    runner.emit_session_output(dialog, "reply-for-group-b", 8, reply_messages(3, 1))
    assert len(notifications) == before_own_reply
    assert graph.active_reply_turn == 3 and graph.held_turn is None


@pytest.mark.asyncio
async def test_an_incomplete_confirmed_group_fences_a_delayed_older_reply():
    """A nonempty partial must cancel an older reply before its speech group completes."""
    runner = NodeOutputsRunner([])
    graph, dialog_session = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    dialog = build({"kind": "dialog"})
    dialog.tentative_barge_in = True
    dialog_seq = 0

    async def dialog_step(*inputs: TimedChunk) -> list[TimedChunk]:
        nonlocal dialog_seq
        outputs = await drain(dialog, list(inputs))
        for output in outputs:
            runner.emit_session_output(dialog_session, "dialog", dialog_seq, output)
            dialog_seq += 1
        else:
            pass
        return outputs

    await dialog_step(
        transcript_chunk("Earlier question", True),
        text_chunk("An answer in progress.", 1),
    )
    interrupted_prior_reply = await dialog_step(control_chunk(SPEECH_STARTED))
    assert [control_type(output) for output in interrupted_prior_reply] == [
        INTERRUPT,
        TURN_INTERRUPTED,
    ]
    await dialog_step(
        control_chunk(SPEECH_STOPPED),
        transcript_chunk("Older follow-up", True),
    )

    for speech_id in (1, 2):
        runner.emit_session_output(
            boundary,
            f"speech-start-{speech_id}",
            speech_id,
            control_chunk(SPEECH_STARTED, **{SPEECH_ID: speech_id}),
        )
        await dialog_step(output_chunk(boundary.outputs[-1][0]))
    else:
        pass
    runner.emit_session_output(
        transcript, "first-nonempty-final", 0, automatic_final([1], "Later phrase")
    )
    incomplete_final = transcript.outputs[-1][0]
    assert incomplete_final.payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE] is False
    await dialog_step(output_chunk(incomplete_final))

    admitted_older_reply = await dialog_step(
        control_chunk(REPLY_DELIVERED, turn=1, audio_ms=0)
    )
    assert [
        control_type(output)
        for output in admitted_older_reply
        if output.turn == 2 and control_type(output) is not None
    ] == [TURN_STARTED, INTERRUPT, TURN_INTERRUPTED]
    assert 2 in graph.interrupted_output
    assert not any(
        control_type(output) == TURN_QUEUED and output.turn == 3
        for output in admitted_older_reply
    )

    runner.emit_session_output(
        transcript, "empty-continuation-final", 1, automatic_final([2], "")
    )
    complete_final = transcript.outputs[-1][0]
    assert complete_final.payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE] is True
    next_input = await dialog_step(output_chunk(complete_final))
    assert sum(control_type(output) == TURN_QUEUED for output in next_input) == 1
    assert any(control_type(output) == TURN_STARTED for output in next_input)
    assert [
        message.content for message in dialog.messages if message.role == "user"
    ] == ["Earlier question Older follow-up Later phrase"]


@pytest.mark.asyncio
async def test_turn_detection_cannot_change_after_tentative_barge_in_admission():
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner)
    attach_tentative_barge_in_sources(runner, graph)

    with pytest.raises(ValueError, match="turn_detection is admission-only"):
        runner.append_graph(
            graph,
            control_chunk(CONFIGURE, turn_detection={"type": "server_vad"}),
        )

    assert graph.next_input == 0
    assert all(not inbox.queued for inbox in graph.inboxes.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [REPLY_RETIRED, TURN_EMPTY, TURN_INTERRUPTED])
async def test_reply_retirement_releases_only_the_matching_hold(terminal: str) -> None:
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    graph.reply_admission_queue = asyncio.Queue()
    client = Client(runner)
    notifications: list[TimedChunk] = []

    def record_control(event: TimedChunk) -> None:
        if control_type(event) == RESUME_OUTPUT:
            assert graph.active_reply_turn == event.turn
        else:
            pass
        notifications.append(event)

    client.set_output_control_sink(graph.session_identity, record_control)

    bind_reply(runner, dialog, 1)
    assert graph.active_reply_turn == 1
    assert client.apply_runtime_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )
    assert graph.held_turn == 1
    before_retire = len(dialog.outputs)
    runner.emit_session_output(dialog, "prompt", 0, control_chunk(terminal, turn=1))
    assert graph.active_reply_turn is None
    assert graph.held_turn is None and graph.pacers["speaker"].paused_turn is None
    if terminal == REPLY_RETIRED:
        assert len(dialog.outputs) == before_retire
    else:
        pass

    bind_reply(runner, dialog, 2)
    assert client.apply_runtime_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=2)
    )
    runner.emit_session_output(dialog, "prompt", 0, control_chunk(terminal, turn=1))
    assert graph.active_reply_turn == 2 and graph.held_turn == 2
    runner.emit_session_output(dialog, "prompt", 0, control_chunk(terminal, turn=2))
    assert graph.active_reply_turn is None and graph.held_turn is None
    expected_notifications = [YIELD_OUTPUT]
    if terminal != TURN_INTERRUPTED:
        expected_notifications.append(RESUME_OUTPUT)
    else:
        pass
    expected_notifications.append(YIELD_OUTPUT)
    if terminal != TURN_INTERRUPTED:
        expected_notifications.append(RESUME_OUTPUT)
    else:
        pass
    assert [control_type(event) for event in notifications] == expected_notifications
    assert [
        control_type(graph.reply_admission_queue.get_nowait())
        for _ in range(len(expected_notifications))
    ] == expected_notifications
    assert graph.reply_admission_queue.empty()


@pytest.mark.asyncio
async def test_accepted_eos_releases_a_held_reply_and_drains_it_before_input_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner, include_listener=False)
    leave_graph_open(monkeypatch, runner)
    graph.active_reply_turn = 1
    graph.open_turns.add(1)
    notifications: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, notifications.append)

    first = replace(speaker_audio(1, 0), payload=b"A" * 3200)
    second = replace(speaker_audio(1, 100), payload=b"B" * 3200)
    done = reply_output("session", {"type": TURN_DONE}, 1)
    pacer = graph.pacers["speaker"]
    monkeypatch.setattr(pacer, "horizon_ms", lambda now: 1000)
    pacer.offer(first, 10)
    pacer.offer(second, 11)
    pacer.offer(done, 12)
    graph.output_bytes = 33

    delivery = asyncio.create_task(runner.deliver_paced_outputs(graph, "speaker"))
    outputs = runner.graph_outputs(graph)
    try:
        await wait_until(
            lambda: graph.outputs.qsize() == 2 and "speaker" in graph.pending_terminals
        )
        terminal = graph.pending_terminals["speaker"][1]
        assert not terminal.done()
        assert runner.apply_output_control(
            graph.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
        )
        assert graph.held_turn == 1 and pacer.paused_turn == 1
        retained_audio, retained_done = [
            output for output, _, _ in graph.retained_outputs
        ]
        assert retained_audio.turn == 1
        assert retained_audio.payload == first.payload + second.payload
        assert retained_audio.duration_ms == 200
        assert control_type(retained_done) == TURN_DONE and retained_done.turn == 1

        eos = chunk(0, eos=True)
        assert runner.append_graph(graph, eos) == 0
        assert graph.end_input == eos
        assert graph.held_turn is None and pacer.paused_turn is None
        assert pacer.is_input_ended
        assert [(control_type(event), event.turn) for event in notifications] == [
            (YIELD_OUTPUT, 1),
            (RESUME_OUTPUT, 1),
        ]
        assert not runner.apply_output_control(
            graph.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
        )

        # This fixture isolates the graph boundary, so it confirms each node input directly.
        for name in ("speaker", "dialog"):
            source, queued, _ = graph.inboxes[name].queued.popleft()
            assert source == "input" and queued == eos
            graph.inboxes[name].counts[source] -= 1
            runner.confirm_graph_input(graph, name, queued)

        handed = await collect(outputs, 2)
        assert handed[0].payload == first.payload + second.payload
        assert handed[0].duration_ms == 200
        assert handed[0].turn == 1
        assert control_type(handed[1]) == TURN_DONE
        assert handed[1].turn == 1
        assert terminal.result()
        assert graph.active_reply_turn is None
        assert graph.drain_task is not None
        await asyncio.wait_for(graph.drain_task, graph.limits.operation_timeout_s)
        input_done = await anext(outputs)
        assert input_done.kind == "input_done" and input_done.eos
        assert graph.error is None
    finally:
        await close_output_stream(delivery, outputs)


@pytest.mark.asyncio
async def test_eos_does_not_resume_a_reply_already_interrupted() -> None:
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner, include_listener=False)
    graph.active_reply_turn = 1
    graph.open_turns.add(1)
    notifications: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, notifications.append)
    assert runner.apply_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )
    assert runner.apply_output_control(
        graph.session_identity,
        control_chunk(INTERRUPT, turn=1),
        authoritative_interrupt=True,
    )

    assert runner.append_graph(graph, chunk(0, eos=True)) == 0

    assert graph.end_input is not None
    assert graph.held_turn is None
    assert graph.pacers["speaker"].is_input_ended
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 1),
        (INTERRUPT, 1),
    ]


@pytest.mark.asyncio
async def test_reply_output_controls_reject_stale_and_interrupted_replies() -> None:
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    queue = asyncio.Queue()
    graph.reply_admission_queue = queue
    client = Client(runner)
    notifications: list[TimedChunk] = []
    client.set_output_control_sink(graph.session_identity, notifications.append)

    assert not runner.apply_output_control(
        graph.session_identity, control_chunk(INTERRUPT, turn=2)
    )
    bind_reply(runner, dialog, 2)
    assert not client.apply_runtime_output_control(
        graph.session_identity, control_chunk(RESUME_OUTPUT, turn=1)
    )
    assert client.apply_runtime_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=2)
    )
    assert not client.apply_runtime_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=2)
    )
    assert client.apply_runtime_output_control(
        graph.session_identity, control_chunk(RESUME_OUTPUT, turn=2)
    )
    assert not client.apply_runtime_output_control(
        graph.session_identity, control_chunk(RESUME_OUTPUT, turn=2)
    )
    accepted_interrupt = control_chunk(INTERRUPT, turn=2, source="dialog")
    assert runner.apply_output_control(graph.session_identity, accepted_interrupt)
    assert notifications[-1] == accepted_interrupt
    runner.emit_session_output(dialog, "prompt", 0, control_chunk(TURN_STARTED, turn=2))
    assert graph.active_reply_turn is None
    with pytest.raises(ValueError, match="only yield and resume"):
        client.apply_runtime_output_control(
            graph.session_identity, control_chunk(INTERRUPT, turn=2)
        )
    generic_client = Client(CoordinatorSessions())
    with pytest.raises(ValueError, match="internal output controls"):
        await generic_client.control_session(
            graph.session_identity, control_chunk(YIELD_OUTPUT, turn=2)
        )
    await runner.control_graph(graph, control_chunk(INTERRUPT, turn=2), None, False)
    assert runner.controls == [control_chunk(INTERRUPT, turn=2)]

    runner.node_outputs = [speaker_audio(2, 100)]
    await runner.route_graph_outputs(graph, "speaker")
    assert not graph.pacers["speaker"].items
    assert graph.outputs.empty() and graph.output_bytes == 0

    bind_reply(runner, dialog, 3)
    stale = control_chunk(INTERRUPT, turn=1)
    assert not runner.apply_output_control(graph.session_identity, stale)
    await runner.control_graph(graph, stale, None, False)
    assert runner.controls == [control_chunk(INTERRUPT, turn=2), stale]
    assert client.apply_runtime_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=3)
    )
    runner.emit_session_output(dialog, "prompt", 0, control_chunk(INTERRUPT, turn=1))
    assert graph.active_reply_turn == 3 and graph.held_turn == 3
    runner.emit_session_output(dialog, "prompt", 0, control_chunk(INTERRUPT, turn=1))
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 2),
        (RESUME_OUTPUT, 2),
        (INTERRUPT, 2),
        (YIELD_OUTPUT, 3),
        (INTERRUPT, 1),
    ]
    admission_events = [queue.get_nowait() for _ in range(queue.qsize())]
    assert [(control_type(event), event.turn) for event in admission_events] == [
        (YIELD_OUTPUT, 2),
        (RESUME_OUTPUT, 2),
        (INTERRUPT, 2),
        (YIELD_OUTPUT, 3),
        (INTERRUPT, 1),
    ]
    assert admission_events[2].payload == {"type": INTERRUPT}
    assert admission_events[2].format == SESSION_CONTROL


@pytest.mark.parametrize(("turn", "active_turn"), [(None, None), (None, 1), (1, 1)])
@pytest.mark.asyncio
async def test_an_interrupt_preserves_scope_without_purging_dialog_appends(
    turn: int | None, active_turn: int | None
) -> None:
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    if active_turn is not None:
        bind_reply(runner, dialog, active_turn)
    semantic_chunk = TimedChunk(
        "text", 0, 0, 0, {"text": "pending"}, TEXT_DELTA, turn=1
    )
    pending = PendingSessionChunk(
        chunk=semantic_chunk,
        encoded_bytes=20,
        request_id="append-1",
        input_kind="inter_stage_chunk",
    )
    dialog.pending.append(pending)
    dialog.pending_count = 1
    dialog.pending_bytes = pending.encoded_bytes

    event = control_chunk(INTERRUPT, turn=turn)
    await runner.control_graph(graph, event, None, True)

    assert runner.controls == [event]
    assert runner.control_calls == [(graph.nodes["dialog"], event, False, True, ())]
    assert list(dialog.pending) == [pending]
    assert dialog.pending_count == 1 and dialog.pending_bytes == 20
    if turn is None:
        assert not graph.interrupted_output
    else:
        assert graph.interrupted_output[1] == {"speaker": 0.0}


@pytest.mark.parametrize("client_input", [False, True])
@pytest.mark.asyncio
async def test_interrupt_selects_submitted_reply_request_ids(
    client_input: bool,
) -> None:
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner)
    speaker = runner.sessions[graph.nodes["speaker"].id]
    submitted = TimedChunk(
        "audio" if client_input else "text",
        0,
        20,
        1,
        bytes(640) if client_input else {"text": "reply"},
        PCM16 if client_input else TEXT_DELTA,
        turn=1,
    )
    speaker.in_flight_append = "submitted"
    speaker.next_input = 3
    speaker.submitted_appends["active-request"] = submitted
    submitted_bytes = wire_size(submitted.to_dict())
    if client_input:
        graph.client_sequences["speaker"][submitted.seq] = 0
    queued_chunk = TimedChunk("text", 0, 0, 2, {"text": "next"}, TEXT_DELTA, turn=2)
    unrelated = PendingSessionChunk(
        chunk=queued_chunk,
        encoded_bytes=wire_size(queued_chunk.to_dict()),
        request_id="queued-turn-2",
        input_kind="inter_stage_chunk",
    )
    speaker.pending.append(unrelated)
    speaker.pending_count = 2
    speaker.pending_bytes = submitted_bytes + unrelated.encoded_bytes

    event = control_chunk(INTERRUPT, turn=1)
    edge = ControlEdge("dialog", INTERRUPT, should_preempt=True)
    await runner.control_edge(graph, "speaker", edge, event)

    request_ids = () if client_input else ("active-request",)
    assert runner.control_calls == [
        (graph.nodes["speaker"], event, True, False, request_ids)
    ]
    assert list(speaker.pending) == [unrelated]
    assert (speaker.pending_count, speaker.pending_bytes) == (
        2,
        submitted_bytes + unrelated.encoded_bytes,
    )


@pytest.mark.asyncio
async def test_yield_keeps_new_media_and_terminal_in_fifo_until_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner, max_output_chunks=2)
    bind_reply(runner, dialog, 1)
    leave_graph_open(monkeypatch, runner)
    notifications: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, notifications.append)

    first_pcm = b"a" * 3200
    first = replace(speaker_audio(1, 0), payload=first_pcm)
    graph.outputs.put_nowait((first, 10, "speaker"))
    graph.output_bytes = 10
    outputs = runner.graph_outputs(graph)
    handed = await anext(outputs)
    assert handed.payload == first_pcm and handed.seq == 0
    assert graph.output_bytes == 0

    assert runner.apply_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )
    pacer = graph.pacers["speaker"]
    pacer.is_input_ended = True
    second_pcm = b"b" * 3200
    second = replace(speaker_audio(1, 100), payload=second_pcm)
    done = reply_output("session", {"type": TURN_DONE}, 1)
    pacer.offer(second, 11)
    pacer.offer(done, 12)
    graph.output_bytes += 23
    assert pacer.release(asyncio.get_running_loop().time()) == []
    assert runner.apply_output_control(
        graph.session_identity, control_chunk(RESUME_OUTPUT, turn=1)
    )
    delivery = asyncio.create_task(runner.deliver_paced_outputs(graph, "speaker"))
    resumed = await collect(outputs, 2)

    assert [output.payload for output in resumed[:1]] == [second_pcm]
    assert control_type(resumed[1]) == TURN_DONE
    assert [output.seq for output in resumed] == [1, 2]
    assert pacer.delivered_ms(1) == 200
    assert graph.output_bytes == 0
    assert not graph.pending_terminals
    await wait_until(lambda: len(runner.controls) == 1)
    assert control_type(runner.controls[0]) == TURN_DONE
    assert [control_type(event) for event in notifications] == [
        YIELD_OUTPUT,
        RESUME_OUTPUT,
    ]
    await close_output_stream(delivery, outputs)


@pytest.mark.asyncio
async def test_yield_retains_unread_audio_prefix_and_terminal_before_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner, max_output_chunks=4)
    bind_reply(runner, dialog, 1)
    leave_graph_open(monkeypatch, runner)
    notifications: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, notifications.append)
    pacer = graph.pacers["speaker"]
    pacer.is_input_ended = True
    pcm_a = b"a" * 3200
    pcm_b = b"b" * 3200
    audio_a = replace(speaker_audio(1, 0), payload=pcm_a)
    audio_b = replace(speaker_audio(1, 200), payload=pcm_b)
    done = reply_output("session", {"type": TURN_DONE}, 1)
    for output, size in ((audio_a, 10), (audio_b, 11), (done, 12)):
        pacer.offer(output, size)
    unrelated = reply_output("text_delta", {"text": "next"}, 9)
    graph.outputs.put_nowait((unrelated, 13, "dialog"))
    graph.output_bytes = 46
    delivery = asyncio.create_task(runner.deliver_paced_outputs(graph, "speaker"))
    await wait_until(
        lambda: graph.outputs.qsize() == 4 and "speaker" in graph.pending_terminals
    )

    assert runner.apply_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )
    assert graph.outputs.qsize() == 1
    assert len(graph.retained_outputs) == 3
    outputs = runner.graph_outputs(graph)
    handed_unrelated = await anext(outputs)
    assert handed_unrelated.payload == {"text": "next"}
    assert handed_unrelated.seq == 0
    assert graph.output_bytes == 33

    assert runner.apply_output_control(
        graph.session_identity, control_chunk(RESUME_OUTPUT, turn=1)
    )
    resumed = await collect(outputs, 3)
    assert [output.payload for output in resumed[:2]] == [pcm_a, pcm_b]
    assert control_type(resumed[2]) == TURN_DONE
    assert [output.seq for output in resumed] == [1, 2, 3]
    assert pacer.delivered_ms(1) == 200
    assert graph.output_bytes == 0
    assert not graph.retained_outputs and not graph.pending_terminals
    await wait_until(lambda: len(runner.controls) == 1)
    assert control_type(runner.controls[0]) == TURN_DONE
    assert [control_type(event) for event in notifications] == [
        YIELD_OUTPUT,
        RESUME_OUTPUT,
    ]
    await close_output_stream(delivery, outputs)


@pytest.mark.asyncio
async def test_close_releases_a_held_terminal_and_rejects_old_identity_commands() -> (
    None
):
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    client = Client(runner)
    old_identity = graph.session_identity
    bind_reply(runner, dialog, 1)
    pacer = graph.pacers["speaker"]
    pacer.is_input_ended = True
    pacer.offer(speaker_audio(1, 0), 10)
    pacer.offer(reply_output("session", {"type": TURN_DONE}, 1), 12)
    graph.output_bytes = 22

    delivery = asyncio.create_task(runner.deliver_paced_outputs(graph, "speaker"))
    graph.tasks.append(delivery)
    await wait_until(
        lambda: graph.outputs.qsize() == 2 and "speaker" in graph.pending_terminals
    )
    terminal = graph.pending_terminals["speaker"][1]
    assert client.apply_runtime_output_control(
        old_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )
    assert not graph.outputs.qsize() and len(graph.retained_outputs) == 2

    await asyncio.wait_for(
        runner.close_session(old_identity), graph.limits.operation_timeout_s
    )

    assert terminal.done() and terminal.result() is False
    assert delivery.done() and delivery.cancelled()
    assert not any(control_type(event) == TURN_DONE for event in runner.controls)
    assert not graph.retained_outputs and graph.output_bytes == 0
    assert old_identity.id not in runner.graphs
    assert all(identity.id not in runner.sessions for identity in graph.nodes.values())

    reopened, reopened_dialog = output_control_runtime(runner, open_index=2)
    bind_reply(runner, reopened_dialog, 1)
    assert not client.apply_runtime_output_control(
        old_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )
    assert reopened.held_turn is None
    assert client.apply_runtime_output_control(
        reopened.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )


@pytest.mark.asyncio
async def test_canonical_interrupt_fences_at_ingress_and_uses_the_original_control_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner, max_output_chunks=4)
    leave_graph_open(monkeypatch, runner)
    notifications: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, notifications.append)
    dialog_component = build({"kind": "dialog"})
    question = TimedChunk(
        "text", 0, 0, 0, {"text": "question", "is_final": True}, TRANSCRIPT_FORMAT
    )
    reply_text = TimedChunk(
        "text", 0, 0, 0, {"text": "One two. Three four."}, TEXT_DELTA, turn=1
    )
    dialog_outputs = await drain(dialog_component, [question, reply_text])
    await dialog_component.control(
        control_chunk(REPLY_PROGRESS, turn=1, text_end=8, audio_ms=1000)
    )
    await dialog_component.control(
        control_chunk(REPLY_PROGRESS, turn=1, text_end=20, audio_ms=2000)
    )
    for output in dialog_outputs:
        runner.emit_session_output(dialog, "prompt", output.seq, output)
        if control_type(output) == TURN_QUEUED:
            assert graph.active_reply_turn is None

    pacer = graph.pacers["speaker"]
    pacer.is_input_ended = True
    audio = replace(speaker_audio(1, 0), duration_ms=2300)
    done = reply_output("session", {"type": TURN_DONE}, 1)
    pacer.offer(audio, 10)
    pacer.offer(done, 12)
    graph.output_bytes = 22
    delivery = asyncio.create_task(runner.deliver_paced_outputs(graph, "speaker"))
    await wait_until(
        lambda: graph.outputs.qsize() == 2 and "speaker" in graph.pending_terminals
    )
    outputs = runner.graph_outputs(graph)
    handed_audio, handed_done = await collect(outputs, 2)
    assert handed_audio.payload == audio.payload
    assert control_type(handed_done) == TURN_DONE
    assert graph.active_reply_turn is None
    assert not graph.pending_terminals
    assert pacer.delivered_ms(1) == 2300

    for text in ("one", "two", "three", "four"):
        unrelated = reply_output("text_delta", {"text": text}, 9)
        graph.outputs.put_nowait((unrelated, 13, "dialog"))
    graph.output_bytes = 52

    interrupted_outputs = await drain(dialog_component, [control_chunk(SPEECH_STARTED)])
    canonical_interrupt = next(
        output for output in interrupted_outputs if control_type(output) == INTERRUPT
    )
    runner.emit_session_output(
        dialog, "prompt", canonical_interrupt.seq, canonical_interrupt
    )
    canonical_output = dialog.outputs[-1][0]
    assert control_type(canonical_output) == INTERRUPT
    semantic_data = TimedChunk("text", 0, 0, 0, {"text": "history"}, TEXT_DELTA, turn=1)
    await runner.put_graph_inbox(graph, "dialog", "input", semantic_data)
    assert graph.inboxes["dialog"].queued[-1][1] == semantic_data
    assert [(control_type(event), event.turn) for event in notifications] == [
        (INTERRUPT, 1)
    ]
    assert graph.active_reply_turn is None and graph.held_turn is None
    assert graph.interrupted_output[1]["speaker"] == 2300
    assert graph.inboxes["dialog"].queued[-1][1] == semantic_data
    assert graph.outputs.qsize() == 4
    assert graph.output_bytes == 52

    presented_audio = speaker_audio(1, 100)
    runner.node_outputs = [presented_audio]
    await runner.route_graph_outputs(graph, "speaker")
    assert graph.outputs.qsize() == 4
    assert [
        chunk.payload
        for source, chunk, _ in graph.inboxes["listener"].queued
        if source == "speaker" and chunk.turn == 1 and chunk.format == PCM16
    ] == [presented_audio.payload]
    assert not graph.pacers["speaker"].items and not graph.pacers["speaker"].unsent
    assert graph.output_bytes == 52

    runner.node_outputs = [canonical_output]
    await runner.route_graph_outputs(graph, "dialog")
    assert graph.interrupted_output[1] == {"speaker": 2300}
    assert graph.interrupted_turns["speaker"] == {1}
    assert graph.inboxes["dialog"].queued[-1][1] == semantic_data

    reader_outputs = len(graph.inboxes["listener"].queued)
    runner.node_outputs = [speaker_audio(1, 200)]
    await runner.route_graph_outputs(graph, "speaker")
    assert len(graph.inboxes["listener"].queued) == reader_outputs
    await wait_until(lambda: len(runner.controls) == 2)
    assert [control_type(event) for event in runner.controls] == [
        TURN_DONE,
        INTERRUPT,
    ]
    assert runner.controls[-1].turn == 1
    assert [
        (source, chunk.payload) for source, chunk, _ in graph.inboxes["listener"].queued
    ] == [
        ("speaker", {"type": TURN_DONE}),
        ("speaker", presented_audio.payload),
        ("speaker", {"type": REPLY_DELIVERED, "audio_ms": 2300.0}),
    ]

    handed = await collect(outputs, 4)
    assert [output.payload for output in handed] == [
        {"text": "one"},
        {"text": "two"},
        {"text": "three"},
        {"text": "four"},
    ]
    assert graph.output_bytes == 0

    delivered = graph.inboxes["listener"].queued[-1][1]
    next_outputs = await drain(
        dialog_component,
        [
            delivered,
            control_chunk(SPEECH_STOPPED),
            TimedChunk(
                "text",
                0,
                0,
                0,
                {"text": "next", "is_final": True},
                TRANSCRIPT_FORMAT,
            ),
        ],
    )
    next_prompt = next(output for output in next_outputs if output.format == MESSAGES)
    assert next_prompt.turn == 2
    assert next_prompt.payload["messages"][-2]["content"] == "One two. Three four.…"
    assert next_prompt.payload["messages"][-1]["content"] == "next"
    runner.emit_session_output(dialog, "prompt", next_prompt.seq, next_prompt)
    assert graph.active_reply_turn == 2

    graph.pacers["speaker"].sent(speaker_audio(2, 0))
    assert graph.pacers["speaker"].delivered_ms(2) == 100
    await runner.report_delivered(graph, "speaker", 1)
    assert graph.inboxes["listener"].queued[-1][1].payload == {
        "type": REPLY_DELIVERED,
        "audio_ms": 2300.0,
    }

    delivery.cancel()
    await asyncio.gather(delivery, return_exceptions=True)
    await outputs.aclose()


@pytest.mark.asyncio
async def test_an_interrupt_drops_the_turn_output_the_client_has_not_taken():
    """Output of an interrupted turn still queued for a slow client reached it after the interrupt, and reply.delivered came from the queued audio, not from what the client took. A turn.done already published stays for the client."""
    runner = NodeOutputsRunner([])
    graph = paced_speaker_runtime(runner)
    pacer = graph.pacers["speaker"]

    async def route(name: str, node_outputs: list[OutputChunk]) -> None:
        runner.node_outputs = node_outputs
        await runner.route_graph_outputs(graph, name)
        await wait_until(lambda: not pacer.items and not pacer.unsent)

    taken_audio = speaker_audio(1, 0)
    untaken_audio = speaker_audio(1, 100)
    dialog_text = reply_output("text_delta", {"text": "kept"}, 1)
    speaker_done = reply_output("session", {"type": "turn.done"}, 1)
    dialog_end = reply_output("session", {"type": "turn.interrupted"}, 1)
    delivery = asyncio.create_task(runner.deliver_paced_outputs(graph, "speaker"))
    outputs = runner.graph_outputs(graph)
    await route("speaker", [taken_audio])
    taken = await collect(outputs, 1)
    await route("dialog", [dialog_text])
    await route("speaker", [untaken_audio, speaker_done])
    interrupt = TimedChunk("control", 0, 0, 0, {"type": "interrupt"}, "session", turn=1)
    await runner.control_graph(graph, interrupt, None, False)
    await route("dialog", [dialog_end])
    taken += await collect(outputs, graph.outputs.qsize())
    delivery.cancel()
    await asyncio.gather(delivery, return_exceptions=True)
    # Note (ruoyu): A seq is given when the output is published, so the dropped audio leaves seq 2 unseen.
    assert taken == [
        replace(output, session_identity=graph.session_identity, seq=seq)
        for seq, output in (
            (0, taken_audio),
            (1, dialog_text),
            (3, speaker_done),
            (4, dialog_end),
        )
    ]
    assert [
        (source, chunk.payload) for source, chunk, _ in graph.inboxes["listener"].queued
    ] == [
        ("speaker", {"type": "turn.done"}),
        ("speaker", {"type": REPLY_DELIVERED, "audio_ms": 100}),
    ]
    assert graph.output_bytes == 0
    await outputs.aclose()


@pytest.mark.asyncio
async def test_a_paced_speakers_readers_hear_its_audio_is_whole_before_its_held_turn_done():
    """A paced node's readers get reply.synthesized right after its audio; its turn.done leaves the pacer only once the time its 100 ms of audio takes to play has passed."""
    runner = NodeOutputsRunner(
        [
            speaker_audio(1, 0),
            reply_output("session", {"type": "reply.synthesized"}, 1),
            reply_output("session", {"type": "turn.done"}, 1),
        ]
    )
    graph, _ = output_control_runtime(runner)
    await runner.route_graph_outputs(graph, "speaker")
    assert [
        control_type(chunk) or chunk.format
        for _, chunk, _ in graph.inboxes["listener"].queued
    ] == ["pcm16", "reply.synthesized"]
    pacer = graph.pacers["speaker"]
    assert [
        [control_type(output) or output.format for output, _ in pacer.release(now)]
        for now in (0.0, 0.099, 0.101)
    ] == [["pcm16"], [], [TURN_DONE]]


QUEUED_AUDIO_OF_TURN_1 = (speaker_audio(1, 0), 0, "speaker")
QUEUED_INPUT_DONE = (
    OutputChunk(
        SessionIdentity("graph", 1),
        0,
        0,
        "audio",
        0,
        100,
        None,
        "pcm16",
        kind="input_done",
    ),
    0,
    "speaker",
)
QUEUED_AUDIO_OF_TURN_2 = (speaker_audio(2, 100), 0, "speaker")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("interrupt_turn", "kept_outputs"),
    [
        (
            None,
            [QUEUED_AUDIO_OF_TURN_1, QUEUED_INPUT_DONE, QUEUED_AUDIO_OF_TURN_2, None],
        ),
        (1, [QUEUED_INPUT_DONE, QUEUED_AUDIO_OF_TURN_2, None]),
    ],
)
async def test_an_interrupt_keeps_the_close_sentinel_and_drops_data_only_of_a_named_turn(
    interrupt_turn, kept_outputs
):
    """An interrupt that met the close sentinel in the client's queue raised, even one naming no turn, which leaves the queue as it was."""
    runner = NodeOutputsRunner([])
    graph = paced_speaker_runtime(runner)
    for queued_output in (
        QUEUED_AUDIO_OF_TURN_1,
        QUEUED_INPUT_DONE,
        QUEUED_AUDIO_OF_TURN_2,
        None,
    ):
        graph.outputs.put_nowait(queued_output)
    interrupt = TimedChunk(
        "control", 0, 0, 0, {"type": "interrupt"}, "session", turn=interrupt_turn
    )
    await runner.control_graph(graph, interrupt, None, False)
    assert [
        graph.outputs.get_nowait() for _ in range(graph.outputs.qsize())
    ] == kept_outputs


class TurnFront(SessionHooks):
    """Makes each client chunk the unit of a new turn and answers the client's interrupt with one naming the current turn."""

    def __init__(self) -> None:
        self.turns: dict[SessionIdentity, int] = {}
        self.emitters: dict[SessionIdentity, ChunkEmitter] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.turns[session_identity] = 0

    def attach_output_stream(
        self, session_identity: SessionIdentity, emit: ChunkEmitter
    ) -> None:
        self.emitters[session_identity] = emit

    def close(self, session_identity: SessionIdentity) -> None:
        self.turns.pop(session_identity)
        self.emitters.pop(session_identity)

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        turn = self.turns[session_identity]
        self.emitters[session_identity](control_chunk(INTERRUPT, turn=turn))

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        self.turns[context.session_identity] += 1
        turn = self.turns[context.session_identity]
        unit = TimedChunk(CONTROL, 0, 0, chunk.seq, {}, format="unit", turn=turn)
        self.emitters[context.session_identity](unit)
        return payload


class HeldRelay(SessionHooks):
    """The source holds turn 1 until it is cancelled and then hands on what it has, a payload the sink cannot take."""

    def __init__(self, name: str, events: Queue[StageEvent]) -> None:
        self.name = name
        self.events = events

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        pass

    def close(self, session_identity: SessionIdentity) -> None:
        pass

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        self.events.put(("append", self.name, context.session_identity.id, chunk.turn))
        if self.name == "source" and chunk.turn == 1:
            context.cancelled.wait(OUTPUT_TIMEOUT_S)
            payload.data = {}
        elif self.name == "source":
            payload.data = {"turn": chunk.turn}
        else:
            reply = {"turn": payload.data["turn"]}
            context.emit(TimedChunk("text", 0, 0, chunk.seq, reply, format="text"))
        return payload


def create_preempt_stage(name: str, events: Queue[StageEvent]) -> SessionScheduler:
    if name == "front":
        return SessionScheduler(TurnFront())
    else:
        return SessionScheduler(HeldRelay(name, events))


def preempt_graph() -> SessionGraph:
    return SessionGraph(
        nodes={
            "front": SessionNode(
                ("front",), ("input",), controls=(ControlEdge("input", INTERRUPT),)
            ),
            "relay": SessionNode(
                ("source", "sink"),
                ("front:unit",),
                controls=(ControlEdge("front", INTERRUPT, should_preempt=True),),
            ),
        },
        publish={"relay": ("text",)},
    )


@pytest.mark.asyncio
async def test_a_preempting_interrupt_drops_its_turn_at_every_owner_of_the_target(
    tmp_path,
):
    """The source sends no completion for the turn it dropped, so turn 2 follows only because the interrupt completes it."""
    factory = f"{__name__}.create_preempt_stage"
    async with pipeline(
        tmp_path,
        other_terminals=("front",),
        factories={"source": factory, "sink": factory, "front": factory},
    ) as (coordinator, events, _):
        coordinator.session_graph = preempt_graph()
        identity = await coordinator.open_session(OmniRequest(None))
        outputs = coordinator.session_outputs(identity)
        log: list[StageEvent] = []

        def has_appended(stage: str, turn: int) -> bool:
            log.extend(event_log(events))
            return any(
                event[0:2] == ("append", stage) and event[3] == turn for event in log
            )

        await coordinator.append_session(identity, chunk(0))
        await wait_until(lambda: has_appended("source", 1))
        await coordinator.control_session(identity, control_chunk(INTERRUPT))
        await coordinator.append_session(identity, chunk(1))
        received = []
        while not any(output.format == "text" for output in received):
            received.append(await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S))
        assert [output.payload for output in received if output.format == "text"] == [
            {"turn": 2}
        ]
        assert has_appended("sink", 2) and not has_appended("sink", 1)
        await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)


def fragment_runtime(
    sessions: SessionGraphRunner, limits: SessionLimits
) -> tuple[SessionGraphRuntime, Session]:
    """A graph whose reader node takes writer units, with the reader's node session registered and not pumped."""
    node = SessionIdentity("graph:reader")
    session = Session(
        session_identity=node,
        request=OmniRequest(None),
        stages=("first", "last"),
        bindings={},
        limits=limits,
        is_node=True,
    )
    sessions.sessions[node.id] = session
    graph = SessionGraphRuntime(
        session_identity=SessionIdentity("graph"),
        graph=SessionGraph(
            nodes={
                "writer": SessionNode(("writer",), ("input",)),
                "reader": SessionNode(("first", "last"), ("writer:unit",)),
            },
            publish={},
        ),
        nodes={"writer": SessionIdentity("graph:writer"), "reader": node},
        limits=limits,
        inboxes={"writer": NodeInbox(), "reader": NodeInbox()},
        outputs=asyncio.Queue(),
        client_sequences={"writer": {}, "reader": {}},
    )
    return graph, session


def blob_unit(turn: int, size: int) -> TimedChunk:
    blob = random.Random(turn).randbytes(size)
    return TimedChunk(CONTROL, 0, 0, 0, {"blob": blob}, format="unit", turn=turn)


@pytest.mark.asyncio
async def test_an_interrupt_drops_the_turns_unsent_fragments(monkeypatch):
    sessions = SessionGraphRunner()
    graph, reader = fragment_runtime(
        sessions, SessionLimits(max_chunk_bytes=1024, max_pending_chunks=2)
    )
    controlled = []

    async def control_session(*args, **kwargs) -> None:
        controlled.append(args[0])

    # note (luojiaxuan): the reader's node session has no running stages, so the control it forwards is recorded instead.
    monkeypatch.setattr(sessions, "control_session", control_session)
    delivery = asyncio.create_task(
        sessions.append_fragments(graph, "reader", blob_unit(1, 5000), 0)
    )
    await wait_until(lambda: reader.pending_count == 2)
    await sessions.control_edge(
        graph,
        "reader",
        ControlEdge("writer", INTERRUPT),
        replace(control_chunk(INTERRUPT, turn=1), format="session"),
    )
    assert await asyncio.wait_for(delivery, OUTPUT_TIMEOUT_S) == 2
    assert (reader.pending_count, reader.pending_bytes, list(reader.pending)) == (
        0,
        0,
        [],
    )
    assert controlled == [graph.nodes["reader"]]


class BlobWriter(SessionHooks):
    """Makes each client chunk the unit of a new turn, a blob of the size the chunk names."""

    def __init__(self) -> None:
        self.turns: dict[SessionIdentity, int] = {}
        self.emitters: dict[SessionIdentity, ChunkEmitter] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.turns[session_identity] = 0

    def attach_output_stream(
        self, session_identity: SessionIdentity, emit: ChunkEmitter
    ) -> None:
        self.emitters[session_identity] = emit

    def close(self, session_identity: SessionIdentity) -> None:
        self.turns.pop(session_identity)
        self.emitters.pop(session_identity)

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        self.turns[context.session_identity] += 1
        turn = self.turns[context.session_identity]
        unit = replace(blob_unit(turn, chunk.payload["size"]), seq=chunk.seq)
        self.emitters[context.session_identity](unit)
        return payload


class BlobReader(SessionHooks):
    """Record hook calls and return the blob digests seen by both owners."""

    def __init__(self, name: str, events: Queue[StageEvent]) -> None:
        self.name = name
        self.events = events

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        pass

    def close(self, session_identity: SessionIdentity) -> None:
        pass

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        self.events.put(("append", self.name, context.session_identity.id, chunk.turn))
        digest = hashlib.sha256(chunk.payload["blob"]).hexdigest()
        if self.name == "sink":
            context.emit(
                TimedChunk(
                    "text",
                    0,
                    0,
                    chunk.seq,
                    {**payload.data, "digest": digest},
                    format="text",
                )
            )
        else:
            payload.data = {"source_digest": digest}
        return payload


def create_blob_stage(name: str, events: Queue[StageEvent]) -> SessionScheduler:
    if name == "front":
        return SessionScheduler(BlobWriter())
    else:
        return SessionScheduler(BlobReader(name, events))


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [False, True], ids=["complete", "interrupted"])
async def test_only_complete_chunks_reach_each_owner_after_fragmentation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: bool
) -> None:
    factory = f"{__name__}.create_blob_stage"
    limits = SessionLimits(max_chunk_bytes=65536, max_pending_chunks=1)
    async with pipeline(
        tmp_path,
        other_terminals=("front",),
        factories={"source": factory, "sink": factory, "front": factory},
    ) as (coordinator, events, _):
        coordinator.session_graph = SessionGraph(
            nodes={
                "front": SessionNode(("front",), ("input",)),
                "relay": SessionNode(
                    ("source", "sink"),
                    ("front:unit",),
                    controls=(ControlEdge("input", INTERRUPT),),
                ),
            },
            publish={"relay": ("text",)},
        )
        identity = await coordinator.open_session(OmniRequest(None), limits=limits)
        first_fragment_sent = asyncio.Event()
        release_fragment = asyncio.Event()
        sent_chunks: list[TimedChunk] = []
        submit = coordinator.control_plane.submit_to_stage

        async def record(stage: str, endpoint: str, message: SubmitMessage) -> None:
            await submit(stage, endpoint, message)
            operation = find_session_operation(message.data.request.metadata)
            if (
                stage == "source"
                and operation is not None
                and operation.operation in ("fragment", "append")
            ):
                sent_chunks.extend(operation.chunks)
                if (
                    operation.operation == "fragment"
                    and not first_fragment_sent.is_set()
                ):
                    first_fragment_sent.set()
                    await release_fragment.wait()

        monkeypatch.setattr(coordinator.control_plane, "submit_to_stage", record)
        outputs = coordinator.session_outputs(identity)
        sizes = (300_000, 1000)
        try:
            await coordinator.append_session(
                identity,
                TimedChunk(CONTROL, 0, 0, 0, {"size": sizes[0]}, format="size"),
            )
            await asyncio.wait_for(first_fragment_sent.wait(), OUTPUT_TIMEOUT_S)
            if interrupt:
                control = asyncio.create_task(
                    coordinator.control_session(
                        identity, control_chunk(INTERRUPT, turn=1)
                    )
                )
                await asyncio.sleep(0)
                release_fragment.set()
                await asyncio.wait_for(control, OUTPUT_TIMEOUT_S)
            else:
                release_fragment.set()
            await coordinator.append_session(
                identity,
                TimedChunk(CONTROL, 0, 0, 1, {"size": sizes[1]}, format="size"),
            )
            expected_turns = [2] if interrupt else [1, 2]
            for turn in expected_turns:
                async with asyncio.timeout(OUTPUT_TIMEOUT_S):
                    output = await anext(outputs)
                    while output.kind == "input_done":
                        output = await anext(outputs)
                digest = hashlib.sha256(
                    blob_unit(turn, sizes[turn - 1]).payload["blob"]
                ).hexdigest()
                assert output.format == "text"
                assert output.payload == {"source_digest": digest, "digest": digest}
            assert [chunk.seq for chunk in sent_chunks] == list(range(len(sent_chunks)))
            assert all(
                wire_size(chunk.to_dict()) <= limits.max_chunk_bytes
                for chunk in sent_chunks
            )
            if interrupt:
                assert [chunk.turn for chunk in sent_chunks] == [1, 2]
            log: list[StageEvent] = []

            def appended_turns(stage: str) -> list[int]:
                log.extend(event_log(events))
                return [event[3] for event in log if event[0:2] == ("append", stage)]

            await wait_until(
                lambda: appended_turns("source") == expected_turns
                and appended_turns("sink") == expected_turns
            )
        finally:
            release_fragment.set()
            await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)
