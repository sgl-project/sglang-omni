# SPDX-License-Identifier: Apache-2.0
"""Session graphs: node routes joined by format-typed edges inside the coordinator."""

from __future__ import annotations

import asyncio
import hashlib
import random
from dataclasses import replace
from multiprocessing.queues import Queue

import pytest

from sglang_omni.admission import QueueFullError
from sglang_omni.client.client import Client
from sglang_omni.config.schema import SessionControlEdgeConfig
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.session_delivery import DeliveryPacer
from sglang_omni.pipeline.session_graph import SessionGraphRunner
from sglang_omni.pipeline.sessions import (
    CoordinatorSessions,
    NodeInbox,
    Session,
    SessionGraphRuntime,
)
from sglang_omni.pipeline.types import SessionOutputBudgetError
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    ControlEdge,
    DataEdge,
    OutputChunk,
    SessionGraph,
    SessionIdentity,
    SessionLimits,
    SessionNode,
    TimedChunk,
    join_fragments,
    wire_size,
)
from sglang_omni.proto.streams import (
    AUDIO,
    CONTROL,
    IMAGE,
    IMAGE_FRAME,
    INTERRUPT,
    MESSAGES,
    PCM16,
    REPLY_DELIVERED,
    REPLY_RETIRED,
    RESUME_OUTPUT,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    TURN_DONE,
    TURN_EMPTY,
    YIELD_OUTPUT,
    control_type,
)
from sglang_omni.scheduling.session import (
    ChunkEmitter,
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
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
    """A chat node and the tool node it calls, answered on `responses` or `controls`."""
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
        self, node_outputs: list[OutputChunk], *, block_controls: bool = False
    ) -> None:
        super().__init__()
        self.node_outputs = node_outputs
        self.block_controls = block_controls
        self.controls: list[TimedChunk] = []
        self.control_started = asyncio.Event()
        self.control_release = asyncio.Event()
        self.returned_turn_ends: list[OutputChunk] = []
        self.output_published = asyncio.Event()
        self.terminal_published = asyncio.Event()
        self.terminal_returned = asyncio.Event()

    async def close_session(self, session_identity: SessionIdentity) -> None:
        self.sessions.pop(session_identity.id, None)

    def return_turn_end(
        self, session_identity: SessionIdentity, output: OutputChunk
    ) -> None:
        self.returned_turn_ends.append(output)
        if control_type(output) == TURN_DONE:
            self.terminal_returned.set()
        else:
            pass

    async def publish_graph_output(
        self,
        graph: SessionGraphRuntime,
        name: str,
        output: OutputChunk,
        size: int,
        *,
        terminal_handoff: asyncio.Future[bool] | None = None,
    ) -> bool:
        published = await super().publish_graph_output(
            graph, name, output, size, terminal_handoff=terminal_handoff
        )
        if published:
            self.output_published.set()
            if control_type(output) == TURN_DONE:
                self.terminal_published.set()
            else:
                pass
        else:
            pass
        return published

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
        if self.block_controls:
            self.control_started.set()
            await self.control_release.wait()
        else:
            pass


def priority_output_runtime(
    runner: SessionGraphRunner,
    *,
    include_sessions: bool = False,
    include_interrupt_edge: bool = True,
    include_speaker_input_interrupt_edge: bool = False,
) -> SessionGraphRuntime:
    graph_identity = SessionIdentity("priority", 1)
    node_identities = {
        "speaker": SessionIdentity("priority:speaker", 1),
        "dialog": SessionIdentity("priority:dialog", 1),
    }
    interrupt_controls = (
        (ControlEdge("dialog", INTERRUPT, should_preempt=True),)
        if include_interrupt_edge
        else ()
    )
    speaker_input_interrupt = (
        (ControlEdge("input", INTERRUPT),)
        if include_speaker_input_interrupt_edge
        else ()
    )
    graph_definition = SessionGraph(
        nodes={
            "speaker": SessionNode(
                ("speaker",),
                ("input",),
                controls=interrupt_controls + speaker_input_interrupt,
            ),
            "dialog": SessionNode(
                ("dialog",),
                ("input", "speaker:session"),
                controls=(ControlEdge("input", INTERRUPT),),
            ),
        },
        publish={"speaker": (PCM16, "session"), "dialog": ("text_delta",)},
        reply_owner="dialog",
    )
    runtime_nodes = node_identities if include_sessions else {}
    graph = SessionGraphRuntime(
        session_identity=graph_identity,
        graph=graph_definition,
        nodes=runtime_nodes,
        limits=SessionLimits(),
        inboxes={name: NodeInbox() for name in node_identities},
        outputs=asyncio.Queue(),
        pacers={"speaker": DeliveryPacer(250, asyncio.Event())},
        client_sequences={name: {} for name in node_identities},
    )
    runner.graphs[graph_identity.id] = graph
    if include_sessions:
        for name, identity in node_identities.items():
            runner.sessions[identity.id] = Session(
                session_identity=identity,
                request=OmniRequest(None),
                stages=(name,),
                bindings={},
                limits=SessionLimits(),
                is_node=True,
            )
    else:
        pass
    return graph


def reply_runtime(sessions: SessionGraphRunner) -> SessionGraphRuntime:
    """A graph of one `reply` node interrupted by the client, with its node session registered."""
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
    """The `reply` graph with a shared timeline, publishing `publish`, after 600 ms of input."""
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
    """A `tts` node whose session output the `aligner` reads, and a `dialog` that takes the aligner's progress on a control edge; both publish `session`."""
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
async def test_the_synthesizer_language_of_a_sentence_reaches_its_readers_but_never_the_client():
    """reply.sentence is only for the aligner; as an ordinary control the client would get it before every sentence as an event the realtime API does not define."""
    sentence = {"type": "reply.sentence", "language": "English"}
    sessions = NodeOutputsRunner(
        [
            reply_output("session", sentence, 1),
            reply_output("session", {"type": "turn.started"}, 1),
        ]
    )
    graph = report_runtime(sessions)
    await sessions.route_graph_outputs(graph, "tts")
    assert graph.outputs.get_nowait()[0].payload == {"type": "turn.started"}
    assert graph.outputs.empty()
    assert [chunk.payload for _, chunk, _ in graph.inboxes["aligner"].queued] == [
        sentence,
        {"type": "turn.started"},
    ]


def input_runtime(
    nodes: dict[str, SessionNode], limits: SessionLimits
) -> SessionGraphRuntime:
    """An open graph of `nodes` whose tasks are not started, so client input stays in their inboxes."""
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


def graph_control_output(
    identity: SessionIdentity, event: str, turn: int
) -> OutputChunk:
    return OutputChunk(
        identity,
        0,
        0,
        CONTROL,
        0,
        0,
        {"type": event},
        SESSION_CONTROL,
        turn=turn,
    )


def paced_speaker_runtime(runner: SessionGraphRunner) -> SessionGraphRuntime:
    """A paced speaker the client interrupts and a listener reads controls from, beside a dialog; both the speaker and the dialog publish, and the speaker's node session is registered."""
    nodes = {
        "speaker": SessionNode(
            ("speaker",), ("input",), controls=(ControlEdge("input", "interrupt"),)
        ),
        "dialog": SessionNode(("dialog",), ("input",)),
        "listener": SessionNode(("listener",), ("speaker:session",)),
    }
    identities = {name: SessionIdentity(f"graph:{name}", 1) for name in nodes}
    runner.sessions[identities["speaker"].id] = Session(
        session_identity=identities["speaker"],
        request=OmniRequest(None),
        stages=("speaker",),
        bindings={},
        limits=SessionLimits(),
        is_node=True,
    )
    return SessionGraphRuntime(
        session_identity=SessionIdentity("graph", 1),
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


@pytest.mark.asyncio
async def test_yield_keeps_later_audio_and_terminal_until_resume():
    runner = NodeOutputsRunner([])
    graph = priority_output_runtime(runner)
    graph.active_reply_turn = 1
    control_events: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, control_events.append)
    audio_one = speaker_audio(1, 0)
    unrelated = graph_control_output(graph.session_identity, TURN_STARTED, 2)
    audio_one_size = runner.reserve_graph_output(graph, "speaker", audio_one)
    unrelated_size = runner.reserve_graph_output(graph, "dialog", unrelated)
    graph.outputs.put_nowait((audio_one, audio_one_size, "speaker"))
    graph.outputs.put_nowait((unrelated, unrelated_size, "dialog"))

    yield_event = TimedChunk(
        CONTROL, 0, 0, 0, {"type": YIELD_OUTPUT}, SESSION_CONTROL, turn=1
    )
    client = Client(runner)
    assert client.apply_runtime_output_control(graph.session_identity, yield_event)
    outputs = runner.graph_outputs(graph)
    eligible = await collect(outputs, 1)
    assert control_type(eligible[0]) == TURN_STARTED
    assert eligible[0].seq == 0
    assert graph.output_bytes == audio_one_size
    pending_audio = asyncio.create_task(anext(outputs))
    await asyncio.sleep(0)
    assert not pending_audio.done()

    audio_two = speaker_audio(1, 100)
    terminal = graph_control_output(graph.session_identity, TURN_DONE, 1)
    audio_two_size = runner.reserve_graph_output(graph, "speaker", audio_two)
    terminal_size = runner.reserve_graph_output(graph, "speaker", terminal)
    assert await runner.publish_graph_output(
        graph, "speaker", audio_two, audio_two_size
    )
    assert await runner.publish_graph_output(graph, "speaker", terminal, terminal_size)
    assert graph.output_bytes == audio_one_size + audio_two_size + terminal_size
    assert not pending_audio.done()

    resume_event = replace(yield_event, payload={"type": RESUME_OUTPUT})
    assert client.apply_runtime_output_control(graph.session_identity, resume_event)
    handed = [await asyncio.wait_for(pending_audio, OUTPUT_TIMEOUT_S)]
    handed += await collect(outputs, 2)
    assert [item.payload for item in handed] == [
        audio_one.payload,
        audio_two.payload,
        terminal.payload,
    ]
    assert [item.seq for item in handed] == [1, 2, 3]
    assert [control_type(item) for item in handed].count(TURN_DONE) == 1
    assert [control_type(event) for event in control_events] == [
        YIELD_OUTPUT,
        RESUME_OUTPUT,
    ]
    assert graph.output_bytes == 0
    await outputs.aclose()


@pytest.mark.asyncio
async def test_terminal_handoff_and_canonical_interrupt_keep_the_next_reply_live():
    runner = NodeOutputsRunner([], block_controls=True)
    graph = priority_output_runtime(runner, include_sessions=True)
    graph.active_reply_turn = 1
    graph.open_turns.add(1)
    owner_identity = graph.nodes["dialog"]
    owner_session = runner.sessions[owner_identity.id]
    runner.graph_node_associations[owner_identity] = (graph.session_identity, "dialog")
    control_events: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, control_events.append)
    audio = OutputChunk(
        graph.session_identity, 0, 0, AUDIO, 0, 100, bytes(3200), PCM16, turn=1
    )
    done = graph_control_output(graph.session_identity, TURN_DONE, 1)
    unrelated = OutputChunk(
        graph.session_identity,
        0,
        0,
        "text",
        0,
        0,
        {"text": "other reply"},
        "text_delta",
        turn=2,
    )
    confirmation = OutputChunk(
        graph.session_identity,
        0,
        0,
        AUDIO,
        0,
        100,
        None,
        PCM16,
        kind="input_done",
    )
    runner.node_outputs = [audio, done]
    graph.pacers["speaker"].end_input()
    await runner.route_graph_outputs(graph, "speaker")
    delivery = asyncio.create_task(runner.deliver_paced_outputs(graph, "speaker"))
    await runner.terminal_published.wait()
    held_bytes = graph.output_bytes

    output_sizes: list[int] = []
    for name, output in (("dialog", unrelated), ("speaker", confirmation)):
        size = runner.reserve_graph_output(graph, name, output)
        output_sizes.append(size)
        graph.outputs.put_nowait((output, size, name))
    assert graph.output_bytes == held_bytes + sum(output_sizes)

    yield_event = TimedChunk(
        CONTROL,
        0,
        0,
        0,
        {"type": YIELD_OUTPUT},
        SESSION_CONTROL,
        turn=1,
    )
    with pytest.raises(ValueError, match="internal"):
        await CoordinatorSessions().control_session(graph.session_identity, yield_event)
    client = Client(runner)
    assert client.apply_runtime_output_control(graph.session_identity, yield_event)
    assert runner.controls == []
    assert graph.output_bytes == held_bytes + sum(output_sizes)

    outputs = runner.graph_outputs(graph)
    eligible = await collect(outputs, 2)
    assert [(item.kind, item.format, item.turn) for item in eligible] == [
        ("data", "text_delta", 2),
        ("input_done", PCM16, None),
    ]
    assert [item.seq for item in eligible] == [0, 1]
    assert graph.output_bytes == held_bytes
    pending_audio = asyncio.create_task(anext(outputs))
    await asyncio.sleep(0)
    assert not pending_audio.done()
    assert not runner.returned_turn_ends
    assert not any(
        control_type(chunk) == TURN_DONE
        for _, chunk, _ in graph.inboxes["dialog"].queued
    )

    resume_event = replace(yield_event, payload={"type": RESUME_OUTPUT})
    assert client.apply_runtime_output_control(graph.session_identity, resume_event)
    assert runner.controls == []
    handed = [await asyncio.wait_for(pending_audio, OUTPUT_TIMEOUT_S)]
    handed += await collect(outputs, 1)
    assert [item.seq for item in handed] == [2, 3]
    assert [item.payload for item in handed] == [
        audio.payload,
        done.payload,
    ]
    assert [control_type(item) for item in handed].count(TURN_DONE) == 1
    assert [control_type(event) for event in control_events] == [
        YIELD_OUTPUT,
        RESUME_OUTPUT,
    ]
    await runner.terminal_returned.wait()
    assert graph.active_reply_turn is None
    assert graph.open_turns == set()
    assert [control_type(chunk) for _, chunk, _ in graph.inboxes["dialog"].queued] == [
        TURN_DONE
    ]

    interrupt = control_chunk(INTERRUPT, turn=1)
    runner.emit_session_output(owner_session, "request", 0, interrupt)
    canonical = owner_session.outputs[-1][0]
    runner.node_outputs = [canonical]
    routing = asyncio.create_task(runner.route_graph_outputs(graph, "dialog"))
    await asyncio.wait_for(runner.control_started.wait(), OUTPUT_TIMEOUT_S)
    assert len(runner.controls) == 1
    assert (control_type(runner.controls[0]), runner.controls[0].turn) == (
        INTERRUPT,
        1,
    )
    delivered = [
        chunk
        for _, chunk, _ in graph.inboxes["dialog"].queued
        if control_type(chunk) == REPLY_DELIVERED
    ]
    assert [chunk.payload for chunk in delivered] == [
        {"type": REPLY_DELIVERED, "audio_ms": 100}
    ]
    runner.control_release.set()
    await asyncio.wait_for(routing, OUTPUT_TIMEOUT_S)

    next_reply = TimedChunk(CONTROL, 0, 0, 0, {"messages": []}, MESSAGES, turn=2)
    runner.emit_session_output(owner_session, "request", 1, next_reply)
    runner.node_outputs = [owner_session.outputs[-1][0]]
    await runner.route_graph_outputs(graph, "dialog")
    next_audio = speaker_audio(2, 0)
    runner.node_outputs = [next_audio]
    await runner.route_graph_outputs(graph, "speaker")
    [handed_next_reply] = await collect(outputs, 1)
    assert (handed_next_reply.turn, handed_next_reply.seq) == (2, 4)

    stale_interrupt = control_chunk(INTERRUPT, turn=1)
    runner.emit_session_output(owner_session, "request", 2, stale_interrupt)
    runner.node_outputs = [owner_session.outputs[-1][0]]
    await runner.route_graph_outputs(graph, "dialog")
    late_audio = speaker_audio(1, 100)
    late_audio_size = runner.reserve_graph_output(graph, "speaker", late_audio)
    assert not await runner.publish_graph_output(
        graph, "speaker", late_audio, late_audio_size
    )
    assert graph.active_reply_turn == 2
    assert len(runner.controls) == 1
    assert [control_type(event) for event in control_events] == [
        YIELD_OUTPUT,
        RESUME_OUTPUT,
        INTERRUPT,
    ]
    assert graph.output_bytes == 0
    delivery.cancel()
    await asyncio.gather(delivery, return_exceptions=True)
    await outputs.aclose()


@pytest.mark.asyncio
async def test_client_output_controls_reach_the_sink_while_graph_publication_is_blocked():
    runner = NodeOutputsRunner([])
    graph = priority_output_runtime(
        runner, include_sessions=True, include_speaker_input_interrupt_edge=True
    )
    graph.active_reply_turn = 1
    client = Client(runner)
    sink_events: list[TimedChunk] = []
    client.set_output_control_sink(graph.session_identity, sink_events.append)
    graph.outputs = asyncio.Queue(maxsize=1)
    unrelated = reply_output("text_delta", {"text": "other"}, 2)
    unrelated_size = runner.reserve_graph_output(graph, "dialog", unrelated)
    graph.outputs.put_nowait((unrelated, unrelated_size, "dialog"))
    pending_audio = speaker_audio(1, 100)
    pending_size = runner.reserve_graph_output(graph, "speaker", pending_audio)
    pacer = graph.pacers["speaker"]
    pacer.end_input()
    pacer.offer(pending_audio, pending_size)
    publishing = asyncio.create_task(runner.deliver_paced_outputs(graph, "speaker"))
    await asyncio.sleep(0)
    assert not publishing.done()
    assert not pacer.unsent
    yield_event = TimedChunk(
        CONTROL, 0, 0, 0, {"type": YIELD_OUTPUT}, SESSION_CONTROL, turn=1
    )
    resume_event = replace(yield_event, payload={"type": RESUME_OUTPUT})
    assert client.apply_runtime_output_control(graph.session_identity, yield_event)
    assert graph.held_turn == 1
    assert sink_events == [yield_event]
    outputs = runner.graph_outputs(graph)
    [handed_unrelated] = await collect(outputs, 1)
    assert handed_unrelated.payload == unrelated.payload
    await asyncio.wait_for(runner.output_published.wait(), OUTPUT_TIMEOUT_S)
    assert client.apply_runtime_output_control(graph.session_identity, resume_event)
    [handed_audio] = await collect(outputs, 1)
    assert handed_audio.payload == pending_audio.payload
    assert sink_events == [yield_event, resume_event]

    graph.active_reply_turn = 2
    unrelated = reply_output("text_delta", {"text": "next"}, 3)
    unrelated_size = runner.reserve_graph_output(graph, "dialog", unrelated)
    graph.outputs.put_nowait((unrelated, unrelated_size, "dialog"))
    interrupted_audio = speaker_audio(2, 0)
    interrupted_size = runner.reserve_graph_output(graph, "speaker", interrupted_audio)
    blocked_publish = asyncio.create_task(
        runner.publish_graph_output(
            graph, "speaker", interrupted_audio, interrupted_size
        )
    )
    await asyncio.sleep(0)
    assert not blocked_publish.done()
    pending_history = TimedChunk(
        "text", 0, 0, 0, {"text": "history data"}, "text_delta", turn=2
    )
    await runner.put_graph_inbox(graph, "dialog", "speaker", pending_history)
    interrupt = TimedChunk(
        CONTROL, 0, 0, 0, {"type": INTERRUPT}, SESSION_CONTROL, turn=2
    )
    await runner.control_graph(graph, interrupt, None, False)
    assert [chunk.payload for _, chunk, _ in graph.inboxes["dialog"].queued] == [
        pending_history.payload,
        {"type": REPLY_DELIVERED, "audio_ms": 0.0},
    ]
    assert [control_type(event) for event in runner.controls] == [INTERRUPT, INTERRUPT]
    [handed_next] = await collect(outputs, 1)
    assert handed_next.payload == unrelated.payload
    assert not await asyncio.wait_for(blocked_publish, OUTPUT_TIMEOUT_S)
    assert graph.outputs.empty() and not graph.retained_outputs
    assert sink_events == [yield_event, resume_event, interrupt]
    assert graph.output_bytes == 0
    publishing.cancel()
    await asyncio.gather(publishing, return_exceptions=True)
    await outputs.aclose()


@pytest.mark.asyncio
async def test_owner_ingress_registers_replies_and_ignores_stale_turn_controls():
    runner = NodeOutputsRunner([])
    graph = priority_output_runtime(runner, include_sessions=True)
    owner_identity = graph.nodes["dialog"]
    owner_session = runner.sessions[owner_identity.id]
    runner.graph_node_associations[owner_identity] = (graph.session_identity, "dialog")
    sink_events: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, sink_events.append)
    await runner.control_graph(
        graph,
        TimedChunk(CONTROL, 0, 0, 0, {"type": INTERRUPT}, SESSION_CONTROL),
        None,
        False,
    )
    assert graph.active_reply_turn is None

    def prompt(turn: int) -> TimedChunk:
        return TimedChunk(CONTROL, 0, 0, 0, {"messages": []}, MESSAGES, turn=turn)

    runner.emit_session_output(owner_session, "request", 0, prompt(1))
    assert graph.active_reply_turn == 1
    assert Client(runner).apply_runtime_output_control(
        graph.session_identity,
        TimedChunk(CONTROL, 0, 0, 0, {"type": YIELD_OUTPUT}, SESSION_CONTROL, turn=1),
    )
    retired = TimedChunk(
        CONTROL,
        0,
        0,
        0,
        {"type": REPLY_RETIRED},
        SESSION_CONTROL_INTERNAL,
        turn=1,
    )
    runner.emit_session_output(owner_session, "request", 0, retired)
    assert graph.active_reply_turn is None
    assert graph.held_turn is None
    assert graph.pacers["speaker"].paused_turn is None

    runner.emit_session_output(owner_session, "request", 0, prompt(2))
    interrupt = TimedChunk(
        CONTROL, 0, 0, 0, {"type": INTERRUPT}, SESSION_CONTROL, turn=2
    )
    assert runner.apply_output_control(graph.session_identity, interrupt)
    assert graph.active_reply_turn is None
    runner.emit_session_output(owner_session, "request", 0, prompt(3))
    assert graph.active_reply_turn == 3

    stale_identity = SessionIdentity(graph.session_identity.id, 0)
    stale_resume = TimedChunk(
        CONTROL, 0, 0, 0, {"type": RESUME_OUTPUT}, SESSION_CONTROL, turn=3
    )
    assert not runner.apply_output_control(stale_identity, stale_resume)
    assert not runner.apply_output_control(
        graph.session_identity, replace(stale_resume, turn=2)
    )
    assert not runner.apply_output_control(graph.session_identity, interrupt)

    assert graph.active_reply_turn == 3
    assert sink_events == [interrupt]

    assert Client(runner).apply_runtime_output_control(
        graph.session_identity,
        TimedChunk(CONTROL, 0, 0, 0, {"type": YIELD_OUTPUT}, SESSION_CONTROL, turn=3),
    )
    runner.emit_session_output(owner_session, "request", 0, replace(retired, turn=3))
    assert graph.active_reply_turn is None
    assert graph.held_turn is None
    assert graph.pacers["speaker"].paused_turn is None
    runner.emit_session_output(owner_session, "request", 0, prompt(4))
    assert graph.active_reply_turn == 4
    assert Client(runner).apply_runtime_output_control(
        graph.session_identity,
        TimedChunk(CONTROL, 0, 0, 0, {"type": YIELD_OUTPUT}, SESSION_CONTROL, turn=4),
    )
    runner.emit_session_output(
        owner_session,
        "request",
        0,
        TimedChunk(CONTROL, 0, 0, 0, {"type": TURN_EMPTY}, SESSION_CONTROL, turn=4),
    )
    assert graph.active_reply_turn is None
    assert graph.held_turn is None
    assert graph.pacers["speaker"].paused_turn is None
    assert all(
        control_type(output) != REPLY_RETIRED for output, _ in owner_session.outputs
    )
    await runner.close_graph(graph)


@pytest.mark.asyncio
async def test_close_clears_held_output_sink_associations_and_owned_tasks():
    runner = NodeOutputsRunner([])
    graph = priority_output_runtime(runner, include_sessions=True)
    sink_events: list[TimedChunk] = []
    runner.set_output_control_sink(graph.session_identity, sink_events.append)
    for name, identity in graph.nodes.items():
        runner.graph_node_associations[identity] = (graph.session_identity, name)
    graph.held_turn = 1
    graph.active_reply_turn = 2
    assert runner.apply_output_control(
        graph.session_identity, control_chunk(INTERRUPT, turn=2)
    )
    output = graph_control_output(graph.session_identity, TURN_DONE, 1)
    graph.retained_outputs.append((output, 20, "speaker"))
    graph.output_bytes = 20
    handoff = asyncio.get_running_loop().create_future()
    graph.terminal_handoffs[id(output)] = handoff
    pacer = graph.pacers["speaker"]
    pacer.pause(1, asyncio.get_running_loop().time())
    release = asyncio.Event()

    async def wait_for_release() -> None:
        await release.wait()

    waiting = asyncio.create_task(wait_for_release())
    graph.tasks.append(waiting)

    await runner.finish_graph_close(graph)

    assert graph.is_closing
    assert graph.held_turn is None and not graph.retained_outputs
    assert not graph.canonical_interrupts
    assert graph.output_control_sink is None
    assert handoff.result() is False
    assert waiting.cancelled()
    assert graph.output_bytes == 0
    assert all(
        identity not in runner.graph_node_associations
        for identity in graph.nodes.values()
    )


@pytest.mark.asyncio
async def test_an_interrupt_drops_the_turn_output_the_client_has_not_taken():
    """A target interrupt drops its unread audio; unrelated outputs and published controls stay queued."""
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
    """A graph whose `reader` node takes `writer` units, with the reader's node session registered and not pumped."""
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
async def test_a_node_chunk_over_max_chunk_bytes_enters_its_reader_as_fragments():
    sessions = SessionGraphRunner()
    graph, reader = fragment_runtime(sessions, SessionLimits(max_chunk_bytes=1024))
    unit = blob_unit(1, 5000)
    next_seq = await sessions.append_fragments(graph, "reader", unit, 0)
    pending = list(reader.pending)
    assert next_seq == len(pending) > 1
    assert [entry.chunk.seq for entry in pending] == list(range(next_seq))
    assert [entry.continues for entry in pending] == [True] * (next_seq - 1) + [False]
    assert all(entry.encoded_bytes <= 1024 for entry in pending)
    restored = join_fragments([entry.chunk for entry in pending])
    assert restored == replace(unit, seq=next_seq - 1)


@pytest.mark.asyncio
async def test_a_turn_interrupted_at_the_reader_takes_no_more_fragments():
    sessions = SessionGraphRunner()
    graph, reader = fragment_runtime(
        sessions, SessionLimits(max_chunk_bytes=1024, max_pending_chunks=2)
    )
    delivery = asyncio.create_task(
        sessions.append_fragments(graph, "reader", blob_unit(1, 5000), 0)
    )
    await wait_until(lambda: reader.pending_count == 2)
    graph.interrupted_turns["reader"] = {1}
    assert await asyncio.wait_for(delivery, OUTPUT_TIMEOUT_S) == 2
    assert [entry.continues for entry in reader.pending] == [True, True]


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
    """Each owner records the turn of every append it runs; the last answers with the digest of the blob it sees."""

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
        if self.name == "sink":
            digest = hashlib.sha256(chunk.payload["blob"]).hexdigest()
            context.emit(
                TimedChunk("text", 0, 0, chunk.seq, {"digest": digest}, format="text")
            )
        else:
            pass
        payload.data = {}
        return payload


def create_blob_stage(name: str, events: Queue[StageEvent]) -> SessionScheduler:
    if name == "front":
        return SessionScheduler(BlobWriter())
    else:
        return SessionScheduler(BlobReader(name, events))


@pytest.mark.asyncio
async def test_a_node_chunk_over_max_chunk_bytes_reaches_every_owner_of_its_reader_whole(
    tmp_path,
):
    factory = f"{__name__}.create_blob_stage"
    async with pipeline(
        tmp_path,
        other_terminals=("front",),
        factories={"source": factory, "sink": factory, "front": factory},
    ) as (coordinator, events, _):
        coordinator.session_graph = SessionGraph(
            nodes={
                "front": SessionNode(("front",), ("input",)),
                "relay": SessionNode(("source", "sink"), ("front:unit",)),
            },
            publish={"relay": ("text",)},
        )
        identity = await coordinator.open_session(
            OmniRequest(None), limits=SessionLimits(max_chunk_bytes=65536)
        )
        outputs = coordinator.session_outputs(identity)
        sizes = (300_000, 1000)
        for seq, size in enumerate(sizes):
            await coordinator.append_session(
                identity, TimedChunk(CONTROL, 0, 0, seq, {"size": size}, format="size")
            )
        received = []
        while len(received) < len(sizes):
            output = await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S)
            if output.format == "text":
                received.append(output.payload["digest"])
            else:
                pass
        assert received == [
            hashlib.sha256(blob_unit(turn, size).payload["blob"]).hexdigest()
            for turn, size in enumerate(sizes, start=1)
        ]
        log: list[StageEvent] = []

        def appended_turns(stage: str) -> list[int]:
            log.extend(event_log(events))
            return [event[3] for event in log if event[0:2] == ("append", stage)]

        await wait_until(lambda: appended_turns("sink") == [1, 2])
        assert appended_turns("source") == [1, 2]
        await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)
