# SPDX-License-Identifier: Apache-2.0
"""The Session graph runtime: node sessions joined by bounded edges, control edges and paced delivery."""

from __future__ import annotations

import asyncio
import logging
import math
import uuid
from collections import Counter, deque
from collections.abc import AsyncIterator, Coroutine
from dataclasses import replace

from sglang_omni.admission import QueueFullError
from sglang_omni.pipeline.session_delivery import DeliveryPacer
from sglang_omni.pipeline.sessions import (
    CanonicalInterrupt,
    CoordinatorSessions,
    NodeInbox,
    SessionGraphRuntime,
    admit_input,
    check_timing,
    output_chunk,
)
from sglang_omni.pipeline.types import SessionOutputBudgetError
from sglang_omni.proto import OmniRequest
from sglang_omni.proto.session import (
    GRAPH_INPUT,
    ControlEdge,
    OutputChunk,
    SessionGraph,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
    fragment_chunk,
    wire_size,
)
from sglang_omni.proto.streams import (
    AUDIO,
    AUDIO_FORMATS,
    CONTROL,
    INTERRUPT,
    MESSAGES,
    NODE_CONTROLS,
    OUTPUT_CONTROL_TYPES,
    REPLY_DELIVERED,
    REPLY_RETIRED,
    REPORT_CONTROLS,
    RESUME_OUTPUT,
    SESSION_CONTROL,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TURN_DONE,
    TURN_EMPTY,
    TURN_INTERRUPTED,
    TURN_QUEUED,
    TURN_STARTED,
    YIELD_OUTPUT,
    control_type,
    edge_event,
    holds_turn_end,
    is_interrupted_reply,
)

logger = logging.getLogger(__name__)

# Note (Junnan Li): A node's pending budget is a few units; a retry this short adds no audible latency.
FULL_QUEUE_RETRY_S = 0.005


class SessionGraphRunner(CoordinatorSessions):
    """Runs the coordinator's Session graphs over its node sessions."""

    def observe_graph_output(
        self,
        graph: SessionGraphRuntime,
        node_name: str,
        output: OutputChunk,
    ) -> bool:
        if graph.is_closing or graph.graph.reply_owner != node_name:
            return False
        else:
            pass
        event = control_type(output)
        if event == REPLY_RETIRED:
            if graph.active_reply_turn == output.turn:
                graph.active_reply_turn = None
            else:
                pass
            self.release_output_hold(graph, output.turn)
            return True
        elif event in (TURN_EMPTY, TURN_INTERRUPTED):
            if graph.active_reply_turn == output.turn:
                graph.active_reply_turn = None
            else:
                pass
            self.release_output_hold(graph, output.turn)
            return False
        elif output.format == MESSAGES or event == TURN_STARTED:
            if (
                output.turn is not None
                and output.turn not in graph.canonical_interrupts
                and not self.is_interrupted(graph, node_name, output)
            ):
                if (
                    graph.active_reply_turn is None
                    or output.turn > graph.active_reply_turn
                ):
                    graph.active_reply_turn = output.turn
                else:
                    pass
            else:
                pass
        elif event in OUTPUT_CONTROL_TYPES:
            if event == INTERRUPT:
                self.apply_output_control(
                    graph.session_identity, output_chunk(output), source_node=node_name
                )
                return False
            else:
                self.apply_output_control(graph.session_identity, output_chunk(output))
                return True
        else:
            pass
        return False

    def release_output_hold(self, graph: SessionGraphRuntime, turn: int | None) -> None:
        if turn is not None and graph.held_turn == turn:
            graph.held_turn = None
            now = asyncio.get_running_loop().time()
            for pacer in graph.pacers.values():
                pacer.resume(turn, now)
            graph.output_wake.set()
        else:
            pass

    def apply_output_control(
        self,
        graph_identity: SessionIdentity,
        event: TimedChunk,
        *,
        source_node: str | None = None,
    ) -> bool:
        """Apply a reply-scoped output command without waiting for delivery."""
        graph = self.graphs.get(graph_identity.id)
        command = control_type(event)
        if (
            graph is None
            or graph.session_identity != graph_identity
            or graph.is_closing
            or command not in OUTPUT_CONTROL_TYPES
            or graph.graph.reply_owner is None
            or event.turn is None
        ):
            return False
        else:
            pass
        turn = event.turn
        if command in (YIELD_OUTPUT, RESUME_OUTPUT) and (
            graph.active_reply_turn != turn or turn in graph.canonical_interrupts
        ):
            return False
        else:
            pass
        if command == YIELD_OUTPUT:
            if graph.held_turn is not None:
                return False
            else:
                graph.held_turn = turn
            now = asyncio.get_running_loop().time()
            for pacer in graph.pacers.values():
                pacer.pause(turn, now)
            self.retain_held_outputs(graph, turn)
            graph.output_wake.set()
        elif command == RESUME_OUTPUT:
            if graph.held_turn != turn:
                return False
            else:
                self.release_output_hold(graph, turn)
        else:
            if source_node is None and (
                graph.active_reply_turn != turn or turn in graph.canonical_interrupts
            ):
                return False
            else:
                pass
            delivery = graph.canonical_interrupts.get(turn)
            if delivery is None:
                audio_ms = self.fence_presentation(graph, event)
                self.notify_output_control(graph, event)
                delivery = CanonicalInterrupt()
                graph.canonical_interrupts[turn] = delivery
            else:
                audio_ms = delivery.delivered_audio_ms
            if graph.active_reply_turn == turn and (
                source_node is None or source_node == graph.graph.reply_owner
            ):
                graph.active_reply_turn = None
            else:
                pass
            if source_node is None:
                delivery.delivered_audio_ms = audio_ms
            elif (
                source_node == graph.graph.reply_owner
                and delivery.task is None
                and not delivery.routed
            ):
                delivery.delivered_audio_ms = {}
                targets = graph.graph.control_targets(source_node, INTERRUPT)
                fenced_targets = [
                    (target, edge)
                    for target, edge in targets
                    if self.fence_control_edge_now(graph, target, event)
                ]
                delivery.task = self.schedule_node_control_delivery(
                    graph,
                    source_node,
                    fenced_targets,
                    event,
                    audio_ms,
                )
            else:
                pass
            return True
        self.notify_output_control(graph, event)
        return True

    def notify_output_control(
        self, graph: SessionGraphRuntime, event: TimedChunk
    ) -> None:
        if graph.output_control_sink is not None:
            try:
                graph.output_control_sink(event)
            except Exception as error:
                graph.error = graph.error or error
                self.begin_graph_close(graph)
                raise
            else:
                pass
        else:
            pass

    def retain_held_outputs(self, graph: SessionGraphRuntime, turn: int) -> None:
        queued: list[tuple[OutputChunk, int, str] | None] = []
        while not graph.outputs.empty():
            item = graph.outputs.get_nowait()
            if item is None:
                queued.append(item)
            else:
                output, _, _ = item
                if output.turn == turn and self.is_presentation_output(
                    graph, item[2], output
                ):
                    graph.retained_outputs.append(item)
                else:
                    queued.append(item)
        for item in queued:
            graph.outputs.put_nowait(item)

    def purge_queued_outputs(
        self, graph: SessionGraphRuntime, turn: int, target: str | None = None
    ) -> None:
        """Drop a target's unread data, or only presentation output when unscoped."""
        queued: list[tuple[OutputChunk, int, str] | None] = []
        while not graph.outputs.empty():
            item = graph.outputs.get_nowait()
            if item is None:
                queued.append(item)
            else:
                output, size, name = item
                if target is None:
                    should_drop = output.turn == turn and self.is_presentation_output(
                        graph, name, output
                    )
                else:
                    should_drop = (
                        name == target
                        and output.turn == turn
                        and control_type(output) is None
                    )
                if should_drop:
                    graph.output_bytes -= size
                    self.resolve_terminal_handoff(graph, output, False)
                else:
                    queued.append(item)
        for item in queued:
            graph.outputs.put_nowait(item)
        retained: deque[tuple[OutputChunk, int, str]] = deque()
        while graph.retained_outputs:
            item = graph.retained_outputs.popleft()
            output, size, name = item
            if target is None:
                should_drop = output.turn == turn and self.is_presentation_output(
                    graph, name, output
                )
            else:
                should_drop = (
                    name == target
                    and output.turn == turn
                    and control_type(output) is None
                )
            if should_drop:
                graph.output_bytes -= size
                self.resolve_terminal_handoff(graph, output, False)
            else:
                retained.append(item)
        graph.retained_outputs = retained

    def fence_presentation(
        self, graph: SessionGraphRuntime, event: TimedChunk
    ) -> dict[str, float]:
        turn = event.turn
        assert turn is not None
        audio_ms = {
            name: pacer.delivered_ms(turn) for name, pacer in graph.pacers.items()
        }
        if graph.held_turn == turn:
            graph.held_turn = None
        else:
            pass
        for name, pacer in graph.pacers.items():
            graph.output_bytes -= pacer.purge(turn)
        self.purge_queued_outputs(graph, turn)
        graph.output_wake.set()
        return audio_ms

    def is_presentation_output(
        self, graph: SessionGraphRuntime, name: str, output: OutputChunk
    ) -> bool:
        event = control_type(output)
        return name in graph.pacers and (
            (output.kind == "data" and output.format in AUDIO_FORMATS)
            or event == TURN_DONE
        )

    def resolve_terminal_handoff(
        self, graph: SessionGraphRuntime, output: OutputChunk, was_handed_off: bool
    ) -> None:
        handoff = graph.terminal_handoffs.pop(id(output), None)
        if handoff is not None and not handoff.done():
            handoff.set_result(was_handed_off)
        else:
            pass

    def schedule_node_control_delivery(
        self,
        graph: SessionGraphRuntime,
        source_node: str,
        fenced_targets: list[tuple[str, ControlEdge]],
        event: TimedChunk,
        delivered_audio_ms: dict[str, float],
    ) -> asyncio.Task[None]:
        async def deliver() -> None:
            await self.deliver_node_control(
                graph, source_node, fenced_targets, event, delivered_audio_ms
            )

        task = asyncio.create_task(deliver())
        graph.tasks.append(task)
        task.add_done_callback(graph.tasks.remove)
        return task

    async def control_graph(
        self,
        graph: SessionGraphRuntime,
        event: TimedChunk,
        stages: list[str] | None,
        should_preempt: bool,
    ) -> None:
        if graph.is_closing:
            raise RuntimeError("session is closing")
        elif stages is not None:
            raise ValueError("a graph delivers a control along its control edges")
        else:
            pass
        event_type = control_type(event)
        if event_type in (YIELD_OUTPUT, RESUME_OUTPUT):
            raise ValueError("output controls are internal to the session runtime")
        else:
            pass
        targets = graph.graph.control_targets(GRAPH_INPUT, event_type)
        if not targets:
            raise ValueError(
                f"no node takes the control {event_type!r} from {GRAPH_INPUT!r}"
            )
        else:
            pass
        if event_type == INTERRUPT:
            if graph.graph.reply_owner is not None:
                if event.turn is None:
                    if graph.active_reply_turn is None:
                        return
                    else:
                        event = replace(event, turn=graph.active_reply_turn)
                else:
                    pass
                if not self.apply_output_control(graph.session_identity, event):
                    return
                else:
                    pass
            else:
                pass
        else:
            pass
        for target, edge in targets:
            await self.control_edge(
                graph, target, edge, event, should_preempt=should_preempt
            )

    async def control_edge(
        self,
        graph: SessionGraphRuntime,
        target: str,
        edge: ControlEdge,
        event: TimedChunk,
        *,
        should_preempt: bool = False,
    ) -> None:
        """Fence the event at the target, then deliver it to the target's owners."""
        event_type = control_type(event)
        if (
            event_type == INTERRUPT
            and target == graph.graph.reply_owner
            and edge.source == GRAPH_INPUT
        ):
            pass
        else:
            if not self.fence_control_edge_now(graph, target, event):
                return
            else:
                pass
        if event_type == INTERRUPT and target in graph.pacers:
            audio_ms = graph.pacers[target].delivered_ms(event.turn)
            await self.report_delivered(graph, target, event.turn, audio_ms)
        else:
            pass
        await self.deliver_control_edge(
            graph, target, edge, event, should_preempt=should_preempt
        )

    def fence_control_edge_now(
        self, graph: SessionGraphRuntime, target: str, event: TimedChunk
    ) -> bool:
        """Apply a target's local turn fence before any asynchronous feedback."""
        if control_type(event) == INTERRUPT and event.turn is not None:
            graph.interrupted_turns.setdefault(target, set()).add(event.turn)
            inbox = graph.inboxes[target]
            inbox.queued = deque(
                item
                for item in inbox.queued
                if item[0] == GRAPH_INPUT
                or not is_interrupted_reply(item[1], event.turn)
            )
            inbox.counts = Counter(source for source, _, _ in inbox.queued)
            inbox.wake.set()
            node = self.sessions[graph.nodes[target].id]
            kept = deque(
                pending
                for pending in node.pending
                if not is_interrupted_reply(pending.chunk, event.turn)
                or pending.chunk.seq in graph.client_sequences[target]
            )
            node.pending_count -= len(node.pending) - len(kept)
            node.pending_bytes -= sum(
                pending.encoded_bytes for pending in node.pending
            ) - sum(pending.encoded_bytes for pending in kept)
            node.pending = kept
            if target in graph.pacers:
                graph.output_bytes -= graph.pacers[target].purge(event.turn)
                self.purge_queued_outputs(graph, event.turn, target)
            else:
                pass
            graph.output_wake.set()
        else:
            pass
        if control_type(event) is None and self.is_interrupted(graph, target, event):
            return False
        else:
            return True

    async def deliver_control_edge(
        self,
        graph: SessionGraphRuntime,
        target: str,
        edge: ControlEdge,
        event: TimedChunk,
        *,
        should_preempt: bool = False,
    ) -> None:
        """Hand a fenced event to every owner of the target; a preempting interrupt also names the turn's appends already sent, other than the controls about the interruption, and every owner aborts them."""
        should_preempt = edge.should_preempt or should_preempt
        if (
            should_preempt
            and control_type(event) == INTERRUPT
            and event.turn is not None
        ):
            node = self.sessions[graph.nodes[target].id]
            # Note (Junnan Li): An append of the turn still being submitted is named once it is out, so no owner meets it after the control without its name.
            while node.in_flight_append == "accepted" and not node.is_closing:
                node.wake.clear()
                await node.wake.wait()
            preempted_request_ids = tuple(
                request_id
                for request_id, chunk in node.submitted_appends.items()
                if is_interrupted_reply(chunk, event.turn)
                and chunk.seq not in graph.client_sequences[target]
            )
        else:
            preempted_request_ids = ()
        await self.control_session(
            graph.nodes[target],
            event,
            should_preempt=should_preempt,
            is_ordered=edge.source == GRAPH_INPUT,
            preempted_request_ids=preempted_request_ids,
        )

    async def report_delivered(
        self,
        graph: SessionGraphRuntime,
        name: str,
        turn: int | None,
        audio_ms: float | None = None,
    ) -> None:
        """Send the readers of a paced node's controls the audio of an interrupted turn the connection took."""
        if turn is None:
            pass
        else:
            delivered = TimedChunk(
                CONTROL,
                0,
                0,
                0,
                {
                    "type": REPLY_DELIVERED,
                    "audio_ms": (
                        graph.pacers[name].delivered_ms(turn)
                        if audio_ms is None
                        else audio_ms
                    ),
                },
                format=SESSION_CONTROL,
                turn=turn,
            )
            for reader in graph.graph.reading_nodes(name, SESSION_CONTROL):
                await self.put_graph_inbox(graph, reader, name, delivered)

    async def open_graph(
        self,
        request: OmniRequest,
        *,
        graph: SessionGraph,
        limits: SessionLimits | None,
        session_id: str | None,
    ) -> SessionIdentity:
        """Open one node session per node, then route between them."""
        limits = limits or SessionLimits()
        session_id = session_id or str(uuid.uuid4())
        if session_id in self.sessions or session_id in self.graphs:
            raise ValueError("session ID already reserved")
        else:
            pass
        nodes = await self.open_graph_nodes(request, graph, limits, session_id)
        runtime = SessionGraphRuntime(
            session_identity=SessionIdentity(session_id, self.next_open_index),
            graph=graph,
            nodes=nodes,
            limits=limits,
            inboxes={name: NodeInbox() for name in nodes},
            outputs=asyncio.Queue(maxsize=limits.max_output_chunks),
            pacers={
                name: DeliveryPacer(self.max_output_lead_ms, asyncio.Event())
                for name, formats in graph.publish.items()
                if AUDIO_FORMATS & set(formats)
            },
            client_sequences={name: {} for name in nodes},
        )
        self.next_open_index += 1
        self.graphs[session_id] = runtime
        for name, identity in nodes.items():
            self.graph_node_associations[identity] = (runtime.session_identity, name)
        self.start_graph_tasks(runtime)
        return runtime.session_identity

    async def open_graph_nodes(
        self,
        request: OmniRequest,
        graph: SessionGraph,
        limits: SessionLimits,
        session_id: str,
    ) -> dict[str, SessionIdentity]:
        """Open the node sessions upstream first; a failed open closes the ones already open."""
        input_nodes = graph.input_nodes()
        nodes: dict[str, SessionIdentity] = {}
        try:
            for name in graph.order():
                node = graph.nodes[name]
                nodes[name] = await self.open_route(
                    request,
                    stages=list(node.stages),
                    # Note (Junnan Li): A node fed only by other nodes may wait a whole conversation; the input nodes bound the idle time.
                    limits=(
                        limits
                        if name in input_nodes
                        else replace(limits, idle_timeout_s=math.inf)
                    ),
                    session_id=f"{session_id}:{name}",
                    is_node=True,
                )
        except BaseException:
            for identity in reversed(list(nodes.values())):
                await self.close_session(identity)
            raise
        return nodes

    def start_graph_tasks(self, graph: SessionGraphRuntime) -> None:
        """Start, per node, the task feeding its inbox, the task routing its outputs and, with a pacer, the task delivering them."""
        for name in graph.nodes:
            graph.forwarders.append(
                self.graph_task(graph, name, self.forward_graph_inputs(graph, name))
            )
            graph.tasks.append(
                self.graph_task(graph, name, self.route_graph_outputs(graph, name))
            )
        for name in graph.pacers:
            graph.tasks.append(
                self.graph_task(graph, name, self.deliver_paced_outputs(graph, name))
            )

    def graph_task(
        self,
        graph: SessionGraphRuntime,
        name: str,
        coroutine: Coroutine[None, None, None],
    ) -> asyncio.Task[None]:
        task = asyncio.create_task(coroutine)

        def done(task: asyncio.Task[None]) -> None:
            if task.cancelled() or graph.is_closing:
                return
            else:
                error = task.exception()
                if error is None:
                    error = RuntimeError(f"graph node {name!r} session ended")
                else:
                    logger.warning(
                        f"graph {graph.session_identity.id} node {name} failed",
                        exc_info=error,
                    )
                graph.error = graph.error or error
                self.begin_graph_close(graph)

        task.add_done_callback(done)
        return task

    def append_graph(self, graph: SessionGraphRuntime, chunk: TimedChunk) -> int:
        """Hand client input to every node reading it; rejected input keeps its seq."""
        if graph.is_closing:
            raise RuntimeError("session is closing")
        elif graph.end_input is not None:
            raise ValueError("input after EOS")
        elif chunk.seq != graph.next_input:
            raise ValueError("input seq must be contiguous within an open index")
        else:
            check_timing(chunk, graph.modality_end_ms)
        chunk, _ = admit_input(
            chunk, graph.limits, graph.modality_end_ms, graph.ended_modalities
        )
        reading_nodes = graph.graph.reading_nodes(GRAPH_INPUT, chunk.format)
        full = [
            name
            for name in reading_nodes
            if graph.inboxes[name].counts[GRAPH_INPUT]
            >= self.edge_capacity(graph, name, GRAPH_INPUT)
        ]
        # Note (Junnan Li): Every input the append confirms, its own or a dropped one, needs an output slot before anything changes.
        dropped_inputs = Counter(
            next(
                seq
                for source, _, seq in graph.inboxes[name].queued
                if source == GRAPH_INPUT
            )
            for name in full
        )
        confirmations = sum(
            count == graph.pending_input_done[seq]
            for seq, count in dropped_inputs.items()
        ) + (0 if reading_nodes else 1)
        if any(
            graph.graph.nodes[name].bound(GRAPH_INPUT).overflow == "block"
            for name in full
        ) or (
            graph.outputs.maxsize > 0
            and graph.outputs.qsize() + confirmations > graph.outputs.maxsize
        ):
            raise QueueFullError()
        else:
            pass
        if reading_nodes:
            graph.pending_input_done[chunk.seq] = len(reading_nodes)
        else:
            self.emit_graph_input_done(graph, GRAPH_INPUT, chunk)
        for name in full:
            inbox = graph.inboxes[name]
            index = next(
                i for i, item in enumerate(inbox.queued) if item[0] == GRAPH_INPUT
            )
            _, dropped, _ = inbox.queued[index]
            del inbox.queued[index]
            inbox.counts[GRAPH_INPUT] -= 1
            self.confirm_graph_input(graph, name, dropped)
        for name in reading_nodes:
            inbox = graph.inboxes[name]
            inbox.queued.append((GRAPH_INPUT, chunk, chunk.seq))
            inbox.counts[GRAPH_INPUT] += 1
            inbox.wake.set()
        if chunk.eos:
            graph.end_input = chunk
            for pacer in graph.pacers.values():
                pacer.end_input()
        else:
            pass
        graph.modality_end_ms[chunk.modality] = chunk.t_start_ms + chunk.duration_ms
        if chunk.eos:
            graph.ended_modalities.add(chunk.modality)
        else:
            pass
        graph.next_input += 1
        return chunk.seq

    def edge_capacity(
        self, graph: SessionGraphRuntime, target: str, source: str
    ) -> int:
        capacity = graph.graph.nodes[target].bound(source).capacity
        if capacity is None:
            return graph.limits.max_pending_chunks
        else:
            return capacity

    def is_interrupted(
        self, graph: SessionGraphRuntime, target: str, chunk: TimedChunk
    ) -> bool:
        return (
            chunk.turn is not None
            and chunk.turn in graph.interrupted_turns.get(target, ())
            and is_interrupted_reply(chunk, chunk.turn)
        )

    async def put_graph_inbox(
        self, graph: SessionGraphRuntime, target: str, source: str, chunk: TimedChunk
    ) -> None:
        """Queue a node's chunk on its edge into `target`; a full edge holds the producer or drops its own oldest chunk, and a chunk of any turn interrupted at `target` is dropped."""
        inbox = graph.inboxes[target]
        capacity = self.edge_capacity(graph, target, source)
        overflow = graph.graph.nodes[target].bound(source).overflow
        while (
            overflow == "block"
            and inbox.counts[source] >= capacity
            and not self.is_interrupted(graph, target, chunk)
        ):
            inbox.wake.clear()
            await inbox.wake.wait()
        if self.is_interrupted(graph, target, chunk):
            return
        elif overflow == "drop_oldest" and inbox.counts[source] >= capacity:
            del inbox.queued[
                next(i for i, item in enumerate(inbox.queued) if item[0] == source)
            ]
            inbox.counts[source] -= 1
        else:
            pass
        inbox.queued.append((source, chunk, None))
        inbox.counts[source] += 1
        inbox.wake.set()
        graph.eos_wake.set()

    async def forward_graph_inputs(self, graph: SessionGraphRuntime, name: str) -> None:
        """Append one node's inbox in that node's own seq order; a chunk leaves the inbox once its node session accepts it.

        A node's chunk over the node session's max_chunk_bytes leaves the
        inbox as its fragments start to enter; the client's input was
        admitted within the same bound.
        """
        identity = graph.nodes[name]
        inbox = graph.inboxes[name]
        max_chunk_bytes = self.sessions[identity.id].limits.max_chunk_bytes
        seq = 0
        deadline: float | None = None
        while True:
            if not inbox.queued:
                inbox.wake.clear()
                await inbox.wake.wait()
                continue
            else:
                source, chunk, client_seq = inbox.queued[0]
            if chunk.eos and client_seq is not None:
                earlier = graph.graph.order()[: graph.graph.order().index(name)]
                waiting = (
                    set(earlier)
                    & set(graph.graph.reading_nodes(GRAPH_INPUT, chunk.format))
                    - graph.eos_confirmed
                )
                node = graph.graph.nodes[name]
                # Note (Junnan Li): A node with a feedback edge takes the client EOS after the open turns end, so it still reads their replies' feedback.
                if waiting or (
                    graph.open_turns
                    and any(node.bound(source).feedback for source in node.edges())
                ):
                    if len(inbox.queued) > 1:
                        inbox.queued.rotate(-1)
                    else:
                        graph.eos_wake.clear()
                        await graph.eos_wake.wait()
                    continue
                else:
                    pass
            else:
                pass
            if (
                client_seq is None
                and wire_size(replace(chunk, seq=seq).to_dict()) > max_chunk_bytes
            ):
                inbox.queued.popleft()
                inbox.counts[source] -= 1
                inbox.wake.set()
                seq = await self.append_fragments(graph, name, chunk, seq)
                deadline = None
                continue
            else:
                pass
            try:
                await self.append_session(identity, replace(chunk, seq=seq))
            except QueueFullError:
                deadline = self.full_input_deadline(graph, name, seq, deadline)
                await asyncio.sleep(FULL_QUEUE_RETRY_S)
            else:
                # Note (Junnan Li): The append completes without yielding, so the head is still the chunk it took.
                inbox.queued.popleft()
                inbox.counts[source] -= 1
                inbox.wake.set()
                if client_seq is not None:
                    graph.client_sequences[name][seq] = client_seq
                else:
                    pass
                seq += 1
                deadline = None

    async def append_fragments(
        self, graph: SessionGraphRuntime, name: str, chunk: TimedChunk, seq: int
    ) -> int:
        """Append a node's chunk over max_chunk_bytes to node `name` as fragments from `seq`; returns the seq after the last one taken.

        Every fragment but the last continues: the node session sends it to
        its route's first owner, which holds it until the append of the last
        restores the chunk. Once the chunk's turn is interrupted at `name`,
        no more of its fragments enter, and the first owner drops the ones
        it holds when input of another turn arrives.
        """
        identity = graph.nodes[name]
        fragments = fragment_chunk(
            chunk, seq, self.sessions[identity.id].limits.max_chunk_bytes
        )
        fragment, continues = next(fragments)
        deadline: float | None = None
        while not self.is_interrupted(graph, name, chunk):
            try:
                await self.append_session(identity, fragment, continues=continues)
            except QueueFullError:
                deadline = self.full_input_deadline(graph, name, fragment.seq, deadline)
                await asyncio.sleep(FULL_QUEUE_RETRY_S)
            else:
                if continues:
                    fragment, continues = next(fragments)
                    deadline = None
                else:
                    return fragment.seq + 1
        return fragment.seq

    def full_input_deadline(
        self,
        graph: SessionGraphRuntime,
        name: str,
        seq: int,
        deadline: float | None,
    ) -> float:
        """When node `name` must have taken input seq `seq` it refused as full; past it, the refusal fails the graph."""
        now = asyncio.get_running_loop().time()
        if deadline is None:
            return now + graph.limits.operation_timeout_s
        elif now >= deadline:
            raise TimeoutError(
                f"graph node {name!r} rejected input seq {seq} for "
                f"{graph.limits.operation_timeout_s} s"
            ) from None
        else:
            return deadline

    async def route_graph_outputs(self, graph: SessionGraphRuntime, name: str) -> None:
        """Deliver one node's outputs to its readers and, when published, to the client.

        A node with a pacer hands it what it publishes, and its published
        turn.done reaches the readers only when the pacer releases it; a
        node without one gets its published turn.done back once published.
        A control is fenced at its targets at once and reaches their owners
        in the background: until it has, the node's input confirmations and
        the outputs only the client hears go on, and every other output waits.
        """
        delivery: asyncio.Task[None] | None = None
        delivery_record: CanonicalInterrupt | None = None

        def clear_delivery(completed_delivery: asyncio.Task[None]) -> None:
            nonlocal delivery, delivery_record
            if (
                delivery_record is not None
                and delivery_record.task is completed_delivery
            ):
                delivery_record.task = None
                delivery_record.routed = True
            else:
                pass
            delivery = None
            delivery_record = None

        async for output in self.session_outputs(graph.nodes[name]):
            if output.kind == "input_done":
                client_seq = graph.client_sequences[name].pop(output.input_seq, None)
                if client_seq is None:
                    pass
                else:
                    self.confirm_graph_input(
                        graph,
                        name,
                        TimedChunk(
                            output.modality,
                            output.t_start_ms,
                            output.duration_ms,
                            client_seq,
                            None,
                            format=output.format,
                            eos=output.eos,
                        ),
                    )
                continue
            else:
                pass
            chunk = output_chunk(output)
            if self.is_interrupted(graph, name, chunk):
                continue
            else:
                pass
            is_published = self.is_client_output(graph, name, chunk)
            control_targets = graph.graph.control_targets(name, edge_event(chunk))
            pacer = graph.pacers.get(name)
            readers = graph.graph.reading_nodes(name, output.format)
            if delivery is None or (
                is_published
                and not control_targets
                and not readers
                and pacer is None
                and control_type(chunk) != TURN_DONE
            ):
                pass
            else:
                await delivery
                clear_delivery(delivery)
            canonical = (
                graph.canonical_interrupts.get(chunk.turn)
                if name == graph.graph.reply_owner
                and control_type(chunk) == INTERRUPT
                and chunk.turn is not None
                else None
            )
            if canonical is not None and canonical.routed:
                pass
            elif canonical is not None and canonical.task is not None:
                delivery = canonical.task
                delivery_record = canonical
            else:
                fenced_targets = []
                for target, edge in control_targets:
                    if self.fence_control_edge_now(graph, target, chunk):
                        fenced_targets.append((target, edge))
                    else:
                        pass
                if fenced_targets:
                    if canonical is not None:
                        delivered_audio_ms = canonical.delivered_audio_ms
                        canonical.delivered_audio_ms = {}
                    else:
                        delivered_audio_ms = {
                            target: graph.pacers[target].delivered_ms(chunk.turn)
                            for target, _ in fenced_targets
                            if target in graph.pacers and chunk.turn is not None
                        }
                    delivery = self.schedule_node_control_delivery(
                        graph, name, fenced_targets, chunk, delivered_audio_ms
                    )
                    if canonical is not None:
                        canonical.task = delivery
                        delivery_record = canonical
                    else:
                        pass
                else:
                    pass
            if control_targets and not (
                is_published and control_type(chunk) in REPORT_CONTROLS
            ):
                continue
            else:
                pass
            if is_published and graph.graph.shared_timeline:
                output = self.time_graph_output(graph, name, output)
                chunk = output_chunk(output)
            else:
                pass
            if not holds_turn_end(chunk, pacer is not None, is_published):
                for reader in readers:
                    await self.put_graph_inbox(graph, reader, name, chunk)
                    # Note (ruoyu): The chunk passed the fence before a full edge held it, and the interrupt may have landed during the wait.
                    if self.is_interrupted(graph, name, chunk):
                        break
                    else:
                        pass
            else:
                pass
            if self.is_interrupted(graph, name, chunk):
                continue
            else:
                pass
            if is_published and pacer is not None:
                size = self.reserve_graph_output(graph, name, output)
                graph.output_bytes -= pacer.offer(output, size)
            elif is_published:
                published = await self.publish_graph_output(
                    graph, name, output, self.reserve_graph_output(graph, name, output)
                )
                if published:
                    self.return_turn_end(graph.nodes[name], output)
                else:
                    pass
            else:
                pass
        if delivery is None:
            pass
        else:
            await delivery
            clear_delivery(delivery)

    async def deliver_node_control(
        self,
        graph: SessionGraphRuntime,
        name: str,
        fenced_targets: list[tuple[str, ControlEdge]],
        chunk: TimedChunk,
        delivered_audio_ms: dict[str, float],
    ) -> None:
        """Deliver node `name`'s fenced control to its targets' owners in edge order; a failure outside a close fails the graph."""
        try:
            for target, edge in fenced_targets:
                if control_type(chunk) == INTERRUPT and target in graph.pacers:
                    await self.report_delivered(
                        graph,
                        target,
                        chunk.turn,
                        delivered_audio_ms.get(target),
                    )
                else:
                    pass
                await self.deliver_control_edge(graph, target, edge, chunk)
        except Exception as error:
            if graph.is_closing:
                pass
            else:
                logger.warning(
                    f"graph {graph.session_identity.id} node {name} control failed",
                    exc_info=error,
                )
                graph.error = graph.error or error
                self.begin_graph_close(graph)

    def is_client_output(
        self, graph: SessionGraphRuntime, name: str, chunk: TimedChunk
    ) -> bool:
        """Whether a node output reaches the client: its format is published, it is no node control, and a report comes from a node no other node reads it from."""
        event = control_type(chunk)
        if not graph.graph.is_published(name, chunk.format) or event in NODE_CONTROLS:
            return False
        elif event in REPORT_CONTROLS:
            return not graph.graph.reading_nodes(name, chunk.format)
        else:
            return True

    def time_graph_output(
        self, graph: SessionGraphRuntime, name: str, output: OutputChunk
    ) -> OutputChunk:
        """Timestamp published reply chunks on the graph's shared media clock; a plugin stream of node `name` keeps its stamps and moves no clock."""
        input_end_ms = graph.modality_end_ms.get(AUDIO, 0.0)
        event = control_type(output)
        if (name, output.format) in graph.graph.plugin_streams:
            return output
        elif output.format in AUDIO_FORMATS:
            start = max(graph.output_end_ms, graph.reply_start_ms)
            graph.output_end_ms = start + output.duration_ms
        elif event == TURN_STARTED:
            start = max(graph.output_end_ms, input_end_ms)
            graph.reply_start_ms = start
        elif event == TURN_DONE:
            start = max(graph.output_end_ms, graph.reply_start_ms)
        elif event == TURN_INTERRUPTED:
            graph.output_end_ms = input_end_ms
            start = input_end_ms
        elif event in (SPEECH_STARTED, SPEECH_STOPPED):
            return output
        else:
            start = input_end_ms
        return replace(output, t_start_ms=start)

    async def deliver_paced_outputs(
        self, graph: SessionGraphRuntime, name: str
    ) -> None:
        """Publish what one node's pacer releases; a released turn.done reaches the readers and returns to the node as a control."""
        pacer = graph.pacers[name]
        loop = asyncio.get_running_loop()
        while True:
            pacer.unsent.extend(pacer.release(loop.time()))
            while pacer.unsent:
                # Note (Junnan Li): A released chunk waits in the pacer, where an interrupt still drops it, until the client's queue has room.
                ready_output = pacer.pop_ready_unsent()
                if ready_output is None:
                    break
                else:
                    pass
                output, size = ready_output
                if self.is_output_interrupted(graph, name, output):
                    graph.output_bytes -= size
                    continue
                else:
                    pass
                handoff = None
                if (
                    control_type(output) == TURN_DONE
                    and graph.graph.reply_owner is not None
                ):
                    handoff = loop.create_future()
                else:
                    pass
                published = await self.publish_graph_output(
                    graph, name, output, size, terminal_handoff=handoff
                )
                if published and handoff is not None:
                    published = await handoff
                else:
                    pass
                if published:
                    if control_type(output) == TURN_DONE:
                        for reader in graph.graph.reading_nodes(name, output.format):
                            await self.put_graph_inbox(
                                graph, reader, name, output_chunk(output)
                            )
                    else:
                        pass
                    self.return_turn_end(graph.nodes[name], output)
                else:
                    pass
            await pacer.wait()

    async def publish_graph_output(
        self,
        graph: SessionGraphRuntime,
        name: str,
        output: OutputChunk,
        size: int,
        *,
        terminal_handoff: asyncio.Future[bool] | None = None,
    ) -> bool:
        """Queue a node output for client handoff without releasing its byte budget."""
        event = control_type(output)
        published = replace(
            output,
            session_identity=graph.session_identity,
            input_seq=max(graph.next_input - 1, 0),
        )
        if graph.graph.reply_owner is None:
            published = replace(published, seq=graph.next_output)
            graph.next_output += 1
        else:
            pass
        if graph.is_closing:
            if terminal_handoff is not None:
                terminal_handoff.set_result(False)
            else:
                pass
            return False
        elif self.is_output_interrupted(graph, name, published):
            graph.output_bytes -= size
            if terminal_handoff is not None:
                terminal_handoff.set_result(False)
            else:
                pass
            return False
        else:
            pass
        if terminal_handoff is not None:
            graph.terminal_handoffs[id(published)] = terminal_handoff
        else:
            pass
        if event == TURN_QUEUED:
            graph.open_turns.add(output.turn)
        elif event in (TURN_DONE, TURN_EMPTY, TURN_INTERRUPTED):
            if terminal_handoff is None:
                graph.open_turns.discard(output.turn)
                graph.eos_wake.set()
            else:
                pass
        else:
            pass
        if (
            graph.graph.reply_owner is not None
            and graph.held_turn == output.turn
            and self.is_presentation_output(graph, name, published)
        ):
            graph.retained_outputs.append((published, size, name))
        else:
            await graph.outputs.put((published, size, name))
            if graph.is_closing:
                self.resolve_terminal_handoff(graph, published, False)
                return False
            elif self.is_output_interrupted(graph, name, published):
                if (
                    graph.graph.reply_owner is not None
                    and published.turn is not None
                    and name in graph.pacers
                    and published.turn in graph.canonical_interrupts
                ):
                    self.purge_queued_outputs(graph, published.turn)
                elif published.turn is not None:
                    self.purge_queued_outputs(graph, published.turn, name)
                else:
                    pass
                return False
            else:
                pass
            if (
                graph.graph.reply_owner is not None
                and graph.held_turn == published.turn
                and self.is_presentation_output(graph, name, published)
            ):
                self.retain_held_outputs(graph, graph.held_turn)
            else:
                pass
        graph.output_wake.set()
        return True

    def is_output_interrupted(
        self, graph: SessionGraphRuntime, name: str, output: OutputChunk
    ) -> bool:
        return (
            output.kind == "data"
            and control_type(output) is None
            and name in graph.pacers
            and self.is_interrupted(graph, name, output)
        ) or (
            name in graph.pacers
            and output.turn is not None
            and output.turn in graph.canonical_interrupts
            and self.is_presentation_output(graph, name, output)
        )

    def reserve_graph_output(
        self, graph: SessionGraphRuntime, name: str, output: OutputChunk
    ) -> int:
        """Count an output against max_output_bytes until the client takes it; over the budget fails the graph."""
        size = wire_size(output.to_dict())
        if graph.output_bytes + size > graph.limits.max_output_bytes:
            raise SessionOutputBudgetError(
                f"output of graph node {name!r} exceeds max_output_bytes "
                f"{graph.limits.max_output_bytes}; the client is not reading"
            )
        else:
            graph.output_bytes += size
        return size

    def confirm_graph_input(
        self, graph: SessionGraphRuntime, name: str, chunk: TimedChunk
    ) -> None:
        """One reader is done with the client's input `chunk`, by taking or by dropping it; the client hears of it once every reader is."""
        if chunk.eos:
            graph.eos_confirmed.add(name)
            graph.eos_wake.set()
        else:
            pass
        graph.pending_input_done[chunk.seq] -= 1
        if graph.pending_input_done[chunk.seq] == 0:
            del graph.pending_input_done[chunk.seq]
            if chunk.eos:
                graph.drain_task = asyncio.create_task(
                    self.drain_graph(graph, name, chunk)
                )
                graph.tasks.append(graph.drain_task)
            else:
                self.emit_graph_input_done(graph, name, chunk)
        else:
            pass

    async def drain_graph(
        self, graph: SessionGraphRuntime, name: str, chunk: TimedChunk
    ) -> None:
        """EOS confirms only after routed work and published reply turns finish."""
        deadline = asyncio.get_running_loop().time() + graph.limits.operation_timeout_s
        try:
            while (
                graph.open_turns
                or graph.pending_input_done
                or any(inbox.queued for inbox in graph.inboxes.values())
                or any(
                    self.sessions[identity.id].pending_count
                    or self.sessions[identity.id].outputs
                    for identity in graph.nodes.values()
                )
                or any(pacer.items for pacer in graph.pacers.values())
                or graph.retained_outputs
            ):
                if asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError("Session graph did not drain after EOS")
                else:
                    await asyncio.sleep(FULL_QUEUE_RETRY_S)
            self.emit_graph_input_done(graph, name, chunk)
        except Exception as error:
            graph.error = graph.error or error
            self.begin_graph_close(graph)

    def emit_graph_input_done(
        self, graph: SessionGraphRuntime, name: str, chunk: TimedChunk
    ) -> None:
        output = OutputChunk(
            session_identity=graph.session_identity,
            seq=graph.next_output if graph.graph.reply_owner is None else 0,
            input_seq=chunk.seq,
            modality=chunk.modality,
            t_start_ms=chunk.t_start_ms,
            duration_ms=chunk.duration_ms,
            payload=None,
            format=chunk.format,
            eos=chunk.eos,
            kind="input_done",
        )
        if graph.outputs.full():
            raise SessionOutputBudgetError(
                f"graph node {name!r} confirmed input seq {chunk.seq} while "
                "max_output_chunks outputs wait for the client"
            )
        else:
            graph.outputs.put_nowait(
                (output, self.reserve_graph_output(graph, name, output), name)
            )
            if graph.graph.reply_owner is None:
                graph.next_output += 1
            else:
                pass
            graph.output_wake.set()

    async def graph_outputs(
        self, graph: SessionGraphRuntime
    ) -> AsyncIterator[OutputChunk]:
        if graph.has_output_consumer:
            raise RuntimeError("session already has an output consumer")
        else:
            graph.has_output_consumer = True
        try:
            while True:
                if graph.graph.reply_owner is None:
                    if graph.is_closing:
                        break
                    else:
                        pass
                    item = await graph.outputs.get()
                    if item is None:
                        break
                    else:
                        pass
                else:
                    while True:
                        graph.output_wake.clear()
                        if graph.held_turn is None and graph.retained_outputs:
                            item = graph.retained_outputs.popleft()
                        else:
                            try:
                                item = graph.outputs.get_nowait()
                            except asyncio.QueueEmpty:
                                await graph.output_wake.wait()
                                continue
                            else:
                                pass
                        break
                    if item is None:
                        break
                    else:
                        pass
                output, size, name = item
                if graph.is_closing:
                    graph.output_bytes -= size
                    self.resolve_terminal_handoff(graph, output, False)
                    continue
                elif self.is_output_interrupted(graph, name, output):
                    graph.output_bytes -= size
                    self.resolve_terminal_handoff(graph, output, False)
                    continue
                elif (
                    graph.graph.reply_owner is not None
                    and graph.held_turn == output.turn
                    and self.is_presentation_output(graph, name, output)
                ):
                    graph.retained_outputs.append((output, size, name))
                    continue
                else:
                    pass
                graph.output_bytes -= size
                if name in graph.pacers:
                    graph.pacers[name].sent(output)
                else:
                    pass
                if graph.graph.reply_owner is None:
                    handed_output = output
                else:
                    handed_output = replace(output, seq=graph.next_output)
                    graph.next_output += 1
                self.resolve_terminal_handoff(graph, output, True)
                if control_type(output) in (TURN_DONE, TURN_EMPTY, TURN_INTERRUPTED):
                    graph.open_turns.discard(output.turn)
                    self.release_output_hold(graph, output.turn)
                    graph.eos_wake.set()
                    if graph.active_reply_turn == output.turn:
                        graph.active_reply_turn = None
                    else:
                        pass
                else:
                    pass
                yield handed_output
            if graph.error is not None:
                raise graph.error
            else:
                return
        finally:
            graph.has_output_consumer = False
            await asyncio.shield(self.close_graph(graph))

    def begin_graph_close(self, graph: SessionGraphRuntime) -> None:
        if graph.close_task is None:
            graph.close_task = self.owned_session_task(self.finish_graph_close(graph))
        else:
            pass

    async def close_graph(self, graph: SessionGraphRuntime) -> None:
        self.begin_graph_close(graph)
        assert graph.close_task is not None
        await asyncio.shield(graph.close_task)

    async def stop_graph_tasks(
        self, graph: SessionGraphRuntime, tasks: list[asyncio.Task[None]]
    ) -> None:
        """Cancel the tasks and wait for them; the first that failed instead of stopping fails the graph."""
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks)
        else:
            pass
        for task in tasks:
            if not task.cancelled() and task.exception() is not None:
                graph.error = graph.error or task.exception()
            else:
                pass

    async def finish_graph_close(self, graph: SessionGraphRuntime) -> None:
        """Stop input, close the nodes downstream first (`nodes` holds them upstream first), then stop routing."""
        graph.is_closing = True
        graph.output_wake.set()
        graph.held_turn = None
        graph.retained_outputs.clear()
        graph.active_reply_turn = None
        for pacer in graph.pacers.values():
            pacer.items.clear()
            pacer.unsent.clear()
            pacer.paused_at = None
            pacer.paused_turn = None
            pacer.wake.set()
        for handoff in graph.terminal_handoffs.values():
            if not handoff.done():
                handoff.set_result(False)
            else:
                pass
        graph.terminal_handoffs.clear()
        await self.stop_graph_tasks(graph, graph.forwarders)
        unclosed: dict[str, Exception] = {}
        for name, identity in reversed(list(graph.nodes.items())):
            node = self.sessions.get(identity.id)
            try:
                await self.close_session(identity)
            except Exception as exc:
                unclosed[name] = exc
            if node is not None and node.error is not None:
                graph.error = graph.error or node.error
            else:
                pass
        if unclosed:
            graph.cleanup_error = RuntimeError(
                f"graph nodes {sorted(unclosed)} did not close: {unclosed}"
            )
            graph.cleanup_error.__cause__ = next(iter(unclosed.values()))
            graph.error = graph.error or next(iter(unclosed.values()))
        else:
            pass
        await self.stop_graph_tasks(graph, graph.tasks)
        # Note (Junnan Li): Close fences output like a route close; queued data is dropped.
        while not graph.outputs.empty():
            item = graph.outputs.get_nowait()
            if item is None:
                pass
            else:
                output, _, _ = item
                self.resolve_terminal_handoff(graph, output, False)
        graph.output_bytes = 0
        graph.outputs.put_nowait(None)
        graph.output_wake.set()
        graph.output_control_sink = None
        graph.canonical_interrupts.clear()
        self.graphs.pop(graph.session_identity.id, None)
        for identity in graph.nodes.values():
            self.graph_node_associations.pop(identity, None)
        self.notify_session_closed()
