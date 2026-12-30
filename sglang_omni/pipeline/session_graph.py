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
    CoordinatorSessions,
    NodeInbox,
    SessionGraphRuntime,
    admit_input,
    check_timing,
    output_chunk,
)
from sglang_omni.pipeline.tentative_barge_in import (
    OutputControlDecision,
    TentativeBargeInPolicy,
)
from sglang_omni.pipeline.types import SessionOutputBudgetError
from sglang_omni.proto import OmniRequest
from sglang_omni.proto.session import (
    GRAPH_INPUT,
    TENTATIVE_BARGE_IN_METADATA_KEY,
    ControlEdge,
    OutputChunk,
    SessionGraph,
    SessionIdentity,
    SessionLimits,
    TentativeBargeInContext,
    TimedChunk,
    fragment_chunk,
    wire_size,
)
from sglang_omni.proto.streams import (
    AUDIO,
    AUDIO_FORMATS,
    CONFIGURE,
    CONTROL,
    INTERRUPT,
    MESSAGES,
    NODE_CONTROLS,
    REPLY_DELIVERED,
    REPLY_RETIRED,
    REPORT_CONTROLS,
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
    TRANSCRIPT_FORMAT,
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
    is_presentation_chunk,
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
    ) -> OutputChunk | None:
        if graph.is_closing:
            return output
        else:
            pass
        policy = graph.tentative_barge_in_policy
        output = self.observe_tentative_barge_in(graph, node_name, output)
        if output is None:
            return None
        else:
            pass
        if graph.graph.reply_owner != node_name:
            return output
        else:
            pass
        event = control_type(output)
        if event in (REPLY_RETIRED, TURN_EMPTY, TURN_INTERRUPTED):
            released = self.release_hold(graph, output.turn)
            if (
                released
                and event != TURN_INTERRUPTED
                and output.turn not in graph.interrupted_output
            ):
                resume = replace(output_chunk(output), payload={"type": RESUME_OUTPUT})
                self.notify_output_control(graph, resume)
            else:
                pass
            if graph.active_reply_turn == output.turn:
                graph.active_reply_turn = None
                graph.active_reply_origin_group_id = None
            else:
                pass
            if policy is not None and output.turn is not None:
                policy.reply_finished(output.turn)
            else:
                pass
        elif event == INTERRUPT:
            if policy is not None and output.turn is not None:
                policy.reply_finished(output.turn)
            else:
                pass
            self.apply_output_control(
                graph.session_identity,
                output_chunk(output),
                authoritative_interrupt=True,
            )
        elif output.format == MESSAGES or event == TURN_STARTED:
            was_active = graph.active_reply_turn == output.turn
            accepted = False
            if (
                output.turn is not None
                and output.turn not in graph.interrupted_output
                and not self.is_interrupted(graph, node_name, output_chunk(output))
            ):
                if (
                    graph.active_reply_turn is None
                    or output.turn >= graph.active_reply_turn
                ):
                    graph.active_reply_turn = output.turn
                    graph.active_reply_origin_group_id = output.payload.get(
                        TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID
                    )
                    accepted = True
                else:
                    pass
            else:
                pass
            if (
                policy is not None
                and accepted
                and not was_active
                and output.turn is not None
            ):
                origin_group_id = output.payload.get(TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID)
                decision = policy.reply_opened(output.turn, origin_group_id)
                self.apply_barge_in_decision(graph, decision)
            else:
                pass
        elif event in (YIELD_OUTPUT, RESUME_OUTPUT):
            self.apply_output_control(graph.session_identity, output_chunk(output))
        else:
            pass
        return output

    def observe_tentative_barge_in(
        self, graph: SessionGraphRuntime, node_name: str, output: OutputChunk
    ) -> OutputChunk | None:
        policy = graph.tentative_barge_in_policy
        sources = graph.tentative_barge_in_sources
        if policy is None or sources is None:
            return output
        elif (
            node_name == sources.speech_boundary_source
            and control_type(output) == SPEECH_STARTED
        ):
            payload = output.payload
            observation = policy.speech_started(
                payload[SPEECH_ID],
                graph.active_reply_turn,
                graph.active_reply_origin_group_id,
            )
            if observation is None:
                return None
            else:
                output = replace(
                    output,
                    payload={
                        **payload,
                        TENTATIVE_BARGE_IN_GROUP_ID: observation.group_id,
                    },
                )
                self.apply_barge_in_decision(graph, observation.output_control)
                return output
        elif (
            node_name == sources.transcript_source
            and output.format == TRANSCRIPT_FORMAT
            and output.payload["is_final"]
            and TENTATIVE_BARGE_IN_SPEECH_IDS in output.payload
        ):
            payload = output.payload
            observation = policy.transcript_final(
                payload[TENTATIVE_BARGE_IN_SPEECH_IDS],
                payload["text"],
                graph.active_reply_turn,
                graph.active_reply_origin_group_id,
            )
            if observation is None:
                return None
            else:
                annotations: dict[str, object] = {
                    TENTATIVE_BARGE_IN_GROUP_ID: observation.group_id,
                    TENTATIVE_BARGE_IN_GROUP_COMPLETE: observation.group_complete,
                }
                if observation.reply_turn is not None:
                    annotations[TENTATIVE_BARGE_IN_REPLY_TURN] = observation.reply_turn
                else:
                    pass
                output = replace(output, payload={**payload, **annotations})
                self.apply_barge_in_decision(graph, observation.output_control)
                return output
        else:
            return output

    def apply_barge_in_decision(
        self,
        graph: SessionGraphRuntime,
        decision: OutputControlDecision | None,
    ) -> None:
        if decision is None:
            return
        else:
            self.apply_output_control(
                graph.session_identity,
                TimedChunk(
                    CONTROL,
                    0,
                    0,
                    0,
                    {"type": decision.command},
                    format=SESSION_CONTROL,
                    turn=decision.reply_turn,
                ),
            )

    def apply_output_control(
        self,
        session_identity: SessionIdentity,
        event: TimedChunk,
        *,
        authoritative_interrupt: bool = False,
    ) -> bool:
        graph = self.graphs.get(session_identity.id)
        command = control_type(event)
        if (
            graph is None
            or graph.session_identity != session_identity
            or graph.is_closing
            or graph.graph.reply_owner is None
            or event.turn is None
        ):
            return False
        else:
            pass
        turn = event.turn
        if command == INTERRUPT:
            if turn in graph.interrupted_output or (
                not authoritative_interrupt and turn != graph.active_reply_turn
            ):
                return False
            else:
                self.fence_presentation(graph, turn)
                self.notify_output_control(graph, event)
                return True
        elif turn in graph.interrupted_output or turn != graph.active_reply_turn:
            return False
        elif command == YIELD_OUTPUT:
            if graph.end_input is not None or graph.held_turn == turn:
                return False
            else:
                graph.held_turn = turn
                now = asyncio.get_running_loop().time()
                for pacer in graph.pacers.values():
                    pacer.pause(turn, now)
                self.filter_presentation_outputs(graph, turn, retain=True)
                graph.output_wake.set()
                self.notify_output_control(graph, event)
                return True
        elif command == RESUME_OUTPUT:
            if graph.held_turn != turn:
                return False
            else:
                self.release_hold(graph, turn)
                self.notify_output_control(graph, event)
                return True
        else:
            return False

    def release_hold(self, graph: SessionGraphRuntime, turn: int | None) -> bool:
        if turn is not None and graph.held_turn == turn:
            graph.held_turn = None
            now = asyncio.get_running_loop().time()
            for pacer in graph.pacers.values():
                pacer.resume(turn, now)
            released = True
        else:
            released = False
        graph.output_wake.set()
        return released

    def notify_output_control(
        self, graph: SessionGraphRuntime, event: TimedChunk
    ) -> None:
        if graph.output_control_sink is not None:
            graph.output_control_sink(event)
        else:
            pass
        self.queue_reply_admission(graph, event)

    def queue_reply_admission(
        self, graph: SessionGraphRuntime, accepted_event: TimedChunk
    ) -> None:
        queue = graph.reply_admission_queue
        if queue is None or graph.is_closing:
            return
        else:
            pass
        event = TimedChunk(
            CONTROL,
            0,
            0,
            0,
            {"type": control_type(accepted_event)},
            format=SESSION_CONTROL,
            turn=accepted_event.turn,
        )
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            graph.error = graph.error or RuntimeError(
                "reply admission sender queue is full"
            )
            self.begin_graph_close(graph)
        else:
            pass

    def is_presentation_output(
        self,
        graph: SessionGraphRuntime,
        name: str,
        output: OutputChunk,
        turn: int,
    ) -> bool:
        return (
            name in graph.pacers
            and output.turn == turn
            and is_presentation_chunk(output)
        )

    def is_presentation_interrupted(
        self, graph: SessionGraphRuntime, name: str, output: OutputChunk
    ) -> bool:
        return (
            output.turn is not None
            and output.turn in graph.interrupted_output
            and self.is_presentation_output(graph, name, output, output.turn)
        )

    def filter_presentation_outputs(
        self, graph: SessionGraphRuntime, turn: int, *, retain: bool
    ) -> None:
        retained: deque[tuple[OutputChunk, int, str]] = deque()
        while graph.retained_outputs:
            item = graph.retained_outputs.popleft()
            output, size, name = item
            if self.is_presentation_output(graph, name, output, turn):
                if retain:
                    retained.append(item)
                else:
                    graph.output_bytes -= size
                    self.resolve_terminal_handoff(graph, name, turn, False)
            else:
                retained.append(item)
        kept: list[tuple[OutputChunk, int, str] | None] = []
        while not graph.outputs.empty():
            item = graph.outputs.get_nowait()
            if item is None:
                kept.append(None)
            elif self.is_presentation_output(graph, item[2], item[0], turn):
                if retain:
                    retained.append(item)
                else:
                    graph.output_bytes -= item[1]
                    self.resolve_terminal_handoff(graph, item[2], turn, False)
            else:
                kept.append(item)
        for item in kept:
            graph.outputs.put_nowait(item)
        graph.retained_outputs = retained

    def fence_presentation(self, graph: SessionGraphRuntime, turn: int) -> None:
        snapshot = {
            name: pacer.delivered_ms(turn) for name, pacer in graph.pacers.items()
        }
        # Delayed feedback must use this turn's count after the pacer advances.
        graph.interrupted_output[turn] = snapshot
        for pacer in graph.pacers.values():
            graph.output_bytes -= pacer.purge(turn, presentation_only=True)
        self.filter_presentation_outputs(graph, turn, retain=False)
        self.release_hold(graph, turn)
        if graph.active_reply_turn == turn:
            graph.active_reply_turn = None
            graph.active_reply_origin_group_id = None
        else:
            pass

    def resolve_terminal_handoff(
        self,
        graph: SessionGraphRuntime,
        name: str,
        turn: int | None,
        delivered: bool,
    ) -> bool:
        pending = graph.pending_terminals.get(name)
        if pending is not None and pending[0] == turn:
            graph.pending_terminals.pop(name)
            future = pending[1]
            if not future.done():
                future.set_result(delivered)
            else:
                pass
            return True
        else:
            return False

    async def control_graph(
        self,
        graph: SessionGraphRuntime,
        event: TimedChunk,
        stages: list[str] | None,
        should_preempt: bool,
    ) -> None:
        targets = graph.graph.control_targets(GRAPH_INPUT, control_type(event))
        if graph.is_closing:
            raise RuntimeError("session is closing")
        elif stages is not None:
            raise ValueError("a graph delivers a control along its control edges")
        elif not targets:
            raise ValueError(
                f"no node takes the control {control_type(event)!r} from {GRAPH_INPUT!r}"
            )
        else:
            pass
        if (
            control_type(event) == INTERRUPT
            and graph.graph.reply_owner is not None
            and event.turn is not None
        ):
            self.apply_output_control(graph.session_identity, event)
        else:
            pass
        for target_index, (target, edge) in enumerate(targets):
            try:
                if (
                    control_type(event) == INTERRUPT
                    and target == graph.graph.reply_owner
                    and edge.source == GRAPH_INPUT
                ):
                    await self.control_session(
                        graph.nodes[target],
                        event,
                        should_preempt=False,
                        is_ordered=True,
                        preempted_request_ids=(),
                    )
                else:
                    await self.control_edge(
                        graph, target, edge, event, should_preempt=should_preempt
                    )
            except QueueFullError:
                # note (shichangs): Even the first node may have delivered to one of its owners.
                identity = graph.nodes[target]
                node = self.sessions.get(identity.id)
                if not graph.is_closing and (
                    target_index > 0
                    or node is None
                    or node.session_identity != identity
                    or node.is_closing
                ):
                    self.begin_graph_close(graph)
                else:
                    pass
                raise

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
        if await self.fence_control_edge(graph, target, event):
            await self.deliver_control_edge(
                graph, target, edge, event, should_preempt=should_preempt
            )
        else:
            pass

    async def fence_control_edge(
        self, graph: SessionGraphRuntime, target: str, event: TimedChunk
    ) -> bool:
        """An interrupt naming a turn first drops what the Session still holds of that turn on its way to the target and from it; returns whether the event still goes to the target's owners.

        The target's inbox and its node session's unsent appends lose the
        turn's chunks from other nodes other than the controls about the
        interruption, and a later chunk of the turn no longer enters the
        inbox; the target's pacer drops the turn's output, the client's queue
        drops the turn's unread reply data, and the target's readers are told
        how much of the turn's audio the connection took. The client's own
        input stays.
        """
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
        else:
            pass
        if control_type(event) == INTERRUPT and target in graph.pacers:
            graph.output_bytes -= graph.pacers[target].purge(event.turn)
            if event.turn is not None:
                # Note (ruoyu): Reply data in the client's queue is not delivered until the connection takes it, so the interrupt drops it there too, while a queued control stays because the graph acted on it when publishing it.
                unread_outputs = [
                    graph.outputs.get_nowait() for _ in range(graph.outputs.qsize())
                ]
                for unread_output in unread_outputs:
                    if unread_output is None:
                        graph.outputs.put_nowait(unread_output)
                    else:
                        output, size, name = unread_output
                        if (
                            name == target
                            and output.turn == event.turn
                            and control_type(output) is None
                        ):
                            graph.output_bytes -= size
                        else:
                            graph.outputs.put_nowait(unread_output)
            else:
                pass
            await self.report_delivered(graph, target, event.turn)
            return True
        elif control_type(event) is None and self.is_interrupted(graph, target, event):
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
        self, graph: SessionGraphRuntime, name: str, turn: int | None
    ) -> None:
        """Send the readers of a paced node's controls the audio of an interrupted turn the connection took."""
        if turn is None:
            pass
        else:
            snapshot = graph.interrupted_output.get(turn)
            if snapshot is not None:
                audio_ms = snapshot[name]
            else:
                audio_ms = graph.pacers[name].delivered_ms(turn)
            delivered = TimedChunk(
                CONTROL,
                0,
                0,
                0,
                {
                    "type": REPLY_DELIVERED,
                    "audio_ms": audio_ms,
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
        tentative_barge_in: bool = False,
    ) -> SessionIdentity:
        """Open one node session per node, then route between them."""
        limits = limits or SessionLimits()
        session_id = session_id or str(uuid.uuid4())
        if session_id in self.sessions or session_id in self.graphs:
            raise ValueError("session ID already reserved")
        else:
            pass
        tentative_barge_in_sources = (
            graph.tentative_barge_in_sources
            if tentative_barge_in
            and request.params.get("turn_detection", True) is not None
            else None
        )
        if (
            tentative_barge_in_sources is not None
            and self.tentative_barge_in_sources_resolver is not None
        ):
            tentative_barge_in_sources = self.tentative_barge_in_sources_resolver(
                graph, request.params
            )
        else:
            pass
        recovery_metadata: dict[str, object] = {}
        if tentative_barge_in_sources is not None:
            assert graph.reply_owner is not None
            context = TentativeBargeInContext(
                reply_owner=graph.reply_owner,
                transcript_source=tentative_barge_in_sources.transcript_source,
            )
            if tentative_barge_in_sources.reply_admission_target is not None:
                context["reply_admission_target"] = (
                    tentative_barge_in_sources.reply_admission_target
                )
            else:
                pass
            recovery_metadata[TENTATIVE_BARGE_IN_METADATA_KEY] = context
        else:
            pass
        node_request = replace(
            request,
            metadata={**request.metadata, **recovery_metadata},
        )
        nodes = await self.open_graph_nodes(node_request, graph, limits, session_id)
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
            tentative_barge_in_policy=(
                TentativeBargeInPolicy()
                if tentative_barge_in_sources is not None
                else None
            ),
            tentative_barge_in_sources=tentative_barge_in_sources,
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
        if graph.reply_admission_target is not None:
            graph.reply_admission_queue = asyncio.Queue(
                maxsize=max(1, graph.limits.max_pending_chunks)
            )
            graph.reply_admission_task = self.graph_task(
                graph,
                "reply admission sender",
                self.reply_admission_sender(graph),
            )
            graph.tasks.append(graph.reply_admission_task)
        else:
            pass

    async def reply_admission_sender(self, graph: SessionGraphRuntime) -> None:
        admission_queue = graph.reply_admission_queue
        assert admission_queue is not None
        target = graph.reply_admission_target
        assert target is not None
        identity = graph.nodes[target]
        session = self.get_session(identity)
        (owner,) = session.stages
        while not graph.is_closing:
            event = await admission_queue.get()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + session.limits.operation_timeout_s
            request_id = await asyncio.wait_for(
                self.submit_session_operation(
                    session,
                    "reply_admission",
                    owner=owner,
                    chunk=event,
                ),
                timeout=max(0, deadline - loop.time()),
            )
            await self.finish_session_operation(
                session, "reply_admission", request_id, deadline=deadline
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
        elif (
            graph.tentative_barge_in_policy is not None
            and control_type(chunk) == CONFIGURE
            and "turn_detection" in chunk.payload
        ):
            raise ValueError(
                "turn_detection is admission-only when tentative barge-in is enabled"
            )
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
            held_turn = graph.held_turn
            if held_turn is not None:
                self.release_hold(graph, held_turn)
                self.notify_output_control(
                    graph,
                    TimedChunk(
                        CONTROL,
                        0,
                        0,
                        0,
                        {"type": RESUME_OUTPUT},
                        format=SESSION_CONTROL,
                        turn=held_turn,
                    ),
                )
            else:
                pass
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
        return any(
            is_interrupted_reply(chunk, turn)
            for turn in graph.interrupted_turns.get(target, ())
        )

    async def put_graph_inbox(
        self, graph: SessionGraphRuntime, target: str, source: str, chunk: TimedChunk
    ) -> None:
        """Queue a node's chunk on its edge into target; a full edge holds the producer or drops its own oldest chunk, and a chunk of any turn interrupted at target is dropped."""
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
        """Append a node's chunk over max_chunk_bytes to node name as fragments from seq; returns the seq after the last one taken.

        Every fragment but the last continues: the node session sends it to
        its route's first owner, which holds it until the append of the last
        restores the chunk. Once the chunk's turn is interrupted at name,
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
        """When node name must have taken input seq seq it refused as full; past it, the refusal fails the graph."""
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
            if any(
                is_interrupted_reply(chunk, turn)
                for turn in graph.interrupted_turns.get(name, ())
            ):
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
                delivery = None
            fenced_targets = [
                (target, edge)
                for target, edge in control_targets
                if await self.fence_control_edge(graph, target, chunk)
            ]
            if fenced_targets:
                delivery = asyncio.create_task(
                    self.deliver_node_control(graph, name, fenced_targets, chunk)
                )
                graph.tasks.append(delivery)
                delivery.add_done_callback(graph.tasks.remove)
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
                    reader_chunk = self.filter_tentative_barge_in_metadata(
                        graph, name, reader, chunk
                    )
                    await self.put_graph_inbox(graph, reader, name, reader_chunk)
                    # Note (ruoyu): The chunk passed the fence before a full edge held it, and the interrupt may have landed during the wait.
                    if any(
                        is_interrupted_reply(chunk, turn)
                        for turn in graph.interrupted_turns.get(name, ())
                    ):
                        break
                    else:
                        pass
            else:
                pass
            if any(
                is_interrupted_reply(chunk, turn)
                for turn in graph.interrupted_turns.get(name, ())
            ):
                continue
            else:
                pass
            if is_published and self.is_presentation_interrupted(graph, name, output):
                continue
            elif is_published and pacer is not None:
                size = self.reserve_graph_output(graph, name, output)
                graph.output_bytes -= pacer.offer(output, size)
            elif is_published:
                await self.publish_graph_output(
                    graph, name, output, self.reserve_graph_output(graph, name, output)
                )
                self.return_turn_end(graph.nodes[name], output)
            else:
                pass
        if delivery is None:
            pass
        else:
            await delivery

    async def deliver_node_control(
        self,
        graph: SessionGraphRuntime,
        name: str,
        fenced_targets: list[tuple[str, ControlEdge]],
        chunk: TimedChunk,
    ) -> None:
        """Deliver node name's fenced control to its targets' owners in edge order; a failure outside a close fails the graph."""
        try:
            for target, edge in fenced_targets:
                filtered_chunk = self.filter_tentative_barge_in_metadata(
                    graph, name, target, chunk
                )
                await self.deliver_control_edge(graph, target, edge, filtered_chunk)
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
        """Timestamp published reply chunks on the graph's shared media clock; a plugin stream of node name keeps its stamps and moves no clock."""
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
                if graph.outputs.full():
                    await asyncio.sleep(FULL_QUEUE_RETRY_S)
                    continue
                else:
                    pass
                output, size = pacer.unsent.popleft()
                if any(
                    is_interrupted_reply(output, turn)
                    for turn in graph.interrupted_turns.get(name, ())
                ):
                    graph.output_bytes -= size
                    continue
                else:
                    pass
                if self.is_presentation_interrupted(graph, name, output):
                    graph.output_bytes -= size
                    self.resolve_terminal_handoff(graph, name, output.turn, False)
                    continue
                else:
                    pass
                terminal: asyncio.Future[bool] | None = None
                if (
                    control_type(output) == TURN_DONE
                    and graph.graph.reply_owner is not None
                ):
                    terminal = loop.create_future()
                    graph.pending_terminals[name] = (output.turn, terminal)
                else:
                    pass
                await self.publish_graph_output(graph, name, output, size)
                if terminal is not None and not await terminal:
                    continue
                else:
                    pass
                if control_type(output) == TURN_DONE:
                    for reader in graph.graph.reading_nodes(name, output.format):
                        await self.put_graph_inbox(
                            graph, reader, name, output_chunk(output)
                        )
                else:
                    pass
                self.return_turn_end(graph.nodes[name], output)
            await pacer.wait()

    async def publish_graph_output(
        self, graph: SessionGraphRuntime, name: str, output: OutputChunk, size: int
    ) -> None:
        """Hand a node output to the client, counted as size bytes of the output budget."""
        output = self.filter_tentative_barge_in_metadata(graph, name, None, output)
        event = control_type(output)
        if event == TURN_QUEUED:
            graph.open_turns.add(output.turn)
        elif event in (TURN_DONE, TURN_EMPTY, TURN_INTERRUPTED):
            graph.open_turns.discard(output.turn)
            graph.eos_wake.set()
        else:
            pass
        published = replace(
            output,
            session_identity=graph.session_identity,
            seq=graph.next_output if graph.graph.reply_owner is None else output.seq,
            input_seq=max(graph.next_input - 1, 0),
        )
        if graph.graph.reply_owner is None:
            graph.next_output += 1
        else:
            pass
        await graph.outputs.put((published, size, name))
        graph.output_wake.set()

    def filter_tentative_barge_in_metadata(
        self,
        graph: SessionGraphRuntime,
        source_name: str,
        target_name: str | None,
        chunk: TimedChunk | OutputChunk,
    ) -> TimedChunk | OutputChunk:
        sources = graph.tentative_barge_in_sources
        payload = chunk.payload
        if sources is None or not isinstance(payload, dict):
            return chunk
        else:
            pass

        reply_owner = graph.graph.reply_owner
        should_strip = (
            (
                source_name == sources.speech_boundary_source
                and control_type(chunk) == SPEECH_STARTED
                and target_name not in (sources.transcript_source, reply_owner)
            )
            or (
                source_name == sources.transcript_source
                and chunk.format == TRANSCRIPT_FORMAT
                and payload["is_final"]
                and target_name != reply_owner
            )
            or (
                source_name == reply_owner
                and (
                    chunk.format == MESSAGES
                    or control_type(chunk) in (TURN_QUEUED, TURN_STARTED)
                )
            )
        )

        if not should_strip or TENTATIVE_BARGE_IN_INTERNAL_FIELDS.isdisjoint(payload):
            return chunk
        else:
            return replace(
                chunk,
                payload={
                    key: value
                    for key, value in payload.items()
                    if key not in TENTATIVE_BARGE_IN_INTERNAL_FIELDS
                },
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
        """One reader is done with the client's input chunk, by taking or by dropping it; the client hears of it once every reader is."""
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
                or (
                    graph.graph.reply_owner is not None
                    and (
                        any(pacer.unsent for pacer in graph.pacers.values())
                        or graph.retained_outputs
                        or graph.pending_terminals
                    )
                )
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
            graph.output_wake.set()
        if graph.graph.reply_owner is None:
            graph.next_output += 1
        else:
            pass

    async def graph_outputs(
        self, graph: SessionGraphRuntime
    ) -> AsyncIterator[OutputChunk]:
        if graph.has_output_consumer:
            raise RuntimeError("session already has an output consumer")
        else:
            graph.has_output_consumer = True
        try:
            while (item := await self.next_graph_output(graph)) is not None:
                output, size, name = item
                if self.is_presentation_interrupted(graph, name, output):
                    graph.output_bytes -= size
                    self.resolve_terminal_handoff(graph, name, output.turn, False)
                    continue
                else:
                    pass
                graph.output_bytes -= size
                if name in graph.pacers:
                    graph.pacers[name].sent(output)
                else:
                    pass
                if graph.graph.reply_owner is not None:
                    output = replace(output, seq=graph.next_output)
                    graph.next_output += 1
                else:
                    pass
                if (
                    control_type(output) == TURN_DONE
                    and graph.graph.reply_owner is not None
                    and name in graph.pacers
                ):
                    self.resolve_terminal_handoff(graph, name, output.turn, True)
                    if graph.active_reply_turn == output.turn:
                        graph.active_reply_turn = None
                        graph.active_reply_origin_group_id = None
                    else:
                        pass
                    if (
                        graph.tentative_barge_in_policy is not None
                        and output.turn is not None
                    ):
                        graph.tentative_barge_in_policy.reply_finished(output.turn)
                    else:
                        pass
                elif control_type(output) in (TURN_EMPTY, TURN_INTERRUPTED):
                    if graph.active_reply_turn == output.turn:
                        graph.active_reply_turn = None
                        graph.active_reply_origin_group_id = None
                    else:
                        pass
                else:
                    pass
                yield output
            if graph.error is not None:
                raise graph.error
            else:
                return
        finally:
            graph.has_output_consumer = False
            await asyncio.shield(self.close_graph(graph))

    async def next_graph_output(
        self, graph: SessionGraphRuntime
    ) -> tuple[OutputChunk, int, str] | None:
        if graph.graph.reply_owner is None:
            return await graph.outputs.get()
        else:
            pass
        while True:
            if graph.retained_outputs:
                output, _, name = graph.retained_outputs[0]
                if graph.held_turn is None or not self.is_presentation_output(
                    graph, name, output, graph.held_turn
                ):
                    return graph.retained_outputs.popleft()
                else:
                    pass
            else:
                pass
            try:
                item = graph.outputs.get_nowait()
            except asyncio.QueueEmpty:
                graph.output_wake.clear()
                if not graph.outputs.empty() or (
                    graph.retained_outputs and graph.held_turn is None
                ):
                    continue
                else:
                    await graph.output_wake.wait()
                continue
            if item is None:
                return None
            elif graph.held_turn is not None and self.is_presentation_output(
                graph, item[2], item[0], graph.held_turn
            ):
                graph.retained_outputs.append(item)
            else:
                return item

    def begin_graph_close(self, graph: SessionGraphRuntime) -> None:
        if graph.close_task is None:
            graph.is_closing = True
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
        """Stop input, close the nodes downstream first (nodes holds them upstream first), then stop routing."""
        graph.output_wake.set()
        reply_admission_task = graph.reply_admission_task
        if reply_admission_task is not None:
            await self.stop_graph_tasks(graph, [reply_admission_task])
            graph.tasks.remove(reply_admission_task)
        else:
            pass
        if graph.reply_admission_queue is not None:
            while not graph.reply_admission_queue.empty():
                graph.reply_admission_queue.get_nowait()
            else:
                pass
        else:
            pass
        for name, (turn, _) in tuple(graph.pending_terminals.items()):
            self.resolve_terminal_handoff(graph, name, turn, False)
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
            graph.outputs.get_nowait()
        graph.retained_outputs.clear()
        graph.held_turn = None
        graph.output_control_sink = None
        graph.output_bytes = 0
        graph.outputs.put_nowait(None)
        graph.output_wake.set()
        self.graphs.pop(graph.session_identity.id, None)
        for identity in graph.nodes.values():
            self.graph_node_associations.pop(identity, None)
        self.notify_session_closed()
