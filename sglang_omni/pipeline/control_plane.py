"""Control plane for inter-stage communication via ZMQ."""

import asyncio
import collections
import logging
from collections.abc import Callable

import msgpack
import zmq
import zmq.asyncio

from sglang_omni.proto import (
    AbortMessage,
    AdminMessage,
    AdminResultMessage,
    CompleteMessage,
    DataAckMessage,
    DataReadyMessage,
    FreezeGCMessage,
    KVTransferPrepareMessage,
    KVTransferReadyMessage,
    ProfilerStartMessage,
    ProfilerStopMessage,
    ShutdownMessage,
    StreamMessage,
    SubmitMessage,
    parse_message,
)
from sglang_omni.proto.messages import (
    MessageBatchMessage,
    PayloadBatchMessage,
    StreamChunkBatchMessage,
)

logger = logging.getLogger(__name__)
ControlMessage = (
    AdminMessage
    | AdminResultMessage
    | DataAckMessage
    | DataReadyMessage
    | StreamChunkBatchMessage
    | PayloadBatchMessage
    | MessageBatchMessage
    | KVTransferPrepareMessage
    | KVTransferReadyMessage
    | AbortMessage
    | CompleteMessage
    | StreamMessage
    | ShutdownMessage
    | FreezeGCMessage
    | SubmitMessage
    | ProfilerStartMessage
    | ProfilerStopMessage
)


def serialize_message(msg: ControlMessage) -> bytes:
    """Serialize a message to bytes."""
    return msgpack.packb(msg.to_dict(), use_bin_type=True)


def deserialize_message(data: bytes | memoryview) -> ControlMessage:
    """Deserialize bytes to a message."""
    d = msgpack.unpackb(data, raw=False)
    return parse_message(d)


def decode_frames(frames: list[zmq.Frame]) -> ControlMessage:
    """Restore an optional PCM attachment from the same atomic ZeroMQ message."""
    message = deserialize_message(frames[0].buffer)
    if len(frames) == 1:
        return message
    elif len(frames) != 2:
        raise ValueError("Expected one control frame and one audio frame")
    elif isinstance(message, CompleteMessage):
        payload = message.result
    elif isinstance(message, StreamMessage):
        payload = message.chunk
    else:
        raise ValueError("Unexpected audio frame for a control message")
    if (
        not isinstance(payload, dict)
        or "audio_data" not in payload
        or payload["audio_data"] is not None
    ):
        raise ValueError("Missing audio frame placeholder")
    else:
        payload["audio_data"] = frames[1].bytes
        return message


class ControlPlaneContext:
    """Shared ZMQ context for control plane."""

    _instance: "ControlPlaneContext | None" = None
    context: zmq.asyncio.Context | None = None

    @classmethod
    def get(cls) -> zmq.asyncio.Context:
        """Get or create the shared ZMQ context."""
        if cls.context is None:
            cls.context = zmq.asyncio.Context()
        else:
            pass
        return cls.context

    @classmethod
    def close(cls) -> None:
        """Close the shared context."""
        if cls.context is not None:
            cls.context.term()
            cls.context = None
        else:
            pass


class PushSocket:
    """Async PUSH socket for sending messages to a single destination."""

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.socket: zmq.asyncio.Socket | None = None

    async def connect(self) -> None:
        """Connect to the endpoint."""
        ctx = ControlPlaneContext.get()
        self.socket = ctx.socket(zmq.PUSH)
        self.socket.connect(self.endpoint)
        logger.debug("PUSH socket connected to %s", self.endpoint)

    async def send(
        self,
        msg: ControlMessage,
        *,
        on_submitted: Callable[[], None] | None = None,
    ) -> None:
        """Send a message and optionally report transport acceptance."""
        if self.socket is None:
            raise RuntimeError("Socket not connected")
        else:
            pass
        if isinstance(msg, CompleteMessage):
            payload = msg.result
        elif isinstance(msg, StreamMessage):
            payload = msg.chunk
        else:
            payload = None
        audio = payload.get("audio_data") if isinstance(payload, dict) else None
        if (
            isinstance(audio, (bytes, memoryview))
            and len(audio) >= zmq.COPY_THRESHOLD
            and (isinstance(audio, bytes) or (audio.readonly and audio.c_contiguous))
        ):
            # note (XXXXRT666): the original PCM buffer stays alive through the send. Only the small envelope goes through MessagePack.
            envelope = msg.to_dict()
            field = "result" if isinstance(msg, CompleteMessage) else "chunk"
            envelope[field] = dict(payload, audio_data=None)
            header = msgpack.packb(envelope, use_bin_type=True)
            pending = self.socket.send_multipart((header, audio), copy=False)
        else:
            pending = self.socket.send(serialize_message(msg))
        try:
            await pending
        finally:
            # Cancellation can reach this task after ZMQ accepted the message.
            # Report the exact send outcome before the caller releases resources.
            if (
                on_submitted is not None
                and pending.done()
                and not pending.cancelled()
                and pending.exception() is None
            ):
                on_submitted()
            else:
                pass
        logger.debug("PUSH sent %s to %s", type(msg).__name__, self.endpoint)

    def close(self) -> None:
        """Close the socket."""
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        else:
            pass


async def send_to_endpoint(
    sockets: dict[str, PushSocket], endpoint: str, msg: ControlMessage
) -> None:
    socket = sockets.get(endpoint)
    if socket is None:
        socket = PushSocket(endpoint)
        await socket.connect()
        sockets[endpoint] = socket
    else:
        pass
    await socket.send(msg)


class PullSocket:
    """Async PULL socket for receiving messages."""

    def __init__(self, endpoint: str, bind: bool = True):
        self.endpoint = endpoint
        self.bind = bind
        self.socket: zmq.asyncio.Socket | None = None

    async def start(self) -> None:
        """Bind or connect the socket."""
        ctx = ControlPlaneContext.get()
        self.socket = ctx.socket(zmq.PULL)
        if self.bind:
            self.socket.bind(self.endpoint)
            logger.debug("PULL socket bound to %s", self.endpoint)
        else:
            self.socket.connect(self.endpoint)
            logger.debug("PULL socket connected to %s", self.endpoint)

    async def recv(self) -> ControlMessage:
        """Receive a message (blocking)."""
        if self.socket is None:
            raise RuntimeError("Socket not started")
        else:
            pass
        msg = decode_frames(await self.socket.recv_multipart(copy=False))
        logger.debug("PULL received %s", type(msg).__name__)
        return msg

    async def recv_nowait(self) -> ControlMessage | None:
        """Try to receive a message (non-blocking)."""
        if self.socket is None:
            raise RuntimeError("Socket not started")
        else:
            pass
        try:
            frames = await self.socket.recv_multipart(flags=zmq.DONTWAIT, copy=False)
            return decode_frames(frames)
        except zmq.Again:
            return None

    def close(self) -> None:
        """Close the socket."""
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        else:
            pass


class PubSocket:
    """Async PUB socket for broadcasting messages (e.g., abort)."""

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.socket: zmq.asyncio.Socket | None = None

    async def bind(self) -> None:
        """Bind the socket."""
        ctx = ControlPlaneContext.get()
        self.socket = ctx.socket(zmq.PUB)
        self.socket.bind(self.endpoint)
        await asyncio.sleep(0.1)
        logger.debug("PUB socket bound to %s", self.endpoint)

    async def publish(self, msg: AbortMessage) -> None:
        """Publish a message to all subscribers."""
        if self.socket is None:
            raise RuntimeError("Socket not bound")
        else:
            pass
        data = serialize_message(msg)
        await self.socket.send(data)
        logger.debug("PUB published %s", type(msg).__name__)

    def close(self) -> None:
        """Close the socket."""
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        else:
            pass


class SubSocket:
    """Async SUB socket for receiving broadcast messages."""

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.socket: zmq.asyncio.Socket | None = None

    async def connect(self) -> None:
        """Connect to the publisher."""
        ctx = ControlPlaneContext.get()
        self.socket = ctx.socket(zmq.SUB)
        self.socket.connect(self.endpoint)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        logger.debug("SUB socket connected to %s", self.endpoint)

    async def recv(self) -> AbortMessage:
        """Receive a broadcast message (blocking)."""
        if self.socket is None:
            raise RuntimeError("Socket not connected")
        else:
            pass
        data = await self.socket.recv()
        msg = deserialize_message(data)
        if not isinstance(msg, AbortMessage):
            raise ValueError(f"Expected AbortMessage, got {type(msg)}")
        else:
            pass
        logger.debug("SUB received %s", type(msg).__name__)
        return msg

    def poll(self, timeout_ms: int = 0) -> bool:
        """Check if a message is available."""
        if self.socket is None:
            raise RuntimeError("Socket not connected")
        else:
            pass
        return self.socket.poll(timeout_ms, zmq.POLLIN) != 0

    def close(self) -> None:
        """Close the socket."""
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        else:
            pass


class StageControlPlane:
    """Control plane interface for a Stage.

    Handles:
    - Receiving work (PULL from coordinator or previous stage)
    - Sending work to next stage (PUSH)
    - Receiving abort broadcasts (SUB)
    - Sending completion to coordinator (PUSH)
    """

    def __init__(
        self,
        stage_name: str,
        recv_endpoint: str,
        coordinator_endpoint: str,
        abort_endpoint: str,
    ):
        self.stage_name = stage_name
        self.recv_endpoint = recv_endpoint
        self.coordinator_endpoint = coordinator_endpoint
        self.abort_endpoint = abort_endpoint
        self.recv_socket: PullSocket | None = None
        self.coordinator_socket: PushSocket | None = None
        self.abort_socket: SubSocket | None = None
        self.next_stage_sockets: dict[str, PushSocket] = {}
        self.coordinator_batch: list[bytes] | None = None
        self.coordinator_batch_callbacks: list[Callable[[], None]] = []
        self.payload_batches: dict[str, PayloadBatchMessage] | None = None

    async def start(self) -> None:
        """Initialize all sockets."""
        self.recv_socket = PullSocket(self.recv_endpoint, bind=True)
        await self.recv_socket.start()
        self.coordinator_socket = PushSocket(self.coordinator_endpoint)
        await self.coordinator_socket.connect()
        self.abort_socket = SubSocket(self.abort_endpoint)
        await self.abort_socket.connect()
        logger.info("Stage %s control plane started", self.stage_name)

    async def recv(
        self,
    ) -> (
        AdminMessage
        | DataAckMessage
        | DataReadyMessage
        | StreamChunkBatchMessage
        | PayloadBatchMessage
        | SubmitMessage
        | ShutdownMessage
        | FreezeGCMessage
        | ProfilerStartMessage
        | ProfilerStopMessage
    ):
        """Receive work from previous stage or coordinator."""
        if self.recv_socket is None:
            raise RuntimeError("Control plane not started")
        else:
            pass
        msg = await self.recv_socket.recv()
        if isinstance(
            msg,
            (
                DataReadyMessage,
                StreamChunkBatchMessage,
                PayloadBatchMessage,
                DataAckMessage,
                SubmitMessage,
                ShutdownMessage,
                FreezeGCMessage,
                ProfilerStartMessage,
                ProfilerStopMessage,
                AdminMessage,
            ),
        ):
            return msg
        else:
            pass
        raise ValueError(f"Unexpected message type: {type(msg)}")

    async def send_to_stage(
        self,
        next_stage: str,
        next_stage_endpoint: str,
        msg: (
            DataReadyMessage
            | StreamChunkBatchMessage
            | PayloadBatchMessage
            | DataAckMessage
        ),
    ) -> None:
        """Send a stage-to-stage control message after what is held."""
        await self.send_held_messages()
        await send_to_endpoint(self.next_stage_sockets, next_stage_endpoint, msg)

    async def send_complete(
        self,
        msg: CompleteMessage,
        *,
        on_submitted: Callable[[], None] | None = None,
    ) -> None:
        """Send completion, with an optional nonthrowing acceptance callback."""
        if self.coordinator_socket is None:
            raise RuntimeError("Control plane not started")
        elif self.coordinator_batch is not None:
            self.coordinator_batch.append(serialize_message(msg))
            if on_submitted is not None:
                self.coordinator_batch_callbacks.append(on_submitted)
            else:
                pass
        else:
            await self.coordinator_socket.send(msg, on_submitted=on_submitted)

    async def send_stream(self, msg: StreamMessage) -> None:
        """Send a stream chunk to coordinator."""
        if self.coordinator_socket is None:
            raise RuntimeError("Control plane not started")
        elif self.coordinator_batch is not None:
            self.coordinator_batch.append(serialize_message(msg))
        else:
            await self.coordinator_socket.send(msg)

    def hold_messages(self) -> None:
        """Hold small payloads, completions and streams until the next flush."""
        self.payload_batches = {}
        self.coordinator_batch = []

    def hold_payloads(self, next_stage_endpoint: str, msg: PayloadBatchMessage) -> None:
        """Add the payloads to the batch held for their target."""
        held = self.payload_batches.get(next_stage_endpoint)
        if held is None:
            self.payload_batches[next_stage_endpoint] = msg
        else:
            held.request_ids.extend(msg.request_ids)
            held.payloads.extend(msg.payloads)
            held.replica_bindings.update(msg.replica_bindings)

    async def send_held_messages(self) -> None:
        """Send what is held and go on holding, for a message that must not overtake it."""
        if self.payload_batches is None:
            return
        else:
            pass
        held = (
            self.payload_batches,
            self.coordinator_batch,
            self.coordinator_batch_callbacks,
        )
        self.payload_batches, self.coordinator_batch = {}, []
        self.coordinator_batch_callbacks = []
        await self.send_messages(*held)

    async def flush_messages(self) -> None:
        """Send what is held and stop holding."""
        held = (
            self.payload_batches,
            self.coordinator_batch,
            self.coordinator_batch_callbacks,
        )
        self.payload_batches, self.coordinator_batch = None, None
        self.coordinator_batch_callbacks = []
        await self.send_messages(*held)

    async def send_messages(
        self,
        payload_batches: dict[str, PayloadBatchMessage],
        messages: list[bytes],
        callbacks: list[Callable[[], None]],
    ) -> None:
        """Send the coordinator its messages in one message, then each target its payloads in one."""
        if messages:

            def submitted() -> None:
                for callback in callbacks:
                    callback()

            await self.coordinator_socket.send(
                MessageBatchMessage(messages=messages), on_submitted=submitted
            )
        else:
            pass
        for endpoint, msg in payload_batches.items():
            await send_to_endpoint(self.next_stage_sockets, endpoint, msg)

    async def send_admin_result(self, msg: AdminResultMessage) -> None:
        """Send an administrative result to coordinator."""
        if self.coordinator_socket is None:
            raise RuntimeError("Control plane not started")
        else:
            pass
        await self.coordinator_socket.send(msg)

    async def recv_abort(self) -> AbortMessage:
        """Receive abort broadcast (blocking).

        This should be run in a separate task.
        """
        if self.abort_socket is None:
            raise RuntimeError("Control plane not started")
        else:
            pass
        return await self.abort_socket.recv()

    def close(self) -> None:
        """Close all sockets."""
        if self.recv_socket:
            self.recv_socket.close()
        else:
            pass
        if self.coordinator_socket:
            self.coordinator_socket.close()
        else:
            pass
        if self.abort_socket:
            self.abort_socket.close()
        else:
            pass
        for sock in self.next_stage_sockets.values():
            sock.close()
        self.next_stage_sockets.clear()


class CoordinatorControlPlane:
    """Control plane interface for the Coordinator.

    Handles:
    - Submitting work to entry stage (PUSH)
    - Receiving completions from stages (PULL)
    - Broadcasting abort signals (PUB)
    """

    def __init__(self, completion_endpoint: str, abort_endpoint: str):
        self.completion_endpoint = completion_endpoint
        self.abort_endpoint = abort_endpoint
        self.completion_socket: PullSocket | None = None
        self.abort_socket: PubSocket | None = None
        self.stage_sockets: dict[str, PushSocket] = {}
        self.batched_events: collections.deque[
            CompleteMessage | StreamMessage | AdminResultMessage
        ] = collections.deque()

    async def start(self) -> None:
        """Initialize all sockets."""
        self.completion_socket = PullSocket(self.completion_endpoint, bind=True)
        await self.completion_socket.start()
        self.abort_socket = PubSocket(self.abort_endpoint)
        await self.abort_socket.bind()
        logger.info("Coordinator control plane started")

    async def submit_to_stage(
        self,
        stage_name: str,
        stage_endpoint: str,
        msg: SubmitMessage | AdminMessage | ShutdownMessage | FreezeGCMessage,
    ) -> None:
        """Submit a request to a stage."""
        if stage_name not in self.stage_sockets:
            sock = PushSocket(stage_endpoint)
            await sock.connect()
            self.stage_sockets[stage_name] = sock
        else:
            pass
        await self.stage_sockets[stage_name].send(msg)

    async def recv_event(self) -> CompleteMessage | StreamMessage | AdminResultMessage:
        """Receive completion or stream event from a stage."""
        if self.completion_socket is None:
            raise RuntimeError("Control plane not started")
        elif self.batched_events:
            return self.batched_events.popleft()
        else:
            pass
        msg = await self.completion_socket.recv()
        if isinstance(msg, MessageBatchMessage):
            events = [deserialize_message(message) for message in msg.messages]
            msg = events[0]
            self.batched_events.extend(events[1:])
        else:
            pass
        if isinstance(msg, (CompleteMessage, StreamMessage, AdminResultMessage)):
            return msg
        else:
            pass
        raise ValueError(
            f"Expected CompleteMessage, StreamMessage, or AdminResultMessage, got {type(msg)}"
        )

    async def send_admin(
        self, stage_name: str, stage_endpoint: str, msg: AdminMessage
    ) -> None:
        """Send an administrative operation to a stage."""
        await self.submit_to_stage(stage_name, stage_endpoint, msg)

    async def broadcast_abort(self, msg: AbortMessage) -> None:
        """Broadcast abort to all stages."""
        if self.abort_socket is None:
            raise RuntimeError("Control plane not started")
        else:
            pass
        await self.abort_socket.publish(msg)

    async def send_shutdown(self, stage_name: str, stage_endpoint: str) -> None:
        """Send shutdown message to a stage."""
        if stage_name not in self.stage_sockets:
            sock = PushSocket(stage_endpoint)
            await sock.connect()
            self.stage_sockets[stage_name] = sock
        else:
            pass
        await self.stage_sockets[stage_name].send(ShutdownMessage())

    def close(self) -> None:
        """Close all sockets."""
        if self.completion_socket:
            self.completion_socket.close()
        else:
            pass
        if self.abort_socket:
            self.abort_socket.close()
        else:
            pass
        for sock in self.stage_sockets.values():
            sock.close()
        self.stage_sockets.clear()
