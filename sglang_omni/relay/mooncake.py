from __future__ import annotations

import asyncio
import logging
import os
import socket
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, TypedDict

import torch

from sglang_omni.comm.kv_transfer import KVPool
from sglang_omni.profiler.comm_trace import elapsed_ms as _comm_elapsed_ms
from sglang_omni.profiler.comm_trace import emit as _comm_trace
from sglang_omni.profiler.comm_trace import now_ns as _comm_now_ns

from .base import CreditAllocator, Relay, RelayOperation, register_relay

DEFAULT_KV_TRANSFER_THREADS = 8


class MooncakeKvBufferMeta(TypedDict):
    ptr: int
    size: int
    bytes_per_page: int
    page_count: int


class MooncakeKvPoolInfo(TypedDict):
    registration_id: str
    device_id: int
    buffers: list[MooncakeKvBufferMeta]


class MooncakeKvMetadata(TypedDict):
    engine_id: str
    session_id: str
    protocol: str
    transfer_info: dict[str, int]
    mooncake_kv: MooncakeKvPoolInfo


def normalize_torch_device(
    device: torch.device, default_cuda_index: int
) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", default_cuda_index)
    else:
        pass
    return device


def coalesce_page_runs(
    source_page_indices: tuple[int, ...],
    destination_page_indices: tuple[int, ...],
) -> list[tuple[int, int, int]]:
    """Merge contiguous (source, destination) page index pairs into runs."""
    if len(source_page_indices) != len(destination_page_indices):
        raise ValueError(
            "source_page_indices and destination_page_indices must have equal length"
        )
    else:
        pass
    if not source_page_indices:
        return []
    else:
        pass
    runs: list[tuple[int, int, int]] = []
    run_src = source_page_indices[0]
    run_dst = destination_page_indices[0]
    run_len = 1
    for src_idx, dst_idx in zip(
        source_page_indices[1:],
        destination_page_indices[1:],
        strict=True,
    ):
        if src_idx == run_src + run_len and dst_idx == run_dst + run_len:
            run_len += 1
        else:
            runs.append((run_src, run_dst, run_len))
            run_src = src_idx
            run_dst = dst_idx
            run_len = 1
    runs.append((run_src, run_dst, run_len))
    return runs


def execute_batch_read_with_refs(
    connection: MooncakeConnection,
    remote_session_id: str,
    local_ptrs: list[int],
    remote_ptrs: list[int],
    lengths: list[int],
    held_references: tuple[torch.Tensor, ...],
) -> int:
    """Keep destination buffer tensors alive until the blocking read finishes."""
    del held_references
    return connection.batch_transfer_sync_read(
        remote_session_id,
        local_ptrs,
        remote_ptrs,
        lengths,
    )


logger = logging.getLogger(__name__)
try:
    from mooncake.engine import TransferEngine, TransferNotify, TransferOpcode

    MOONCAKE_AVAILABLE = True
except ImportError as e:
    logger.error(
        f"Failed to import mooncake: {e}. MooncakeRelay will not work. Install with: pip install mooncake-transfer-engine"
    )
    MOONCAKE_AVAILABLE = False

    class TransferEngine:

        def __init__(self):
            pass

        def initialize(self, *args):
            return -1

        def get_rpc_port(self):
            return 0

        def register_memory(self, *args):
            return -1

        def unregister_memory(self, *args):
            pass

        def transfer_sync_write(self, *args):
            return -1

        def transfer_sync_read(self, *args):
            return -1

        def batch_transfer_sync_read(self, *args):
            return -1

        def transfer_sync(self, *args, **kwargs):
            return -1

        def get_notifies(self):
            return []

    class TransferNotify:

        def __init__(self, name, message):
            self.name = name
            self.message = message

    class TransferOpcode:
        Read = 0
        Write = 1


class MooncakeConnection:
    """
    Wrapper for Mooncake TransferEngine connection.
    Uses P2P handshake mode - no etcd required!
    """

    def __init__(
        self,
        engine_id: str,
        hostname: str,
        protocol: str = "tcp",
        device_name: str = "",
    ):
        """
        Initialize Mooncake connection using P2P handshake mode.

        Args:
            engine_id: Unique identifier for this engine instance
            hostname: Local hostname or IP address
            protocol: Transfer protocol ("tcp", "rdma", "nvlink")
            device_name: RDMA device name (e.g., "mlx5_0") for RDMA protocol
        """
        self.engine_id = engine_id
        self.hostname = hostname
        self.protocol = protocol
        self.device_name = device_name
        self.engine = TransferEngine()
        logger.debug(
            f"[{engine_id}] Initializing TransferEngine with protocol='{protocol}'"
        )
        ret = self.engine.initialize(
            hostname, "P2PHANDSHAKE", protocol, device_name if device_name else ""
        )
        logger.debug(f"[{engine_id}] TransferEngine initialization returned: {ret}")
        if ret != 0:
            raise RuntimeError(
                f"Failed to initialize Mooncake TransferEngine (error code: {ret})"
            )
        else:
            pass
        self.session_id = f"{hostname}:{self.engine.get_rpc_port()}"
        self.memory_handles: dict[int, int] = {}
        logger.info(
            f"[{engine_id}] Mooncake connection initialized: protocol={protocol}, session_id={self.session_id}"
        )

    def register_memory(self, ptr: int, size: int) -> int:
        """
        Register GPU/CPU memory with Mooncake.

        Args:
            ptr: Memory pointer
            size: Memory size in bytes

        Returns:
            Memory handle (ptr itself)
        """
        if ptr in self.memory_handles:
            logger.warning(f"Memory at {hex(ptr)} already registered")
            return self.memory_handles[ptr]
        else:
            pass
        ret = self.engine.register_memory(ptr, size)
        if ret != 0:
            raise RuntimeError(f"Failed to register memory (error code: {ret})")
        else:
            pass
        self.memory_handles[ptr] = ptr
        logger.debug(f"Registered memory: ptr={hex(ptr)}, size={size} bytes")
        return ptr

    def deregister_memory(self, handle: int) -> None:
        """Deregister memory from Mooncake."""
        if handle not in self.memory_handles:
            logger.warning(f"Memory handle {hex(handle)} not found")
            return
        else:
            pass
        try:
            self.engine.unregister_memory(handle)
            del self.memory_handles[handle]
            logger.debug(f"Deregistered memory: handle={hex(handle)}")
        except Exception as e:
            logger.error(f"Failed to deregister memory: {e}")

    def transfer_sync_write(
        self, session_id: str, src_ptr: int, dst_ptr: int, size: int
    ) -> int:
        """
        Synchronously transfer data to remote peer.

        Args:
            session_id: Remote peer session ID (hostname:port)
            src_ptr: Source buffer pointer
            dst_ptr: Destination buffer pointer
            size: Transfer size in bytes

        Returns:
            0 on success, negative on error
        """
        ret = self.engine.transfer_sync_write(session_id, src_ptr, dst_ptr, size)
        if ret < 0:
            raise RuntimeError(f"Transfer failed with error code: {ret}")
        else:
            pass
        return ret

    def transfer_sync_read(
        self, session_id: str, local_ptr: int, remote_ptr: int, size: int
    ) -> int:
        """
        Synchronously read data from remote peer.

        Args:
            session_id: Remote peer session ID (hostname:port)
            local_ptr: Local buffer pointer (destination)
            remote_ptr: Remote buffer pointer (source)
            size: Transfer size in bytes

        Returns:
            0 on success, negative on error
        """
        ret = self.engine.transfer_sync_read(session_id, local_ptr, remote_ptr, size)
        if ret < 0:
            raise RuntimeError(f"Transfer failed with error code: {ret}")
        else:
            pass
        return ret

    def batch_transfer_sync_read(
        self,
        session_id: str,
        local_ptrs: list[int],
        remote_ptrs: list[int],
        lengths: list[int],
    ) -> int:
        """
        Synchronously read multiple memory ranges from a remote peer.

        Uses TransferEngine.batch_transfer_sync_read when available, falling back
        to sequential transfer_sync_read calls otherwise.
        """
        if not (len(local_ptrs) == len(remote_ptrs) == len(lengths)):
            raise ValueError(
                "local_ptrs, remote_ptrs, and lengths must have equal length"
            )
        else:
            pass
        if not local_ptrs:
            return 0
        else:
            pass
        batch_read = getattr(self.engine, "batch_transfer_sync_read", None)
        if batch_read is not None:
            ret = batch_read(session_id, local_ptrs, remote_ptrs, lengths)
            if ret < 0:
                raise RuntimeError(f"Batch transfer read failed with error code: {ret}")
            else:
                pass
            return ret
        else:
            for local_ptr, remote_ptr, length in zip(
                local_ptrs, remote_ptrs, lengths, strict=True
            ):
                self.transfer_sync_read(session_id, local_ptr, remote_ptr, length)
            return 0

    def transfer_sync(
        self,
        session_id: str,
        local_ptr: int,
        remote_ptr: int,
        size: int,
        opcode,
        notify=None,
    ) -> int:
        """
        Synchronously transfer data with optional notification.

        Args:
            session_id: Remote peer session ID (hostname:port)
            local_ptr: Local buffer pointer
            remote_ptr: Remote buffer pointer
            size: Transfer size in bytes
            opcode: Transfer operation (TransferOpcode.READ or WRITE)
            notify: Optional TransferNotify object

        Returns:
            0 on success, negative on error
        """
        ret = self.engine.transfer_sync(
            session_id, local_ptr, remote_ptr, size, opcode, notify
        )
        if ret < 0:
            raise RuntimeError(f"Transfer failed with error code: {ret}")
        else:
            pass
        return ret

    def get_notifies(self):
        """
        Get pending transfer notifications from remote peers.

        Returns:
            List of TransferNotify objects
        """
        return self.engine.get_notifies()

    def close(self) -> None:
        """Close the Mooncake connection and cleanup resources."""
        for handle in list(self.memory_handles.keys()):
            self.deregister_memory(handle)
        logger.info(f"[{self.engine_id}] Mooncake connection closed")


class MooncakeOperation(RelayOperation):
    """Base class for Mooncake async operations."""

    def __init__(
        self,
        connection: MooncakeConnection,
        metadata: dict[str, object] | None = None,
    ) -> None:
        self.conn = connection
        self._metadata = metadata  # noqa: leading-underscore
        self.completed = False

    @property
    def metadata(self) -> dict[str, object] | None:
        return self._metadata  # noqa: leading-underscore


class PutOperation(MooncakeOperation):
    """
    Handle for a Put operation.
    In P2P mode, data is prepared in buffer and receiver pulls it.
    Waits for receiver notification before releasing credit.
    """

    def __init__(
        self,
        connection: MooncakeConnection,
        metadata: dict[str, object],
        transfer_id: str,
        tensor_ref: torch.Tensor,
        on_completion_cb: Callable[[], None],
    ) -> None:
        super().__init__(connection, metadata)
        self.transfer_id = transfer_id
        self.tensor_ref = tensor_ref
        self.on_completion_cb = on_completion_cb

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        """
        Wait for receiver notification before completing.
        This ensures the receiver has finished reading before we reuse the buffer.
        Uses Mooncake's built-in notification mechanism via get_notifies().
        """
        if self.completed:
            return
        else:
            pass
        try:
            await MooncakeRelay.wait_for_mooncake_notification(
                self.transfer_id, timeout
            )
        finally:
            self.completed = True
            if self.on_completion_cb:
                self.on_completion_cb()
            else:
                pass


class GetOperation(MooncakeOperation):
    """
    Handle for a Get operation using memory pool.
    Transfers data from remote peer to memory pool, then copies to dest_tensor.
    Sends completion notification to sender after transfer completes.
    """

    def __init__(
        self,
        connection: MooncakeConnection,
        remote_session_id: str,
        local_ptr: int,
        remote_ptr: int,
        size: int,
        transfer_id: str,
        on_completion_cb: Callable[[], None],
    ) -> None:
        super().__init__(connection, metadata=None)
        self.remote_session_id = remote_session_id
        self.local_ptr = local_ptr
        self.remote_ptr = remote_ptr
        self.size = size
        self.transfer_id = transfer_id
        self.on_completion_cb = on_completion_cb

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if self.completed:
            return
        else:
            pass
        try:
            notify = TransferNotify(self.transfer_id, "transfer_complete")
            await asyncio.get_event_loop().run_in_executor(
                None,
                self.conn.transfer_sync,
                self.remote_session_id,
                self.local_ptr,
                self.remote_ptr,
                self.size,
                TransferOpcode.Read,
                notify,
            )
        finally:
            self.completed = True
            if self.on_completion_cb:
                self.on_completion_cb()
            else:
                pass


class MooncakeKvPutOperation(MooncakeOperation):
    """Sender-side handle holding KV pool byte views until receiver ACK."""

    def __init__(
        self,
        connection: MooncakeConnection,
        metadata: MooncakeKvMetadata,
        *,
        held_references: tuple[torch.Tensor, ...] = (),
    ) -> None:
        super().__init__(connection, metadata)
        self.receiver_done: asyncio.Future[None] = (
            asyncio.get_running_loop().create_future()
        )
        self.held_references = held_references

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if self.completed:
            return
        else:
            pass
        try:
            await asyncio.wait_for(self.receiver_done, timeout=timeout)
        finally:
            self.completed = True
            self.held_references = ()

    def mark_receiver_done(self) -> None:
        if not self.receiver_done.done():
            self.receiver_done.set_result(None)
        else:
            pass

    def mark_receiver_failed(self, exc: BaseException) -> None:
        if not self.receiver_done.done():
            self.receiver_done.set_exception(exc)
        else:
            pass


class MooncakeKvGetOperation(MooncakeOperation):
    """Receiver-side handle pulling coalesced KV page ranges via Mooncake."""

    def __init__(
        self,
        connection: MooncakeConnection,
        *,
        remote_session_id: str,
        local_ptrs: list[int],
        remote_ptrs: list[int],
        lengths: list[int],
        transfer_executor: ThreadPoolExecutor,
        held_references: tuple[torch.Tensor, ...],
        request_id: str,
        transfer_id: str | None = None,
        num_pages: int = 0,
        total_bytes: int = 0,
    ) -> None:
        super().__init__(connection, metadata=None)
        self.remote_session_id = remote_session_id
        self.local_ptrs = local_ptrs
        self.remote_ptrs = remote_ptrs
        self.lengths = lengths
        self.transfer_executor = transfer_executor
        self.held_references = held_references
        self.request_id = request_id
        self.transfer_id = transfer_id
        self.num_pages = num_pages
        self.total_bytes = total_bytes

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if self.completed:
            return
        else:
            pass
        start_ns = _comm_now_ns()
        try:
            if self.local_ptrs:
                loop = asyncio.get_running_loop()
                read_future = loop.run_in_executor(
                    self.transfer_executor,
                    execute_batch_read_with_refs,
                    self.conn,
                    self.remote_session_id,
                    self.local_ptrs,
                    self.remote_ptrs,
                    self.lengths,
                    self.held_references,
                )
                await asyncio.wait_for(read_future, timeout=timeout)
            else:
                pass
            _comm_trace(
                "mooncake_kv_get_complete",
                transfer_id=self.transfer_id,
                request_id=self.request_id,
                num_pages=self.num_pages,
                num_slices=len(self.local_ptrs),
                bytes=self.total_bytes,
                elapsed_ms=round(_comm_elapsed_ms(start_ns), 6),
            )
        finally:
            self.completed = True
            self.held_references = ()


@register_relay("mooncake")
class MooncakeRelay(Relay):
    """
    Mooncake Transfer Engine based Relay for high-performance data transfer.

    Features:
    - P2P handshake mode (no etcd required!)
    - Multi-protocol support (RDMA, TCP, NVLink)
    - Credit-based flow control
    - Pre-allocated memory pool for stable RDMA registration
    - Completion notification mechanism for safe buffer reuse
    """

    notification_registry: dict[str, asyncio.Event] = {}
    registry_lock = asyncio.Lock()

    def __init__(
        self,
        engine_id: str,
        slot_size_mb: int = 64,
        credits: int = 2,
        device: str = "cuda",
        hostname: str | None = None,
        protocol: str = "tcp",
        device_name: str = "",
        **kwargs,
    ):
        """
        Initialize Mooncake Relay.

        Args:
            engine_id: Unique identifier for this relay instance
            slot_size_mb: Size of each buffer slot in MB
            credits: Number of concurrent transfers allowed
            device: Device to use (e.g., "cuda:0")
            hostname: Local hostname or IP (auto-detected if None)
            protocol: Transfer protocol ("tcp", "rdma", "nvlink")
            device_name: RDMA device name (e.g., "mlx5_0")
        """
        self.engine_id = engine_id
        self.device = device
        self.torch_device = torch.device(device)
        self.device_id = 0
        if "cuda" in device and ":" in device:
            try:
                self.device_id = int(device.split(":")[1])
            except ValueError:
                self.device_id = 0
        else:
            pass
        if hostname is None:
            hostname = socket.gethostname()
        else:
            pass
        self.connection = MooncakeConnection(
            engine_id=engine_id,
            hostname=hostname,
            protocol=protocol,
            device_name=device_name,
        )
        self.slot_size = slot_size_mb * 1024 * 1024
        total_pool_bytes = self.slot_size * credits
        logger.info(
            f"[{engine_id}] Allocating memory pool: {total_pool_bytes / 1024 ** 2:.2f} MB on {device}"
        )
        self.pool_tensor = torch.zeros(
            total_pool_bytes, dtype=torch.uint8, device=self.torch_device
        )
        self.pool_ptr = self.pool_tensor.data_ptr()
        if MOONCAKE_AVAILABLE:
            self.pool_handle = self.connection.register_memory(
                self.pool_ptr, total_pool_bytes
            )
            logger.info(
                f"[{engine_id}] Memory pool registered: handle={hex(self.pool_handle)}"
            )
        else:
            self.pool_handle = self.pool_ptr
            logger.warning(f"[{engine_id}] Mooncake not available, using mock handle")
        self.allocator = CreditAllocator(
            credits=credits, slot_size=self.slot_size, base_ptr=self.pool_ptr
        )
        self.kv_pools: dict[str, KVPool] = {}
        self.kv_pool_registration_ids: dict[str, str] = {}
        self.kv_pool_memory_handles: dict[str, list[int]] = {}
        self.kv_pool_buffer_views: dict[str, tuple[torch.Tensor, ...]] = {}
        self.kv_transfer_executor = ThreadPoolExecutor(
            max_workers=DEFAULT_KV_TRANSFER_THREADS,
            thread_name_prefix=f"mooncake-kv-{engine_id}",
        )
        self.running = True
        self.listener_task = None
        logger.info(
            f"[{engine_id}] MooncakeRelay initialized: protocol={protocol}, device={device}, session_id={self.connection.session_id}"
        )

    async def put_async(
        self,
        tensor: torch.Tensor,
        request_id: str | None = None,
        dst_rank: int | None = None,
        receiver_id: str | None = None,
    ) -> PutOperation:
        """
        Asynchronously send tensor via Mooncake using memory pool.
        Copies tensor data to pre-registered memory pool to avoid RDMA registration overhead.

        Args:
            tensor: Tensor to send
            request_id: Optional request identifier
            dst_rank: Destination rank (not used in P2P mode)
            receiver_id: Stable destination process (unused in P2P mode)

        Returns:
            PutOperation handle with metadata
        """
        self.ensure_listener_started()
        size_bytes = tensor.numel() * tensor.element_size()
        if size_bytes > self.slot_size:
            raise ValueError(
                f"Tensor size {size_bytes} exceeds slot size {self.slot_size}"
            )
        else:
            pass
        transfer_id = f"{self.engine_id}_{uuid.uuid4().hex[:8]}"
        logger.debug(
            f"[{self.engine_id}] put_async: transfer_id={transfer_id}, size={size_bytes}"
        )
        await self.register_notification(transfer_id)
        credit_id = await self.allocator.acquire_async()
        try:
            pool_slice = self.pool_tensor[credit_id : credit_id + size_bytes]
            tensor_view = tensor.view(torch.uint8).reshape(-1)
            pool_slice.copy_(tensor_view)
            buffer_ptr = self.pool_ptr + credit_id
            metadata: dict[str, object] = {
                "engine_id": self.engine_id,
                "session_id": self.connection.session_id,
                "protocol": self.connection.protocol,
                "transfer_id": transfer_id,
                "mooncake": {"buffer_ptr": buffer_ptr, "device_id": self.device_id},
                "transfer_info": {
                    "size": size_bytes,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "credit_id": credit_id,
                },
            }

            def cleanup_callback():
                self.allocator.release(credit_id)

            return PutOperation(
                connection=self.connection,
                metadata=metadata,
                transfer_id=transfer_id,
                tensor_ref=self.pool_tensor,
                on_completion_cb=cleanup_callback,
            )
        except Exception as e:
            self.allocator.release(credit_id)
            raise e

    async def get_async(
        self,
        metadata: Mapping[str, object],
        dest_tensor: torch.Tensor,
        request_id: str | None = None,
    ) -> GetOperation:
        """
        Asynchronously receive tensor via Mooncake using memory pool.
        Transfers data to pre-registered memory pool, then copies to destination tensor.

        Args:
            metadata: Metadata from sender's put_async
            dest_tensor: Destination tensor to receive data
            request_id: Optional request identifier

        Returns:
            GetOperation handle
        """
        self.ensure_listener_started()
        remote_session_id = metadata["session_id"]
        transfer_info = metadata["transfer_info"]
        mooncake_info = metadata["mooncake"]
        transfer_id = metadata["transfer_id"]
        data_size = transfer_info["size"]
        remote_ptr = mooncake_info["buffer_ptr"]
        logger.debug(
            f"[{self.engine_id}] get_async: transfer_id={transfer_id}, size={data_size}, remote_session={remote_session_id}"
        )
        if data_size > self.slot_size:
            raise ValueError(
                f"Data size {data_size} exceeds slot size {self.slot_size}"
            )
        else:
            pass
        local_credit_id = await self.allocator.acquire_async()
        try:
            dest_size = dest_tensor.numel() * dest_tensor.element_size()
            if dest_size < data_size:
                raise ValueError(
                    f"Destination tensor size {dest_size} is smaller than data size {data_size}"
                )
            else:
                pass
            local_ptr = self.pool_ptr + local_credit_id

            def cleanup_callback():
                pool_slice = self.pool_tensor[
                    local_credit_id : local_credit_id + data_size
                ]
                dest_view = dest_tensor.view(torch.uint8).reshape(-1)[:data_size]
                dest_view.copy_(pool_slice)
                self.allocator.release(local_credit_id)

            return GetOperation(
                connection=self.connection,
                remote_session_id=remote_session_id,
                local_ptr=local_ptr,
                remote_ptr=remote_ptr,
                size=data_size,
                transfer_id=transfer_id,
                on_completion_cb=cleanup_callback,
            )
        except Exception as e:
            self.allocator.release(local_credit_id)
            raise e

    def ensure_listener_started(self) -> None:
        """Ensure the notification listener task is running."""
        if self.listener_task is None or self.listener_task.done():
            try:
                loop = asyncio.get_event_loop()
                self.listener_task = loop.create_task(self.notification_listener_loop())
                logger.debug(
                    f"[{self.engine_id}] Mooncake notification listener started"
                )
            except RuntimeError as e:
                logger.error(
                    f"[{self.engine_id}] Failed to start notification listener: {e}"
                )
        else:
            pass

    async def notification_listener_loop(self) -> None:
        """
        Background task that polls Mooncake for transfer completion notifications.
        Receives notifications sent by remote peers via get_notifies().
        """
        logger.debug(f"[{self.engine_id}] Notification listener loop started")
        while self.running:
            try:
                notifies = self.connection.get_notifies()
                for notify in notifies:
                    transfer_id = notify.name
                    logger.debug(
                        f"[{self.engine_id}] Received Mooncake notification: {transfer_id}"
                    )
                    async with self.registry_lock:
                        if transfer_id in self.notification_registry:
                            self.notification_registry[transfer_id].set()
                            logger.debug(
                                f"[{self.engine_id}] Triggered event for {transfer_id}"
                            )
                        else:
                            pass
                await asyncio.sleep(0.001)
            except Exception as e:
                if self.running:
                    logger.error(
                        f"[{self.engine_id}] Error in notification listener: {e}"
                    )
                    await asyncio.sleep(0.1)
                else:
                    pass
        logger.debug(f"[{self.engine_id}] Notification listener loop stopped")

    @classmethod
    async def register_notification(cls, transfer_id: str) -> asyncio.Event:
        """Register a notification event for a transfer."""
        async with cls.registry_lock:
            event = asyncio.Event()
            cls.notification_registry[transfer_id] = event
            return event

    @classmethod
    async def wait_for_mooncake_notification(
        cls, transfer_id: str, timeout: float
    ) -> None:
        """
        Wait for a Mooncake notification with timeout.
        The notification will be received via get_notifies() in the listener loop.
        """
        event = await cls.register_notification(transfer_id)
        logger.debug(f"Waiting for Mooncake notification: {transfer_id}")
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
            logger.debug(f"Received Mooncake notification: {transfer_id}")
        except asyncio.TimeoutError as exc:
            logger.error(
                f"Mooncake notification timeout for {transfer_id} after {timeout}s"
            )
            raise asyncio.TimeoutError(
                f"Notification timeout for {transfer_id}"
            ) from exc
        finally:
            async with cls.registry_lock:
                cls.notification_registry.pop(transfer_id, None)

    def register_kv_pool(self, pool: KVPool) -> None:
        expected_device = normalize_torch_device(self.torch_device, self.device_id)
        pool_device = normalize_torch_device(pool.device, self.device_id)
        if pool_device != expected_device:
            raise ValueError(
                f"KV pool {pool.pool_id!r} is on {pool.device}, but relay uses "
                f"{expected_device}"
            )
        else:
            pass
        byte_views = tuple(buffer.byte_view() for buffer in pool.buffers)
        new_signature = tuple(
            (int(view.data_ptr()), int(view.numel()), int(buffer.bytes_per_page))
            for buffer, view in zip(pool.buffers, byte_views, strict=True)
        )
        existing_pool = self.kv_pools.get(pool.pool_id)
        if existing_pool is not None:
            existing_views = self.kv_pool_buffer_views.get(pool.pool_id, ())
            existing_signature = tuple(
                (int(view.data_ptr()), int(view.numel()), int(buffer.bytes_per_page))
                for buffer, view in zip(
                    existing_pool.buffers, existing_views, strict=True
                )
            )
            if existing_signature == new_signature:
                return
            else:
                self.deregister_kv_pool_handles(pool.pool_id)
        else:
            pass

        registered_handles: list[int] = []
        try:
            for view in byte_views:
                ptr = int(view.data_ptr())
                size = int(view.numel())
                if ptr not in self.connection.memory_handles:
                    handle = self.connection.register_memory(ptr, size)
                    registered_handles.append(handle)
                else:
                    pass
        except Exception:
            for handle in registered_handles:
                self.connection.deregister_memory(handle)
            raise

        self.kv_pools[pool.pool_id] = pool
        self.kv_pool_buffer_views[pool.pool_id] = byte_views
        self.kv_pool_memory_handles[pool.pool_id] = registered_handles
        self.kv_pool_registration_ids[pool.pool_id] = (
            f"{self.engine_id}:{os.getpid()}:{uuid.uuid4().hex}"
        )

    def deregister_kv_pool_handles(self, pool_id: str) -> None:
        handles = self.kv_pool_memory_handles.pop(pool_id, [])
        for handle in handles:
            if handle in self.connection.memory_handles:
                self.connection.deregister_memory(handle)
            else:
                pass
        self.kv_pool_buffer_views.pop(pool_id, None)
        self.kv_pool_registration_ids.pop(pool_id, None)
        self.kv_pools.pop(pool_id, None)

    def prepare_kv_destination(self, pool_id: str) -> dict[str, dict[str, str]]:
        pool = self.kv_pools.get(pool_id)
        if pool is None:
            raise KeyError(f"unknown mooncake KV pool {pool_id!r}")
        else:
            pass
        return {
            "mooncake_kv_destination": {
                "session_id": self.connection.session_id,
                "registration_id": self.kv_pool_registration_ids[pool_id],
            },
        }

    async def put_kv_pages(
        self,
        *,
        source_pool_id: str,
        source_page_indices: tuple[int, ...],
        destination_ref: Mapping[str, object],
        transfer_id: str | None = None,
    ) -> MooncakeKvPutOperation:
        pool = self.kv_pools.get(source_pool_id)
        if pool is None:
            raise KeyError(f"unknown mooncake KV pool {source_pool_id!r}")
        else:
            pass
        destination_info = destination_ref.get("mooncake_kv_destination")
        if (
            not isinstance(destination_info, Mapping)
            or "registration_id" not in destination_info
        ):
            raise ValueError(
                "destination_ref must include mooncake_kv_destination.registration_id"
            )
        else:
            pass
        if source_page_indices:
            pool.validate_page_indices(source_page_indices)
        else:
            pass

        if pool.device.type == "cuda":
            # RDMA/TCP reads bypass CUDA streams, so flush pending GPU writes first.
            torch.cuda.current_stream(pool.device).synchronize()
        else:
            pass

        byte_views = self.kv_pool_buffer_views[source_pool_id]
        buffers_meta: list[MooncakeKvBufferMeta] = [
            {
                "ptr": int(view.data_ptr()),
                "size": int(view.numel()),
                "bytes_per_page": int(buffer.bytes_per_page),
                "page_count": int(buffer.page_count),
            }
            for buffer, view in zip(pool.buffers, byte_views, strict=True)
        ]
        total_bytes = sum(
            buffer.bytes_per_page * len(source_page_indices) for buffer in pool.buffers
        )
        metadata: MooncakeKvMetadata = {
            "engine_id": self.engine_id,
            "session_id": self.connection.session_id,
            "protocol": self.connection.protocol,
            "transfer_info": {"size": total_bytes},
            "mooncake_kv": {
                "registration_id": self.kv_pool_registration_ids[source_pool_id],
                "device_id": self.device_id,
                "buffers": buffers_meta,
            },
        }
        _comm_trace(
            "mooncake_kv_put",
            transfer_id=transfer_id,
            source_pool_id=source_pool_id,
            num_pages=len(source_page_indices),
            bytes=total_bytes,
            device_id=self.device_id,
        )
        return MooncakeKvPutOperation(
            self.connection,
            metadata,
            held_references=byte_views,
        )

    async def get_kv_pages(
        self,
        metadata: Mapping[str, object],
        *,
        destination_pool_id: str,
        source_page_indices: tuple[int, ...],
        destination_page_indices: tuple[int, ...],
        request_id: str,
        transfer_id: str | None = None,
    ) -> MooncakeKvGetOperation:
        destination = self.kv_pools.get(destination_pool_id)
        if destination is None:
            raise KeyError(f"unknown mooncake KV pool {destination_pool_id!r}")
        else:
            pass
        if len(source_page_indices) != len(destination_page_indices):
            raise ValueError(
                "source_page_indices and destination_page_indices must have equal length"
            )
        else:
            pass
        if destination_page_indices:
            destination.validate_page_indices(destination_page_indices)
        else:
            pass

        remote_session_id = str(metadata["session_id"])
        source_meta = metadata["mooncake_kv"]
        if not isinstance(source_meta, Mapping):
            raise ValueError("mooncake_kv metadata must be a mapping")
        else:
            pass
        source_buffers = source_meta["buffers"]
        if not isinstance(source_buffers, list):
            raise ValueError("mooncake_kv.buffers must be a list")
        else:
            pass
        if len(source_buffers) != len(destination.buffers):
            raise ValueError(
                f"KV buffer count mismatch: source has {len(source_buffers)}, "
                f"destination has {len(destination.buffers)}"
            )
        else:
            pass

        dst_views = self.kv_pool_buffer_views[destination_pool_id]
        runs = coalesce_page_runs(source_page_indices, destination_page_indices)
        local_ptrs: list[int] = []
        remote_ptrs: list[int] = []
        lengths: list[int] = []

        for src_buf, dst_buf, dst_view in zip(
            source_buffers, destination.buffers, dst_views, strict=True
        ):
            src_bpp = int(src_buf["bytes_per_page"])
            src_size = int(src_buf["size"])
            src_base_ptr = int(src_buf["ptr"])
            if src_bpp != dst_buf.bytes_per_page:
                raise ValueError(
                    f"KV buffer {dst_buf.name!r} bytes_per_page mismatch: "
                    f"source has {src_bpp}, destination has {dst_buf.bytes_per_page}"
                )
            else:
                pass
            dst_base_ptr = int(dst_view.data_ptr())
            for src_start, dst_start, run_len in runs:
                byte_len = run_len * src_bpp
                src_end_offset = (src_start + run_len) * src_bpp
                if src_start < 0 or src_end_offset > src_size:
                    raise ValueError(
                        f"source KV page range [{src_start}, {src_start + run_len}) "
                        f"exceeds source buffer size {src_size}"
                    )
                else:
                    pass
                local_ptrs.append(dst_base_ptr + dst_start * src_bpp)
                remote_ptrs.append(src_base_ptr + src_start * src_bpp)
                lengths.append(byte_len)

        if destination.device.type == "cuda":
            # Ensure prior GPU kernels finish touching destination pages before RDMA writes.
            torch.cuda.current_stream(destination.device).synchronize()
        else:
            pass

        total_bytes = sum(lengths)
        _comm_trace(
            "mooncake_kv_get",
            transfer_id=transfer_id,
            request_id=request_id,
            destination_pool_id=destination_pool_id,
            num_pages=len(source_page_indices),
            num_slices=len(local_ptrs),
            bytes=total_bytes,
            device_id=self.device_id,
        )
        return MooncakeKvGetOperation(
            self.connection,
            remote_session_id=remote_session_id,
            local_ptrs=local_ptrs,
            remote_ptrs=remote_ptrs,
            lengths=lengths,
            transfer_executor=self.kv_transfer_executor,
            held_references=dst_views,
            request_id=request_id,
            transfer_id=transfer_id,
            num_pages=len(source_page_indices),
            total_bytes=total_bytes,
        )

    def cleanup(self, request_id: str) -> None:
        """
        Clean up resources for a specific request.

        Args:
            request_id: Request identifier
        """

    def health(self) -> dict:
        """Return health status of the relay."""
        return {
            "status": "healthy",
            "engine_id": self.engine_id,
            "protocol": self.connection.protocol,
            "session_id": self.connection.session_id,
            "device": self.device,
            "slot_size_mb": self.slot_size // (1024 * 1024),
            "credits": self.allocator.credits,
        }

    def close(self) -> None:
        """Shutdown relay and release all resources."""
        logger.info(f"[{self.engine_id}] Closing MooncakeRelay...")
        self.running = False
        if self.listener_task is not None and (not self.listener_task.done()):
            self.listener_task.cancel()
            logger.info(f"[{self.engine_id}] Notification listener task cancelled")
        else:
            pass
        for pool_id in list(self.kv_pools.keys()):
            self.deregister_kv_pool_handles(pool_id)
        self.kv_transfer_executor.shutdown(wait=False, cancel_futures=False)
        self.connection.deregister_memory(self.pool_handle)
        logger.info(f"[{self.engine_id}] Memory pool deregistered")
        self.connection.close()
        logger.info(f"[{self.engine_id}] MooncakeRelay closed")
