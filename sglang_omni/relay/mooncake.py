# SPDX-License-Identifier: Apache-2.0
"""Mooncake relay for high-speed cross-node and intra-node tensor transfers.

Supports both the Mooncake TENT engine (``mooncake.tent``, Transfer Engine Next)
and the classic Mooncake TransferEngine (``mooncake.engine``). When TENT is
active, GPU and CPU slot pools are registered directly with TENT so transfers
use zero-copy NVLink, GPUDirect RDMA, SHM, or TCP without host bounce buffers.
"""
from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import os
import socket
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, TypedDict

import torch

from sglang_omni.utils import find_available_port

from .base import Relay, RelayOperation, register_relay

logger = logging.getLogger(__name__)


def check_mooncake_tent_available() -> bool:
    try:
        import mooncake.tent  # noqa: F401

        return True
    except ImportError:
        return False


def check_mooncake_classic_available() -> bool:
    try:
        from mooncake.engine import TransferEngine  # noqa: F401

        return True
    except ImportError:
        return False


MOONCAKE_TENT_AVAILABLE = check_mooncake_tent_available()
MOONCAKE_CLASSIC_AVAILABLE = check_mooncake_classic_available()
MOONCAKE_AVAILABLE = MOONCAKE_TENT_AVAILABLE or MOONCAKE_CLASSIC_AVAILABLE


class MooncakeTransferInfo(TypedDict):
    session_id: str
    buffer_address: int
    size: int
    transfer_id: str


class MooncakePutMetadata(TypedDict):
    engine_id: str
    transfer_info: MooncakeTransferInfo


class MooncakeConfig:
    """Configuration for Mooncake initialization."""

    def __init__(
        self,
        local_hostname: str,
        metadata_server: str = "P2PHANDSHAKE",
        protocol: str = "rdma",
        device_name: str = "",
        backend: str = "auto",
    ):
        self.local_hostname = local_hostname
        self.metadata_server = metadata_server
        self.protocol = protocol
        self.device_name = device_name
        self.backend = backend

    @staticmethod
    def get_local_ip() -> str:
        """Detect the local outbound IPv4 address."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                return s.getsockname()[0]
        except Exception:
            return "127.0.0.1"

    @classmethod
    def from_file(cls, file_path: str) -> MooncakeConfig:
        """Load configuration from a JSON file."""
        with open(file_path) as f:
            data = json.load(f)
        return cls(
            local_hostname=data.get("local_hostname") or cls.get_local_ip(),
            metadata_server=data.get("metadata_server", "P2PHANDSHAKE"),
            protocol=data.get("protocol", "rdma"),
            device_name=data.get("device_name", ""),
            backend=data.get("backend", "auto"),
        )

    @classmethod
    def from_env(cls) -> MooncakeConfig:
        """Load configuration from environment variables or a config file."""
        config_file_path = os.getenv("MOONCAKE_CONFIG_PATH")
        if config_file_path:
            return cls.from_file(config_file_path)
        else:
            pass

        default_rdma_devices = cls.detect_ib_devices()
        default_protocol = "rdma" if default_rdma_devices else "tcp"

        protocol = os.getenv("MOONCAKE_PROTOCOL", default_protocol).lower()
        if protocol not in ("rdma", "tcp"):
            raise ValueError(
                f"Invalid MOONCAKE_PROTOCOL={protocol!r}; expected 'rdma' or 'tcp'"
            )
        else:
            pass

        device_name = os.getenv(
            "MOONCAKE_DEVICE",
            default_rdma_devices if protocol == "rdma" else "",
        )
        backend = os.getenv("MOONCAKE_BACKEND", "auto").lower()

        return cls(
            local_hostname=os.getenv("LOCAL_HOSTNAME") or cls.get_local_ip(),
            metadata_server=os.getenv("MOONCAKE_METADATA_SERVER", "P2PHANDSHAKE"),
            protocol=protocol,
            device_name=device_name,
            backend=backend,
        )

    @staticmethod
    def detect_ib_devices() -> str:
        """Auto-detect active InfiniBand/RoCE devices from sysfs."""
        ib_root = Path("/sys/class/infiniband")
        if not ib_root.exists():
            return ""
        else:
            pass

        active_devices: list[str] = []
        for dev_dir in sorted(ib_root.iterdir()):
            ports_dir = dev_dir / "ports"
            if not ports_dir.exists():
                continue
            else:
                pass
            for port_dir in sorted(ports_dir.iterdir()):
                state_file = port_dir / "state"
                try:
                    state_text = state_file.read_text(encoding="utf-8").strip()
                except OSError:
                    continue
                if "ACTIVE" in state_text:
                    active_devices.append(dev_dir.name)
                    break
                else:
                    pass
        return ",".join(active_devices)

    @staticmethod
    def detect_rocev2_gid_index(device_name: str = "") -> int | None:
        """Detect a valid RoCE v2 GID index when IPv4-mapped GIDs are absent."""
        ib_root = Path("/sys/class/infiniband")
        if not ib_root.exists():
            return None
        else:
            pass

        candidate_names = [
            name.strip() for name in device_name.split(",") if name.strip()
        ]
        if candidate_names:
            dev_dirs = [
                ib_root / name
                for name in candidate_names
                if (ib_root / name).exists()
            ]
        else:
            dev_dirs = sorted(ib_root.iterdir())

        for dev_dir in dev_dirs:
            port_dir = dev_dir / "ports" / "1"
            gids_dir = port_dir / "gids"
            types_dir = port_dir / "gid_attrs" / "types"
            ndevs_dir = port_dir / "gid_attrs" / "ndevs"
            if not gids_dir.exists() or not types_dir.exists():
                continue
            else:
                pass

            non_link_local: int | None = None
            link_local: int | None = None
            for gid_file in sorted(
                gids_dir.iterdir(),
                key=lambda p: int(p.name) if p.name.isdigit() else 9999,
            ):
                if not gid_file.name.isdigit():
                    continue
                else:
                    pass
                idx = int(gid_file.name)
                try:
                    gid_val = gid_file.read_text(encoding="utf-8").strip()
                    type_val = (
                        (types_dir / gid_file.name)
                        .read_text(encoding="utf-8")
                        .strip()
                    )
                except OSError:
                    continue
                if (
                    not gid_val
                    or gid_val == "0000:0000:0000:0000:0000:0000:0000:0000"
                ):
                    continue
                else:
                    pass
                if "RoCE v2" not in type_val:
                    continue
                else:
                    pass
                ndev_val = ""
                if (ndevs_dir / gid_file.name).exists():
                    try:
                        ndev_val = (
                            (ndevs_dir / gid_file.name)
                            .read_text(encoding="utf-8")
                            .strip()
                        )
                    except OSError:
                        ndev_val = ""
                else:
                    pass
                if not ndev_val:
                    continue
                else:
                    pass
                if not gid_val.lower().startswith("fe80:"):
                    non_link_local = idx
                    break
                elif link_local is None:
                    link_local = idx
                else:
                    pass
            if non_link_local is not None:
                return non_link_local
            elif link_local is not None:
                return link_local
            else:
                pass
        return None


class MooncakeOperation(RelayOperation):
    """Base class for Mooncake operations."""

    def __init__(self, metadata: Mapping[str, object] | MooncakePutMetadata) -> None:
        self._metadata = metadata  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self.completed = False

    @property
    def metadata(self) -> Mapping[str, object] | MooncakePutMetadata:
        return (
            self._metadata
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken


class MooncakeOpPut(MooncakeOperation):
    """Operation representing an async put in Mooncake."""

    def __init__(
        self,
        metadata: MooncakePutMetadata,
        transfer_id: str,
        relay: MooncakeRelay,
        release_callback: Callable[[], None],
        transfer_future: asyncio.Future[Any] | None = None,
    ):
        super().__init__(metadata)
        self.transfer_id = transfer_id
        self.relay = relay
        self.release_callback = release_callback
        self.transfer_future = transfer_future
        self.released = False

    def release_once(self) -> None:
        if not self.released:
            self.released = True
            self.release_callback()
        else:
            pass

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if self.completed:
            return
        else:
            pass

        try:
            if self.transfer_future is not None:
                await asyncio.wait_for(self.transfer_future, timeout=timeout)
            else:
                await self.relay.wait_for_notification(self.transfer_id, timeout)
            self.completed = True
        finally:
            self.release_once()


class MooncakeOpGet(MooncakeOperation):
    """Operation representing an async get in Mooncake."""

    def __init__(
        self,
        metadata: Mapping[str, object] | MooncakePutMetadata,
        dest_tensor: torch.Tensor,
        relay: MooncakeRelay,
        slot_index: int | None = None,
    ):
        super().__init__(metadata)
        self.transfer_info = metadata["transfer_info"]
        self.dest_tensor = dest_tensor
        self.relay = relay
        self.slot_index = slot_index
        self.transfer_id = self.transfer_info["transfer_id"]
        self.task: asyncio.Task[None] | None = None

    def start_read(self) -> None:
        """Start the background pull transfer task."""
        loop = asyncio.get_running_loop()
        self.task = loop.create_task(self.execute_read())

    async def execute_read(self) -> None:
        """Execute a pull transfer from the sender's buffer and notify completion."""
        src_session = self.transfer_info["session_id"]
        src_addr = self.transfer_info["buffer_address"]
        size = self.transfer_info["size"]

        if self.slot_index is None:
            raise RuntimeError("Mooncake get_async requires a slot_index")
        else:
            pass

        if self.relay.use_tent:
            slot_idx = self.slot_index
            loop = asyncio.get_running_loop()
            direct_registered = await loop.run_in_executor(
                None,
                lambda: self.relay.execute_tent_read_into_slot(
                    src_session=src_session,
                    src_addr=src_addr,
                    size=size,
                    slot_index=slot_idx,
                    dest_tensor=self.dest_tensor,
                    transfer_id=self.transfer_id,
                ),
            )
            if not direct_registered and self.relay.slot_pool_tensor is not None:
                if self.dest_tensor.is_cuda:
                    torch.cuda.set_device(self.dest_tensor.device)
                else:
                    pass
                slot_view = self.relay.slot_pool_tensor[slot_idx, :size]
                self.dest_tensor.view(torch.uint8).reshape(-1)[:size].copy_(
                    slot_view, non_blocking=False
                )
                if self.dest_tensor.is_cuda:
                    torch.cuda.synchronize(self.dest_tensor.device)
                else:
                    pass
            else:
                pass
            return
        else:
            pass

        local_buffer_addr = self.relay.buffer_pool[self.slot_index]
        loop = asyncio.get_running_loop()

        def do_read_and_notify() -> int:
            if (
                hasattr(self.relay.engine, "transfer_sync")
                and hasattr(self.relay.engine, "TransferOpcode")
            ):
                try:
                    from mooncake.engine import TransferNotify

                    notify = TransferNotify(self.transfer_id, "completed")
                except ImportError:
                    notify = None
                opcode_cls = self.relay.engine.TransferOpcode
                read_opcode = getattr(
                    opcode_cls, "Read", getattr(opcode_cls, "READ", None)
                )
                return int(
                    self.relay.engine.transfer_sync(
                        src_session,
                        local_buffer_addr,
                        src_addr,
                        size,
                        read_opcode,
                        notify,
                    )
                )
            else:
                ret = int(
                    self.relay.engine.transfer_sync_read(
                        src_session, local_buffer_addr, src_addr, size
                    )
                )
                if ret != 0:
                    return ret
                else:
                    pass
                send_notify = getattr(
                    self.relay.engine, "send_notify_by_name", None
                )
                if callable(send_notify):
                    send_notify(src_session, self.transfer_id, "completed")
                else:
                    pass
                return 0

        ret = await loop.run_in_executor(None, do_read_and_notify)
        if ret != 0:
            raise RuntimeError(
                f"Mooncake transfer_sync_read failed with code {ret} for {self.transfer_id}"
            )
        else:
            pass

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if self.completed:
            return
        else:
            pass

        try:
            if self.task is not None:
                await asyncio.wait_for(self.task, timeout=timeout)
                if not self.relay.use_tent and self.slot_index is not None:
                    local_buffer_addr = self.relay.buffer_pool[self.slot_index]
                    self.relay.copy_buffer_to_tensor(
                        local_buffer_addr,
                        self.dest_tensor,
                        self.transfer_info["size"],
                    )
                else:
                    pass
            else:
                await self.relay.wait_for_notification(self.transfer_id, timeout)
                if self.slot_index is not None:
                    local_buffer_addr = self.relay.buffer_pool[self.slot_index]
                    self.relay.copy_buffer_to_tensor(
                        local_buffer_addr,
                        self.dest_tensor,
                        self.transfer_info["size"],
                    )
                else:
                    pass
            self.completed = True
        finally:
            if self.slot_index is not None:
                self.relay.free_slot(self.slot_index)
                self.slot_index = None
            else:
                pass


@register_relay("mooncake")
@register_relay("mooncake_tent")
class MooncakeRelay(Relay):
    def __init__(
        self,
        engine_id: str,
        slot_size_mb: int = 64,
        credits: int = 2,
        device: str = "cpu",
        gpu_id: int | None = None,
        rank: int | None = None,
        world_size: int | None = None,
        config: MooncakeConfig | None = None,
        use_tent: bool | None = None,
        hostname: str | None = None,
        protocol: str | None = None,
        device_name: str | None = None,
        metadata_server: str | None = None,
    ):
        self.engine_id = engine_id
        self.slot_size = slot_size_mb * 1024 * 1024
        self.credits = credits
        self.device = (
            f"cuda:{gpu_id}"
            if gpu_id is not None and device == "cuda"
            else device
        )

        base_config = config or MooncakeConfig.from_env()
        resolved_protocol = (protocol or base_config.protocol).lower()
        if resolved_protocol not in ("rdma", "tcp"):
            raise ValueError(
                f"Invalid protocol={resolved_protocol!r}; expected 'rdma' or 'tcp'"
            )
        else:
            pass
        resolved_device_name = (
            device_name
            if device_name is not None
            else (
                base_config.device_name
                if resolved_protocol == "rdma"
                else ""
            )
        )
        if resolved_protocol == "rdma" and not resolved_device_name:
            resolved_device_name = MooncakeConfig.detect_ib_devices()
        else:
            pass

        self.config = MooncakeConfig(
            local_hostname=hostname or base_config.local_hostname,
            metadata_server=metadata_server or base_config.metadata_server,
            protocol=resolved_protocol,
            device_name=resolved_device_name,
            backend=base_config.backend,
        )
        self.use_tent = self.resolve_use_tent(use_tent, self.config.backend)

        self.tent_module: Any = None
        self.engine: Any = None
        self.session_id: str = ""

        # Classic engine host buffer pool
        self.buffer_pool: list[int] = []
        # TENT direct device/host tensor slot pool
        self.slot_pool_tensor: torch.Tensor | None = None
        self.slot_pool_base_ptr: int = 0
        self.slot_pool_total_bytes: int = 0
        self.registered_ptrs: dict[int, int] = {}
        self.segment_cache: dict[str, int] = {}
        self.segment_cache_lock = threading.Lock()

        self.free_slots: list[int] = list(range(credits))
        self.slot_lock = threading.Lock()
        self.sem = asyncio.Semaphore(credits)

        # Per-instance notification state (fixes cross-instance collision)
        self.notification_events: dict[str, threading.Event] = {}
        self.received_notifications: set[str] = set()
        self.notification_lock = threading.Lock()
        self.listener_running = True
        self.listener_thread: threading.Thread | None = None

        self.initialize_engine_and_buffers()
        self.start_notification_listener()

        self.peer_sessions: dict[int, str] = {}
        self.peer_buffers: dict[int, list[int]] = {}

        logger.info(
            "MooncakeRelay initialized: engine_id=%s, backend=%s, protocol=%s, session=%s, device=%s",
            self.engine_id,
            "tent" if self.use_tent else "classic",
            self.config.protocol,
            self.session_id,
            self.device,
        )

    @staticmethod
    def resolve_use_tent(explicit_use_tent: bool | None, backend: str) -> bool:
        """Determine whether to use Mooncake TENT (mooncake.tent)."""
        if explicit_use_tent is not None:
            return explicit_use_tent
        else:
            pass
        if backend in ("classic", "legacy", "engine"):
            return False
        else:
            pass
        try:
            import mooncake.tent  # noqa: F401

            return True
        except ImportError:
            if backend == "tent":
                raise RuntimeError(
                    "MOONCAKE_BACKEND='tent' requested, but 'mooncake.tent' is not installed."
                )
            else:
                return False

    def initialize_engine_and_buffers(self) -> None:
        if self.use_tent:
            self.initialize_tent_engine_and_buffers()
        else:
            self.initialize_classic_engine_and_buffers()

    def initialize_tent_engine_and_buffers(self) -> None:
        """Initialize Mooncake TENT (Transfer Engine Next) and register direct device/host buffers."""
        try:
            import mooncake.tent as tent
        except ImportError as exc:
            raise RuntimeError(
                "Mooncake TENT module (mooncake.tent) is not available."
            ) from exc

        self.tent_module = tent

        # Note (Dayuxiaoshui): On RoCE v2 fabrics without IPv4-mapped GIDs, set MC_GID_INDEX
        # automatically if the user has not specified one.
        if (
            self.config.protocol == "rdma"
            and not os.getenv("MC_GID_INDEX")
            and not os.getenv("NCCL_IB_GID_INDEX")
        ):
            detected_gid = MooncakeConfig.detect_rocev2_gid_index(
                self.config.device_name
            )
            if detected_gid is not None:
                os.environ["MC_GID_INDEX"] = str(detected_gid)
            else:
                pass
        else:
            pass

        tent_cfg: dict[str, Any] = {
            "local_segment_name": f"{self.engine_id}_{uuid.uuid4().hex[:8]}",
            "rpc_server_hostname": self.config.local_hostname,
            "log_level": os.getenv("MOONCAKE_LOG_LEVEL", "warning"),
        }

        meta_server = self.config.metadata_server
        if not meta_server or meta_server.upper() == "P2PHANDSHAKE":
            tent_cfg["metadata_type"] = "p2p"
        else:
            tent_cfg["metadata_servers"] = meta_server
            if "etcd" in meta_server.lower():
                tent_cfg["metadata_type"] = "etcd"
            elif "redis" in meta_server.lower():
                tent_cfg["metadata_type"] = "redis"
            else:
                tent_cfg["metadata_type"] = "http"

        if self.config.protocol == "tcp":
            tent_cfg["transports"] = {
                "force_tcp": True,
                "tcp": {"enable": True},
            }
        elif self.config.device_name:
            rdma_list = [
                d.strip()
                for d in self.config.device_name.split(",")
                if d.strip()
            ]
            if rdma_list:
                tent_cfg["topology"] = {"rdma_whitelist": rdma_list}
            else:
                pass
        else:
            pass

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=True
        ) as cfg_file:
            json.dump(tent_cfg, cfg_file)
            cfg_file.flush()
            self.engine = tent.TransferEngine(cfg_file.name)

        if not self.engine.available():
            raise RuntimeError(
                f"Mooncake TENT TransferEngine failed to start for {self.engine_id}"
            )
        else:
            pass

        self.session_id = self.engine.get_segment_name()

        target_device = (
            torch.device(self.device)
            if str(self.device).startswith("cuda")
            else torch.device("cpu")
        )
        if target_device.type == "cuda":
            torch.cuda.set_device(target_device)
        else:
            pass

        self.slot_pool_tensor = torch.empty(
            (self.credits, self.slot_size),
            dtype=torch.uint8,
            device=target_device,
        )
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        else:
            pass

        self.slot_pool_base_ptr = int(self.slot_pool_tensor.data_ptr())
        self.slot_pool_total_bytes = int(
            self.slot_pool_tensor.numel() * self.slot_pool_tensor.element_size()
        )
        self.engine.register_local_memory(
            self.slot_pool_base_ptr,
            self.slot_pool_total_bytes,
            tent.Permission.GlobalReadWrite,
        )
        self.registered_ptrs[self.slot_pool_base_ptr] = self.slot_pool_total_bytes

        for idx in range(self.credits):
            slot_ptr = int(self.slot_pool_tensor[idx].data_ptr())
            self.buffer_pool.append(slot_ptr)

    def initialize_classic_engine_and_buffers(self) -> None:
        """Initialize the classic Mooncake TransferEngine and host buffer pool."""
        try:
            from mooncake.engine import TransferEngine
        except ImportError as exc:
            raise RuntimeError(
                "Mooncake is not installed. Please install Mooncake first."
            ) from exc

        self.engine = TransferEngine()

        ret = self.engine.initialize(
            self.config.local_hostname,
            self.config.metadata_server,
            self.config.protocol,
            self.config.device_name,
        )
        if ret != 0:
            raise RuntimeError(
                f"Mooncake engine initialization failed with code {ret}"
            )
        else:
            pass

        get_rpc_port = getattr(self.engine, "get_rpc_port", None)
        rpc_port = (
            int(get_rpc_port())
            if callable(get_rpc_port)
            else find_available_port()
        )
        self.session_id = f"{self.config.local_hostname}:{rpc_port}"

        allocate_managed = getattr(self.engine, "allocate_managed_buffer", None)
        for _ in range(self.credits):
            buf_addr = (
                int(allocate_managed(self.slot_size)) if allocate_managed else 0
            )
            if not buf_addr:
                raise RuntimeError("Failed to allocate Mooncake managed buffer")
            else:
                pass
            self.buffer_pool.append(buf_addr)

    def start_notification_listener(self) -> None:
        """Start a per-instance background thread to poll Mooncake notifications."""

        def listen_loop() -> None:
            while self.listener_running:
                try:
                    if self.use_tent:
                        notifies = self.engine.recv_notifi()
                    else:
                        notifies = self.engine.get_notifies()
                    for notify in notifies:
                        if notify.msg == "completed":
                            self.notify_received(notify.name)
                        elif notify.msg.startswith("error:"):
                            logger.error(
                                "Mooncake transfer failed for %s: %s",
                                notify.name,
                                notify.msg,
                            )
                            self.notify_received(notify.name)
                        else:
                            pass
                    time.sleep(0.0005)
                except Exception as exc:
                    if self.listener_running:
                        logger.error("Error in Mooncake notification listener: %s", exc)
                    else:
                        pass
                    time.sleep(0.01)

        self.listener_thread = threading.Thread(
            target=listen_loop,
            daemon=True,
            name=f"MooncakeNotify-{self.engine_id}",
        )
        self.listener_thread.start()

    def notify_received(self, transfer_id: str) -> None:
        with self.notification_lock:
            self.received_notifications.add(transfer_id)
            event = self.notification_events.get(transfer_id)
            if event is not None:
                event.set()
            else:
                pass

    async def wait_for_notification(
        self, transfer_id: str, timeout: float = 30.0
    ) -> None:
        with self.notification_lock:
            if transfer_id in self.received_notifications:
                self.received_notifications.discard(transfer_id)
                self.notification_events.pop(transfer_id, None)
                return
            else:
                pass
            event = self.notification_events.get(transfer_id)
            if event is None:
                event = threading.Event()
                self.notification_events[transfer_id] = event
            else:
                pass

        loop = asyncio.get_running_loop()
        success = await loop.run_in_executor(None, event.wait, timeout)
        with self.notification_lock:
            self.notification_events.pop(transfer_id, None)
            self.received_notifications.discard(transfer_id)
        if not success:
            raise TimeoutError(f"Notification timeout for {transfer_id}")
        else:
            pass

    def open_tent_segment(self, session_id: str) -> int:
        with self.segment_cache_lock:
            seg_id = self.segment_cache.get(session_id)
            if seg_id is not None:
                return seg_id
            else:
                pass
        seg_id = int(self.engine.open_segment(session_id))
        with self.segment_cache_lock:
            existing = self.segment_cache.get(session_id)
            if existing is not None:
                return existing
            else:
                self.segment_cache[session_id] = seg_id
                return seg_id

    def ensure_tensor_registered(self, tensor: torch.Tensor) -> tuple[int, int, bool]:
        """Return (ptr, size_bytes, temporary_registration) for a destination tensor."""
        ptr = int(tensor.data_ptr())
        size_bytes = int(tensor.numel() * tensor.element_size())
        if (
            self.slot_pool_base_ptr
            <= ptr
            < self.slot_pool_base_ptr + self.slot_pool_total_bytes
        ):
            return ptr, size_bytes, False
        else:
            pass
        if ptr in self.registered_ptrs and self.registered_ptrs[ptr] >= size_bytes:
            return ptr, size_bytes, False
        else:
            pass
        self.engine.register_local_memory(
            ptr,
            size_bytes,
            self.tent_module.Permission.GlobalReadWrite,
        )
        return ptr, size_bytes, True

    def execute_tent_read_into_slot(
        self,
        *,
        src_session: str,
        src_addr: int,
        size: int,
        slot_index: int,
        dest_tensor: torch.Tensor,
        transfer_id: str,
    ) -> bool:
        """Pull data into a pre-registered TENT slot or direct registered dest_tensor."""
        if not dest_tensor.is_contiguous():
            raise ValueError("Destination tensor for Mooncake get_async must be contiguous")
        else:
            pass

        dest_bytes = int(dest_tensor.numel() * dest_tensor.element_size())
        if dest_bytes < size:
            raise ValueError(
                f"Destination tensor has {dest_bytes} bytes, but transfer requires {size} bytes"
            )
        else:
            pass

        tent = self.tent_module
        if size == 0:
            seg_id = self.open_tent_segment(src_session)
            self.engine.send_notifi(
                seg_id,
                tent.Notification(transfer_id, "completed"),
            )
            return True
        else:
            pass

        dst_ptr = int(dest_tensor.data_ptr())
        direct_registered = (
            self.slot_pool_base_ptr
            <= dst_ptr
            < self.slot_pool_base_ptr + self.slot_pool_total_bytes
        ) or (
            dst_ptr in self.registered_ptrs
            and self.registered_ptrs[dst_ptr] >= dest_bytes
        )

        target_local_ptr = (
            dst_ptr if direct_registered else self.buffer_pool[slot_index]
        )
        seg_id = self.open_tent_segment(src_session)
        batch_id = self.engine.allocate_transfer_batch(1)
        try:
            req = tent.Request(
                opcode=tent.OpCode.READ,
                source=target_local_ptr,
                target_id=seg_id,
                target_offset=src_addr,
                length=size,
            )
            self.engine.submit_transfer_notif(
                batch_id, [req], transfer_id, "completed"
            )
            statuses = self.engine.wait_transfer(batch_id, timeout_ms=30000)
        finally:
            self.engine.free_transfer_batch(batch_id)

        if (
            not statuses
            or statuses[0].state != tent.TransferStatusEnum.COMPLETED
        ):
            state = statuses[0].state if statuses else "EMPTY"
            raise RuntimeError(
                f"Mooncake TENT read failed for {transfer_id}: status={state}"
            )
        else:
            pass

        return direct_registered

    def register_peer(
        self, rank: int, session_id: str, buffer_addresses: list[int]
    ) -> None:
        self.peer_sessions[rank] = session_id
        self.peer_buffers[rank] = buffer_addresses

    def get_peer_buffer(self, dst_rank: int, slot_index: int) -> tuple[str, int]:
        if dst_rank not in self.peer_sessions:
            raise ValueError(f"Peer rank {dst_rank} not registered")
        else:
            pass
        session_id = self.peer_sessions[dst_rank]
        buffers = self.peer_buffers[dst_rank]
        if slot_index >= len(buffers):
            raise ValueError(
                f"Slot index {slot_index} exceeds peer buffers (max {len(buffers)})"
            )
        else:
            pass
        return session_id, buffers[slot_index]

    def allocate_slot(self) -> int:
        with self.slot_lock:
            if not self.free_slots:
                raise RuntimeError("No free buffer slots available")
            else:
                pass
            return self.free_slots.pop(0)

    def free_slot(self, slot_index: int) -> None:
        with self.slot_lock:
            if slot_index not in self.free_slots:
                self.free_slots.append(slot_index)
            else:
                pass

    def copy_tensor_to_slot(
        self, tensor: torch.Tensor, slot_index: int
    ) -> tuple[int, int]:
        """Copy a contiguous tensor into the given slot and return (slot_addr, size_bytes)."""
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        else:
            pass

        size = int(tensor.numel() * tensor.element_size())
        if size > self.slot_size:
            raise ValueError(
                f"Tensor size {size} exceeds slot size {self.slot_size}"
            )
        else:
            pass

        slot_addr = self.buffer_pool[slot_index]
        if self.use_tent and self.slot_pool_tensor is not None:
            if size > 0:
                src_bytes = tensor.view(torch.uint8).reshape(-1)
                slot_view = self.slot_pool_tensor[slot_index, :size]
                slot_view.copy_(src_bytes, non_blocking=False)
                if self.slot_pool_tensor.is_cuda:
                    torch.cuda.synchronize(self.slot_pool_tensor.device)
                elif tensor.is_cuda:
                    torch.cuda.synchronize(tensor.device)
                else:
                    pass
            else:
                pass
            return slot_addr, size
        else:
            self.copy_tensor_to_buffer(tensor, slot_addr)
            return slot_addr, size

    def copy_chunks_to_slot(
        self, chunks: list[torch.Tensor], slot_index: int
    ) -> tuple[int, int]:
        """Copy a list of uint8 byte chunks into the given slot."""
        total_size = sum(int(chunk.numel() * chunk.element_size()) for chunk in chunks)
        if total_size > self.slot_size:
            raise ValueError(
                f"Combined chunk size {total_size} exceeds slot size {self.slot_size}"
            )
        else:
            pass

        slot_addr = self.buffer_pool[slot_index]
        if self.use_tent and self.slot_pool_tensor is not None:
            offset = 0
            for chunk in chunks:
                chunk_bytes = chunk.contiguous().view(torch.uint8).reshape(-1)
                nbytes = int(chunk_bytes.numel())
                if nbytes > 0:
                    self.slot_pool_tensor[
                        slot_index, offset : offset + nbytes
                    ].copy_(chunk_bytes, non_blocking=False)
                    offset += nbytes
                else:
                    pass
            if self.slot_pool_tensor.is_cuda:
                torch.cuda.synchronize(self.slot_pool_tensor.device)
            else:
                pass
            return slot_addr, total_size
        else:
            offset = 0
            for chunk in chunks:
                chunk_contig = chunk.contiguous()
                nbytes = int(chunk_contig.numel() * chunk_contig.element_size())
                if nbytes > 0:
                    self.copy_tensor_to_buffer(chunk_contig, slot_addr + offset)
                    offset += nbytes
                else:
                    pass
            return slot_addr, total_size

    def copy_tensor_to_buffer(
        self, tensor: torch.Tensor, buffer_addr: int
    ) -> int:
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        else:
            pass

        size = int(tensor.numel() * tensor.element_size())
        if size > self.slot_size:
            raise ValueError(
                f"Tensor size {size} exceeds slot size {self.slot_size}"
            )
        else:
            pass

        if tensor.is_cuda:
            tensor_cpu = tensor.cpu()
            ctypes.memmove(buffer_addr, tensor_cpu.data_ptr(), size)
        else:
            ctypes.memmove(buffer_addr, tensor.data_ptr(), size)
        return size

    def copy_buffer_to_tensor(
        self, buffer_addr: int, tensor: torch.Tensor, size: int
    ) -> None:
        if not tensor.is_contiguous():
            raise ValueError("Destination tensor must be contiguous")
        else:
            pass

        if tensor.is_cuda:
            temp = torch.empty(size, dtype=torch.uint8, device="cpu")
            ctypes.memmove(temp.data_ptr(), buffer_addr, size)
            tensor.view(torch.uint8).reshape(-1)[:size].copy_(temp)
        else:
            ctypes.memmove(tensor.data_ptr(), buffer_addr, size)

    async def put_async(
        self,
        tensor: torch.Tensor,
        request_id: str | None = None,
        dst_rank: int | None = None,
        receiver_id: str | None = None,
    ) -> MooncakeOpPut:
        await self.sem.acquire()

        slot_index: int | None = None
        try:
            slot_index = self.allocate_slot()
            buffer_addr, size = self.copy_tensor_to_slot(tensor, slot_index)
            transfer_id = (
                f"{self.engine_id}_{request_id}"
                if request_id
                else f"{self.engine_id}_{uuid.uuid4().hex[:8]}"
            )
            return self.start_put_operation(
                slot_index=slot_index,
                buffer_addr=buffer_addr,
                size=size,
                transfer_id=transfer_id,
                dst_rank=dst_rank,
            )
        except Exception:
            if slot_index is not None:
                self.free_slot(slot_index)
            else:
                pass
            self.sem.release()
            raise

    async def put_chunks_async(
        self,
        chunks: list[torch.Tensor],
        request_id: str | None = None,
        dst_rank: int | None = None,
        receiver_id: str | None = None,
    ) -> MooncakeOpPut:
        """Concatenate byte chunks directly into a registered Mooncake slot."""
        await self.sem.acquire()

        slot_index: int | None = None
        try:
            slot_index = self.allocate_slot()
            buffer_addr, size = self.copy_chunks_to_slot(chunks, slot_index)
            transfer_id = (
                f"{self.engine_id}_{request_id}"
                if request_id
                else f"{self.engine_id}_{uuid.uuid4().hex[:8]}"
            )
            return self.start_put_operation(
                slot_index=slot_index,
                buffer_addr=buffer_addr,
                size=size,
                transfer_id=transfer_id,
                dst_rank=dst_rank,
            )
        except Exception:
            if slot_index is not None:
                self.free_slot(slot_index)
            else:
                pass
            self.sem.release()
            raise

    def start_put_operation(
        self,
        *,
        slot_index: int,
        buffer_addr: int,
        size: int,
        transfer_id: str,
        dst_rank: int | None,
    ) -> MooncakeOpPut:
        transfer_future: asyncio.Future[Any] | None = None
        if dst_rank is not None:
            peer_session, peer_buffer_addr = self.get_peer_buffer(
                dst_rank, slot_index
            )
            loop = asyncio.get_running_loop()
            if self.use_tent:
                tent = self.tent_module

                def do_tent_write() -> int:
                    seg_id = self.open_tent_segment(peer_session)
                    batch_id = self.engine.allocate_transfer_batch(1)
                    try:
                        req = tent.Request(
                            opcode=tent.OpCode.WRITE,
                            source=buffer_addr,
                            target_id=seg_id,
                            target_offset=peer_buffer_addr,
                            length=size,
                        )
                        self.engine.submit_transfer_notif(
                            batch_id, [req], transfer_id, "completed"
                        )
                        statuses = self.engine.wait_transfer(
                            batch_id, timeout_ms=30000
                        )
                        if (
                            not statuses
                            or statuses[0].state
                            != tent.TransferStatusEnum.COMPLETED
                        ):
                            raise RuntimeError(
                                f"Mooncake TENT write failed for {transfer_id}"
                            )
                        else:
                            pass
                        return 0
                    finally:
                        self.engine.free_transfer_batch(batch_id)

                transfer_future = loop.run_in_executor(None, do_tent_write)
            else:
                transfer_future = loop.run_in_executor(
                    None,
                    self.engine.batch_transfer_async_write,
                    peer_session,
                    [buffer_addr],
                    [peer_buffer_addr],
                    [size],
                )
        else:
            pass

        metadata: MooncakePutMetadata = {
            "engine_id": self.engine_id,
            "transfer_info": {
                "session_id": self.session_id,
                "buffer_address": buffer_addr,
                "size": size,
                "transfer_id": transfer_id,
            },
        }

        def release() -> None:
            self.free_slot(slot_index)
            self.sem.release()

        return MooncakeOpPut(
            metadata=metadata,
            transfer_id=transfer_id,
            relay=self,
            release_callback=release,
            transfer_future=transfer_future,
        )

    async def get_async(
        self,
        metadata: Mapping[str, object] | MooncakePutMetadata,
        dest_tensor: torch.Tensor,
        request_id: str | None = None,
    ) -> MooncakeOpGet:
        slot_index = self.allocate_slot()
        try:
            op = MooncakeOpGet(
                metadata=metadata,
                dest_tensor=dest_tensor,
                relay=self,
                slot_index=slot_index,
            )
            op.start_read()
            return op
        except Exception:
            self.free_slot(slot_index)
            raise

    def cleanup(self, request_id: str) -> None:
        pass

    def health(self) -> dict[str, object]:
        """Return health status of the relay."""
        return {
            "status": "healthy",
            "engine_id": self.engine_id,
            "backend": "tent" if self.use_tent else "classic",
            "protocol": self.config.protocol,
            "session_id": self.session_id,
            "device": self.device,
            "slot_size_mb": self.slot_size // (1024 * 1024),
            "credits": self.credits,
        }

    def close(self) -> None:
        self.listener_running = False
        if self.listener_thread is not None and self.listener_thread.is_alive():
            self.listener_thread.join(timeout=1.0)
        else:
            pass

        if self.use_tent and self.engine is not None:
            with self.segment_cache_lock:
                cached_segments = list(self.segment_cache.values())
                self.segment_cache.clear()
            for seg_id in cached_segments:
                try:
                    self.engine.close_segment(seg_id)
                except Exception as exc:
                    logger.debug("Error closing TENT segment %s: %s", seg_id, exc)
            for ptr, size_bytes in list(self.registered_ptrs.items()):
                try:
                    self.engine.unregister_local_memory(ptr, size_bytes)
                except Exception as exc:
                    logger.debug("Error unregistering TENT memory: %s", exc)
            self.registered_ptrs.clear()
            self.buffer_pool.clear()
            self.slot_pool_tensor = None
        else:
            free_managed = getattr(self.engine, "free_managed_buffer", None)
            if free_managed:
                for buf_addr in self.buffer_pool:
                    try:
                        free_managed(buf_addr, self.slot_size)
                    except Exception as exc:
                        logger.warning("Error freeing Mooncake buffer: %s", exc)
            else:
                pass
            self.buffer_pool.clear()
