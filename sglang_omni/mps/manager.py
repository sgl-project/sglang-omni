# SPDX-License-Identifier: Apache-2.0
"""Ownership-based lifecycle for one shared per-GPU CUDA MPS daemon.

The manager has no lifecycle state of its own. A successful acquire
returns the only cleanup authority, an MpsLease; every later operation
requires that token. Existing state is joined only when the native daemon
identity is provable and every published owner lease is held. Anything
ambiguous is preserved for an operator instead of being repaired in place.
"""

from __future__ import annotations

import fcntl
import logging
import os
import shlex
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from sglang_omni.mps.state import (
    PRIVILEGED_SOCKET_NAME,
    MpsGpuPaths,
    state_root_lock,
    validate_control_socket,
)

logger = logging.getLogger(__name__)


class MpsError(RuntimeError):
    """Raised when the MPS lifecycle cannot proceed safely."""


class MpsDirtyStateError(MpsError):
    """Cleanup persisted dirty state and released its owner lock."""


class MpsControlError(MpsError):
    """Raised when a strict MPS control or process query fails."""


class MpsRetryableControlError(MpsControlError):
    """A transient read failure; mutating control commands must not be replayed."""


class MpsDaemonNotStartedError(MpsControlError):
    """The control binary was not executed, so it cannot have created a daemon."""


_OWNER_ACTIVE = "active"
_OWNER_RETAINED = "retained"
_OWNER_STATUSES = {_OWNER_ACTIVE, _OWNER_RETAINED}
MPS_CLIENT_TOKEN_ENV = "SGLANG_OMNI_MPS_CLIENT_TOKEN"


@dataclass(frozen=True, order=True)
class MpsClientRef:
    """One CUDA client as identified by the MPS server that owns it."""

    server_pid: int
    client_pid: int


@dataclass(frozen=True)
class MpsProcessIdentity:
    pid: int
    starttime: int


@dataclass
class MpsLease:
    """All authority and runtime-local evidence owned by one acquisition."""

    daemon_identity: MpsProcessIdentity
    owner_fd: int
    client_tokens: dict[str, str]
    attachment_verified: bool = False
    server_identities: frozenset[MpsProcessIdentity] = field(default_factory=frozenset)

    @property
    def daemon_pid(self) -> int:
        return self.daemon_identity.pid


class MpsControlClient(Protocol):
    """Strict domain I/O used by MpsManager."""

    def start_daemon(self, pipe_dir: Path, log_dir: Path, gpu_uuid: str) -> None: ...

    def read_daemon_process_identity(self, pipe_dir: Path) -> MpsProcessIdentity: ...

    def read_server_process_identity(
        self,
        pipe_dir: Path,
        pid: int,
    ) -> MpsProcessIdentity: ...

    def snapshot(self, pipe_dir: Path) -> set[MpsClientRef]: ...

    def terminate_client(self, pipe_dir: Path, client: MpsClientRef) -> None: ...

    def quit_daemon(self, pipe_dir: Path) -> None: ...

    def daemon_process_alive(self, pid: int) -> bool: ...

    def client_token(self, pid: int) -> str | None: ...

    def owner_lease_held(self, lease_file: Path) -> bool: ...


@dataclass
class ExistingState:
    daemon_identity: MpsProcessIdentity | None = None
    owners: dict[int, bool] = field(default_factory=dict)
    owner_statuses: dict[int, str] = field(default_factory=dict)
    clients: set[MpsClientRef] | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def joinable(self) -> bool:
        """A daemon of proven identity that answers, with every published owner lease held and active."""
        return (
            not self.errors
            and self.daemon_identity is not None
            and self.clients is not None
            and bool(self.owners)
            and all(self.owners.values())
            and set(self.owner_statuses.values()) == {_OWNER_ACTIVE}
        )


@dataclass
class MpsManager:
    paths: MpsGpuPaths
    gpu_uuid: str
    client: MpsControlClient
    poll_interval: float = 0.2
    start_timeout: float = 5.0
    verify_timeout: float = 30.0
    drain_timeout: float = 60.0
    stop_timeout: float = 10.0

    @property
    def owner_file(self) -> Path:
        return self.paths.owners_dir / str(os.getpid())

    def acquire(self, client_tokens: Mapping[str, str]) -> MpsLease:
        """Create or join the daemon and return the sole cleanup token."""

        tokens = dict(client_tokens)
        if not tokens or len(set(tokens.values())) != len(tokens):
            raise MpsError(
                "MPS acquisition requires one unique client token per process"
            )
        else:
            pass
        validate_control_socket(self.paths.pipe_dir / PRIVILEGED_SOCKET_NAME)
        try:
            with state_root_lock(self.paths.state_root, f".lock-{self.gpu_uuid}"):
                if not self.paths.state_dir.exists():
                    return self.create_locked(tokens)
                else:
                    pass
                return self.join_locked(tokens)
        except MpsError:
            raise
        except Exception as exc:
            raise MpsError(
                f"failed to acquire MPS on {self.gpu_uuid}: {exc}. State dir "
                f"preserved for inspection: {self.paths.state_dir}"
            ) from exc

    def create_locked(self, client_tokens: dict[str, str]) -> MpsLease:
        self.paths.pipe_dir.mkdir(parents=True)
        self.paths.log_dir.mkdir()
        self.paths.owners_dir.mkdir()
        owner_fd = self.publish_owner()
        lease: MpsLease | None = None
        startup_error: BaseException | None = None
        try:
            self.client.start_daemon(
                self.paths.pipe_dir, self.paths.log_dir, self.gpu_uuid
            )
        except MpsDaemonNotStartedError as exc:
            try:
                self.discard_owner_fd(owner_fd)
                shutil.rmtree(self.paths.state_dir)
            except BaseException as cleanup_error:
                raise exc from cleanup_error
            raise
        except BaseException as exc:
            startup_error = exc
        else:
            try:
                daemon_identity = self.client.read_daemon_process_identity(
                    self.paths.pipe_dir
                )
                lease = MpsLease(
                    daemon_identity=daemon_identity,
                    owner_fd=owner_fd,
                    client_tokens=client_tokens,
                )
                self.wait_for_snapshot(
                    daemon_identity,
                    self.start_timeout,
                    "MPS control daemon did not answer on its control socket",
                )
            except BaseException as exc:
                startup_error = exc

        if startup_error is not None:
            cleanup_error: MpsError | None = None
            if lease is None:
                try:
                    daemon_identity = self.client.read_daemon_process_identity(
                        self.paths.pipe_dir
                    )
                    lease = MpsLease(
                        daemon_identity=daemon_identity,
                        owner_fd=owner_fd,
                        client_tokens=client_tokens,
                    )
                except MpsControlError as identity_error:
                    cleanup_error = self.persist_unidentified_dirty(
                        owner_fd,
                        identity_error,
                    )
            else:
                pass
            if lease is not None:
                cleanup_error = self.rollback_create(lease)
            else:
                pass
            if cleanup_error is not None:
                raise startup_error from cleanup_error
            else:
                pass
            raise startup_error
        else:
            pass
        assert lease is not None
        return lease

    def join_locked(self, client_tokens: dict[str, str]) -> MpsLease:
        state = self.inspect_existing_state()
        if state.joinable:
            owner_fd = self.publish_owner()
            logger.info(
                "Joining shared MPS daemon pid %d on %s (owners: %s)",
                state.daemon_identity.pid,
                self.gpu_uuid,
                sorted(state.owners),
            )
            return MpsLease(
                daemon_identity=state.daemon_identity,
                owner_fd=owner_fd,
                client_tokens=client_tokens,
            )
        else:
            pass
        raise MpsError(self.dirty_state_report(state))

    def publish_owner(self) -> int:
        try:
            owner_fd = os.open(
                self.owner_file,
                os.O_CREAT | os.O_EXCL | os.O_RDWR,
                0o600,
            )
        except FileExistsError as exc:
            raise MpsError(
                f"owner lease {self.owner_file} already exists; refusing to "
                "replace ambiguous state"
            ) from exc
        try:
            fcntl.flock(owner_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.write_owner_status(owner_fd, _OWNER_ACTIVE)
        except BaseException:
            os.close(owner_fd)
            self.owner_file.unlink(missing_ok=True)
            raise
        return owner_fd

    @staticmethod
    def write_owner_status(owner_fd: int, status: str) -> None:
        if status not in _OWNER_STATUSES:
            raise ValueError(f"invalid owner status {status!r}")
        else:
            pass
        value = f"{status}\n".encode()
        if os.pwrite(owner_fd, value, 0) != len(value):
            raise OSError("short write while updating MPS owner status")
        else:
            pass
        os.ftruncate(owner_fd, len(value))
        os.fsync(owner_fd)

    @staticmethod
    def read_owner_status(owner_file: Path) -> str:
        try:
            status = owner_file.read_text().strip()
        except OSError as exc:
            raise MpsError(
                f"cannot read owner lease status {owner_file}: {exc}"
            ) from exc
        if status not in _OWNER_STATUSES:
            raise MpsError(f"owner lease {owner_file} has invalid status {status!r}")
        else:
            pass
        return status

    def owner_files(self) -> dict[int, Path]:
        if not self.paths.owners_dir.is_dir():
            raise MpsError(f"owner lease directory is missing: {self.paths.owners_dir}")
        else:
            pass
        owners: dict[int, Path] = {}
        for entry in self.paths.owners_dir.iterdir():
            if not entry.name.isdigit() or int(entry.name) <= 0 or not entry.is_file():
                raise MpsError(f"malformed owner lease entry: {entry}")
            else:
                pass
            owners[int(entry.name)] = entry
        return owners

    def inspect_existing_state(self) -> ExistingState:
        state = ExistingState()
        try:
            state.daemon_identity = self.client.read_daemon_process_identity(
                self.paths.pipe_dir
            )
        except MpsControlError as exc:
            state.errors.append(f"daemon identity: {exc}")
        try:
            clients = self.client.snapshot(self.paths.pipe_dir)
            if state.daemon_identity is not None:
                self.require_daemon_identity(state.daemon_identity)
            else:
                pass
            state.clients = clients
        except MpsControlError as exc:
            state.errors.append(f"control snapshot: {exc}")
        try:
            owner_files = self.owner_files()
        except MpsError as exc:
            state.errors.append(str(exc))
        else:
            for pid, owner_file in owner_files.items():
                try:
                    state.owners[pid] = self.client.owner_lease_held(owner_file)
                    state.owner_statuses[pid] = self.read_owner_status(owner_file)
                except MpsControlError as exc:
                    state.errors.append(f"owner lease {pid}: {exc}")
                except MpsError as exc:
                    state.errors.append(str(exc))
        return state

    def dirty_state_report(self, state: ExistingState) -> str:
        daemon = (
            f"pid {state.daemon_identity.pid} with verified native identity"
            if state.daemon_identity is not None
            else "identity unverified"
        )
        owners = {
            pid: {
                "lock": "held" if held else "dead",
                "status": state.owner_statuses.get(pid, "unknown"),
            }
            for pid, held in sorted(state.owners.items())
        }
        clients = sorted(state.clients) if state.clients is not None else "unavailable"
        details = f"; query errors: {state.errors}" if state.errors else ""
        return (
            f"MPS state dir {self.paths.state_dir} holds dirty state from a previous "
            f"run: daemon {daemon}; owner leases {owners or 'none'}; clients "
            f"{clients}{details}. Refusing to start and preserving all evidence. "
            f"{self.cleanup_guidance(state.clients, owned_clients=set())}"
        )

    def cleanup_guidance(
        self,
        clients: set[MpsClientRef] | None,
        *,
        owned_clients: set[MpsClientRef] | None = None,
    ) -> str:
        control = (
            f"CUDA_MPS_PIPE_DIRECTORY={shlex.quote(str(self.paths.pipe_dir))} "
            "nvidia-cuda-mps-control"
        )

        def command(value: str) -> str:
            return f"printf '%s\\n' {shlex.quote(value)} | {control}"

        actionable_clients = (
            None if clients is None else clients & (owned_clients or set())
        )
        foreign_clients = (
            set() if clients is None else clients - (owned_clients or set())
        )

        if actionable_clients is None:
            client_steps = (
                "The control snapshot is unavailable, so no safe client command "
                "can be generated. Restore control access before signaling any "
                "possible CUDA client."
            )
            if owned_clients:
                client_steps += (
                    " The last verified refs for this owner were "
                    f"{sorted(owned_clients)}; revalidate them against a fresh "
                    "snapshot before issuing terminate_client."
                )
            else:
                pass
        elif actionable_clients:
            client_steps = (
                "Run only these commands for clients proven to belong to this "
                "owner before any forced OS signal:\n  "
                + "\n  ".join(
                    command(f"terminate_client {client.server_pid} {client.client_pid}")
                    for client in sorted(actionable_clients)
                )
            )
        else:
            client_steps = "No current client is proven to belong to this owner."

        if foreign_clients:
            client_steps += (
                f" Other observed refs are not proven to belong to this lease: "
                f"{sorted(foreign_clients)}. Do not terminate them from this report."
            )
        else:
            pass

        current_clients = "unavailable" if clients is None else repr(sorted(clients))
        prefix = (
            f"Current MPS client refs: {current_clients}. After confirming no "
            "workload owned by this serve should remain, clean up in this order. "
            f"{client_steps}\n"
        )
        return prefix + (
            "Stop every remaining workload process, repeat the snapshot and client "
            "termination if needed, and only after every owner lease is unlocked "
            "and a fresh snapshot is empty run:\n  "
            f"{command('quit')}\n  "
            f"rm -rf {shlex.quote(str(self.paths.state_dir))}"
        )

    def rollback_create(self, lease: MpsLease) -> MpsError | None:
        try:
            self.release_locked(lease)
            return None
        except BaseException as exc:
            if lease.owner_fd >= 0:
                dirty_error: MpsError = self.persist_dirty_locked(lease, exc)
            elif isinstance(exc, MpsError):
                dirty_error = exc
            else:
                dirty_error = MpsError(f"MPS startup rollback failed: {exc}")
            logger.error(
                "MPS startup rollback persisted dirty state at %s: %s",
                self.paths.state_dir,
                dirty_error,
            )
            return dirty_error

    def env_for_stage(self) -> dict[str, str]:
        return {
            "CUDA_MPS_PIPE_DIRECTORY": str(self.paths.pipe_dir),
            "CUDA_MPS_LOG_DIRECTORY": str(self.paths.log_dir),
            "CUDA_VISIBLE_DEVICES": self.gpu_uuid,
        }

    def verify(self, lease: MpsLease) -> set[MpsClientRef]:
        """Gate startup on one current MPS client per managed process."""

        self.require_live_lease(lease)
        lease.attachment_verified = False
        lease.server_identities = frozenset()
        expected_by_token = {
            token: process_name for process_name, token in lease.client_tokens.items()
        }
        missing = set(lease.client_tokens)
        last_error: MpsControlError | None = None
        deadline = time.monotonic() + self.verify_timeout
        while True:
            try:
                snapshot = self.client.snapshot(self.paths.pipe_dir)
                attached, observed_tokens, _ = self.classify_clients(
                    snapshot,
                    lease,
                )
                missing = {
                    expected_by_token[token]
                    for token in expected_by_token.keys() - observed_tokens
                }
                if not missing:
                    server_pids = {ref.server_pid for ref in attached}
                    try:
                        server_identities = frozenset(
                            self.client.read_server_process_identity(
                                self.paths.pipe_dir,
                                server_pid,
                            )
                            for server_pid in sorted(server_pids)
                        )
                    except MpsRetryableControlError as exc:
                        last_error = exc
                    except MpsControlError as exc:
                        raise MpsError(
                            "MPS startup verification could not prove server identity "
                            f"(pipe dir {self.paths.pipe_dir}): {exc}. State dir "
                            f"preserved for inspection: {self.paths.state_dir}"
                        ) from exc
                    else:
                        self.require_daemon_identity(lease.daemon_identity)
                        lease.server_identities = server_identities
                        lease.attachment_verified = True
                        return attached
                else:
                    last_error = None
            except MpsRetryableControlError as exc:
                last_error = exc
            if time.monotonic() >= deadline:
                detail = f"; last control error: {last_error}" if last_error else ""
                if not missing and last_error is not None:
                    raise MpsError(
                        "MPS startup verification could not prove server identity "
                        f"(pipe dir {self.paths.pipe_dir}): {last_error}. State dir "
                        f"preserved for inspection: {self.paths.state_dir}"
                    ) from last_error
                else:
                    pass
                raise MpsError(
                    f"stage process(es) {sorted(missing)} never attached to the MPS "
                    f"server (pipe dir {self.paths.pipe_dir}){detail}. State dir "
                    f"preserved for inspection: {self.paths.state_dir}"
                )
            else:
                pass
            time.sleep(self.poll_interval)

    def retire_clients_for(
        self,
        lease: MpsLease,
        process_name: str,
    ) -> set[MpsClientRef]:
        """Destroy one managed process's CUDA contexts through the daemon.

        # Note (Jiaxin Deng): NVIDIA documents signalling a client that still has
        # work in flight as leaving the MPS server and its other clients in an
        # undefined state, so our own SIGTERM escalation must not reach a client
        # that a colocated serve is sharing a daemon with.
        """

        self.require_live_lease(lease)
        token = lease.client_tokens.get(process_name)
        if token is None:
            return set()
        else:
            pass
        deadline = time.monotonic() + self.stop_timeout
        while True:
            with state_root_lock(self.paths.state_root, f".lock-{self.gpu_uuid}"):
                self.require_live_lease(lease)
                try:
                    targets = {
                        client
                        for client in self.client.snapshot(self.paths.pipe_dir)
                        if self.client.client_token(client.client_pid) == token
                    }
                    self.require_daemon_identity(lease.daemon_identity)
                except MpsRetryableControlError as error:
                    read_error = error
                else:
                    # The ownership read and every termination share one GPU
                    # transaction. Never replay a failed termination.
                    for client in sorted(targets):
                        self.client.terminate_client(self.paths.pipe_dir, client)
                    return targets
            self.wait_for_retry(
                deadline,
                f"MPS client ownership could not be inspected for {process_name!r}",
                read_error,
            )

    def probe(self, lease: MpsLease) -> str | None:
        """Check verified MPS session identities without control commands."""

        self.require_live_lease(lease)
        try:
            daemon_identity = self.client.read_daemon_process_identity(
                self.paths.pipe_dir
            )
        except MpsControlError as exc:
            return f"control identity unavailable: {exc}"
        if daemon_identity != lease.daemon_identity:
            expected = lease.daemon_identity
            return (
                "control identity changed: "
                f"expected {expected.pid}/{expected.starttime}, "
                f"got {daemon_identity.pid}/{daemon_identity.starttime}"
            )
        else:
            pass
        if not lease.server_identities:
            return "server identity unavailable"
        else:
            pass
        for expected in lease.server_identities:
            try:
                server_identity = self.client.read_server_process_identity(
                    self.paths.pipe_dir,
                    expected.pid,
                )
            except MpsControlError as exc:
                return f"server identity unavailable for pid {expected.pid}: {exc}"
            if server_identity != expected:
                return (
                    "server identity changed: "
                    f"expected {expected.pid}/{expected.starttime}, "
                    f"got {server_identity.pid}/{server_identity.starttime}"
                )
            else:
                pass
        return None

    def release(
        self,
        lease: MpsLease,
        *,
        clients_could_have_attached: bool = True,
    ) -> None:
        """Release one lease, quitting only as the last owner.

        clients_could_have_attached may be false only for an acquisition
        rollback that finishes before any managed process can receive this
        manager's environment.
        """

        self.require_live_lease(lease)
        deadline = time.monotonic() + self.drain_timeout
        try:
            while True:
                with state_root_lock(self.paths.state_root, f".lock-{self.gpu_uuid}"):
                    try:
                        self.release_locked(
                            lease,
                            clients_could_have_attached=clients_could_have_attached,
                        )
                    except MpsRetryableControlError as exc:
                        read_error = exc
                        if time.monotonic() >= deadline:
                            timeout_error = MpsError(
                                f"MPS release timed out; last observation: {exc}"
                            )
                            raise self.persist_dirty_locked(
                                lease, timeout_error
                            ) from exc
                        else:
                            pass
                    except BaseException as exc:
                        if lease.owner_fd >= 0:
                            raise self.persist_dirty_locked(lease, exc) from exc
                        else:
                            pass
                        raise
                    else:
                        return
                try:
                    self.wait_for_retry(deadline, "MPS release timed out", read_error)
                except MpsError as exc:
                    with state_root_lock(
                        self.paths.state_root, f".lock-{self.gpu_uuid}"
                    ):
                        raise self.persist_dirty_locked(lease, exc) from exc
        except MpsDirtyStateError:
            raise
        except MpsError:
            raise
        except Exception as exc:
            if lease.owner_fd >= 0:
                owner_pid = os.getpid()
                self.abandon_owner(lease)
                raise MpsDirtyStateError(
                    f"MPS cleanup could not persist a retained status under the "
                    f"GPU lock for {self.gpu_uuid}: {exc}. Owner PID {owner_pid} "
                    f"marker {self.owner_file} was left in place with an "
                    f"unconfirmed status and its lock is released; state "
                    f"directory {self.paths.state_dir} is preserved. "
                    f"{self.cleanup_guidance(None, owned_clients=None)}"
                ) from exc
            else:
                pass
            raise MpsError(
                f"MPS control I/O failed during release: {exc}. State dir "
                f"preserved for inspection: {self.paths.state_dir}"
            ) from exc

    def release_locked(
        self,
        lease: MpsLease,
        *,
        clients_could_have_attached: bool = True,
    ) -> None:
        self.require_live_lease(lease)
        snapshot = self.client.snapshot(self.paths.pipe_dir)
        self.require_daemon_identity(lease.daemon_identity)

        if clients_could_have_attached:
            owned_clients, _, unknown_clients = self.classify_clients(
                snapshot,
                lease,
            )
            if owned_clients or unknown_clients:
                raise MpsRetryableControlError(
                    "MPS client ownership is not clean at shutdown: "
                    f"owned={sorted(owned_clients)}, "
                    f"unattributable={sorted(unknown_clients)}. State preserved: "
                    f"{self.paths.state_dir}"
                )
            else:
                pass
        else:
            pass

        remaining_owner_pids = {
            pid for pid, path in self.owner_files().items() if path != self.owner_file
        }

        if remaining_owner_pids:
            if (
                snapshot
                and clients_could_have_attached
                and not lease.attachment_verified
            ):
                raise MpsError(
                    "MPS client ownership is incomplete at shutdown; refusing "
                    "to release this owner while a shared daemon still has "
                    f"clients. State preserved: "
                    f"{self.paths.state_dir}"
                )
            else:
                pass
            self.drop_owner(lease)
            logger.info(
                "Leaving shared MPS daemon on %s to owner markers %s",
                self.gpu_uuid,
                sorted(remaining_owner_pids),
            )
            return
        else:
            pass

        if snapshot:
            raise MpsRetryableControlError(
                f"MPS clients {sorted(snapshot)} remain while releasing the last "
                f"owner; refusing to release its lease or quit daemon "
                f"{lease.daemon_pid}. State preserved: {self.paths.state_dir}"
            )
        else:
            pass

        quit_error: MpsControlError | None = None
        try:
            self.client.quit_daemon(self.paths.pipe_dir)
        except MpsControlError as exc:
            # The command may commit despite losing its response. Observe the
            # old PID; never send quit twice.
            quit_error = exc

        stop_deadline = time.monotonic() + self.stop_timeout
        while True:
            try:
                alive = self.client.daemon_process_alive(lease.daemon_pid)
            except MpsRetryableControlError as exc:
                read_error = exc
            else:
                if not alive:
                    break
                else:
                    pass
                if quit_error is not None:
                    # An ambiguous quit may already have committed. Do not let
                    # its retryable I/O classification replay the command.
                    raise MpsControlError(
                        f"MPS quit could not be confirmed: {quit_error}"
                    ) from quit_error
                else:
                    pass
                read_error = None
            self.wait_for_retry(
                stop_deadline,
                "MPS daemon did not exit after quit",
                read_error,
            )
        self.drop_owner(lease)
        shutil.rmtree(self.paths.state_dir)

    def persist_dirty_locked(
        self,
        lease: MpsLease,
        error: BaseException,
        *,
        clients: set[MpsClientRef] | None = None,
    ) -> MpsDirtyStateError:
        owner_pid = os.getpid()
        status_error: BaseException | None = None
        try:
            self.mark_retained_locked(lease)
        except BaseException as exc:
            status_error = exc

        observed_daemon_identity: MpsProcessIdentity | None = None
        owned_clients: set[MpsClientRef] | None = None
        query_error: MpsControlError | None = None
        try:
            observed_daemon_identity = self.client.read_daemon_process_identity(
                self.paths.pipe_dir
            )
            if clients is None:
                clients = self.client.snapshot(self.paths.pipe_dir)
            else:
                pass
            owned_clients, _, _ = self.classify_clients(clients, lease)
        except MpsControlError as exc:
            query_error = exc

        guidance = self.cleanup_guidance(
            clients,
            owned_clients=owned_clients,
        )
        self.abandon_owner(lease)
        status = (
            "retained"
            if status_error is None
            else f"unconfirmed because the retained-status write failed: {status_error}"
        )
        observed = (
            str(observed_daemon_identity.pid)
            if observed_daemon_identity is not None
            else f"unavailable ({query_error})"
        )
        snapshot = "unavailable" if clients is None else repr(sorted(clients))
        return MpsDirtyStateError(
            f"MPS cleanup persisted dirty state for GPU {self.gpu_uuid}: {error}. "
            f"Owner PID {owner_pid} marker {self.owner_file} is {status} and its "
            f"lock is released; state directory {self.paths.state_dir} is preserved. "
            f"Expected daemon PID {lease.daemon_pid}; observed daemon PID {observed}; "
            f"current clients proven to belong to this owner "
            f"{sorted(owned_clients or set())}; current snapshot {snapshot}. {guidance}"
        )

    def persist_unidentified_dirty(
        self,
        owner_fd: int,
        error: BaseException,
    ) -> MpsDirtyStateError:
        owner_pid = os.getpid()
        status_error = self.abandon_owner_fd(owner_fd)
        status = (
            "retained"
            if status_error is None
            else f"unconfirmed because the retained-status write failed: {status_error}"
        )
        return MpsDirtyStateError(
            f"MPS startup persisted dirty state for GPU {self.gpu_uuid}: {error}. "
            f"Owner PID {owner_pid} marker {self.owner_file} is {status} and its "
            f"lock is released; state directory {self.paths.state_dir} is preserved. "
            "Daemon identity and client snapshot are unavailable. "
            f"{self.cleanup_guidance(None, owned_clients=set())}"
        )

    def classify_clients(
        self,
        clients: set[MpsClientRef],
        lease: MpsLease,
    ) -> tuple[set[MpsClientRef], set[str], set[MpsClientRef]]:
        owned: set[MpsClientRef] = set()
        observed_tokens: set[str] = set()
        unknown: set[MpsClientRef] = set()
        expected_tokens = set(lease.client_tokens.values())
        for client in clients:
            token = self.client.client_token(client.client_pid)
            if token is None:
                unknown.add(client)
            elif token in expected_tokens:
                owned.add(client)
                observed_tokens.add(token)
            else:
                pass
        return owned, observed_tokens, unknown

    def require_live_lease(self, lease: MpsLease) -> None:
        try:
            fd_stat = os.fstat(lease.owner_fd)
            owner_stat = self.owner_file.stat()
        except (OSError, ValueError):
            raise MpsError("operation requires this manager's live MPS lease") from None
        if (fd_stat.st_dev, fd_stat.st_ino) != (owner_stat.st_dev, owner_stat.st_ino):
            raise MpsError("operation requires this manager's live MPS lease")
        else:
            pass

    def mark_retained_locked(self, lease: MpsLease) -> None:
        self.require_live_lease(lease)
        self.write_owner_status(lease.owner_fd, _OWNER_RETAINED)

    def drop_owner(self, lease: MpsLease) -> None:
        owner_fd = lease.owner_fd
        lease.owner_fd = -1
        self.discard_owner_fd(owner_fd)

    def abandon_owner(self, lease: MpsLease) -> None:
        owner_fd = lease.owner_fd
        lease.owner_fd = -1
        os.close(owner_fd)

    def abandon_owner_fd(self, owner_fd: int) -> BaseException | None:
        status_error: BaseException | None = None
        try:
            self.write_owner_status(owner_fd, _OWNER_RETAINED)
        except BaseException as exc:
            status_error = exc
            logger.error(
                "Could not write retained status to %s; the unlocked owner marker "
                "will still block future acquisition: %s",
                self.owner_file,
                exc,
            )
        os.close(owner_fd)
        return status_error

    def discard_owner_fd(self, owner_fd: int) -> None:
        os.close(owner_fd)
        self.owner_file.unlink(missing_ok=True)

    def require_daemon_identity(self, expected_identity: MpsProcessIdentity) -> None:
        current_identity = self.client.read_daemon_process_identity(self.paths.pipe_dir)
        if current_identity != expected_identity:
            raise MpsControlError(
                "MPS control identity changed: "
                f"expected {expected_identity.pid}/{expected_identity.starttime}, "
                f"got {current_identity.pid}/{current_identity.starttime}"
            )
        else:
            pass

    def wait_for_snapshot(
        self, expected_identity: MpsProcessIdentity, timeout: float, message: str
    ) -> set[MpsClientRef]:
        deadline = time.monotonic() + timeout
        last_error: MpsControlError | None = None
        while True:
            try:
                snapshot = self.client.snapshot(self.paths.pipe_dir)
                self.require_daemon_identity(expected_identity)
                return snapshot
            except MpsRetryableControlError as exc:
                last_error = exc
            if time.monotonic() >= deadline:
                detail = f": {last_error}" if last_error else ""
                raise MpsError(f"{message}{detail}")
            else:
                pass
            time.sleep(self.poll_interval)

    def wait_for_retry(
        self,
        deadline: float,
        message: str,
        error: MpsRetryableControlError | None,
    ) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MpsError(f"{message}; last observation: {error}") from error
        else:
            pass
        time.sleep(min(self.poll_interval, remaining))
