# SPDX-License-Identifier: Apache-2.0
"""Cross-process ownership checks for localhost TCP port claims."""

from __future__ import annotations

import os
import select
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from sglang_omni.utils.port_claim import CLAIM_DIR_ENV, claim_tcp_port, release_tcp_port

CLAIM_OWNER_SCRIPT = """
import sys
from sglang_omni.utils.port_claim import claim_tcp_port
port = claim_tcp_port(int(sys.argv[1]), int(sys.argv[2]))
print(port, flush=True)
sys.stdin.readline()
"""


def select_candidate_port_range(port_span: int) -> tuple[int, int]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        base_port = sock.getsockname()[1]
    return min(base_port, 65536 - port_span), port_span


def start_claim_owner_process(
    claim_directory_path: Path,
    temporary_directory_path: Path,
    base_port: int,
    port_span: int,
) -> subprocess.Popen[str]:
    temporary_directory_path.mkdir(parents=True, exist_ok=True)
    child_environment = os.environ.copy()
    child_environment["TMPDIR"] = str(temporary_directory_path)
    child_environment["TEMP"] = str(temporary_directory_path)
    child_environment["TMP"] = str(temporary_directory_path)
    child_environment[CLAIM_DIR_ENV] = str(claim_directory_path)
    return subprocess.Popen(
        [sys.executable, "-c", CLAIM_OWNER_SCRIPT, str(base_port), str(port_span)],
        cwd=Path(__file__).resolve().parents[3],
        env=child_environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def wait_for_claimed_port(claim_owner_process: subprocess.Popen[str]) -> int:
    assert claim_owner_process.stdout is not None
    ready_streams, _, _ = select.select([claim_owner_process.stdout], [], [], 30)
    assert ready_streams, "claim owner did not report its port"
    claimed_port_line = claim_owner_process.stdout.readline()
    assert claimed_port_line, "claim owner exited before reporting its port"
    return int(claimed_port_line)


def test_concurrent_claims_share_namespace(tmp_path: Path) -> None:
    base_port, port_span = select_candidate_port_range(8)
    shared_claim_directory = tmp_path / "shared-claims"
    shared_claim_directory.mkdir()
    temporary_directories = [tmp_path / "shard-0-tmp", tmp_path / "shard-1-tmp"]
    assert temporary_directories[0] != temporary_directories[1]
    claim_owner_processes: list[subprocess.Popen[str]] = []
    try:
        for temporary_directory in temporary_directories:
            claim_owner_processes.append(
                start_claim_owner_process(
                    shared_claim_directory,
                    temporary_directory,
                    base_port,
                    port_span,
                )
            )

        claimed_ports = [
            wait_for_claimed_port(claim_owner_process)
            for claim_owner_process in claim_owner_processes
        ]
        assert claimed_ports[0] != claimed_ports[1]
        assert all(
            base_port <= claimed_port < base_port + port_span
            for claimed_port in claimed_ports
        )
        assert all(
            claim_owner_process.poll() is None
            for claim_owner_process in claim_owner_processes
        )

        for claim_owner_process in claim_owner_processes:
            assert claim_owner_process.stdin is not None
            claim_owner_process.stdin.write("release\n")
            claim_owner_process.stdin.flush()
        for claim_owner_process in claim_owner_processes:
            return_code = claim_owner_process.wait(timeout=30)
            error_output = (
                claim_owner_process.stderr.read()
                if claim_owner_process.stderr is not None
                else ""
            )
            assert return_code == 0, error_output
    finally:
        for claim_owner_process in claim_owner_processes:
            if claim_owner_process.poll() is None:
                claim_owner_process.kill()
                claim_owner_process.wait(timeout=30)
            for stream in (
                claim_owner_process.stdin,
                claim_owner_process.stdout,
                claim_owner_process.stderr,
            ):
                if stream is not None:
                    stream.close()


def test_live_owner_and_explicit_release_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    base_port, port_span = select_candidate_port_range(8)
    claim_directory_path = tmp_path / "shared-claims"
    claim_directory_path.mkdir()
    monkeypatch.setenv(CLAIM_DIR_ENV, str(claim_directory_path))
    claim_owner_process = start_claim_owner_process(
        claim_directory_path,
        tmp_path / "owner-tmp",
        base_port,
        1,
    )
    owned_ports: set[int] = set()
    try:
        assert wait_for_claimed_port(claim_owner_process) == base_port
        release_tcp_port(base_port)
        with pytest.raises(RuntimeError, match="no free TCP port"):
            claim_tcp_port(base_port, 1)

        first_port = claim_tcp_port(base_port, port_span)
        owned_ports.add(first_port)
        second_port = claim_tcp_port(base_port, port_span)
        owned_ports.add(second_port)
        assert first_port != second_port

        release_tcp_port(first_port)
        owned_ports.remove(first_port)
        reused_port = claim_tcp_port(first_port, 1)
        owned_ports.add(reused_port)
        assert reused_port == first_port
        release_tcp_port(reused_port)
        owned_ports.remove(reused_port)
        release_tcp_port(second_port)
        owned_ports.remove(second_port)

        environment_port = claim_tcp_port(base_port, port_span)
        owned_ports.add(environment_port)
        monkeypatch.setenv(CLAIM_DIR_ENV, str(tmp_path / "different-claims"))
        release_tcp_port(environment_port)
        owned_ports.remove(environment_port)
        monkeypatch.setenv(CLAIM_DIR_ENV, str(claim_directory_path))
        reused_environment_port = claim_tcp_port(environment_port, 1)
        owned_ports.add(reused_environment_port)
        assert reused_environment_port == environment_port
    finally:
        if claim_owner_process.poll() is None:
            claim_owner_process.kill()
            claim_owner_process.wait(timeout=30)
        for stream in (
            claim_owner_process.stdin,
            claim_owner_process.stdout,
            claim_owner_process.stderr,
        ):
            if stream is not None:
                stream.close()
        for claimed_port in owned_ports:
            release_tcp_port(claimed_port)


def test_claim_released_after_owner_exit_and_socket_bindability(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    base_port, _ = select_candidate_port_range(1)
    claim_directory_path = tmp_path / "shared-claims"
    claim_directory_path.mkdir()
    monkeypatch.setenv(CLAIM_DIR_ENV, str(claim_directory_path))
    claim_owner_process = start_claim_owner_process(
        claim_directory_path,
        tmp_path / "owner-tmp",
        base_port,
        1,
    )
    try:
        assert wait_for_claimed_port(claim_owner_process) == base_port
        claim_owner_process.kill()
        claim_owner_process.wait(timeout=30)

        assert (claim_directory_path / str(base_port)).exists()
        reclaimed_port = claim_tcp_port(base_port, 1)
        try:
            assert reclaimed_port == base_port
        finally:
            release_tcp_port(reclaimed_port)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", base_port))
            listener.listen()
            with pytest.raises(RuntimeError, match="no free TCP port"):
                claim_tcp_port(base_port, 1)
    finally:
        if claim_owner_process.poll() is None:
            claim_owner_process.kill()
            claim_owner_process.wait(timeout=30)
        for stream in (
            claim_owner_process.stdin,
            claim_owner_process.stdout,
            claim_owner_process.stderr,
        ):
            if stream is not None:
                stream.close()


def test_forked_child_does_not_own_parent_claim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    base_port, _ = select_candidate_port_range(1)
    claim_directory_path = tmp_path / "shared-claims"
    claim_directory_path.mkdir()
    monkeypatch.setenv(CLAIM_DIR_ENV, str(claim_directory_path))
    claimed_port = claim_tcp_port(base_port, 1)
    ready_read_fd, ready_write_fd = os.pipe()
    release_read_fd, release_write_fd = os.pipe()
    open_file_descriptors = {
        ready_read_fd,
        ready_write_fd,
        release_read_fd,
        release_write_fd,
    }
    child_pid: int | None = None
    child_reaped = False
    parent_owns_claim = True
    try:
        child_pid = os.fork()
        if child_pid == 0:
            try:
                os.close(ready_read_fd)
                os.close(release_write_fd)
                os.write(ready_write_fd, b"ready")
                assert os.read(release_read_fd, 1) == b"x"
            except BaseException:
                os._exit(1)  # noqa: leading-underscore
            os._exit(0)  # noqa: leading-underscore

        os.close(ready_write_fd)
        open_file_descriptors.remove(ready_write_fd)
        os.close(release_read_fd)
        open_file_descriptors.remove(release_read_fd)
        ready_streams, _, _ = select.select([ready_read_fd], [], [], 30)
        assert ready_streams, "forked child did not reach its synchronization point"
        assert os.read(ready_read_fd, 5) == b"ready"

        release_tcp_port(claimed_port)
        parent_owns_claim = False
        reclaimed_port = claim_tcp_port(claimed_port, 1)
        parent_owns_claim = True
        try:
            assert reclaimed_port == claimed_port
        finally:
            release_tcp_port(reclaimed_port)
            parent_owns_claim = False
        os.write(release_write_fd, b"x")
        _, child_status = os.waitpid(child_pid, 0)
        child_reaped = True
        assert os.WIFEXITED(child_status)
        assert os.WEXITSTATUS(child_status) == 0
    finally:
        if parent_owns_claim:
            release_tcp_port(claimed_port)
        for file_descriptor in open_file_descriptors:
            os.close(file_descriptor)
        if child_pid is not None and child_pid > 0 and not child_reaped:
            reaped_pid, _ = os.waitpid(child_pid, os.WNOHANG)
            if reaped_pid == 0:
                os.kill(child_pid, signal.SIGKILL)
                os.waitpid(child_pid, 0)
