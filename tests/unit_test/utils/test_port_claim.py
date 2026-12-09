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
            _, error_output = claim_owner_process.communicate(timeout=30)
            assert claim_owner_process.returncode == 0, error_output
    finally:
        for claim_owner_process in claim_owner_processes:
            if claim_owner_process.poll() is None:
                claim_owner_process.kill()
            claim_owner_process.communicate(timeout=30)


def test_claim_lifecycle(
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
    owned_ports: list[int] = []
    try:
        assert wait_for_claimed_port(claim_owner_process) == base_port
        with pytest.raises(RuntimeError, match="no free TCP port"):
            claim_tcp_port(base_port, 1)

        release_tcp_port(base_port)
        with pytest.raises(RuntimeError, match="no free TCP port"):
            claim_tcp_port(base_port, 1)

        first_port = claim_tcp_port(base_port, port_span)
        owned_ports.append(first_port)
        second_port = claim_tcp_port(base_port, port_span)
        owned_ports.append(second_port)
        assert first_port != second_port
        release_tcp_port(second_port)

        release_tcp_port(first_port)
        release_tcp_port(first_port)
        with pytest.raises(RuntimeError, match="no free TCP port"):
            claim_tcp_port(base_port, 1)
        reused_port = claim_tcp_port(first_port, 1)
        owned_ports.append(reused_port)
        assert reused_port == first_port
        release_tcp_port(reused_port)

        claim_owner_process.kill()
        claim_owner_process.wait(timeout=30)
        claim_file_path = claim_directory_path / str(base_port)
        assert claim_file_path.exists()
        reclaimed_port = claim_tcp_port(base_port, 1)
        owned_ports.append(reclaimed_port)
        assert reclaimed_port == base_port
        release_tcp_port(reclaimed_port)
        assert claim_file_path.exists()

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", base_port))
            listener.listen()
            with pytest.raises(RuntimeError, match="no free TCP port"):
                claim_tcp_port(base_port, 1)

        environment_port = claim_tcp_port(base_port, port_span)
        owned_ports.append(environment_port)
        monkeypatch.setenv(CLAIM_DIR_ENV, str(tmp_path / "different-claims"))
        release_tcp_port(environment_port)
        monkeypatch.setenv(CLAIM_DIR_ENV, str(claim_directory_path))
        reused_environment_port = claim_tcp_port(environment_port, 1)
        owned_ports.append(reused_environment_port)
        assert reused_environment_port == environment_port
    finally:
        if claim_owner_process.poll() is None:
            claim_owner_process.kill()
        claim_owner_process.communicate(timeout=30)
        for claimed_port in owned_ports:
            release_tcp_port(claimed_port)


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
    child_pid = os.fork()
    child_reaped = False
    if child_pid == 0:
        try:
            os.close(ready_read_fd)
            os.close(release_write_fd)
            release_tcp_port(claimed_port)
            os.write(ready_write_fd, b"ready")
            os.read(release_read_fd, 1)
            os.write(ready_write_fd, b"done")
        except BaseException:
            os._exit(1)  # noqa: leading-underscore
        os._exit(0)  # noqa: leading-underscore

    os.close(ready_write_fd)
    os.close(release_read_fd)
    try:
        ready_streams, _, _ = select.select([ready_read_fd], [], [], 30)
        assert ready_streams, "forked child did not reach its synchronization point"
        assert os.read(ready_read_fd, 5) == b"ready"
        with pytest.raises(RuntimeError, match="no free TCP port"):
            claim_tcp_port(claimed_port, 1)

        release_tcp_port(claimed_port)
        reclaimed_port = claim_tcp_port(claimed_port, 1)
        assert reclaimed_port == claimed_port
        release_tcp_port(reclaimed_port)
        os.write(release_write_fd, b"x")
        finished_streams, _, _ = select.select([ready_read_fd], [], [], 30)
        assert finished_streams, "forked child did not finish after release"
        assert os.read(ready_read_fd, 4) == b"done"
        _, child_status = os.waitpid(child_pid, 0)
        child_reaped = True
        assert os.WIFEXITED(child_status)
        assert os.WEXITSTATUS(child_status) == 0
    finally:
        release_tcp_port(claimed_port)
        os.close(ready_read_fd)
        os.close(release_write_fd)
        if not child_reaped:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(child_pid, 0)
