# SPDX-License-Identifier: Apache-2.0
"""Cross-process ownership checks for localhost TCP port claims."""

from __future__ import annotations

import json
import os
import select
import selectors
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from sglang_omni.utils.port_claim import claim_tcp_port, release_tcp_port

CLAIM_BASE_PORT = 25100
CLAIM_PORT_SPAN = 20
CLAIM_OWNER_SCRIPT = "\n".join(
    [
        "import json",
        "import os",
        "import sys",
        "from sglang_omni.utils.port_claim import claim_tcp_port",
        "port = claim_tcp_port(int(sys.argv[1]), int(sys.argv[2]))",
        "print(json.dumps({",
        "    'port': port,",
        "    'temporary_directory': os.environ['TMPDIR'],",
        "    'claim_directory': os.environ['SGLANG_OMNI_PORT_CLAIM_DIR'],",
        "}), flush=True)",
        "sys.stdin.readline()",
    ]
)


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
    child_environment["SGLANG_OMNI_PORT_CLAIM_DIR"] = str(claim_directory_path)
    return subprocess.Popen(
        [
            sys.executable,
            "-c",
            CLAIM_OWNER_SCRIPT,
            str(base_port),
            str(port_span),
        ],
        cwd=Path(__file__).resolve().parents[3],
        env=child_environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_concurrent_claims_share_namespace_across_temporary_directories(
    tmp_path: Path,
) -> None:
    shared_claim_directory = tmp_path / "shared-claims"
    shared_claim_directory.mkdir()
    claim_owner_processes = [
        start_claim_owner_process(
            shared_claim_directory,
            tmp_path / f"shard-{shard_index}-tmp",
            CLAIM_BASE_PORT,
            CLAIM_PORT_SPAN,
        )
        for shard_index in range(2)
    ]
    try:
        with selectors.DefaultSelector() as claim_selector:
            for claim_owner_process in claim_owner_processes:
                assert claim_owner_process.stdout is not None
                claim_selector.register(
                    claim_owner_process.stdout,
                    selectors.EVENT_READ,
                    data=claim_owner_process.pid,
                )
            deadline = time.monotonic() + 30
            ready_process_ids: set[int] = set()
            while len(ready_process_ids) < len(claim_owner_processes):
                remaining_seconds = deadline - time.monotonic()
                assert remaining_seconds > 0, "both owners must acquire before release"
                ready_streams = claim_selector.select(timeout=remaining_seconds)
                assert ready_streams, "both owners must acquire before release"
                ready_process_ids.update(key.data for key, _ in ready_streams)

        claim_records = [
            json.loads(claim_owner_process.stdout.readline())
            for claim_owner_process in claim_owner_processes
        ]
        claimed_ports = [record["port"] for record in claim_records]
        assert (
            claim_records[0]["temporary_directory"]
            != claim_records[1]["temporary_directory"]
        )
        assert claim_records[0]["claim_directory"] == str(shared_claim_directory)
        assert claim_records[1]["claim_directory"] == str(shared_claim_directory)
        assert claimed_ports[0] != claimed_ports[1]
        assert all(
            CLAIM_BASE_PORT <= port < CLAIM_BASE_PORT + CLAIM_PORT_SPAN
            for port in claimed_ports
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
            _, stderr = claim_owner_process.communicate(timeout=30)
            assert claim_owner_process.returncode == 0, stderr
    finally:
        for claim_owner_process in claim_owner_processes:
            if claim_owner_process.poll() is None:
                claim_owner_process.kill()
            else:
                pass
            claim_owner_process.communicate(timeout=30)


def test_live_claim_is_skipped_and_reused_after_owner_exit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    claim_directory_path = tmp_path / "shared-claims"
    claim_directory_path.mkdir()
    monkeypatch.setenv("SGLANG_OMNI_PORT_CLAIM_DIR", str(claim_directory_path))
    claim_owner_process = start_claim_owner_process(
        claim_directory_path,
        tmp_path / "owner-tmp",
        CLAIM_BASE_PORT,
        1,
    )
    try:
        assert claim_owner_process.stdout is not None
        ready_descriptors, _, _ = select.select(
            [claim_owner_process.stdout], [], [], 30
        )
        assert ready_descriptors, "live owner did not report its claim"
        owner_record = json.loads(claim_owner_process.stdout.readline())
        assert owner_record["port"] == CLAIM_BASE_PORT
        with pytest.raises(RuntimeError, match="no free TCP port"):
            claim_tcp_port(CLAIM_BASE_PORT, 1)

        claim_owner_process.kill()
        claim_owner_process.wait(timeout=30)
        claim_file = claim_directory_path / str(CLAIM_BASE_PORT)
        assert claim_file.exists()
        reclaimed_port = claim_tcp_port(CLAIM_BASE_PORT, 1)
        assert reclaimed_port == CLAIM_BASE_PORT
        release_tcp_port(reclaimed_port)
        assert claim_file.exists()

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", CLAIM_BASE_PORT))
            listener.listen()
            with pytest.raises(RuntimeError, match="no free TCP port"):
                claim_tcp_port(CLAIM_BASE_PORT, 1)
    finally:
        if claim_owner_process.poll() is None:
            claim_owner_process.kill()
        else:
            pass
        claim_owner_process.communicate(timeout=30)


def test_claims_are_unique_within_the_same_process(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    claim_directory_path = tmp_path / "shared-claims"
    monkeypatch.setenv("SGLANG_OMNI_PORT_CLAIM_DIR", str(claim_directory_path))
    first_port = claim_tcp_port(CLAIM_BASE_PORT, CLAIM_PORT_SPAN)
    second_port: int | None = None
    try:
        second_port = claim_tcp_port(CLAIM_BASE_PORT, CLAIM_PORT_SPAN)
        assert first_port != second_port
    finally:
        release_tcp_port(first_port)
        if second_port is not None:
            release_tcp_port(second_port)
        else:
            pass


def test_forked_child_closes_inherited_claim_without_releasing_parent_claim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    claim_directory_path = tmp_path / "shared-claims"
    claim_directory_path.mkdir()
    monkeypatch.setenv("SGLANG_OMNI_PORT_CLAIM_DIR", str(claim_directory_path))
    claimed_port = claim_tcp_port(CLAIM_BASE_PORT, 1)
    ready_read_fd, ready_write_fd = os.pipe()
    release_read_fd, release_write_fd = os.pipe()
    child_pid = os.fork()
    child_reaped = False
    if child_pid == 0:
        os.close(ready_read_fd)
        os.close(release_write_fd)
        release_tcp_port(claimed_port)
        os.write(ready_write_fd, b"ready")
        os.read(release_read_fd, 1)
        raise SystemExit(0)
    else:
        os.close(ready_write_fd)
        os.close(release_read_fd)

    try:
        ready_descriptors, _, _ = select.select([ready_read_fd], [], [], 30)
        assert ready_descriptors, "forked child did not reach the synchronization point"
        assert os.read(ready_read_fd, 5) == b"ready"
        with pytest.raises(RuntimeError, match="no free TCP port"):
            claim_tcp_port(CLAIM_BASE_PORT, 1)

        release_tcp_port(claimed_port)
        reclaimed_port = claim_tcp_port(CLAIM_BASE_PORT, 1)
        assert reclaimed_port == CLAIM_BASE_PORT
        release_tcp_port(reclaimed_port)
        os.write(release_write_fd, b"x")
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
            else:
                pass
            os.waitpid(child_pid, 0)
        else:
            pass
