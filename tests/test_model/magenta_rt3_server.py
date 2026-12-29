# SPDX-License-Identifier: Apache-2.0
"""Launching a Magenta RealTime 3 server for the GPU tests."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from sglang_omni.utils import find_available_port
from tests.utils import server_log_file, start_server_from_cmd


def model_path() -> str:
    path = os.environ.get("MAGENTA_RT3_MODEL_PATH")
    if path is None:
        pytest.skip(
            "set MAGENTA_RT3_MODEL_PATH to a local google/magenta-realtime-3 copy"
        )
    else:
        assert Path(path).is_dir()
        return path


def start_server(
    tmp_path_factory: pytest.TempPathFactory, name: str, arguments: list[str]
) -> tuple[subprocess.Popen, int]:
    port = find_available_port()
    process = start_server_from_cmd(
        [
            sys.executable,
            "-m",
            "sglang_omni.cli",
            "serve",
            "--model-path",
            model_path(),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            *arguments,
        ],
        server_log_file(tmp_path_factory, name),
        port,
    )
    return process, port
