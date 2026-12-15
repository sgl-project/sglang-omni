# SPDX-License-Identifier: Apache-2.0
"""The Inkling installer reuses its venv and falls back when its optional AOT wheel is unavailable."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPOSITORY_ROOT / "examples/streaming_cascade/inkling_chat_service.sh"


def run_install(
    temporary_path: Path,
    *,
    aot_available: bool,
    pip_status: int,
    installer_status: int,
) -> tuple[subprocess.CompletedProcess[str], Path, str]:
    venv_path = temporary_path / "inkling-venv"
    stub_path = temporary_path / "bin"
    stub_path.mkdir()
    call_log_path = temporary_path / "calls.log"
    fake_python_path = stub_path / "fake-python"
    fake_python_path.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf 'python %s\\n' "$*" >> "${TEST_CALL_LOG}"
if [[ "${1:-}" == "-m" && "${2:-}" == "pip" ]]; then
  exit "${TEST_PIP_STATUS}"
elif [[ "${1:-}" == "-m" && "${2:-}" == "flashinfer" ]]; then
  printf 'aot-installer\\n' >> "${TEST_CALL_LOG}"
  exit "${TEST_INSTALLER_STATUS}"
elif [[ "${1:-}" == "-" ]]; then
  source_code="$(cat)"
  if [[ "${source_code}" == *'get_aot_artifacts("sampling")'* ]]; then
    printf 'sampling-aot-check\\n' >> "${TEST_CALL_LOG}"
    if [[ "${TEST_AOT_AVAILABLE}" == "1" ]]; then
      echo True
    else
      echo False
    fi
  elif [[ "${source_code}" == *'get_sampling_module()'* ]]; then
    printf 'sampling-warmup\\n' >> "${TEST_CALL_LOG}"
  else
    printf 'compatibility-check\\n' >> "${TEST_CALL_LOG}"
  fi
fi
"""
    )
    fake_python_path.chmod(0o755)

    uv_path = stub_path / "uv"
    uv_path.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf 'uv %s\\n' "$*" >> "${TEST_CALL_LOG}"
if [[ "${1:-}" == "venv" ]]; then
  mkdir -p "${INKLING_VENV}/bin"
  cp "${FAKE_PYTHON}" "${INKLING_VENV}/bin/python"
elif [[ "${1:-}" == "pip" && "${2:-}" == "install" && "${@: -1}" == "pip" ]]; then
  exit "${TEST_UV_PIP_STATUS}"
fi
"""
    )
    uv_path.chmod(0o755)

    marker_match = re.search(
        r'^SGLANG_COMMIT="([^"]+)"$', SCRIPT_PATH.read_text(), re.MULTILINE
    )
    assert marker_match is not None
    (venv_path / "bin").mkdir(parents=True)
    shutil.copy(fake_python_path, venv_path / "bin/python")
    (venv_path / ".sglang-commit").write_text(f"{marker_match.group(1)}\n")
    (venv_path / "existing-venv-sentinel").touch()

    result = subprocess.run(
        ["bash", str(SCRIPT_PATH), "install"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env={
            **os.environ,
            "PATH": f"{stub_path}:{os.environ['PATH']}",
            "INKLING_VENV": str(venv_path),
            "TEST_AOT_AVAILABLE": "1" if aot_available else "0",
            "TEST_CALL_LOG": str(call_log_path),
            "TEST_INSTALLER_STATUS": str(installer_status),
            "TEST_PIP_STATUS": str(pip_status),
            "TEST_UV_PIP_STATUS": "0",
            "FAKE_PYTHON": str(fake_python_path),
        },
    )
    return result, venv_path, call_log_path.read_text()


def test_matching_marker_skips_rebuild_and_compatible_aot_install(
    tmp_path: Path,
) -> None:
    """An installed compatible provider avoids both venv recreation and the official installer."""
    result, venv_path, calls = run_install(
        tmp_path,
        aot_available=True,
        pip_status=0,
        installer_status=0,
    )

    assert result.returncode == 0, result.stderr
    assert "uv venv" not in calls
    assert "sglang @ git+" not in calls
    assert "aot-installer" not in calls
    assert "sampling-warmup" in calls
    assert (venv_path / "existing-venv-sentinel").exists()


def test_missing_aot_wheel_warns_and_runs_sampling_warmup(tmp_path: Path) -> None:
    """An unavailable provider wheel leaves the existing JIT warmup enabled."""
    result, venv_path, calls = run_install(
        tmp_path,
        aot_available=False,
        pip_status=1,
        installer_status=1,
    )

    assert result.returncode == 0, result.stderr
    assert "uv venv" not in calls
    assert "uv pip install --python" in calls and " pip\n" in calls
    assert "install-jit-cache-wheel --mode minimal" in calls
    assert "WARNING: FlashInfer sampling AOT installation failed" in result.stderr
    assert "sampling-warmup" in calls
    assert (venv_path / "existing-venv-sentinel").exists()
