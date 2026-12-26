# SPDX-License-Identifier: Apache-2.0
"""Test safety, preflight checks, and argument handling for install_rocm.sh."""

from __future__ import annotations

import builtins
import importlib.metadata
import os
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

SCRIPT = Path("scripts/rocm/install_rocm.sh")
ORIGINAL_MARKER = "# ORIGINAL-CUDA-MANIFEST"
SUPPORTED_SGLANG_VERSION = "1.0.0"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Create a minimal repository root containing the files install_rocm.sh touches."""
    root = tmp_path / "repo"
    (root / "scripts" / "rocm").mkdir(parents=True)
    shutil.copy(SCRIPT, root / "scripts" / "rocm" / "install_rocm.sh")
    (root / "pyproject.toml").write_text(f'{ORIGINAL_MARKER}\n[project]\nname = "x"\n')
    shutil.copy("pyproject_rocm.toml", root / "pyproject_rocm.toml")

    # A space in the executable path catches accidental shell word splitting.
    fake_python = root / "fake python"
    fake_python.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "-m" && "$2" == "pip" && "$3" == "--version" ]]; then\n'
        '  [[ "${FAKE_PIP_AVAILABLE:-1}" == "1" ]] || exit 1\n'
        '  echo "pip 25.0"\n'
        "  exit 0\n"
        'elif [[ "$1" == "-m" && "$2" == "pip" && "$3" == "install" ]]; then\n'
        '  if [[ "${FAKE_TERM_ON_INSTALL:-0}" == "1" ]]; then\n'
        '    kill -TERM "$PPID"\n'
        "    sleep 1\n"
        "  fi\n"
        "  exit 0\n"
        'elif [[ "$1" == "-" && $# -ge 2 ]]; then\n'
        f'  exec {shlex.quote(sys.executable)} "$@"\n'
        'elif [[ "$1" == "-" ]]; then\n'
        "  cat >/dev/null\n"
        "  exit 0\n"
        'elif [[ "$1" == "-c" && "$2" == *\'version("sglang")\'* ]]; then\n'
        '  [[ "${FAKE_SGLANG_INSTALLED:-1}" == "1" ]] || exit 1\n'
        f"  printf '%s\\n' \"${{FAKE_SGLANG_VERSION:-{SUPPORTED_SGLANG_VERSION}}}\"\n"
        'elif [[ "$1" == "-c" && "$2" == *\'version("sglang-omni")\'* ]]; then\n'
        '  echo "0.3.0"\n'
        'elif [[ "$1" == "-c" && "$2" == *"import sys"* ]]; then\n'
        '  printf "%s\\n" "$0"\n'
        "fi\n"
        "exit 0\n"
    )
    fake_python.chmod(0o755)
    return root


def run_installer(
    repo: Path, *args: str, env_overrides: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHON"] = str(repo / "fake python")
    if env_overrides is not None:
        environment.update(env_overrides)
    return subprocess.run(
        ["bash", "scripts/rocm/install_rocm.sh", *args],
        cwd=repo,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_rerun_after_interrupted_swap_preserves_original(repo: Path) -> None:
    backup = repo / ".pyproject.rocm.bak"
    shutil.copy(repo / "pyproject.toml", backup)
    shutil.copy(repo / "pyproject_rocm.toml", repo / "pyproject.toml")

    result = run_installer(repo, "--check")

    assert result.returncode != 0
    assert ORIGINAL_MARKER in backup.read_text()
    assert "leftover backup" in result.stderr
    assert "cp" in result.stderr and ".pyproject.rocm.bak" in result.stderr
    assert "git checkout" not in result.stderr


def test_clean_dry_run_does_not_modify_manifest(repo: Path) -> None:
    result = run_installer(repo, "--check")

    assert result.returncode == 0, result.stderr
    assert "would run" in result.stdout
    assert "--no-build-isolation" in result.stdout
    assert (repo / "pyproject.toml").read_text().startswith(ORIGINAL_MARKER)
    assert not (repo / ".pyproject.rocm.bak").exists()


def test_a_partial_staging_backup_is_discarded(repo: Path) -> None:
    staging = repo / ".pyproject.rocm.bak.tmp"
    staging.write_text("partial backup")

    result = run_installer(repo, "--check")

    assert result.returncode == 0, result.stderr
    assert not staging.exists()
    assert ORIGINAL_MARKER in (repo / "pyproject.toml").read_text()


def test_second_run_refuses_while_lock_is_held(repo: Path) -> None:
    lock = repo / ".pyproject.rocm.lock"
    lock.touch()
    holder = subprocess.Popen(["flock", str(lock), "sleep", "10"])
    try:
        time.sleep(1)
        result = run_installer(repo, "--check")
    finally:
        holder.kill()
        holder.wait()

    assert result.returncode != 0
    assert "holds" in result.stderr
    assert ORIGINAL_MARKER in (repo / "pyproject.toml").read_text()
    assert not (repo / ".pyproject.rocm.bak").exists()


def test_term_restores_the_manifest_and_exits(repo: Path) -> None:
    result = run_installer(
        repo,
        "--skip-device-check",
        env_overrides={"FAKE_TERM_ON_INSTALL": "1"},
    )

    assert result.returncode == 143
    assert ORIGINAL_MARKER in (repo / "pyproject.toml").read_text()
    assert not (repo / ".pyproject.rocm.bak").exists()
    assert not (repo / ".pyproject.rocm.bak.tmp").exists()


def test_non_editable_install_restores_manifest(repo: Path) -> None:
    result = run_installer(repo, "--no-editable", "--skip-device-check")

    assert result.returncode == 0, result.stderr
    command = next(
        line for line in result.stdout.splitlines() if line.startswith(">>> ")
    )
    assert shlex.split(command[4:]) == [
        str(repo / "fake python"),
        "-m",
        "pip",
        "install",
        ".",
        "--no-build-isolation",
    ]
    assert (repo / "pyproject.toml").read_text().startswith(ORIGINAL_MARKER)
    assert not (repo / ".pyproject.rocm.bak").exists()


def test_relative_python_path_verifies_outside_repo(repo: Path) -> None:
    result = run_installer(
        repo,
        "--skip-device-check",
        env_overrides={"PYTHON": "./fake python"},
    )

    assert result.returncode == 0, result.stderr
    assert "[ok] import sglang_omni works from outside the repo" in result.stdout


def test_auto_falls_back_to_uv_when_pip_is_missing(repo: Path) -> None:
    if shutil.which("uv") is None:
        pytest.skip("uv is not installed on PATH")

    result = run_installer(
        repo,
        "--check",
        env_overrides={"FAKE_PIP_AVAILABLE": "0"},
    )

    assert result.returncode == 0, result.stderr
    assert "installer:   uv" in result.stdout
    assert "uv pip install --python" in result.stdout


@pytest.mark.parametrize(
    "installed",
    [
        f"{SUPPORTED_SGLANG_VERSION}.dev7+gec43c1f20",
        f"{SUPPORTED_SGLANG_VERSION}rc1",
        SUPPORTED_SGLANG_VERSION,
        f"{SUPPORTED_SGLANG_VERSION}+rocm700",
        f"{SUPPORTED_SGLANG_VERSION}.post1",
        f"{SUPPORTED_SGLANG_VERSION}.1",
    ],
)
def test_matching_sglang_version_is_accepted(repo: Path, installed: str) -> None:
    result = run_installer(
        repo, "--check", env_overrides={"FAKE_SGLANG_VERSION": installed}
    )

    assert result.returncode == 0, result.stderr
    assert f"sglang:      {installed}" in result.stdout


@pytest.mark.parametrize("installed", ["0.5.23", "0.0.1", "99.0.0"])
def test_mismatched_sglang_version_is_rejected(repo: Path, installed: str) -> None:
    result = run_installer(
        repo, "--check", env_overrides={"FAKE_SGLANG_VERSION": installed}
    )

    assert result.returncode != 0
    assert f"supported: {SUPPORTED_SGLANG_VERSION} release line" in result.stderr
    assert f"installed: {installed}" in result.stderr
    assert "would run" not in result.stdout


def test_missing_sglang_is_rejected(repo: Path) -> None:
    result = run_installer(
        repo, "--check", env_overrides={"FAKE_SGLANG_INSTALLED": "0"}
    )

    assert result.returncode != 0
    assert "installed: not installed" in result.stderr
    assert "would run" not in result.stdout


def test_supported_extras_are_preserved_as_one_argument(repo: Path) -> None:
    result = run_installer(repo, "--check", "--extras", "audar-tts")

    assert result.returncode == 0, result.stderr
    assert ".\\[audar-tts\\]" in result.stdout


def test_unknown_extra_is_rejected(repo: Path) -> None:
    result = run_installer(repo, "--check", "--extras", "audar-tts] --index-url bad [")

    assert result.returncode == 2
    assert "unsupported extra" in result.stderr


def test_missing_extra_value_is_rejected(repo: Path) -> None:
    result = run_installer(repo, "--extras")

    assert result.returncode == 2


@pytest.mark.parametrize(
    ("torch_version", "kernel_dist", "aiter_dist", "expected_exit"),
    [
        ("2.9.1+rocm7.0", ("sglang-kernel", "0.4.11"), ("aiter", "0.1.0"), 0),
        ("2.9.1+rocm7.0", ("sgl-kernel", "0.4.11"), ("amd-aiter", "0.1.0"), 0),
        ("2.9.1+rocm7.0", None, ("aiter", "0.1.0"), 1),
        ("2.9.1+rocm7.0", ("sglang-kernel", "0.4.11"), None, 1),
        ("2.14.1+cu130", ("sglang-kernel", "0.4.11"), ("aiter", "0.1.0"), 1),
        (None, ("sglang-kernel", "0.4.11"), ("aiter", "0.1.0"), 1),
    ],
)
def test_device_free_precheck_uses_metadata(
    monkeypatch: pytest.MonkeyPatch,
    torch_version: str | None,
    kernel_dist: tuple[str, str] | None,
    aiter_dist: tuple[str, str] | None,
    expected_exit: int,
) -> None:
    marker = 'SGLANG_OMNI_SKIP_ROCM_DEVICE_CHECK="${SKIP_DEVICE_CHECK}" "${PYBIN}" - <<\'PY\'\n'
    source = SCRIPT.read_text().split(marker, 1)[1].split("\nPY\n", 1)[0]
    original_import = builtins.__import__

    def guarded_import(name: str, *args: object, **kwargs: object) -> object:
        assert name not in {"torch", "sgl_kernel", "aiter"}
        return original_import(name, *args, **kwargs)

    def fake_version(package: str) -> str:
        if package == "torch" and torch_version is not None:
            return torch_version
        if kernel_dist is not None and package == kernel_dist[0]:
            return kernel_dist[1]
        if aiter_dist is not None and package == aiter_dist[0]:
            return aiter_dist[1]
        raise importlib.metadata.PackageNotFoundError(package)

    monkeypatch.setenv("SGLANG_OMNI_SKIP_ROCM_DEVICE_CHECK", "1")
    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(SystemExit) as result:
        exec(compile(source, str(SCRIPT), "exec"), {})
    assert result.value.code == expected_exit


def test_the_rocm_manifest_registers_the_default_entry_points() -> None:
    """Keep ROCm plugin entry points aligned with the default manifest."""
    default_entry_points, rocm_entry_points = (
        tomllib.loads(Path(manifest).read_text())["project"]["entry-points"]
        for manifest in ("pyproject.toml", "pyproject_rocm.toml")
    )

    assert rocm_entry_points == default_entry_points


def test_the_rocm_manifest_requires_the_default_silero_vad() -> None:
    """Keep silero-vad bounds aligned with the default manifest."""
    default_requirement, rocm_requirement = (
        [
            requirement
            for requirement in tomllib.loads(Path(manifest).read_text())["project"][
                "dependencies"
            ]
            if requirement.startswith("silero-vad")
        ]
        for manifest in ("pyproject.toml", "pyproject_rocm.toml")
    )

    assert rocm_requirement == default_requirement
