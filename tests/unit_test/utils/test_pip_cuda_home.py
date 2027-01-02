# SPDX-License-Identifier: Apache-2.0
"""CPU tests for CUDA toolkit discovery during stage startup."""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from sglang_omni.utils import gpu_compat


def install_wheel(site: Path, version: str, header_version: int) -> Path:
    metadata = site / f"nvidia_cuda_nvcc-{version}.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text(f"Name: nvidia-cuda-nvcc\nVersion: {version}\n")
    root = site / "nvidia/cu13"
    for directory in ("bin", "include/cccl", "lib", "nvvm"):
        (root / directory).mkdir(parents=True)
    compiler = root / "bin/nvcc"
    release = version.rsplit(".", 1)[0]
    compiler.write_text(
        f"#!/bin/sh\necho 'Cuda compilation tools, release {release}, V{version}'\n"
    )
    compiler.chmod(0o755)
    (root / "include/cuda_runtime_api.h").write_text(
        f"#define CUDART_VERSION  {header_version}\n"
    )
    (root / "lib/libcudart.so.13").touch()
    return root


@pytest.fixture
def wheel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(
        gpu_compat, "SYSTEM_CUDA_HOME", tmp_path / "cuda", raising=False
    )
    root = install_wheel(tmp_path, "13.5.79", 13050)
    (root / "cccl").mkdir()
    driver = tmp_path / "libcuda.so.1"
    driver.touch()
    ldconfig = tmp_path / "ldconfig"
    ldconfig.write_text(
        f"#!/bin/sh\necho '  libcuda.so.1 (libc6,x86-64) => {driver}'\n"
    )
    ldconfig.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    return root


@pytest.fixture
def environment(wheel: Path) -> dict[str, str]:
    return {
        "FLASHINFER_USE_CUDA_NORM": "0",
        "FLASHINFER_CUDA_ARCH_LIST": "8.9",
        "PATH": os.environ["PATH"],
    }


@pytest.mark.parametrize("existing", ["CUDA_HOME", "CUDA_PATH", "nvcc", "system"])
def test_existing_toolkit_wins(
    existing: str, environment: dict[str, str], wheel: Path, tmp_path: Path
) -> None:
    if existing == "nvcc":
        environment["PATH"] = str(wheel / "bin")
    elif existing == "system":
        (tmp_path / "cuda").mkdir()
    else:
        environment[existing] = "/custom/cuda"
    original = environment.copy()
    gpu_compat.apply_gpu_compat_env_defaults(environment)
    assert environment.get("CUDA_HOME") == original.get("CUDA_HOME")
    assert environment.get("CUDA_PATH") == original.get("CUDA_PATH")
    assert environment["PATH"] == original["PATH"]
    assert not (tmp_path / ".cache/sglang-omni/cuda-home-cu13").exists()


def test_wheel_compiler_and_linker_inputs(
    environment: dict[str, str], wheel: Path, tmp_path: Path
) -> None:
    """JIT builds need an executable compiler and both unversioned linker names."""
    gpu_compat.apply_gpu_compat_env_defaults(environment)
    home = tmp_path / ".cache/sglang-omni/cuda-home-cu13"
    assert environment["CUDA_HOME"] == str(home)
    assert environment["PATH"] == f"{home}/bin{os.pathsep}{tmp_path}"
    assert shutil.which("nvcc", path=environment["PATH"]) == str(home / "bin/nvcc")
    for directory in ("bin", "include", "nvvm", "cccl"):
        assert (home / directory).samefile(wheel / directory)
    assert (home / "lib64").readlink() == Path("lib")
    assert (home / "lib64/libcudart.so").samefile(wheel / "lib/libcudart.so.13")
    assert (home / "lib64/stubs/libcuda.so").samefile(tmp_path / "libcuda.so.1")
    assert list((wheel / "lib").iterdir()) == [wheel / "lib/libcudart.so.13"]


@pytest.mark.parametrize("cached", [False, True], ids=["fresh", "after-13.5"])
def test_cuda_13_0_wheel_without_top_level_cccl(
    cached: bool, wheel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CUDA 13.0 through 13.2 provide CCCL headers without a top-level directory."""
    home = tmp_path / ".cache/sglang-omni/cuda-home-cu13"
    if cached:
        assert gpu_compat.derive_pip_cuda_home() == home
        assert (home / "cccl").samefile(wheel / "cccl")
        (wheel / "cccl").rmdir()
        assert (home / "cccl").is_symlink()
    else:
        assert not home.exists()

    site = tmp_path / "cu130"
    older_wheel = install_wheel(site, "13.0.88", 13000)
    monkeypatch.syspath_prepend(str(site))
    assert gpu_compat.derive_pip_cuda_home() == home
    assert (home / "include/cccl").samefile(older_wheel / "include/cccl")
    assert not os.path.lexists(home / "cccl")


def test_missing_cccl_headers_rejects_wheel(wheel: Path) -> None:
    """Top-level CCCL metadata cannot substitute for the compiler's headers."""
    (wheel / "include/cccl").rmdir()
    assert gpu_compat.derive_pip_cuda_home() is None


@pytest.mark.parametrize("missing", ["nvidia/cu13/lib/libcudart.so.13", "libcuda.so.1"])
def test_incomplete_link_inputs_leave_environment_alone(
    missing: str,
    environment: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gpu_compat, "CUDA_DRIVER_DIRS", (), raising=False)
    (tmp_path / missing).unlink()
    gpu_compat.apply_gpu_compat_env_defaults(environment)
    assert "CUDA_HOME" not in environment
    assert environment["PATH"] == str(tmp_path)
    assert not (tmp_path / ".cache/sglang-omni/cuda-home-cu13").exists()


@pytest.mark.parametrize(
    "directory", ["/usr/lib/wsl/lib", "/usr/lib64-nvidia", "/usr/local/nvidia/lib64"]
)
def test_driver_directory_fallback(
    directory: str,
    environment: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver = Path(f"{tmp_path}{directory}/libcuda.so.1")
    driver.parent.mkdir(parents=True)
    (tmp_path / "libcuda.so.1").rename(driver)
    directories = tuple(f"{tmp_path}{path}" for path in gpu_compat.CUDA_DRIVER_DIRS)
    monkeypatch.setattr(gpu_compat, "CUDA_DRIVER_DIRS", directories)
    gpu_compat.apply_gpu_compat_env_defaults(environment)
    assert (Path(environment["CUDA_HOME"]) / "lib64/stubs/libcuda.so").samefile(driver)


@pytest.mark.parametrize("directory", ["/sbin", "/usr/sbin"])
def test_ldconfig_outside_path(
    directory: str, wheel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restricted virtual environment PATH can omit both system sbin directories."""
    monkeypatch.setenv("PATH", "/venv/bin:/usr/bin:/bin")
    monkeypatch.setattr(gpu_compat, "CUDA_DRIVER_DIRS", (), raising=False)
    original_which = shutil.which

    def _which(command: str, *, path: str | None = None) -> str | None:
        search = os.environ["PATH"] if path is None else path
        if directory in search.split(os.pathsep):
            return original_which(command, path=str(tmp_path))
        else:
            return None

    monkeypatch.setattr(shutil, "which", _which)
    home = gpu_compat.derive_pip_cuda_home()
    assert home is not None
    assert (home / "lib64/stubs/libcuda.so").samefile(tmp_path / "libcuda.so.1")


@pytest.mark.parametrize("header_version", [13000, 12050])
def test_mixed_wheels_report_versions_before_jit(
    environment: dict[str, str], wheel: Path, tmp_path: Path, header_version: int
) -> None:
    """A mixed toolkit used to fail deep inside the CCCL headers."""
    metadata = tmp_path / "nvidia_cuda_runtime-13.0.96.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: nvidia-cuda-runtime\nVersion: 13.0.96\n")
    (wheel / "include/cuda_runtime_api.h").write_text(
        f"#define CUDART_VERSION {header_version}\n"
    )
    with pytest.raises(RuntimeError) as error:
        gpu_compat.apply_gpu_compat_env_defaults(environment)
    assert "13.5.79" in str(error.value)
    assert "13.0.96" in str(error.value)
    assert f"CUDART_VERSION {header_version}" in str(error.value)
    assert "cuda-toolkit[nvcc,cudart,cccl]==13.5.*" in str(error.value)
    assert "CUDA_HOME" not in environment
    assert environment["PATH"] == str(tmp_path)
    assert not (tmp_path / ".cache/sglang-omni/cuda-home-cu13").exists()


def test_concurrent_stage_startup(environment: dict[str, str]) -> None:
    start = Barrier(4)

    def _start_stage() -> str:
        stage = environment.copy()
        start.wait()
        gpu_compat.apply_gpu_compat_env_defaults(stage)
        home = Path(stage["CUDA_HOME"])
        assert (home / "lib64").readlink() == Path("lib")
        assert (home / "lib64/libcudart.so").is_file()
        assert (home / "lib64/stubs/libcuda.so").is_file()
        gpu_compat.apply_gpu_compat_env_defaults(stage)
        assert stage["PATH"].split(os.pathsep).count(str(home / "bin")) == 1
        return str(home)

    with ThreadPoolExecutor(max_workers=start.parties) as pool:
        stages = [pool.submit(_start_stage) for _ in range(start.parties)]
        assert len({stage.result() for stage in stages}) == 1
