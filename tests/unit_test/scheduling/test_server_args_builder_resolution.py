# SPDX-License-Identifier: Apache-2.0
"""The builder hands out a resolved ServerArgs.

A real config.json is needed because the resolution pipeline returns before
the cuda graph handler on a dummy model path. The device is pinned to cuda
the way upstream's own resolution tests pin it, so the record resolves the
same on an accelerator-less host.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.utils import device as sglang_device

from sglang_omni.scheduling.generation_batch_policy import (
    get_decode_cuda_graph_max_bs,
    get_prefill_cuda_graph_backend,
)
from sglang_omni.scheduling.sglang_backend.server_args_builder import (
    apply_encoder_mem_reserve,
    build_sglang_server_args,
)
from sglang_omni.utils import gpu_compat
from sglang_omni.utils.gpu_compat import (
    DEFAULT_TORCH_COMPILE_MODE,
    apply_gpu_compat_env_defaults,
    apply_torch_compile_cache_env,
    apply_torch_compile_mode_env,
    get_gpu_compat_env_defaults,
)
from tests.unit_test.fixtures.mini_checkpoint import write_mini_llama_checkpoint

DEFAULT_TORCHINDUCTOR_CACHE_DIRECTORY = str(
    Path.home() / ".cache" / "sglang-omni" / "torchinductor"
)


@pytest.fixture(autouse=True)
def isolate_torch_compile_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """CI exports the compile default, and the builder writes the cache directory."""
    monkeypatch.delenv("SGLANG_OMNI_TORCH_COMPILE_DEFAULT", raising=False)
    monkeypatch.delenv("SGLANG_TORCH_COMPILE_MODE", raising=False)
    monkeypatch.delenv("SGLANG_CACHE_DIR", raising=False)
    monkeypatch.delenv("SGLANG_JIT_CACHE_DIR", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)


def test_builder_record_is_resolved_with_the_cuda_graph_config_declared(
    tmp_path: Path,
) -> None:
    server_args = build_sglang_server_args(
        write_mini_llama_checkpoint(tmp_path), context_length=2048, device="cuda"
    )

    assert (
        server_args._resolution_finished is True
    )  # noqa: leading-underscore  # upstream name
    assert server_args.cuda_graph_config is None
    cuda_graph_config = resolution_result(server_args, "cuda_graph_config")
    assert cuda_graph_config.prefill.backend == Backend.DISABLED


def test_accessors_read_the_declared_cuda_graph_config(tmp_path: Path) -> None:
    server_args = build_sglang_server_args(
        write_mini_llama_checkpoint(tmp_path),
        context_length=2048,
        device="cuda",
        cuda_graph_max_bs=8,
    )

    declared = resolution_result(server_args, "cuda_graph_config")

    assert get_prefill_cuda_graph_backend(server_args) == Backend.DISABLED
    assert declared.decode.max_bs is not None
    assert get_decode_cuda_graph_max_bs(server_args) == declared.decode.max_bs


def test_encoder_mem_reserve_reads_the_declared_fraction(tmp_path: Path) -> None:
    server_args = build_sglang_server_args(
        write_mini_llama_checkpoint(tmp_path), context_length=2048, device="cuda"
    )
    declared = resolution_result(server_args, "mem_fraction_static")

    assert server_args.mem_fraction_static is None
    assert declared is not None

    apply_encoder_mem_reserve(server_args, 0.1)

    assert resolution_result(server_args, "mem_fraction_static") == round(
        declared - 0.1, 3
    )


def test_builder_enables_torch_compile_by_default(tmp_path: Path) -> None:
    server_args = build_sglang_server_args(
        write_mini_llama_checkpoint(tmp_path), context_length=2048, device="cuda"
    )

    assert resolution_result(server_args, "enable_torch_compile") is True


def test_builder_keeps_stage_torch_compile_opt_out(tmp_path: Path) -> None:
    server_args = build_sglang_server_args(
        write_mini_llama_checkpoint(tmp_path),
        context_length=2048,
        device="cuda",
        enable_torch_compile=False,
    )

    assert resolution_result(server_args, "enable_torch_compile") is False


def test_builder_disables_torch_compile_by_default_when_ci_turns_default_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SGLANG_OMNI_TORCH_COMPILE_DEFAULT", "0")

    server_args = build_sglang_server_args(
        write_mini_llama_checkpoint(tmp_path), context_length=2048, device="cuda"
    )

    assert resolution_result(server_args, "enable_torch_compile") is False


def test_builder_keeps_stage_torch_compile_opt_in_when_ci_turns_default_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SGLANG_OMNI_TORCH_COMPILE_DEFAULT", "0")

    server_args = build_sglang_server_args(
        write_mini_llama_checkpoint(tmp_path),
        context_length=2048,
        device="cuda",
        enable_torch_compile=True,
    )

    assert resolution_result(server_args, "enable_torch_compile") is True


def test_torchinductor_cache_directory_keeps_existing_value() -> None:
    env = {"TORCHINDUCTOR_CACHE_DIR": "/var/cache/custom-torchinductor"}

    assert apply_torch_compile_cache_env(env) == "/var/cache/custom-torchinductor"
    assert env["TORCHINDUCTOR_CACHE_DIR"] == "/var/cache/custom-torchinductor"


def test_torch_compile_mode_defaults_to_default_and_preserves_override() -> None:
    unset_env: dict[str, str] = {}
    assert apply_torch_compile_mode_env(unset_env) == DEFAULT_TORCH_COMPILE_MODE
    assert unset_env["SGLANG_TORCH_COMPILE_MODE"] == DEFAULT_TORCH_COMPILE_MODE

    custom_env = {"SGLANG_TORCH_COMPILE_MODE": "max-autotune-no-cudagraphs"}
    assert apply_torch_compile_mode_env(custom_env) == "max-autotune-no-cudagraphs"
    assert custom_env["SGLANG_TORCH_COMPILE_MODE"] == "max-autotune-no-cudagraphs"


def test_server_args_builder_defaults_torch_compile_mode_when_unset(
    tmp_path: Path,
) -> None:
    build_sglang_server_args(
        write_mini_llama_checkpoint(tmp_path),
        context_length=2048,
        device="cuda",
    )

    assert os.environ["SGLANG_TORCH_COMPILE_MODE"] == DEFAULT_TORCH_COMPILE_MODE


def test_server_args_builder_preserves_explicit_torch_compile_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SGLANG_TORCH_COMPILE_MODE", "reduce-overhead")

    build_sglang_server_args(
        write_mini_llama_checkpoint(tmp_path),
        context_length=2048,
        device="cuda",
    )

    assert os.environ["SGLANG_TORCH_COMPILE_MODE"] == "reduce-overhead"


def test_server_args_builder_pins_torchinductor_cache_directory_when_unset(
    tmp_path: Path,
) -> None:
    build_sglang_server_args(
        write_mini_llama_checkpoint(tmp_path),
        context_length=2048,
        device="cuda",
    )

    assert (
        os.environ["TORCHINDUCTOR_CACHE_DIR"] == DEFAULT_TORCHINDUCTOR_CACHE_DIRECTORY
    )


def test_gpu_compat_env_defaults_pin_torchinductor_cache_directory_when_unset() -> None:
    # note (zhaochenyang20): set FlashInfer keys skip the GPU topology probes.
    env = {"FLASHINFER_USE_CUDA_NORM": "0", "FLASHINFER_CUDA_ARCH_LIST": "9.0a"}

    apply_gpu_compat_env_defaults(env)

    assert env["TORCHINDUCTOR_CACHE_DIR"] == DEFAULT_TORCHINDUCTOR_CACHE_DIRECTORY
    assert "SGLANG_JIT_CACHE_DIR" not in env


def test_gpu_compat_defaults_only_the_native_jit_cache_under_a_mounted_root(
    tmp_path: Path,
) -> None:
    environment = {
        "FLASHINFER_USE_CUDA_NORM": "0",
        "FLASHINFER_CUDA_ARCH_LIST": "9.0a",
        "SGLANG_CACHE_DIR": str(tmp_path),
    }

    apply_gpu_compat_env_defaults(environment)

    assert environment["SGLANG_JIT_CACHE_DIR"] == str(tmp_path / "jit")
    assert "TORCHINDUCTOR_CACHE_DIR" not in environment
    assert "TRITON_CACHE_DIR" not in environment
    assert "FLASHINFER_WORKSPACE_BASE" not in environment


def test_cli_import_uses_the_mounted_root_for_an_empty_jit_cache_directory(
    tmp_path: Path,
) -> None:
    environment = {
        **os.environ,
        "SGLANG_CACHE_DIR": str(tmp_path),
        "SGLANG_JIT_CACHE_DIR": "",
    }
    probe = "import os, sglang_omni.cli; print(os.environ['SGLANG_JIT_CACHE_DIR'])"

    directory = subprocess.check_output(
        [sys.executable, "-c", probe], env=environment, text=True, timeout=60
    )

    assert directory.strip() == str(tmp_path / "jit")


@pytest.mark.parametrize(
    ("capability", "cuda_arch"),
    [((12, 0), "12.0a"), ((10, 0), "10.0a"), ((9, 0), "9.0a"), ((8, 6), "8.6")],
)
def test_gpu_compat_env_defaults_match_sglang_flashinfer_arch(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    cuda_arch: str,
) -> None:
    monkeypatch.setattr(gpu_compat, "get_compute_capability", lambda *_: capability)
    monkeypatch.setattr(
        sglang_device.torch.cuda, "get_device_capability", lambda *_: capability
    )
    monkeypatch.setattr(sglang_device, "is_flashinfer_available", lambda: True)
    # note (Junnan Li): setenv registers the key, so the value set_cuda_arch writes is undone.
    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "")
    sglang_device.set_cuda_arch()

    assert get_gpu_compat_env_defaults({"FLASHINFER_USE_CUDA_NORM": "0"}) == {
        "FLASHINFER_CUDA_ARCH_LIST": os.environ["FLASHINFER_CUDA_ARCH_LIST"]
    }
    assert os.environ["FLASHINFER_CUDA_ARCH_LIST"] == cuda_arch


def test_gpu_compat_env_defaults_keep_set_flashinfer_arch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gpu_compat, "get_compute_capability", lambda *_: (12, 0))
    env = {"FLASHINFER_USE_CUDA_NORM": "0", "FLASHINFER_CUDA_ARCH_LIST": "12.0f"}

    assert get_gpu_compat_env_defaults(env) == {}
