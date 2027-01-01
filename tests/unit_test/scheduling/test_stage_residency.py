# SPDX-License-Identifier: Apache-2.0
"""Device selection for serial stage offload."""

from __future__ import annotations

from importlib.machinery import ModuleSpec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.scheduling import stage_residency
from sglang_omni.scheduling.stage_residency import (
    device_fingerprint,
    offload_environment,
    require_offload_memory_saver,
)


class InitializedMemorySaver:
    """A saver SGLang already initialized, which refuses a new hook mode."""

    @property
    def hook_mode(self) -> str:
        raise AttributeError("hook_mode")

    @hook_mode.setter
    def hook_mode(self, value: str) -> None:
        raise AttributeError("Cannot configure after initialization")


def use_xpu_build(monkeypatch: pytest.MonkeyPatch, spec: ModuleSpec | None) -> None:
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "xpu", "20260100")
    monkeypatch.setattr(stage_residency, "find_spec", Mock(return_value=spec))


def test_xpu_offload_keeps_the_environment_without_a_preload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_xpu_build(
        monkeypatch,
        ModuleSpec("torch_memory_saver", None, origin=str(tmp_path / "__init__.py")),
    )
    environment = {"LD_PRELOAD": "libtrace.so", "OMP_NUM_THREADS": "2"}

    assert offload_environment(environment) == environment


def test_xpu_offload_requires_the_memory_saver(monkeypatch: pytest.MonkeyPatch) -> None:
    use_xpu_build(monkeypatch, None)

    with pytest.raises(RuntimeError, match="XPU offload requires torch_memory_saver"):
        offload_environment({})


def test_offload_rejects_a_device_without_an_allocator_hook() -> None:
    with pytest.raises(ValueError, match="requires CUDA or XPU"):
        require_offload_memory_saver(torch.device("cpu"), "Music3")


def test_xpu_offload_selects_the_in_process_allocator_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = SimpleNamespace(hook_mode="preload")
    monkeypatch.setattr(stage_residency, "torch_memory_saver", saver)

    require_offload_memory_saver(torch.device("xpu", 0), "AuK")

    assert saver.hook_mode == "torch"


def test_xpu_offload_accepts_a_saver_sglang_already_initialized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stage_residency, "torch_memory_saver", InitializedMemorySaver())

    require_offload_memory_saver(torch.device("xpu", 0), "Music3")


def test_folded_weight_identity_keeps_cuda_and_names_the_xpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_capability", Mock(return_value=(9, 0)))
    monkeypatch.setattr(
        torch.xpu, "get_device_name", Mock(return_value="Intel(R) Arc(TM) Pro B60")
    )

    assert device_fingerprint(torch.device("cuda", 0)) == "(9, 0)"
    assert device_fingerprint(torch.device("xpu", 0)) == "Intel(R) Arc(TM) Pro B60"
