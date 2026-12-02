# SPDX-License-Identifier: Apache-2.0
"""Device selection and stable-address restoration for serial stage offload."""

from __future__ import annotations

import subprocess
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest
import torch

try:
    from torch_memory_saver.testing_utils import get_and_print_gpu_memory
except ModuleNotFoundError as failure:
    if failure.name not in ("torch_memory_saver", "torch_memory_saver.testing_utils"):
        raise
    else:
        get_and_print_gpu_memory = None

from sglang_omni.scheduling import stage_residency
from sglang_omni.scheduling.stage_residency import (
    StageResidency,
    device_fingerprint,
    offload_environment,
    require_offload_memory_saver,
    torch_memory_saver,
)
from sglang_omni.scheduling.weight_cache import StagingRing, writable_cache_directory

REQUIRES_XPU_MEMORY_SAVER = pytest.mark.skipif(
    not torch.xpu.is_available()
    or torch_memory_saver is None
    or get_and_print_gpu_memory is None,
    reason="Intel XPU and torch_memory_saver are required",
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


@pytest.mark.accelerator
@REQUIRES_XPU_MEMORY_SAVER
@pytest.mark.parametrize("source", ["ram", "mmap"])
def test_xpu_cycles_release_physical_memory_and_replay_graph_without_recapture(
    tmp_path: Path, source: Literal["ram", "mmap"]
) -> None:
    if source == "mmap":
        try:
            writable_cache_directory(str(tmp_path))
        except ValueError:
            pytest.skip("the runtime weight cache needs non-tmpfs storage")
    else:
        pass
    run_in_fresh_process("run_xpu_offload_cycles", str(tmp_path), source)


@pytest.mark.accelerator
@REQUIRES_XPU_MEMORY_SAVER
def test_xpu_sleep_waits_for_compute_on_another_stream() -> None:
    run_in_fresh_process("run_sleep_with_concurrent_compute")


def run_in_fresh_process(function_name: str, *arguments: str) -> None:
    """The memory saver fixes its allocator hook once per process."""
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; "
            "runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])",
            str(Path(__file__).resolve()),
            function_name,
            *arguments,
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert process.returncode == 0, process.stdout + process.stderr


def run_xpu_offload_cycles(cache_dir: str, source: Literal["ram", "mmap"]) -> None:
    """Reads the saver's committed pages: mem_get_info misses unmapped pages on some drivers."""
    device = torch.device("xpu", torch.xpu.current_device())
    require_offload_memory_saver(device, "test")
    tag = f"test_xpu_{source}"
    with torch_memory_saver.region(tag=tag, enable_cpu_backup=False):
        model = torch.nn.Linear(4096, 4096, bias=False).to(device)
    expected = model.weight.detach().clone()
    address = model.weight.data_ptr()
    residency = StageResidency(
        {"model": model},
        device,
        tags=(tag,),
        source=source,
        cache_dir=cache_dir,
        staging_ring=StagingRing(device),
    )
    inputs = torch.ones((2, 4096), device=device)
    graph = torch.xpu.XPUGraph()
    warmup_stream = torch.xpu.Stream()
    warmup_stream.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(warmup_stream), torch.no_grad():
        model(inputs)
    warmup_stream.synchronize()
    with torch.xpu.graph(graph), torch.no_grad():
        output = model(inputs)
    graph.replay()
    torch.xpu.synchronize()
    expected_output = output.clone()
    for _ in range(3):
        torch.xpu.synchronize()
        used_before = get_and_print_gpu_memory("before sleep", device.index)
        residency.sleep()
        used_after = get_and_print_gpu_memory("after sleep", device.index)
        assert used_before - used_after >= model.weight.nbytes
        assert model.weight.data_ptr() == address
        residency.wake()
        assert torch.equal(model.weight, expected)
        graph.replay()
        torch.xpu.synchronize()
        assert torch.equal(output, expected_output)


def run_sleep_with_concurrent_compute() -> None:
    device = torch.device("xpu", torch.xpu.current_device())
    require_offload_memory_saver(device, "test")
    with torch_memory_saver.region(tag="test_xpu_stream", enable_cpu_backup=False):
        model = torch.nn.Linear(256, 256, bias=False).to(device)
    expected = model.weight.detach().cpu().clone()
    residency = StageResidency(
        {"module": model},
        device,
        tags=("test_xpu_stream",),
        staging_ring=StagingRing(device),
    )
    residency.sleep()
    residency.wake()
    busy = torch.randn((8192, 8192), device=device)
    compute_stream = torch.xpu.Stream(device=device)
    completed = torch.xpu.Event()
    compute_stream.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(compute_stream):
        busy @ busy
        output = model(torch.eye(256, device=device))
        completed.record()

    residency.sleep()

    assert completed.query()
    torch.testing.assert_close(output.cpu(), expected.T)
