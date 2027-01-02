# SPDX-License-Identifier: Apache-2.0
"""Child-process probes for serial offload physical memory and stream sleep."""

from __future__ import annotations

from typing import Literal

import torch

try:
    from torch_memory_saver import torch_memory_saver
except ModuleNotFoundError as failure:
    if failure.name != "torch_memory_saver":
        raise
    else:
        torch_memory_saver = None

try:
    from torch_memory_saver.testing_utils import get_and_print_gpu_memory
except ModuleNotFoundError as failure:
    if failure.name not in ("torch_memory_saver", "torch_memory_saver.testing_utils"):
        raise
    else:
        get_and_print_gpu_memory = None

from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.stage_residency import (
    StageResidency,
    require_offload_memory_saver,
)
from sglang_omni.scheduling.weight_cache import SHARD_BYTES, StagingRing


def device_used_bytes(device: torch.device) -> int:
    """XPU reads the saver's committed pages: mem_get_info misses unmapped ones there."""
    if device.type == "xpu":
        return get_and_print_gpu_memory("offload cycle", device.index)
    else:
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        return total_bytes - free_bytes


def run_offload_cycles(
    device_type: str, cache_dir: str, source: Literal["ram", "mmap"]
) -> None:
    device = torch.device(device_type, 0)
    require_offload_memory_saver(device, "test")
    device_module = torch.get_device_module(device)
    tag = "weights"
    with torch_memory_saver.region(tag=tag, enable_cpu_backup=False):
        model = torch.nn.Linear(4096, 4096, bias=False).to(device)
    expected = model.weight.detach().clone()
    address = model.weight.data_ptr()
    staging_ring = StagingRing(device)
    assert sum(buffer.numel() for buffer in staging_ring.buffers) <= 2 * SHARD_BYTES
    residency = StageResidency(
        {"model": model},
        device,
        tags=(tag,),
        source=source,
        cache_dir=cache_dir,
        staging_ring=staging_ring,
    )
    replays_graph = current_platform.supports_graph_replay_after_memory_remap()
    with torch_memory_saver.region(tag="kv_cache", enable_cpu_backup=False):
        inputs = torch.randn((2, 4096), device=device)
    cache_address = inputs.data_ptr()
    expected_inputs = inputs.clone()
    if replays_graph:
        capture_stream = device_module.Stream()
        capture_stream.wait_stream(device_module.current_stream())
        with device_module.stream(capture_stream), torch.no_grad():
            model(inputs)
        capture_stream.synchronize()
        with (
            current_platform.get_device_graph_backend(device).capture() as graph,
            torch.no_grad(),
        ):
            output = model(inputs)
        graph.replay()
        device_module.synchronize()
        expected_output = output.clone()
    else:
        pass
    for _ in range(3):
        device_module.synchronize()
        used_before = device_used_bytes(device)
        residency.sleep()
        assert used_before - device_used_bytes(device) >= model.weight.nbytes
        assert model.weight.device == device
        assert model.weight.data_ptr() == address
        assert inputs.data_ptr() == cache_address
        assert torch.equal(inputs, expected_inputs)
        residency.wake()
        assert inputs.data_ptr() == cache_address
        assert torch.equal(model.weight, expected)
        if replays_graph:
            graph.replay()
            device_module.synchronize()
            assert torch.equal(output, expected_output)
        else:
            pass


def run_sleep_with_concurrent_compute(device_type: str) -> None:
    device = torch.device(device_type, 0)
    require_offload_memory_saver(device, "test")
    device_module = torch.get_device_module(device)
    with torch_memory_saver.region(tag="test_music3_stream", enable_cpu_backup=False):
        model = torch.nn.Linear(256, 256, bias=False).to(device)
    expected = model.weight.detach().cpu().clone()
    residency = StageResidency(
        {"module": model},
        device,
        tags=("test_music3_stream",),
        staging_ring=StagingRing(device),
    )
    residency.sleep()
    residency.wake()
    compute_stream = device_module.Stream(device=device)
    completed = device_module.Event()
    with device_module.stream(compute_stream):
        if device.type == "cuda":
            torch.cuda._sleep(
                10_000_000
            )  # noqa: leading-underscore  # upstream CUDA test API
        else:
            busy = torch.randn((8192, 8192), device=device)
            busy @ busy
        output = model(torch.eye(256, device=device))
        completed.record()

    residency.sleep()

    assert completed.query()
    torch.testing.assert_close(output.cpu(), expected.T)
