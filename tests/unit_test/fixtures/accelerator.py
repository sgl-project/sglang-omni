# SPDX-License-Identifier: Apache-2.0
"""Runtime accelerator probes for accelerator-marked tests.

Probed in the test body, not at collection time, so the marker still assigns
the test to the accelerator CI job (see tests/README.md).
"""

from __future__ import annotations

from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.kernels.ops.attention import rope as cuda_rope

from sglang_omni.platforms import current_platform, npu
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import (
    OmniPlatform,
    reference_joint_rope_inplace,
    reference_rmsnorm,
)
from sglang_omni.platforms.npu import NPUOmniPlatform
from sglang_omni.utils.device import supports_device_streams


def require_cuda(min_devices: int = 1) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if torch.cuda.device_count() < min_devices:
        pytest.skip(f"requires {min_devices} visible CUDA devices")


def require_device_streams(
    device_types: frozenset[str] | None = None,
) -> torch.device:
    """This host's accelerator, skipping when it has no streams or graphs."""
    device = torch.device(current_platform.device_type)
    if not supports_device_streams(device):
        pytest.skip(f"{device.type} has no device streams")
    elif device_types is not None and device.type not in device_types:
        pytest.skip(f"{device.type} is not in {sorted(device_types)}")
    else:
        pass
    try:
        index = torch.get_device_module(device).current_device()
    except RuntimeError as exc:
        pytest.skip(f"{device.type} cannot initialize in this session: {exc}")
    return torch.device(device.type, index)


def assert_replay_matches_eager(
    replayed: torch.Tensor, eager: torch.Tensor, device: torch.device
) -> None:
    """Bit for bit, except on XPU, where two eager decodes already differ by rounding."""
    atol = 1e-5 * float(eager.abs().max()) if device.type == "xpu" else 0.0
    torch.testing.assert_close(replayed, eager, atol=atol, rtol=0.0)


def fake_gcn_arch_name(
    monkeypatch: pytest.MonkeyPatch, gcn_arch_name: str
) -> list[int]:
    """Report gcn_arch_name for every GPU; return the GPU ids that were queried."""
    queried_gpu_ids: list[int] = []
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda gpu_id: queried_gpu_ids.append(gpu_id)
        or SimpleNamespace(gcnArchName=gcn_arch_name),
    )
    return queried_gpu_ids


CODEC_ROPE_PLATFORMS = (CPUOmniPlatform(), NPUOmniPlatform(), CUDAOmniPlatform())


def patch_codec_rope(
    monkeypatch: pytest.MonkeyPatch, codec_module: ModuleType, platform: OmniPlatform
) -> Mock:
    """Emulate Ascend rotation on CPU and reject either CUDA JIT entry point."""
    monkeypatch.setattr(codec_module, "current_platform", platform)
    npu_rope_kernel = Mock(wraps=reference_joint_rope_inplace)
    if platform.is_npu():
        monkeypatch.setattr(platform, "device_type", "cpu")
        monkeypatch.setattr(platform, "get_rmsnorm", lambda: reference_rmsnorm)
        monkeypatch.setattr(npu, "joint_rope_inplace", npu_rope_kernel)
    else:
        pass
    forbidden_cuda_rope = Mock(
        side_effect=AssertionError(
            "CUDA JIT rope must not be called on non-CUDA platform"
        )
    )
    monkeypatch.setattr(cuda_rope, "apply_rope_inplace", forbidden_cuda_rope)
    monkeypatch.setattr(
        cuda_rope, "apply_rope_inplace_with_kvcache", forbidden_cuda_rope
    )
    return npu_rope_kernel
