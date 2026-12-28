# SPDX-License-Identifier: Apache-2.0
"""Intel XPU stage processes keep SDPA off the fused oneDNN kernel before torch 2.16."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.xpu import XPU_FUSED_SDPA_ENV, XPUOmniPlatform

# PyTorch exposes the overrideable backend flag only through these C++ bindings.
overrideable_sdpa_enabled = (
    torch._C._get_overrideable_sdp_enabled  # noqa: leading-underscore  # PyTorch upstream C++ binding
)
set_overrideable_sdpa = (
    torch._C._set_sdp_use_overrideable  # noqa: leading-underscore  # PyTorch upstream C++ binding
)


@pytest.fixture
def restore_overrideable_sdpa(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(XPU_FUSED_SDPA_ENV, raising=False)
    enabled = overrideable_sdpa_enabled()
    yield
    set_overrideable_sdpa(enabled)


@pytest.mark.parametrize(
    ("platform", "torch_version", "fused_sdpa_switch", "keeps_fused", "unmasked"),
    [
        (XPUOmniPlatform(), "2.14.0+xpu", None, False, True),
        (XPUOmniPlatform(), "2.15.1+xpu", None, False, True),
        (XPUOmniPlatform(), "2.16.0.dev20261101+xpu", None, False, True),
        (XPUOmniPlatform(), "2.16.0", None, True, False),
        (XPUOmniPlatform(), "2.16.0+xpu", None, True, False),
        (XPUOmniPlatform(), "2.17.1+xpu", None, True, False),
        (XPUOmniPlatform(), "2.14.0+xpu", "1", True, False),
        (CPUOmniPlatform(), "2.14.0", None, True, False),
        (CUDAOmniPlatform(), "2.14.0", None, True, False),
    ],
)
def test_the_fused_sdpa_backend_is_off_only_on_xpu_before_torch_2_16(
    monkeypatch: pytest.MonkeyPatch,
    restore_overrideable_sdpa: None,
    platform: XPUOmniPlatform | CPUOmniPlatform | CUDAOmniPlatform,
    torch_version: str,
    fused_sdpa_switch: str | None,
    keeps_fused: bool,
    unmasked: bool,
) -> None:
    """The oneDNN bundled before torch 2.16 breaks the XPU kernel; the switch keeps it for a build with the fix."""
    monkeypatch.setattr(torch, "__version__", torch_version)
    monkeypatch.setattr(
        "sglang_omni.platforms.cpu.cpu_numa_worker.apply_bound_affinity", lambda: None
    )
    if fused_sdpa_switch is not None:
        monkeypatch.setenv(XPU_FUSED_SDPA_ENV, fused_sdpa_switch)
    else:
        monkeypatch.delenv(XPU_FUSED_SDPA_ENV, raising=False)
    set_overrideable_sdpa(True)

    platform.prepare_worker_process()

    assert overrideable_sdpa_enabled() is keeps_fused
    assert platform.prefers_unmasked_attention() is unmasked


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU is required")
def test_xpu_half_sdpa_with_16_query_rows_matches_float64_after_the_workaround(
    restore_overrideable_sdpa: None,
) -> None:
    """The failing 16-row half shape is accurate after the workaround."""
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(2, 8, 16, 64, generator=generator)
    key = torch.randn(2, 8, 318, 64, generator=generator)
    value = torch.randn(2, 8, 318, 64, generator=generator)
    reference = F.scaled_dot_product_attention(
        query.double(), key.double(), value.double()
    )
    XPUOmniPlatform().prepare_worker_process()

    for dtype in (torch.float16, torch.bfloat16):
        output = F.scaled_dot_product_attention(
            query.to("xpu", dtype), key.to("xpu", dtype), value.to("xpu", dtype)
        )
        error = (output.double().cpu() - reference).abs().max().item()

        assert error < 1e-2, f"{dtype}: max error {error}"
