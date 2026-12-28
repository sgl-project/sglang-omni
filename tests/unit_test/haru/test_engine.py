# SPDX-License-Identifier: Apache-2.0
"""Test which devices the Haru stage admits and where it pins a static fraction."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang_omni.models.haru.engine import XPU_MEM_FRACTION_STATIC, HaruEngineBuilder


def builder() -> HaruEngineBuilder:
    return HaruEngineBuilder(
        max_sessions=1, reference_cache_bytes=0, codec_backend="auto"
    )


def validate_device(device: str) -> None:
    config = SimpleNamespace(
        device=device,
        pp_size=1,
        ep_size=1,
        tp_size=1,
        enable_streaming_session=True,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        max_running_requests=8,
    )
    with patch("sglang_omni.models.haru.engine.resolved_view", return_value=config):
        builder().validate_before_infrastructure(SimpleNamespace())


@pytest.mark.parametrize("device", ["cuda", "xpu"])
def test_cuda_and_xpu_are_admitted(device: str) -> None:
    validate_device(device)


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_other_devices_are_refused(device: str) -> None:
    with pytest.raises(ValueError, match="CUDA or XPU"):
        validate_device(device)


@pytest.mark.parametrize(
    ("is_xpu", "fraction"),
    [(True, XPU_MEM_FRACTION_STATIC), (False, None)],
)
def test_static_fraction_is_pinned_only_on_xpu(
    is_xpu: bool, fraction: float | None
) -> None:
    with patch("sglang_omni.models.haru.engine.current_platform") as platform:
        platform.is_xpu.return_value = is_xpu
        defaults = builder().generation_defaults(dtype="bfloat16")

    assert defaults["mem_fraction_static"] == fraction
