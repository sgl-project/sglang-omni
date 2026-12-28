# SPDX-License-Identifier: Apache-2.0
"""Test which devices the Haru stage admits and where it pins a static fraction."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang_omni.models.haru.engine import (
    NPU_MEM_FRACTION_STATIC,
    XPU_MEM_FRACTION_STATIC,
    HaruEngineBuilder,
)


def builder(tp_size: int = 1) -> HaruEngineBuilder:
    return HaruEngineBuilder(
        max_sessions=1,
        reference_cache_bytes=0,
        codec_backend="auto",
        tp_size=tp_size,
    )


def validate_device(
    device: str, env: dict[str, str] | None = None, tp_size: int = 1
) -> None:
    config = SimpleNamespace(
        device=device,
        pp_size=1,
        ep_size=1,
        tp_size=tp_size,
        enable_streaming_session=True,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        max_running_requests=8,
        disable_cuda_graph=False,
    )
    with (
        patch("sglang_omni.models.haru.engine.resolved_view", return_value=config),
        patch("sglang_omni.models.haru.engine.current_platform") as platform,
        patch.dict(
            "os.environ",
            env if env is not None else {"PER_STREAM_QUEUE": "1"},
            clear=True,
        ),
    ):
        platform.is_npu.return_value = device == "npu"
        builder(tp_size).validate_before_infrastructure(SimpleNamespace())


@pytest.mark.parametrize("device", ["cuda", "xpu", "npu"])
def test_cuda_xpu_and_npu_are_admitted(device: str) -> None:
    validate_device(device)


@pytest.mark.parametrize("device", ["cpu", "musa"])
def test_other_devices_are_refused(device: str) -> None:
    with pytest.raises(ValueError, match="CUDA, XPU, or NPU"):
        validate_device(device)


def test_npu_graph_environment_is_validated() -> None:
    with pytest.raises(ValueError, match="PER_STREAM_QUEUE=1"):
        validate_device("npu", env={})


@pytest.mark.parametrize(
    "env",
    [{}, {"PER_STREAM_QUEUE": "0"}],
)
def test_tp_npu_graph_environment_without_per_stream_queue(
    env: dict[str, str],
) -> None:
    # CANN 9.2.0 corrupts the host heap when TP graphs capture HCCL allreduce with per-stream queues.
    validate_device("npu", env=env, tp_size=8)


@pytest.mark.parametrize(
    "env",
    [
        {"PER_STREAM_QUEUE": "1"},
        {"PER_STREAM_QUEUE": "2"},
        {"TASK_QUEUE_ENABLE": "2"},
        {"ASCEND_LAUNCH_BLOCKING": "1"},
    ],
)
def test_tp_npu_graph_environment_is_validated(env: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="TP>1 NPU graphs require"):
        validate_device("npu", env=env, tp_size=8)


@pytest.mark.parametrize(
    ("is_xpu", "is_npu", "fraction"),
    [
        (True, False, XPU_MEM_FRACTION_STATIC),
        (False, False, None),
        (False, True, NPU_MEM_FRACTION_STATIC),
    ],
)
def test_static_fraction_is_pinned_per_accelerator(
    is_xpu: bool, is_npu: bool, fraction: float | None
) -> None:
    with patch("sglang_omni.models.haru.engine.current_platform") as platform:
        platform.is_xpu.return_value = is_xpu
        platform.is_npu.return_value = is_npu
        defaults = builder().generation_defaults(dtype="bfloat16")

    assert defaults["mem_fraction_static"] == fraction
    assert defaults.get("attention_backend") == ("ascend" if is_npu else None)
    assert defaults.get("page_size") == (16 if is_npu else None)
