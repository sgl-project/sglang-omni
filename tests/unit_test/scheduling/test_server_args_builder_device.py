# SPDX-License-Identifier: Apache-2.0
"""ServerArgs must carry the platform-resolved device.

SGLang picks a backend off a CUDA-first ladder that consults the platform layer
last, so an unset device can contradict the platform Omni resolved.
"""

from __future__ import annotations

from typing import Any

import pytest
from sglang.srt.server_args import ServerArgs

import sglang_omni.platforms as platforms
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.scheduling.sglang_backend import server_args_builder


class CapturedServerArgs:
    """Stands in for ServerArgs so no HF checkpoint is needed."""

    __struct_fields__ = ServerArgs.__struct_fields__

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.attn_dp_size = 1
        self.enable_nccl_nvls = kwargs.get("enable_nccl_nvls", False)
        self.enable_symm_mem = kwargs.get("enable_symm_mem", False)
        self.startup_weight_load_mode = kwargs.get("startup_weight_load_mode", "serial")
        self.weight_cache_mode = kwargs.get("weight_cache_mode", "off")
        self.enable_unified_memory = kwargs.get("enable_unified_memory", False)
        self.enable_hisparse = kwargs.get("enable_hisparse", False)
        self._resolution_finished = False  # noqa: leading-underscore  # upstream name

    def resolve_once(self) -> None:
        self._resolution_finished = True  # noqa: leading-underscore  # upstream name


def build(monkeypatch, **extra: Any) -> dict[str, Any]:
    monkeypatch.setattr(server_args_builder, "ServerArgs", CapturedServerArgs)
    built = server_args_builder.build_sglang_server_args(
        "model", context_length=128, **extra
    )
    return built.kwargs


def test_pinned_platform_reaches_server_args(monkeypatch) -> None:
    """A pinned platform must win over SGLang's own detection."""
    monkeypatch.setattr(platforms.current_platform, "device_type", "xpu", raising=False)
    assert build(monkeypatch)["device"] == "xpu"


def test_caller_resolved_device_is_not_overwritten(monkeypatch) -> None:
    """A cpu stage on an accelerator host keeps cpu, index-free."""
    monkeypatch.setattr(platforms.current_platform, "device_type", "xpu", raising=False)
    assert build(monkeypatch, device="cpu")["device"] == "cpu"


def test_overlapped_startup_weight_load_is_rejected(monkeypatch) -> None:
    """Omni's bootstrap never calls finalize_startup_weight_load, so the
    overlap mode would serve the staged sentinel weights.
    """
    with pytest.raises(ValueError, match="startup_weight_load_mode"):
        build(monkeypatch, startup_weight_load_mode="overlap")


def test_ipc_weight_cache_modes_are_rejected(monkeypatch) -> None:
    """The bootstrap sizes the KV pool from a free-memory baseline that never
    has the bytes a weight cache daemon already holds added back.
    """
    for mode in ("client", "daemon"):
        with pytest.raises(ValueError, match="weight_cache_mode"):
            build(monkeypatch, weight_cache_mode=mode)

    assert build(monkeypatch, weight_cache_mode="off")["weight_cache_mode"] == "off"


def test_the_unified_memory_pool_is_rejected(monkeypatch) -> None:
    """A stage on the unified pool fails the first prefill of a windowed model that keeps a prefix cache."""
    with pytest.raises(ValueError, match="enable_unified_memory"):
        build(monkeypatch, enable_unified_memory=True)


def test_enable_hisparse_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enabling HiSparse crashes during KV pool allocation on unsupported models."""
    with pytest.raises(ValueError, match="enable_hisparse"):
        build(monkeypatch, enable_hisparse=True)

    assert build(monkeypatch, enable_hisparse=False)["enable_hisparse"] is False


def test_nvls_and_symmetric_memory_engine_flags_are_rejected(monkeypatch) -> None:
    with pytest.raises(ValueError, match="enable_nccl_nvls"):
        build(monkeypatch, enable_nccl_nvls=True)
    with pytest.raises(ValueError, match="enable_symm_mem"):
        build(monkeypatch, enable_symm_mem=True)


def drive_build(monkeypatch, *, overrides, gpu_id=0):
    """Run SGLangGenerationEngineBuilder.build() far enough to reach the device
    reconciliation, then stop. Returns the device handed to SGLang.
    """
    from sglang_omni.scheduling import engine_factory

    captured: dict[str, Any] = {}

    class Stop(Exception):
        pass

    def fake_server_args(_checkpoint, **kwargs):
        captured.update(kwargs)
        raise Stop

    # build() imports sglang_backend locally, so patch the source module.
    from sglang_omni.scheduling import sglang_backend

    monkeypatch.setattr(sglang_backend, "build_sglang_server_args", fake_server_args)

    class Builder(engine_factory.SGLangGenerationEngineBuilder):
        model_name = "probe"
        context_length = 16

        def generation_defaults(self, *, dtype):
            del dtype
            return {"max_running_requests": 4}

        def make_adapters(self, *args, **kwargs):
            raise NotImplementedError

        def make_model_runner(self, *args, **kwargs):
            raise NotImplementedError

    builder = Builder()
    with pytest.raises((Stop, ValueError)) as raised:
        builder.build(
            "unused", device=None, gpu_id=gpu_id, server_args_overrides=overrides
        )
    if isinstance(raised.value, ValueError):
        raise raised.value
    return captured.get("device")


def test_an_operator_device_that_agrees_with_placement_is_passed_through(
    monkeypatch,
) -> None:
    resolved = platforms.current_platform.device_type

    assert drive_build(monkeypatch, overrides={"device": resolved}) == resolved


def test_an_operator_device_that_contradicts_placement_is_rejected(monkeypatch) -> None:
    """setdefault() used to leave the override in place, so SGLang could run on a
    different device than the one this stage was placed on.
    """
    resolved = platforms.current_platform.device_type
    other = "cuda" if resolved != "cuda" else "xpu"

    with pytest.raises(ValueError, match="stage placement"):
        drive_build(monkeypatch, overrides={"device": other})


def test_placement_supplies_the_device_when_no_override_is_given(monkeypatch) -> None:
    resolved = platforms.current_platform.device_type

    assert drive_build(monkeypatch, overrides=None) == resolved


def with_decode_backend(monkeypatch, backend: str | None) -> None:
    monkeypatch.setattr(
        platforms.current_platform,
        "get_decode_cuda_graph_backend",
        lambda: backend,
    )


def test_the_platform_decode_graph_backend_reaches_server_args(monkeypatch) -> None:
    with_decode_backend(monkeypatch, "full")
    assert build(monkeypatch)["cuda_graph_backend_decode"] == "full"


def test_a_platform_with_no_preference_leaves_the_decode_backend_alone(
    monkeypatch,
) -> None:
    """Byte-identical to the arguments built before these gates existed."""
    with_decode_backend(monkeypatch, None)
    gated = build(monkeypatch)

    monkeypatch.setattr(
        server_args_builder,
        "apply_platform_decode_cuda_graph_backend",
        lambda kwargs: None,
    )
    ungated = build(monkeypatch)

    assert gated == ungated


def test_a_stage_that_named_cpu_gets_no_accelerator_decode_backend(
    monkeypatch,
) -> None:
    monkeypatch.setattr(platforms.current_platform, "device_type", "xpu", raising=False)
    with_decode_backend(monkeypatch, "full")

    kwargs = build(monkeypatch, device="cpu")

    assert kwargs["device"] == "cpu"
    assert "cuda_graph_backend_decode" not in kwargs


def test_an_engine_that_asked_for_eager_decode_keeps_it(monkeypatch) -> None:
    with_decode_backend(monkeypatch, "full")

    for opt_out in ("disable_cuda_graph", "disable_decode_cuda_graph"):
        kwargs = build(monkeypatch, **{opt_out: True})
        assert "cuda_graph_backend_decode" not in kwargs, opt_out

    # An engine naming its own backend keeps that too.
    pinned = build(monkeypatch, cuda_graph_backend_decode="disabled")
    assert pinned["cuda_graph_backend_decode"] == "disabled"


@pytest.mark.parametrize(
    ("platform_class", "extra", "expected"),
    [
        pytest.param(
            XPUOmniPlatform,
            {"enable_deterministic_inference": True},
            "triton",
            id="deterministic-xpu",
        ),
        pytest.param(
            XPUOmniPlatform,
            {"enable_deterministic_inference": True, "attention_backend": "intel_xpu"},
            "intel_xpu",
            id="explicit-backend",
        ),
        pytest.param(
            XPUOmniPlatform,
            {"enable_deterministic_inference": False},
            None,
            id="ordinary-xpu",
        ),
        pytest.param(
            XPUOmniPlatform,
            {"enable_deterministic_inference": True, "device": "cpu"},
            None,
            id="cpu-stage-on-xpu",
        ),
        pytest.param(
            CUDAOmniPlatform,
            {"enable_deterministic_inference": True, "device": "xpu"},
            None,
            id="deterministic-cuda",
        ),
    ],
)
def test_deterministic_attention_backend_selection(
    monkeypatch, platform_class, extra, expected
) -> None:
    monkeypatch.setattr(platforms, "current_platform", platform_class())

    assert build(monkeypatch, **extra).get("attention_backend") == expected
