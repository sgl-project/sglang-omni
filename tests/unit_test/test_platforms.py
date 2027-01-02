# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from types import ModuleType, SimpleNamespace

import pytest
import torch
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.platforms.device_mixin import DeviceMixin, PlatformEnum
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.platforms.mps import MpsDeviceMixin
from sglang.srt.platforms.musa import MusaDeviceMixin
from sglang.srt.platforms.npu import NPUDeviceMixin
from sglang.srt.platforms.rocm import RocmSRTPlatform
from sglang.srt.platforms.xpu import XpuSRTPlatform

import sglang_omni.platforms as platforms
import sglang_omni.platforms.cuda as cuda_platform
import sglang_omni.platforms.xpu as xpu_platform
from sglang_omni.pipeline.stage_workers import StageLaunchConfig
from sglang_omni.platforms.apple import AppleOmniPlatform
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.device_graph import (
    NpuDeviceGraphBackend,
    XpuDeviceGraphBackend,
)
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.musa import MUSAOmniPlatform
from sglang_omni.platforms.npu import NPUOmniPlatform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from tests.unit_test.fixtures.accelerator import fake_gcn_arch_name

# Importing sglang_omni pulls in torch and sglang, which measures 10-12 s per
# fresh interpreter on a B60 host; this leaves room for a loaded CI runner
# without letting three cases hold a job for minutes.
IMPORT_PROBE_TIMEOUT_S = 60


class VendorDeviceMixin(DeviceMixin):
    _enum = PlatformEnum.OOT
    device_name = "vendor"
    device_type = "vendor"

    def get_device(self, device_id: int = 0) -> str:
        return f"vendor:{device_id}"

    def set_device(self, device: torch.device) -> None:
        pass


class VendorSRTPlatform(SRTPlatform, VendorDeviceMixin):
    pass


def test_cuda_tp_stage_env_is_the_narrowing_plus_nvls_off() -> None:
    spec = StageLaunchConfig(stage_name="thinker", tp_size=2, gpu_id=1)

    env = CUDAOmniPlatform().get_stage_process_env(
        spec, {"CUDA_VISIBLE_DEVICES": "3,4"}
    )

    assert env == {
        "CUDA_VISIBLE_DEVICES": "4",
        "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS": "true",
        "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false",
        "SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2": "0",
        "NCCL_NVLS_ENABLE": "0",
    }


def test_cuda_tp_stage_keeps_a_shell_custom_all_reduce_choice() -> None:
    spec = StageLaunchConfig(stage_name="thinker", tp_size=2, gpu_id=1)

    env = CUDAOmniPlatform().get_stage_process_env(
        spec, {"SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2": "1"}
    )

    assert "SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2" not in env


def test_rocm_platform_keeps_cuda_compatible_tp_mapping() -> None:
    platform = platforms.as_omni_platform(RocmSRTPlatform())
    spec = SimpleNamespace(
        stage_name="thinker", tp_size=2, allow_child_processes=False, gpu_id=1
    )

    assert platform.is_rocm()
    assert not isinstance(platform, CUDAOmniPlatform)
    assert platform.device_type == "cuda"
    assert (
        platform.get_stage_process_env(spec, {"CUDA_VISIBLE_DEVICES": "3,4"})[
            "CUDA_VISIBLE_DEVICES"
        ]
        == "4"
    )


def test_rocm_platform_maps_tp_rank_through_hip_visible_devices() -> None:
    platform = ROCMOmniPlatform()
    spec = SimpleNamespace(
        stage_name="thinker", tp_size=2, allow_child_processes=False, gpu_id=1
    )

    mapped_env = platform.get_stage_process_env(spec, {"HIP_VISIBLE_DEVICES": "3,4"})

    assert mapped_env["HIP_VISIBLE_DEVICES"] == "4"
    assert mapped_env["CUDA_VISIBLE_DEVICES"] == "4"
    assert mapped_env["SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"] == "true"


def test_rocm_platform_prefers_hip_visibility_over_cuda_alias() -> None:
    """HIP_VISIBLE_DEVICES wins in the HIP runtime, so the rank maps through it;
    the CUDA alias mirrors the same physical id for the CUDA-named helpers."""
    platform = ROCMOmniPlatform()
    spec = SimpleNamespace(
        stage_name="thinker", tp_size=2, allow_child_processes=False, gpu_id=1
    )

    mapped_env = platform.get_stage_process_env(
        spec,
        {
            "HIP_VISIBLE_DEVICES": "3,5",
            "CUDA_VISIBLE_DEVICES": "6,7",
        },
    )

    assert mapped_env["HIP_VISIBLE_DEVICES"] == "5"
    assert mapped_env["CUDA_VISIBLE_DEVICES"] == "5"


def test_rocm_platform_without_hip_visibility_sets_only_the_cuda_alias() -> None:
    platform = ROCMOmniPlatform()
    spec = SimpleNamespace(
        stage_name="thinker", tp_size=2, allow_child_processes=False, gpu_id=0
    )

    assert "HIP_VISIBLE_DEVICES" not in platform.get_stage_process_env(spec, {})
    assert platform.get_stage_process_env(spec, {})["CUDA_VISIBLE_DEVICES"] == "0"


def test_rocm_talker_keeps_auto_moe_backend() -> None:
    server_args = SimpleNamespace(
        quantization=None,
        moe_runner_backend="auto",
    )
    model_config = SimpleNamespace(quantization=None)

    ROCMOmniPlatform().apply_model_worker_backend_policy(
        server_args,
        model_config,
        "Qwen3OmniTalker",
    )

    assert resolution_result(server_args, "moe_runner_backend") == "auto"


@pytest.mark.parametrize("backend", ["flashinfer_cutlass", "cutlass"])
def test_rocm_qwen3_omni_rejects_cutlass_moe_backends(backend: str) -> None:
    server_args = SimpleNamespace(quantization=None, moe_runner_backend=backend)
    model_config = SimpleNamespace(quantization=None)

    with pytest.raises(ValueError, match="NVIDIA CUDA-only"):
        ROCMOmniPlatform().apply_model_worker_backend_policy(
            server_args,
            model_config,
            "Qwen3OmniThinkerForCausalLM",
        )


def test_srt_plugin_identity_round_trips_to_spawned_process() -> None:
    qualname = f"{__name__}.VendorSRTPlatform"
    platform = platforms.load_platform_class(qualname)()

    restored = platforms.load_platform_class(platforms.get_platform_spec(platform))()

    assert isinstance(restored, OmniPlatform)
    assert restored.get_device(2) == "vendor:2"
    assert restored.get_stage_process_env(SimpleNamespace(), {}) == {}


@pytest.mark.parametrize(
    ("argument", "expected_index"),
    [
        (2, 2),
        (torch.device("xpu", 3), 3),
        (torch.device("xpu", 0), 0),  # index 0 must not read as "no index"
        (torch.device("xpu"), 0),
    ],
)
def test_xpu_set_device_accepts_an_index_or_a_device(
    monkeypatch, argument, expected_index
) -> None:
    seen: list[int] = []
    monkeypatch.setattr(
        xpu_platform.torch,
        "xpu",
        SimpleNamespace(set_device=seen.append),
        raising=False,
    )

    XPUOmniPlatform().set_device(argument)

    assert seen == [expected_index]


def test_xpu_joint_rope_returns_the_kernel_for_a_supported_or_unstated_rotary_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel = object()
    rope_module = ModuleType("sgl_kernel.jit.rope")
    rope_module.apply_rope_inplace = kernel
    monkeypatch.setitem(sys.modules, "sgl_kernel.jit.rope", rope_module)
    platform = XPUOmniPlatform()

    assert platform.get_joint_rope_inplace_kernel(rotary_dimension=128) is kernel
    assert platform.get_joint_rope_inplace_kernel() is kernel


def test_xpu_platform_resolves_to_the_omni_xpu_platform() -> None:
    platform = platforms.as_omni_platform(XpuSRTPlatform())

    assert type(platform) is XPUOmniPlatform
    spec = SimpleNamespace(tp_size=2, gpu_id=0, stage_name="talker")
    assert platform.get_stage_process_env(spec, {"ZE_AFFINITY_MASK": "0,1"}) == {
        "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false"
    }


@pytest.mark.parametrize(
    ("opt_in", "available", "expected"),
    [
        (None, True, "shm"),
        ("0", True, "shm"),
        ("1", False, "shm"),
        ("1", True, "level_zero_ipc"),
    ],
)
def test_xpu_uses_level_zero_ipc_only_when_opted_in_and_available(
    monkeypatch: pytest.MonkeyPatch,
    opt_in: str | None,
    available: bool,
    expected: str,
) -> None:
    if opt_in is None:
        monkeypatch.delenv(xpu_platform.LEVEL_ZERO_IPC_ENV, raising=False)
    else:
        monkeypatch.setenv(xpu_platform.LEVEL_ZERO_IPC_ENV, opt_in)
    monkeypatch.setattr(xpu_platform, "is_level_zero_ipc_available", lambda: available)

    assert XPUOmniPlatform().get_intra_node_transport().value == expected


def test_each_platform_names_the_graph_backend_its_hardware_uses() -> None:
    """The accelerators that capture name a backend; the rest answer None.

    CPU and Apple keep the base None.
    """
    from sglang_omni.platforms.apple import AppleOmniPlatform
    from sglang_omni.platforms.device_graph import (
        CudaDeviceGraphBackend,
        NpuDeviceGraphBackend,
        XpuDeviceGraphBackend,
    )
    from sglang_omni.platforms.musa import MUSAOmniPlatform

    expected = {
        CUDAOmniPlatform: CudaDeviceGraphBackend,
        ROCMOmniPlatform: CudaDeviceGraphBackend,
        MUSAOmniPlatform: CudaDeviceGraphBackend,
        xpu_platform.XPUOmniPlatform: XpuDeviceGraphBackend,
        NPUOmniPlatform: NpuDeviceGraphBackend,
        CPUOmniPlatform: None,
        AppleOmniPlatform: None,
        OmniPlatform: None,
    }
    for platform_class, backend_class in expected.items():
        platform = platform_class()
        device = SimpleNamespace(type=platform.device_type)
        backend = platform.get_device_graph_backend(device)
        if backend_class is None:
            assert backend is None, platform_class.__name__
        else:
            assert isinstance(backend, backend_class), platform_class.__name__


def test_a_non_reclaiming_capture_leaves_both_caches_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert NpuDeviceGraphBackend().supports_non_reclaiming_capture() is False

    for backend, module_name, inference_mode_at_begin in (
        (
            CUDAOmniPlatform().get_device_graph_backend(torch.device("cuda", 0)),
            "cuda",
            True,
        ),
        (
            ROCMOmniPlatform().get_device_graph_backend(torch.device("cuda", 0)),
            "cuda",
            False,
        ),
        (XpuDeviceGraphBackend(), "xpu", False),
    ):
        assert backend is not None
        module = getattr(torch, module_name)
        calls: list[str] = []
        begin_modes: list[bool] = []

        begin_args: list[tuple[tuple[object, ...], dict[str, object]]] = []
        entered: list[object] = []

        class FakeGraph:
            def capture_begin(self, *args: object, **kwargs: object) -> None:
                calls.append("capture_begin")
                begin_modes.append(torch.is_inference_mode_enabled())
                begin_args.append((args, kwargs))

            def capture_end(self) -> None:
                calls.append("capture_end")

        @contextmanager
        def fake_stream_context(stream: object) -> Iterator[None]:
            entered.append(stream)
            calls.append("stream_enter")
            try:
                yield
            finally:
                calls.append("stream_exit")

        graph_attribute = "CUDAGraph" if module_name == "cuda" else "XPUGraph"
        monkeypatch.setattr(module, graph_attribute, FakeGraph, raising=False)
        monkeypatch.setattr(
            module, "empty_cache", lambda: calls.append("empty_cache"), raising=False
        )

        def fake_graph(**kwargs: object) -> nullcontext[None]:
            calls.append("context_manager")
            return nullcontext()

        monkeypatch.setattr(module, "graph", fake_graph, raising=False)
        monkeypatch.setattr(module, "stream", fake_stream_context, raising=False)

        assert backend.supports_non_reclaiming_capture() is True, module_name

        sentinel_pool = ("pool", module_name)
        sentinel_stream = object()
        with torch.inference_mode():
            with backend.capture(
                pool=sentinel_pool,
                stream=sentinel_stream,
                thread_local_errors=True,
                reclaim_memory=False,
            ) as graph:
                assert isinstance(graph, FakeGraph), module_name
                assert torch.is_inference_mode_enabled(), module_name
        assert calls == [
            "stream_enter",
            "capture_begin",
            "capture_end",
            "stream_exit",
        ], (module_name, calls)
        assert begin_modes == [inference_mode_at_begin], (module_name, begin_modes)
        assert entered == [sentinel_stream], module_name
        args, kwargs = begin_args[0]
        assert sentinel_pool in args or kwargs.get("pool") == sentinel_pool, (
            module_name,
            args,
            kwargs,
        )
        expected_error_mode = "thread_local" if module_name == "cuda" else None
        assert kwargs.get("capture_error_mode") == expected_error_mode, (
            module_name,
            kwargs,
        )

        calls.clear()
        with torch.inference_mode():
            with pytest.raises(RuntimeError, match="body failed"):
                with backend.capture(
                    pool=sentinel_pool, stream=sentinel_stream, reclaim_memory=False
                ):
                    raise RuntimeError("body failed")
        assert calls == [
            "stream_enter",
            "capture_begin",
            "capture_end",
            "stream_exit",
        ], (module_name, calls)

        calls.clear()
        entered.clear()
        waited: list[object] = []
        ambient_stream = object()

        class FakeSideStream:
            def wait_stream(self, other: object) -> None:
                waited.append(other)

        current_device = [0]
        monkeypatch.setattr(type(backend), "capture_streams", {})
        monkeypatch.setattr(module, "Stream", FakeSideStream, raising=False)
        monkeypatch.setattr(
            module, "current_stream", lambda *args: ambient_stream, raising=False
        )
        monkeypatch.setattr(
            module, "current_device", lambda: current_device[0], raising=False
        )
        with torch.inference_mode():
            for _ in range(2):
                with backend.capture(reclaim_memory=False):
                    pass
            current_device[0] = 1
            with backend.capture(reclaim_memory=False):
                pass
        assert (
            calls
            == [
                "stream_enter",
                "capture_begin",
                "capture_end",
                "stream_exit",
            ]
            * 3
        ), (module_name, calls)
        assert isinstance(entered[0], FakeSideStream), (module_name, entered)
        assert entered[1] is entered[0], (module_name, entered)
        assert entered[2] is not entered[0], (module_name, entered)
        assert waited == [ambient_stream] * 3, (module_name, waited)


def test_only_xpu_declines_graph_replay_after_offload_remaps_its_pages() -> None:
    """The Level Zero driver faults appending a graph whose pages were remapped."""
    assert CUDAOmniPlatform().supports_graph_replay_after_memory_remap() is True
    assert XPUOmniPlatform().supports_graph_replay_after_memory_remap() is False


def test_npu_platform_opts_only_mimi_into_decode_graphs() -> None:
    platform = NPUOmniPlatform()
    assert platform.enable_mimi_decode_graph() is True
    # #1721: the Higgs TTS codec keeps its eager NPU vocoder policy.
    assert platform.enable_codec_decode_graph() is False


@pytest.mark.parametrize(
    ("platform", "captures_decode", "captures_encode"),
    [
        (XPUOmniPlatform(), True, True),
        (CUDAOmniPlatform(), True, False),
        (NPUOmniPlatform(), True, False),
        (CPUOmniPlatform(), False, False),
    ],
)
def test_platforms_choose_which_mimi_directions_they_capture(
    platform: OmniPlatform, captures_decode: bool, captures_encode: bool
) -> None:
    assert platform.enable_mimi_decode_graph() is captures_decode
    assert platform.enable_mimi_encode_graph() is captures_encode


def test_npu_platform_serves_zonos2_bf16_without_torch_compile() -> None:
    """No fp8 expert kernel is registered for the NPU SoCs, and torch_npu's inductor
    backend cannot compile the ZONOS2 graphs, so ZONOS2 takes bf16 experts and keeps
    its decode graph free of torch.compile."""
    platform = NPUOmniPlatform()
    assert platform.supports_fp8_moe() is False
    assert platform.enable_zonos2_torch_compile() is False


def test_cuda_platform_runs_paged_fa3_only_where_its_wheel_is_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A card FA3 supports takes the SDPA path on a host without the FA3 package."""
    platform = CUDAOmniPlatform()
    monkeypatch.setattr(cuda_platform, "_is_fa3_supported", lambda: True)
    monkeypatch.setattr(cuda_platform, "HAS_FA3_WHEEL", False)

    assert platform.supports_paged_fa3(torch.device("cuda", 0)) is False

    monkeypatch.setattr(cuda_platform, "HAS_FA3_WHEEL", True)

    assert platform.supports_paged_fa3(torch.device("cuda", 0)) is True
    assert platform.supports_paged_fa3(torch.device("cpu")) is False
    assert OmniPlatform().supports_paged_fa3(torch.device("cuda", 0)) is False


@pytest.mark.parametrize(
    ("platform", "decodes_draft_synchronously"),
    [
        (XPUOmniPlatform(), True),
        (CUDAOmniPlatform(), False),
        (NPUOmniPlatform(), False),
        (ROCMOmniPlatform(), False),
        (CPUOmniPlatform(), False),
    ],
)
def test_only_xpu_decodes_a_draft_synchronously_instead_of_overlapping_it(
    platform: OmniPlatform, decodes_draft_synchronously: bool
) -> None:
    """Speculative overlap needs CUDA; XPU serves a draft stage that asks for it synchronously, and every other platform keeps refusing the request."""
    assert platform.decodes_draft_synchronously() is decodes_draft_synchronously


@pytest.mark.parametrize(
    ("platform", "captures_gdn_extend"),
    [
        (XPUOmniPlatform(), False),
        (CUDAOmniPlatform(), True),
        (NPUOmniPlatform(), True),
        (ROCMOmniPlatform(), True),
        (CPUOmniPlatform(), True),
    ],
)
def test_only_xpu_keeps_the_gdn_extend_out_of_the_prefill_graphs(
    platform: OmniPlatform, captures_gdn_extend: bool
) -> None:
    """Capturing the GDN extend lost the device on XPU at Drama 3's 512-token prefill bucket; every other platform keeps capturing it."""
    assert platform.supports_graph_captured_gdn_extend() is captures_gdn_extend


@pytest.mark.parametrize(
    ("platform", "requested_priority", "stream_priority"),
    [
        (XPUOmniPlatform(), -1, 0),
        (XPUOmniPlatform(), 1, 0),
        (CUDAOmniPlatform(), -1, -1),
        (ROCMOmniPlatform(), -1, -1),
        (NPUOmniPlatform(), -1, -1),
        (CPUOmniPlatform(), -1, -1),
    ],
)
def test_only_xpu_creates_a_requested_priority_stream_at_the_default_priority(
    platform: OmniPlatform, requested_priority: int, stream_priority: int
) -> None:
    assert platform.get_stream_priority(requested_priority) == stream_priority


def test_a_platform_declines_a_device_that_is_not_its_own() -> None:
    """A caller holding a tensor's device does not have to check that first."""
    platform = CUDAOmniPlatform()

    assert platform.get_device_graph_backend(torch.device("xpu", 0)) is None
    assert platform.get_device_graph_backend(torch.device("meta")) is None
    assert platform.get_device_graph_backend(torch.device("cpu")) is None


def test_joint_rope_inplace_feeds_both_layouts_as_full_width_coefficients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Ascend op takes full-width cos/sin, so each layout expands its own way."""
    calls: list[tuple[torch.Tensor, torch.Tensor, str]] = []
    vendor = ModuleType("torch_npu")

    def recording_rotary(
        tensor: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rotary_mode: str,
    ) -> torch.Tensor:
        calls.append((cos.clone(), sin.clone(), rotary_mode))
        return tensor + 1.0

    vendor.npu_rotary_mul = recording_rotary
    monkeypatch.setitem(sys.modules, "torch_npu", vendor)

    head_dim, rows = 4, 3
    phase = torch.arange(rows * head_dim // 2, dtype=torch.float32).reshape(rows, -1)
    sin = phase + 100.0
    cache = torch.cat((phase, sin), dim=-1)
    # Non-identity positions catch a kernel that gathers the cache by row index.
    positions = torch.tensor([2, 0, 1])
    gathered_cos, gathered_sin = phase[positions], sin[positions]
    kernel = NPUOmniPlatform().get_joint_rope_inplace_kernel()
    assert kernel is not None
    query = torch.zeros(rows, 2, head_dim)
    key = torch.zeros(rows, 1, head_dim)

    kernel(query, key, cache, positions, is_neox=True)
    assert [mode for _, _, mode in calls] == ["half", "half"]
    half_cos, half_sin, _ = calls[0]
    assert half_cos.shape == (1, rows, 1, head_dim)
    assert torch.equal(
        half_cos[0, :, 0], torch.cat((gathered_cos, gathered_cos), dim=-1)
    )
    assert torch.equal(
        half_sin[0, :, 0], torch.cat((gathered_sin, gathered_sin), dim=-1)
    )
    # The op returns a changed tensor, so both in-place writes have to land.
    assert torch.equal(query, torch.ones_like(query))
    assert torch.equal(key, torch.ones_like(key))

    calls.clear()
    query.zero_()
    key.zero_()
    kernel(query, key, cache, positions, is_neox=False)
    assert [mode for _, _, mode in calls] == ["interleave", "interleave"]
    pair_cos, pair_sin, _ = calls[0]
    assert pair_cos.shape == (1, rows, 1, head_dim)
    assert torch.equal(pair_cos[0, :, 0], gathered_cos.repeat_interleave(2, dim=-1))
    assert torch.equal(pair_sin[0, :, 0], gathered_sin.repeat_interleave(2, dim=-1))
    assert torch.equal(query, torch.ones_like(query))
    assert torch.equal(key, torch.ones_like(key))


def test_cpu_cuda_rocm_xpu_and_musa_implement_the_shared_device_operations() -> None:
    for platform_type in (
        CPUOmniPlatform,
        CUDAOmniPlatform,
        ROCMOmniPlatform,
        XPUOmniPlatform,
        platforms.MUSAOmniPlatform,
    ):
        platform = platform_type()
        assert type(platform).empty_cache is not DeviceMixin.empty_cache, platform_type
        assert (
            type(platform).get_available_memory is not DeviceMixin.get_available_memory
        ), platform_type


@pytest.mark.parametrize(
    ("platform_type", "device_class"),
    [
        (NPUOmniPlatform, NPUDeviceMixin),
        (MUSAOmniPlatform, MusaDeviceMixin),
        (AppleOmniPlatform, MpsDeviceMixin),
    ],
)
def test_npu_musa_and_apple_platforms_take_their_device_class_operations(
    platform_type: type[OmniPlatform], device_class: type[DeviceMixin]
) -> None:
    platform = platform_type()

    assert isinstance(platform, device_class)
    assert type(platform).empty_cache is device_class.empty_cache
    assert type(platform).synchronize is device_class.synchronize
    assert (
        platform.get_torch_distributed_backend_str()
        == device_class().get_torch_distributed_backend_str()
    )


@pytest.mark.parametrize(
    ("gcn_arch_name", "expected_defaults"),
    [
        (
            "gfx1100",
            {
                "attention_backend": "triton",
                "mm_attention_backend": "triton_attn",
                "enable_lean_attention": False,
            },
        ),
        (
            "gfx1201",
            {
                "attention_backend": "triton",
                "mm_attention_backend": "triton_attn",
                "enable_lean_attention": False,
            },
        ),
        ("gfx942", {}),
        ("gfx950", {}),
        ("gfx1250", {}),
    ],
)
def test_rocm_platform_attention_defaults_by_gcn_arch(
    monkeypatch: pytest.MonkeyPatch,
    gcn_arch_name: str,
    expected_defaults: dict[str, str | bool],
) -> None:
    """Consumer RDNA GPUs need Triton attention with Lean decode off on SGLang 0.5.23, while CDNA and gfx1250 keep SGLang's defaults."""
    queried_gpu_ids = fake_gcn_arch_name(monkeypatch, gcn_arch_name)

    defaults = ROCMOmniPlatform().get_attention_defaults(1)

    assert defaults == expected_defaults
    assert queried_gpu_ids == [1]


@pytest.mark.parametrize(
    "platform_type",
    [
        OmniPlatform,
        CUDAOmniPlatform,
        CPUOmniPlatform,
        XPUOmniPlatform,
        NPUOmniPlatform,
    ],
)
def test_non_rocm_platforms_return_empty_attention_defaults_without_probing_gpu(
    monkeypatch: pytest.MonkeyPatch,
    platform_type: type[OmniPlatform],
) -> None:
    queried_gpu_ids = fake_gcn_arch_name(monkeypatch, "gfx1100")

    defaults = platform_type().get_attention_defaults(0)

    assert defaults == {}
    assert queried_gpu_ids == []


@pytest.mark.parametrize(
    "first_import", ["sglang_omni.platforms", "sglang_omni.comm", "sglang_omni.relay"]
)
def test_comm_and_the_platforms_import_in_either_order(first_import: str) -> None:
    """The platforms return TransportKind and comm consumes it, so neither package
    may need the other half-initialized. Each order runs in a fresh interpreter."""
    probe = (
        f"import {first_import}\n"
        "from sglang_omni.comm import CommEngine, CommRouter\n"
        "from sglang_omni.comm.data_ref import TransportKind as CommTransportKind\n"
        "from sglang_omni.platforms.xpu import TransportKind\n"
        "assert TransportKind is CommTransportKind\n"
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=IMPORT_PROBE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as expired:
        raise AssertionError(
            f"importing {first_import} first did not finish in "
            f"{IMPORT_PROBE_TIMEOUT_S}s, which is what a cycle between comm and "
            f"the platforms looks like"
        ) from expired
    assert completed.returncode == 0, (
        f"importing {first_import} first failed\n"
        f"stdout:\n{completed.stdout[-1000:]}\n"
        f"stderr:\n{completed.stderr[-2000:]}"
    )
