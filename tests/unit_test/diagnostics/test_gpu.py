# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib
import json
import subprocess
import sys
import uuid
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Literal

import pytest
from typer.testing import CliRunner

import sglang_omni.diagnostics.gpu as gpu_diagnostics
from sglang_omni.cli import app
from sglang_omni.platforms import load_platform_class
from sglang_omni.platforms.apple import AppleOmniPlatform
from sglang_omni.platforms.cpu import CPUOmniPlatform


class FakeCuda:
    def __init__(self) -> None:
        self.properties = [
            SimpleNamespace(
                name="GPU-A",
                major=12,
                minor=0,
                total_memory=32 * 1024**3,
                uuid="uuid-a",
            ),
            SimpleNamespace(
                name="GPU-B",
                major=12,
                minor=0,
                total_memory=32 * 1024**3,
                uuid="uuid-b",
            ),
        ]

    def is_available(self) -> bool:
        return True

    def device_count(self) -> int:
        return len(self.properties)

    def get_device_properties(self, index: int) -> SimpleNamespace:
        return self.properties[index]


class FakeTorch:
    __version__ = "2.11.0+cu130"
    version = SimpleNamespace(cuda="13.0")

    def __init__(self) -> None:
        self.cuda = FakeCuda()


class FakePlatform:
    """Stand in for the resolved platform so a report describes one arm."""

    def __init__(self, device_type: str) -> None:
        self.device_type = device_type

    def is_xpu(self) -> bool:
        return self.device_type == "xpu"

    def is_npu(self) -> bool:
        return self.device_type == "npu"

    def is_musa(self) -> bool:
        return self.device_type == "musa"

    def is_rocm(self) -> bool:
        return False

    def is_cuda(self) -> bool:
        return self.device_type == "cuda"


def pin_platform(monkeypatch, device_type: str) -> None:
    monkeypatch.setattr(gpu_diagnostics, "current_platform", FakePlatform(device_type))


class FakeNVML(ModuleType):
    def __init__(self) -> None:
        super().__init__("pynvml")
        self.shutdown_called = False

    def nvmlInit(self) -> None:
        pass

    def nvmlShutdown(self) -> None:
        self.shutdown_called = True

    def nvmlDeviceGetCount(self) -> int:
        return 2

    def nvmlDeviceGetHandleByIndex(self, index: int) -> str:
        return f"handle:{index}"

    def nvmlDeviceGetMemoryInfo(self, handle: str) -> SimpleNamespace:
        index = int(handle.split(":")[1])
        return SimpleNamespace(total=32 * 1024**3, free=(30 - index) * 1024**3)

    def nvmlDeviceGetPciInfo(self, handle: str) -> SimpleNamespace:
        index = int(handle.split(":")[1])
        return SimpleNamespace(busId=f"00000000:{index + 1:02x}:00.0")

    def nvmlDeviceGetCudaComputeCapability(self, handle: str) -> tuple[int, int]:
        return (12, 0)

    def nvmlDeviceGetUUID(self, handle: str) -> str:
        index = int(handle.split(":")[1])
        return f"GPU-uuid-{'a' if index == 0 else 'b'}"

    def nvmlDeviceGetName(self, handle: str) -> str:
        index = int(handle.split(":")[1])
        return f"GPU-{'A' if index == 0 else 'B'}"

    def nvmlSystemGetDriverVersion(self) -> str:
        return "610.43.02"

    def nvmlSystemGetCudaDriverVersion_v2(self) -> int:
        return 13030


def test_collect_gpu_diagnostics_preserves_reordered_visible_mapping(
    monkeypatch,
) -> None:
    fake_nvml = FakeNVML()
    fake_torch = FakeTorch()
    fake_torch.cuda.properties.reverse()
    monkeypatch.setattr(gpu_diagnostics, "cuda_runtime_version", lambda: "13.3")
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    pin_platform(monkeypatch, "cuda")

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"CUDA_VISIBLE_DEVICES": "1,0"},
        torch_module=fake_torch,
        pynvml_module=fake_nvml,
    )

    assert [gpu["logical_index"] for gpu in report["gpus"]] == [0, 1]
    assert [gpu["physical_index"] for gpu in report["gpus"]] == [1, 0]
    assert [gpu["uuid"] for gpu in report["gpus"]] == [
        "GPU-uuid-b",
        "GPU-uuid-a",
    ]
    assert report["environment"]["cuda_visible_devices"] == "1,0"
    assert report["environment"]["pytorch_accelerator_build"] == "13.0"
    assert report["environment"]["pytorch_accelerator_build_type"] == "cuda"
    assert report["environment"]["pytorch_cuda_build"] == "13.0"
    assert report["schema_version"] == 3
    assert set(report) == {
        "schema_version",
        "environment",
        "gpus",
        "backends",
        "warnings",
    }
    rendered = gpu_diagnostics.render_gpu_diagnostics(report)
    assert "logical 0 -> physical 1" in rendered
    assert fake_nvml.shutdown_called is True


def test_rocm_build_uses_hip_version_and_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """ROCm's CUDA-compatible device type previously hid its HIP build version."""
    fake_torch = FakeRocmTorch(FakeRocmCuda([0]))
    fake_torch.version = SimpleNamespace(cuda=None, hip="7.0")
    pin_platform(monkeypatch, "cuda")
    monkeypatch.setattr(gpu_diagnostics.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    monkeypatch.setattr(gpu_diagnostics, "cuda_runtime_version", lambda: None)

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={}, torch_module=fake_torch, pynvml_module=FakeNVML()
    )

    environment = report["environment"]
    assert environment["device_type"] == "cuda"
    assert environment["pytorch_accelerator_build_type"] == "hip"
    assert environment["pytorch_accelerator_build"] == "7.0"
    assert environment["pytorch_cuda_build"] is None
    pin_platform(monkeypatch, "cpu")
    assert "PyTorch/HIP build:" in gpu_diagnostics.render_gpu_diagnostics(report)
    assert f"{fake_torch.__version__} / 7.0" in gpu_diagnostics.render_gpu_diagnostics(
        report
    )


def test_nvml_inventory_failure_is_isolated_per_physical_device(
    monkeypatch,
) -> None:
    class PartiallyFailingNVML(FakeNVML):
        def nvmlDeviceGetCount(self) -> int:
            return 3

        def nvmlDeviceGetHandleByIndex(self, index: int) -> str:
            if index == 1:
                raise RuntimeError("device is temporarily unavailable")
            return super().nvmlDeviceGetHandleByIndex(index)

    fake_nvml = PartiallyFailingNVML()
    fake_torch = FakeTorch()
    monkeypatch.setattr(gpu_diagnostics, "cuda_runtime_version", lambda: "13.3")
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    pin_platform(monkeypatch, "cuda")

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"CUDA_VISIBLE_DEVICES": "0,2"},
        torch_module=fake_torch,
        pynvml_module=fake_nvml,
    )

    assert [gpu["physical_index"] for gpu in report["gpus"]] == [0, 2]
    assert any(
        "physical_index=1" in warning and "device is temporarily unavailable" in warning
        for warning in report["warnings"]
    )
    assert fake_nvml.shutdown_called is True


def test_nvml_inventory_failure_is_isolated_per_device_field(monkeypatch) -> None:
    class PartiallyFailingNVML(FakeNVML):
        def nvmlDeviceGetPciInfo(self, handle: str) -> SimpleNamespace:
            if handle == "handle:0":
                raise RuntimeError("PCI information is unavailable")
            return super().nvmlDeviceGetPciInfo(handle)

    fake_nvml = PartiallyFailingNVML()
    fake_torch = FakeTorch()
    monkeypatch.setattr(gpu_diagnostics, "cuda_runtime_version", lambda: "13.3")
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    pin_platform(monkeypatch, "cuda")

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"CUDA_VISIBLE_DEVICES": "0,1"},
        torch_module=fake_torch,
        pynvml_module=fake_nvml,
    )

    assert [gpu["physical_index"] for gpu in report["gpus"]] == [0, 1]
    assert report["gpus"][0]["pci_bus_id"] is None
    assert report["gpus"][0]["free_memory_bytes"] == 30 * 1024**3
    assert report["gpus"][0]["uuid"] == "GPU-uuid-a"
    assert any(
        "PCI query failed for physical_index=0" in warning
        and "PCI information is unavailable" in warning
        for warning in report["warnings"]
    )
    assert fake_nvml.shutdown_called is True


def test_mig_visible_device_emits_unsupported_mapping_warning(monkeypatch) -> None:
    fake_nvml = FakeNVML()
    fake_torch = FakeTorch()
    fake_torch.cuda.properties = [
        SimpleNamespace(
            name="MIG Device",
            major=12,
            minor=0,
            total_memory=10 * 1024**3,
            uuid="MIG-instance-uuid",
        )
    ]
    monkeypatch.setattr(gpu_diagnostics, "cuda_runtime_version", lambda: "13.3")
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    pin_platform(monkeypatch, "cuda")

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"CUDA_VISIBLE_DEVICES": "MIG-instance-uuid"},
        torch_module=fake_torch,
        pynvml_module=fake_nvml,
    )

    assert report["gpus"][0]["physical_index"] is None
    assert report["gpus"][0]["free_memory_bytes"] is None
    assert any(
        "MIG device" in warning and "unsupported" in warning
        for warning in report["warnings"]
    )


def test_backend_inventory_reports_installed_but_unimportable(monkeypatch) -> None:
    monkeypatch.setattr(
        gpu_diagnostics,
        "_BACKENDS",
        (("communication", "nixl", "nixl._api"),),
    )
    monkeypatch.setattr(
        gpu_diagnostics,
        "distribution_info",
        lambda module: ("nixl", "1.3.1"),
    )
    monkeypatch.setattr(
        gpu_diagnostics,
        "module_import_error",
        lambda module: "exited with code 1: OSError: libcudart.so",
    )

    backend = gpu_diagnostics.backend_inventory(is_rocm=False)[0]

    assert backend["installed"] is True
    assert backend["importable"] is False
    assert backend["distribution"] == "nixl"
    assert "failed to import: exited with code 1" in backend["reason"]


def test_backend_inventory_resolves_cuda_variant_distributions(monkeypatch) -> None:
    monkeypatch.setattr(
        gpu_diagnostics,
        "_BACKENDS",
        (
            ("communication", "nixl", "nixl._api"),
            ("communication", "mooncake", "mooncake.engine"),
        ),
    )
    monkeypatch.setattr(gpu_diagnostics, "module_import_error", lambda module: None)
    monkeypatch.setattr(
        gpu_diagnostics.importlib.metadata,
        "packages_distributions",
        lambda: {
            "nixl": ["nixl"],
            "mooncake": ["mooncake-transfer-engine"],
        },
    )
    versions = {
        "nixl": "1.2.0",
        "mooncake-transfer-engine": "0.3.10",
    }
    monkeypatch.setattr(
        gpu_diagnostics.importlib.metadata,
        "version",
        lambda distribution: versions[distribution],
    )

    backends = gpu_diagnostics.backend_inventory(is_rocm=False)

    assert [(backend["distribution"], backend["version"]) for backend in backends] == [
        ("nixl", "1.2.0"),
        ("mooncake-transfer-engine", "0.3.10"),
    ]
    assert all(backend["installed"] for backend in backends)
    assert all(backend["importable"] for backend in backends)


def test_module_import_probe_survives_hard_crash(tmp_path, monkeypatch) -> None:
    assert gpu_diagnostics.module_import_error("json") is None

    module = tmp_path / "crashing_backend.py"
    module.write_text(
        "import os\nimport signal\nos.kill(os.getpid(), signal.SIGKILL)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))

    error = gpu_diagnostics.module_import_error("crashing_backend")

    assert error is not None
    assert "terminated by signal" in error


def test_module_import_probe_reports_import_error() -> None:
    error = gpu_diagnostics.module_import_error("_missing_sglang_omni_backend")

    assert error is not None
    assert "ModuleNotFoundError" in error


class FakeXpu:
    """Two cards, keyed by physical index so a mask can be checked by uuid."""

    UUIDS = {0: "uuid-0", 1: "uuid-1", 2: "uuid-2", 5: "uuid-5"}

    def __init__(self, physical_indices: list[int]) -> None:
        self.physical_indices = physical_indices

    def is_available(self) -> bool:
        return True

    def device_count(self) -> int:
        return len(self.physical_indices)

    def get_device_properties(self, index: int):
        physical = self.physical_indices[index]
        return SimpleNamespace(
            name="Intel(R) Arc(TM) Pro B60 Graphics",
            total_memory=24 * 1024**3,
            uuid=self.UUIDS[physical],
            driver_version="1.15.38646+6",
        )

    def mem_get_info(self, index: int) -> tuple[int, int]:
        return (20 * 1024**3, 24 * 1024**3)


class FakeXpuTorch:
    __version__ = "2.14.0.dev+xpu"
    version = SimpleNamespace(cuda=None)

    def __init__(self, physical_indices: list[int]) -> None:
        self.cuda = SimpleNamespace(is_available=lambda: False)
        self.xpu = FakeXpu(physical_indices)

    def get_device_module(self, device_type: str) -> FakeXpu:
        return self.xpu


def test_a_non_cuda_accelerator_is_enumerated_through_its_device_module(
    monkeypatch,
) -> None:
    """check-gpu reported no GPU at all on a healthy Intel host, because both
    the inventory and the strict gate went through NVML and torch.cuda.
    """
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    pin_platform(monkeypatch, "xpu")

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={}, torch_module=FakeXpuTorch([0, 1])
    )

    environment = report["environment"]
    assert environment["device_type"] == "xpu"
    assert environment["visible_devices_variable"] == "ZE_AFFINITY_MASK"
    assert environment["cuda_available"] is False
    assert environment["logical_device_count"] == 2
    assert environment["driver_version"] == "1.15.38646+6"
    assert environment["pytorch_accelerator_build"] is None
    assert environment["pytorch_accelerator_build_type"] == "xpu"
    assert [gpu["name"] for gpu in report["gpus"]] == [
        "Intel(R) Arc(TM) Pro B60 Graphics"
    ] * 2
    assert [gpu["free_memory_bytes"] for gpu in report["gpus"]] == [20 * 1024**3] * 2
    assert report["warnings"] == []
    rendered = gpu_diagnostics.render_gpu_diagnostics(report)
    assert "logical 1 -> physical 1" in rendered
    assert "name=Intel(R) Arc(TM) Pro B60 Graphics" in rendered


def test_an_unset_affinity_mask_ignores_an_unrelated_cuda_mask(monkeypatch) -> None:
    """With ZE_AFFINITY_MASK unset, a CUDA_VISIBLE_DEVICES left in the process
    environment was parsed as the XPU mask, so two unmasked cards were reported
    as physical 2 and 5 while their uuids said 0 and 1.
    """
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,2")
    monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)
    pin_platform(monkeypatch, "xpu")

    report = gpu_diagnostics.collect_gpu_diagnostics(torch_module=FakeXpuTorch([0, 1]))

    assert [gpu["physical_index"] for gpu in report["gpus"]] == [0, 1]
    assert [gpu["uuid"] for gpu in report["gpus"]] == ["uuid-0", "uuid-1"]
    assert report["environment"]["visible_devices"] is None


@pytest.mark.parametrize(
    "platform",
    [
        pytest.param(
            load_platform_class("sglang.srt.platforms.interface.SRTPlatform")(),
            id="no-device-fallback",
        ),
        pytest.param(CPUOmniPlatform(), id="cpu"),
        # torch.mps has no get_device_properties, so the device-module arm
        # would turn every healthy Apple host into a warning.
        pytest.param(AppleOmniPlatform(), id="apple-mps"),
    ],
)
def test_a_platform_without_a_device_module_keeps_the_nvml_report(
    monkeypatch, platform
) -> None:
    """With no card visible, SGLang falls back to its base platform, whose
    device_type is "cpu" while is_cpu() is False. On a CUDA host whose driver is
    too old for torch, NVML is still the only source of the driver version, and
    enumerating torch.cpu instead would list a device that does not exist.
    """
    fake_nvml = FakeNVML()
    monkeypatch.setattr(gpu_diagnostics, "cuda_runtime_version", lambda: None)
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    monkeypatch.setattr(gpu_diagnostics, "current_platform", platform)

    def no_device_module(device_type: str) -> None:
        pytest.fail(f"enumerated the {device_type!r} device module")

    torch_without_cuda = SimpleNamespace(
        __version__="2.11.0+cu130",
        version=SimpleNamespace(cuda="13.0", hip=None),
        cuda=SimpleNamespace(is_available=lambda: False),
        get_device_module=no_device_module,
    )

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={}, torch_module=torch_without_cuda, pynvml_module=fake_nvml
    )

    assert report["gpus"] == []
    assert report["environment"]["driver_version"] == "610.43.02"
    assert report["environment"]["visible_devices_variable"] == "CUDA_VISIBLE_DEVICES"
    assert report["environment"]["pytorch_accelerator_build"] == "13.0"
    assert report["environment"]["pytorch_cuda_build"] == "13.0"
    assert "PyTorch/CUDA build: 2.11.0+cu130 / 13.0" in (
        gpu_diagnostics.render_gpu_diagnostics(report)
    )
    assert fake_nvml.shutdown_called is True
    assert "No GPUs are visible to PyTorch." in (
        gpu_diagnostics.render_gpu_diagnostics(report)
    )


@pytest.mark.parametrize("mask", ["5,2", "5,2,2", "2,5,5,2"])
def test_an_affinity_mask_maps_to_physical_cards_in_ascending_order(
    monkeypatch, mask
) -> None:
    """Level Zero admits each masked card once, in ascending order, however
    often and in whatever order it was written, so ZE_AFFINITY_MASK=5,2 and
    5,2,2 both make physical 2 the logical 0 and physical 5 the logical 1.
    Reading it like CUDA_VISIBLE_DEVICES, or keeping a repeat, names the wrong
    card.
    """
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    pin_platform(monkeypatch, "xpu")

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"ZE_AFFINITY_MASK": mask}, torch_module=FakeXpuTorch([2, 5])
    )

    assert [gpu["physical_index"] for gpu in report["gpus"]] == [2, 5]
    assert [gpu["uuid"] for gpu in report["gpus"]] == ["uuid-2", "uuid-5"]


class FakeMusa:
    UUIDS = {0: "musa-uuid-0", 1: "musa-uuid-1", 2: "musa-uuid-2"}

    def __init__(
        self,
        physical_indices: list[int],
        *,
        is_available: bool = True,
        memory_failure_index: int | None = None,
    ) -> None:
        self.physical_indices = physical_indices
        self.available = is_available
        self.memory_failure_index = memory_failure_index

    def is_available(self) -> bool:
        return self.available

    def device_count(self) -> int:
        return len(self.physical_indices)

    def get_device_properties(self, index: int) -> SimpleNamespace:
        physical_index = self.physical_indices[index]
        return SimpleNamespace(
            name="MTT S5000",
            total_memory=48 * 1024**3,
            uuid=self.UUIDS[physical_index],
        )

    def mem_get_info(self, index: int) -> tuple[int, int]:
        if index == self.memory_failure_index:
            raise RuntimeError("MUSA memory query failed")
        else:
            pass
        return ((40 - index) * 1024**3, 48 * 1024**3)


class FakeMusaTorch:
    __version__ = "2.11.0.post2+musa5.2.0"
    version = SimpleNamespace(cuda=None, musa="5.2.0")

    def __init__(self, musa: FakeMusa) -> None:
        self.cuda = SimpleNamespace(is_available=lambda: False)
        self.musa = musa

    def get_device_module(self, device_type: str) -> FakeMusa:
        assert device_type == "musa"
        return self.musa


class ForbiddenNVML(ModuleType):
    def __init__(self) -> None:
        super().__init__("forbidden_pynvml")

    def nvmlInit(self) -> None:
        pytest.fail("MUSA diagnostics must not initialize NVML")


@pytest.fixture(autouse=True)
def optional_mtml_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pymtml", None)


class FakeMtml(ModuleType):
    def __init__(
        self,
        driver_version: str | bytes = b"3.3.1-server",
        failure_stage: Literal["init", "query", "shutdown"] | None = None,
    ) -> None:
        super().__init__("pymtml")
        self.driver_version = driver_version
        self.failure_stage = failure_stage
        self.shutdown_count = 0

    def mtmlLibraryInit(self) -> None:
        if self.failure_stage == "init":
            raise RuntimeError("MTML init failed")
        else:
            pass

    def mtmlLibraryInitSystem(self) -> str:
        return "system"

    def mtmlSystemGetDriverVersion(self, system: str) -> str | bytes:
        assert system == "system"
        if self.failure_stage == "query":
            raise RuntimeError("MTML query failed")
        else:
            pass
        return self.driver_version

    def mtmlLibraryShutDown(self) -> None:
        self.shutdown_count += 1
        if self.failure_stage == "shutdown":
            raise RuntimeError("MTML shutdown failed")
        else:
            pass


@pytest.mark.parametrize("driver_version", [b"3.3.1-server", "3.3.1-server"])
@pytest.mark.parametrize("available", [True, False])
def test_musa_reports_mtml_driver_version(
    monkeypatch: pytest.MonkeyPatch, driver_version: str | bytes, available: bool
) -> None:
    """MUSA reports the driver even when the runtime cannot enumerate devices."""
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    pin_platform(monkeypatch, "musa")
    mtml = FakeMtml(driver_version)
    monkeypatch.setitem(sys.modules, "pymtml", mtml)

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={}, torch_module=FakeMusaTorch(FakeMusa([0, 1], is_available=available))
    )

    assert report["environment"]["driver_version"] == "3.3.1-server"
    assert report["environment"]["logical_device_count"] == (2 if available else 0)
    assert "Driver: 3.3.1-server" in gpu_diagnostics.render_gpu_diagnostics(report)
    assert report["warnings"] == []
    assert mtml.shutdown_count == 1


@pytest.mark.parametrize("failure_stage", ["init", "query", "shutdown"])
def test_musa_mtml_failure_preserves_devices(
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: Literal["init", "query", "shutdown"],
) -> None:
    """Optional driver queries must preserve device reports and release MTML."""
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    pin_platform(monkeypatch, "musa")
    mtml = FakeMtml(failure_stage=failure_stage)
    monkeypatch.setitem(sys.modules, "pymtml", mtml)

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={}, torch_module=FakeMusaTorch(FakeMusa([0, 1]))
    )

    assert report["environment"]["logical_device_count"] == 2
    assert [device["name"] for device in report["gpus"]] == ["MTT S5000"] * 2
    assert any(
        f"MTML {failure_stage} failed" in warning for warning in report["warnings"]
    )
    assert mtml.shutdown_count == (0 if failure_stage == "init" else 1)


def test_musa_mtml_internal_dependency_failure_is_not_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken MTML installation must not look like an absent optional package."""
    pin_platform(monkeypatch, "musa")
    original_import = importlib.import_module

    def broken_mtml_import(name: str, package: str | None = None) -> ModuleType:
        if name == "pymtml":
            raise ModuleNotFoundError("missing MTML dependency", name="mtml_dependency")
        else:
            return original_import(name, package)

    monkeypatch.setattr(gpu_diagnostics.importlib, "import_module", broken_mtml_import)
    with pytest.raises(ModuleNotFoundError) as error:
        gpu_diagnostics.collect_gpu_diagnostics(
            env={}, torch_module=FakeMusaTorch(FakeMusa([0, 1]))
        )
    assert error.value.name == "mtml_dependency"


def test_musa_uses_native_visibility_and_device_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MUSA diagnostics used CUDA/NVML and ignored the native device mask."""
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    pin_platform(monkeypatch, "musa")

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={
            "MUSA_VISIBLE_DEVICES": "2,0",
            "CUDA_VISIBLE_DEVICES": "7,8",
        },
        torch_module=FakeMusaTorch(FakeMusa([2, 0])),
        pynvml_module=ForbiddenNVML(),
    )

    environment = report["environment"]
    assert report["schema_version"] == 3
    assert environment["device_type"] == "musa"
    assert environment["visible_devices_variable"] == "MUSA_VISIBLE_DEVICES"
    assert environment["visible_devices"] == "2,0"
    assert environment["cuda_visible_devices"] == "7,8"
    assert environment["logical_device_count"] == 2
    assert environment["pytorch_accelerator_build"] == "5.2.0"
    assert environment["pytorch_accelerator_build_type"] == "musa"
    assert environment["driver_version"] is None
    assert [gpu["physical_index"] for gpu in report["gpus"]] == [2, 0]
    assert [gpu["name"] for gpu in report["gpus"]] == ["MTT S5000"] * 2
    assert [gpu["uuid"] for gpu in report["gpus"]] == [
        "musa-uuid-2",
        "musa-uuid-0",
    ]
    assert [gpu["total_memory_bytes"] for gpu in report["gpus"]] == [48 * 1024**3] * 2
    assert [gpu["free_memory_bytes"] for gpu in report["gpus"]] == [
        40 * 1024**3,
        39 * 1024**3,
    ]
    assert "PyTorch/MUSA build: 2.11.0.post2+musa5.2.0 / 5.2.0" in (
        gpu_diagnostics.render_gpu_diagnostics(report)
    )


def test_musa_ignores_cuda_mask_when_native_mask_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CUDA compatibility mask must not be mistaken for the MUSA mask."""
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    pin_platform(monkeypatch, "musa")

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"CUDA_VISIBLE_DEVICES": "5,2"},
        torch_module=FakeMusaTorch(FakeMusa([0, 1])),
        pynvml_module=ForbiddenNVML(),
    )

    assert report["environment"]["visible_devices"] is None
    assert [gpu["physical_index"] for gpu in report["gpus"]] == [0, 1]


def test_unavailable_musa_does_not_fall_back_to_nvml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable MUSA runtime must not report unrelated NVML devices."""
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    pin_platform(monkeypatch, "musa")

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"MUSA_VISIBLE_DEVICES": "0,1"},
        torch_module=FakeMusaTorch(FakeMusa([], is_available=False)),
        pynvml_module=ForbiddenNVML(),
    )

    assert report["gpus"] == []
    assert report["environment"]["logical_device_count"] == 0


def test_musa_memory_failure_preserves_the_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One failed memory query must not hide an otherwise healthy MUSA card."""
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    pin_platform(monkeypatch, "musa")

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"MUSA_VISIBLE_DEVICES": "0,1"},
        torch_module=FakeMusaTorch(FakeMusa([0, 1], memory_failure_index=1)),
        pynvml_module=ForbiddenNVML(),
    )

    assert len(report["gpus"]) == 2
    assert report["gpus"][1]["free_memory_bytes"] is None
    assert any(
        "free memory on musa:1 is unavailable" in warning
        for warning in report["warnings"]
    )


class FakeRocmCuda:
    UUIDS = {
        0: uuid.UUID(bytes=b"7b1512a51f4c6c7d"),
        1: uuid.UUID(bytes=b"1111111111111111"),
        2: uuid.UUID(bytes=b"2222222222222222"),
        3: uuid.UUID("12345678-1234-5678-1234-567812345678"),
        8: uuid.UUID(bytes=b"8888888888888888"),
    }

    def __init__(
        self,
        physical_indices: list[int],
        *,
        gcn_arch_name: str | None = "gfx1100",
        reported_device_count: int | None = None,
        reported_is_available: bool | None = None,
    ) -> None:
        self.physical_indices = physical_indices
        self.gcn_arch_name = gcn_arch_name
        self.reported_device_count = reported_device_count
        self.reported_is_available = reported_is_available

    def is_available(self) -> bool:
        if self.reported_is_available is not None:
            return self.reported_is_available
        else:
            return bool(self.physical_indices)

    def device_count(self) -> int:
        if self.reported_device_count is not None:
            return self.reported_device_count
        else:
            return len(self.physical_indices)

    def init(self) -> None:
        self._get_device_properties = (  # noqa: leading-underscore  # PyTorch upstream C++ binding bound by torch.cuda.init()
            self.raw_device_properties
        )

    def raw_device_properties(self, logical_index: int) -> SimpleNamespace:
        physical_index = self.physical_indices[logical_index]
        return SimpleNamespace(
            name="AMD Radeon Graphics",
            gcnArchName=self.gcn_arch_name,
            total_memory=48 * 1024**3,
            uuid=self.UUIDS[physical_index],
            pci_domain_id=0,
            pci_bus_id=35 + physical_index,
            pci_device_id=0,
        )

    def get_device_properties(self, logical_index: int) -> SimpleNamespace:
        if logical_index < 0 or logical_index >= self.device_count():
            raise AssertionError("Invalid device id")
        else:
            pass
        return self.raw_device_properties(logical_index)

    def mem_get_info(self, logical_index: int) -> tuple[int, int]:
        return ((47 - logical_index) * 1024**3, 48 * 1024**3)


class FakeRocmTorch:
    __version__ = "2.10.0+rocm7.2.4"
    version = SimpleNamespace(cuda=None, hip="7.2.53211")

    def __init__(
        self,
        rocm_cuda: FakeRocmCuda,
        *,
        runtime_device_count: int | None = None,
    ) -> None:
        self.cuda = rocm_cuda
        effective_count = (
            len(rocm_cuda.physical_indices)
            if runtime_device_count is None
            else runtime_device_count
        )
        self._C = SimpleNamespace(  # noqa: leading-underscore  # PyTorch upstream C extension module
            _cuda_getDeviceCount=lambda: effective_count
        )


def pin_rocm_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    pin_platform(monkeypatch, "cuda")
    monkeypatch.setattr(gpu_diagnostics.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(gpu_diagnostics.current_platform, "is_cuda", lambda: False)


def forbid_cuda_runtime_probe() -> None:
    pytest.fail("ROCm diagnostics must not probe CUDA runtime")


def test_rocm_diagnostics_skips_nvml_and_reports_hip_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ROCm diagnostics previously initialized NVML, probed CUDA runtime, and dropped HIP visibility, driver, PCI, arch, and free memory."""
    driver_file = tmp_path / "version"
    driver_file.write_text("7.1.3.31500001\n", encoding="utf-8")
    monkeypatch.setattr(gpu_diagnostics, "AMDGPU_DRIVER_VERSION_PATH", driver_file)
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    monkeypatch.setattr(
        gpu_diagnostics, "cuda_runtime_version", forbid_cuda_runtime_probe
    )
    pin_rocm_platform(monkeypatch)

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"HIP_VISIBLE_DEVICES": "2,0", "CUDA_VISIBLE_DEVICES": "1"},
        torch_module=FakeRocmTorch(FakeRocmCuda([2, 0])),
        pynvml_module=ForbiddenNVML(),
    )

    environment = report["environment"]
    assert environment["device_type"] == "cuda"
    assert environment["visible_devices_variable"] == "HIP_VISIBLE_DEVICES"
    assert environment["visible_devices"] == "2,0"
    assert environment["cuda_visible_devices"] == "1"
    assert environment["driver_version"] == "7.1.3.31500001"
    assert environment["cuda_driver_api_version"] is None
    assert environment["cuda_runtime_version"] is None
    assert environment["pytorch_accelerator_build_type"] == "hip"
    assert environment["pytorch_accelerator_build"] == "7.2.53211"
    assert environment["pytorch_cuda_build"] is None
    assert report["warnings"] == []
    assert [gpu["visible_device"] for gpu in report["gpus"]] == [0, 1]
    assert [gpu["physical_index"] for gpu in report["gpus"]] == [None, None]
    assert [gpu["compute_capability"] for gpu in report["gpus"]] == [
        "gfx1100",
        "gfx1100",
    ]
    assert [gpu["pci_bus_id"] for gpu in report["gpus"]] == [
        "0000:25:00.0",
        "0000:23:00.0",
    ]
    assert [gpu["free_memory_bytes"] for gpu in report["gpus"]] == [
        47 * 1024**3,
        46 * 1024**3,
    ]
    assert [gpu["uuid"] for gpu in report["gpus"]] == [
        "GPU-2222222222222222",
        "GPU-7b1512a51f4c6c7d",
    ]
    rendered = gpu_diagnostics.render_gpu_diagnostics(report)
    assert "HIP_VISIBLE_DEVICES: 2,0" in rendered
    assert "Driver: 7.1.3.31500001" in rendered
    assert "cc=gfx1100" in rendered
    assert "pci=0000:25:00.0" in rendered
    assert "uuid=GPU-7b1512a51f4c6c7d" in rendered

    missing_arch_report = gpu_diagnostics.collect_gpu_diagnostics(
        env={},
        torch_module=FakeRocmTorch(FakeRocmCuda([0], gcn_arch_name=None)),
        pynvml_module=ForbiddenNVML(),
    )
    assert missing_arch_report["gpus"][0]["compute_capability"] is None


@pytest.mark.parametrize(
    (
        "env",
        "runtime_physical_indices",
        "expected_variable",
        "expected_value",
        "expected_visible_devices",
        "expected_physical_indices",
    ),
    [
        ({}, [0, 1], "HIP_VISIBLE_DEVICES", None, [0, 1], [0, 1]),
        (
            {"HIP_VISIBLE_DEVICES": "0"},
            [0],
            "HIP_VISIBLE_DEVICES",
            "0",
            [0],
            [None],
        ),
        (
            {"CUDA_VISIBLE_DEVICES": "1"},
            [1],
            "CUDA_VISIBLE_DEVICES",
            "1",
            [0],
            [None],
        ),
        (
            {"ROCR_VISIBLE_DEVICES": "2"},
            [2],
            "ROCR_VISIBLE_DEVICES",
            "2",
            [0],
            [None],
        ),
        (
            {"ROCR_VISIBLE_DEVICES": "2,3", "HIP_VISIBLE_DEVICES": "1,0"},
            [3, 2],
            "HIP_VISIBLE_DEVICES",
            "1,0",
            [0, 1],
            [None, None],
        ),
        (
            {"ROCR_VISIBLE_DEVICES": "GPU-uuid-2"},
            [2],
            "ROCR_VISIBLE_DEVICES",
            "GPU-uuid-2",
            [0],
            [None],
        ),
        (
            {"ROCR_VISIBLE_DEVICES": "010", "HIP_VISIBLE_DEVICES": "0"},
            [8],
            "HIP_VISIBLE_DEVICES",
            "0",
            [0],
            [None],
        ),
        (
            {"ROCR_VISIBLE_DEVICES": "4294967296"},
            [0],
            "ROCR_VISIBLE_DEVICES",
            "4294967296",
            [0],
            [None],
        ),
        (
            {"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "1"},
            [1],
            "HIP_VISIBLE_DEVICES",
            "",
            [0],
            [None],
        ),
        (
            {"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "1"},
            [],
            "HIP_VISIBLE_DEVICES",
            "",
            [],
            [],
        ),
    ],
)
def test_rocm_diagnostics_visibility_masks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env: dict[str, str],
    runtime_physical_indices: list[int],
    expected_variable: str,
    expected_value: str | None,
    expected_visible_devices: list[int | str],
    expected_physical_indices: list[int | None],
) -> None:
    """ROCm diagnostics report the active visibility variable and never fabricate physical indices when any ROCm mask is set."""
    monkeypatch.setattr(
        gpu_diagnostics, "AMDGPU_DRIVER_VERSION_PATH", tmp_path / "missing"
    )
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    monkeypatch.setattr(
        gpu_diagnostics, "cuda_runtime_version", forbid_cuda_runtime_probe
    )
    pin_rocm_platform(monkeypatch)

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env=env,
        torch_module=FakeRocmTorch(FakeRocmCuda(runtime_physical_indices)),
        pynvml_module=ForbiddenNVML(),
    )

    assert report["environment"]["visible_devices_variable"] == expected_variable
    assert report["environment"]["visible_devices"] == expected_value
    assert report["environment"]["cuda_visible_devices"] == env.get(
        "CUDA_VISIBLE_DEVICES"
    )
    assert report["environment"]["driver_version"] is None
    assert [gpu["visible_device"] for gpu in report["gpus"]] == expected_visible_devices
    assert [
        gpu["physical_index"] for gpu in report["gpus"]
    ] == expected_physical_indices


def test_rocm_hip_build_with_cpu_platform_fallback_skips_nvml_and_reports_hip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When an empty HIP mask makes platform discovery fall back to CPU, diagnostics must still recognize the HIP build and skip NVIDIA probes."""
    driver_file = tmp_path / "version"
    driver_file.write_text("7.1.3.31500001\n", encoding="utf-8")
    monkeypatch.setattr(gpu_diagnostics, "AMDGPU_DRIVER_VERSION_PATH", driver_file)
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    monkeypatch.setattr(
        gpu_diagnostics, "cuda_runtime_version", forbid_cuda_runtime_probe
    )
    pin_platform(monkeypatch, "cpu")

    report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "0"},
        torch_module=FakeRocmTorch(FakeRocmCuda([]), runtime_device_count=0),
        pynvml_module=ForbiddenNVML(),
    )

    environment = report["environment"]
    assert environment["device_type"] == "cpu"
    assert environment["visible_devices_variable"] == "HIP_VISIBLE_DEVICES"
    assert environment["visible_devices"] == ""
    assert environment["cuda_visible_devices"] == "0"
    assert environment["driver_version"] == "7.1.3.31500001"
    assert environment["cuda_runtime_version"] is None
    assert environment["pytorch_accelerator_build_type"] == "hip"
    assert environment["pytorch_accelerator_build"] == "7.2.53211"
    assert environment["cuda_available"] is False
    assert environment["logical_device_count"] == 0
    assert report["gpus"] == []
    assert report["warnings"] == []


def test_rocm_diagnostics_uses_runtime_device_count_when_amdsmi_diverges(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """PyTorch's AMD SMI device_count can over-report under ROCR+CUDA masks or under-report under empty HIP masks; diagnostics must use the HIP runtime count."""
    monkeypatch.setattr(
        gpu_diagnostics, "AMDGPU_DRIVER_VERSION_PATH", tmp_path / "missing"
    )
    monkeypatch.setattr(gpu_diagnostics, "backend_inventory", lambda is_rocm=False: [])
    monkeypatch.setattr(
        gpu_diagnostics, "cuda_runtime_version", forbid_cuda_runtime_probe
    )
    pin_rocm_platform(monkeypatch)

    overcount_cuda = FakeRocmCuda([3], reported_device_count=2)
    overcount_report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"ROCR_VISIBLE_DEVICES": "2,3", "CUDA_VISIBLE_DEVICES": "1"},
        torch_module=FakeRocmTorch(overcount_cuda, runtime_device_count=1),
        pynvml_module=ForbiddenNVML(),
    )
    assert overcount_report["warnings"] == []
    assert overcount_report["environment"]["logical_device_count"] == 1
    assert [gpu["physical_index"] for gpu in overcount_report["gpus"]] == [None]
    assert overcount_report["gpus"][0]["uuid"] == "12345678-1234-5678-1234-567812345678"

    undercount_cuda = FakeRocmCuda(
        [1], reported_device_count=0, reported_is_available=False
    )
    undercount_report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "1"},
        torch_module=FakeRocmTorch(undercount_cuda, runtime_device_count=1),
        pynvml_module=ForbiddenNVML(),
    )
    assert undercount_report["warnings"] == []
    assert undercount_report["environment"]["cuda_available"] is True
    assert undercount_report["environment"]["logical_device_count"] == 1
    assert undercount_report["gpus"][0]["name"] == "AMD Radeon Graphics"
    assert undercount_report["gpus"][0]["compute_capability"] == "gfx1100"
    assert undercount_report["gpus"][0]["pci_bus_id"] == "0000:24:00.0"
    assert undercount_report["gpus"][0]["uuid"] == "GPU-1111111111111111"
    assert [gpu["physical_index"] for gpu in undercount_report["gpus"]] == [None]


def test_rocm_backend_inventory_includes_aiter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """check-gpu previously omitted aiter from backend diagnostics on ROCm and CPU-fallback HIP hosts."""
    probed_modules: list[str] = []

    def fake_module_import_error(module: str) -> None:
        probed_modules.append(module)
        return None

    monkeypatch.setattr(
        gpu_diagnostics, "_BACKENDS", (("attention", "triton", "triton"),)
    )
    monkeypatch.setattr(
        gpu_diagnostics, "module_import_error", fake_module_import_error
    )
    monkeypatch.setattr(
        gpu_diagnostics, "distribution_info", lambda module: (module, "1.0.0")
    )

    cuda_backends = gpu_diagnostics.backend_inventory(is_rocm=False)
    assert [backend["name"] for backend in cuda_backends] == ["triton"]
    assert probed_modules == ["triton"]

    probed_modules.clear()
    rocm_backends = gpu_diagnostics.backend_inventory(is_rocm=True)
    assert probed_modules == ["aiter", "triton"]
    assert rocm_backends[0]["category"] == "attention"
    assert rocm_backends[0]["name"] == "aiter"
    assert rocm_backends[0]["module"] == "aiter"
    assert rocm_backends[0]["importable"] is True
    assert [backend["name"] for backend in rocm_backends] == ["aiter", "triton"]

    probed_modules.clear()
    pin_platform(monkeypatch, "cpu")
    monkeypatch.setattr(
        gpu_diagnostics, "AMDGPU_DRIVER_VERSION_PATH", tmp_path / "missing"
    )
    monkeypatch.setattr(
        gpu_diagnostics, "cuda_runtime_version", forbid_cuda_runtime_probe
    )
    cpu_fallback_report = gpu_diagnostics.collect_gpu_diagnostics(
        env={"HIP_VISIBLE_DEVICES": ""},
        torch_module=FakeRocmTorch(FakeRocmCuda([]), runtime_device_count=0),
        pynvml_module=ForbiddenNVML(),
    )
    assert probed_modules == ["aiter", "triton"]
    assert [backend["name"] for backend in cpu_fallback_report["backends"]] == [
        "aiter",
        "triton",
    ]


def test_importing_check_gpu_does_not_pull_quantization_in_subprocess() -> None:
    """Importing sglang_omni.cli.check_gpu previously dragged in quantization via platforms.cpu and crashed when ROCm kernel packages were absent."""
    script = """
import sys
import sglang_omni.cli.check_gpu

assert "sglang.srt.layers.quantization" not in sys.modules
assert "sglang.srt.configs.model_config" not in sys.modules
assert "sglang.srt.server_args" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr or result.stdout


def test_check_gpu_json_output(monkeypatch) -> None:
    check_gpu_module = importlib.import_module("sglang_omni.cli.check_gpu")
    report = {
        "schema_version": 1,
        "environment": {"logical_device_count": 0},
        "gpus": [],
    }

    def noisy_collect() -> dict[str, object]:
        print("Dependency initialization log")
        return report

    monkeypatch.setattr(check_gpu_module, "collect_gpu_diagnostics", noisy_collect)

    result = CliRunner().invoke(app, ["check-gpu", "--json"])

    assert result.exit_code == 0
    assert json.loads(result.stdout) == report
    assert "Dependency initialization log" in result.stderr


def test_loading_a_subcommand_routes_dependency_output_to_stderr() -> None:
    script = """
import builtins

original_import = builtins.__import__

def noisy_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "sglang_omni.diagnostics.gpu" and level == 0:
        print("Dependency startup log")
    return original_import(name, globals, locals, fromlist, level)

builtins.__import__ = noisy_import
from sglang_omni.cli import load_subcommand

load_subcommand("check-gpu")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert "Dependency startup log" in result.stderr


def test_check_gpu_strict_fails_on_warning(monkeypatch) -> None:
    check_gpu_module = importlib.import_module("sglang_omni.cli.check_gpu")
    report = {
        "schema_version": 3,
        "environment": {
            "logical_device_count": 1,
        },
        "gpus": [{"logical_index": 0}],
        "backends": [],
        "warnings": ["Installed backend failed to import."],
    }
    monkeypatch.setattr(
        check_gpu_module,
        "collect_gpu_diagnostics",
        lambda: report,
    )

    result = CliRunner().invoke(app, ["check-gpu", "--json", "--strict"])

    assert result.exit_code == 1
    assert json.loads(result.stdout) == report


def test_check_gpu_strict_fails_without_a_visible_accelerator(monkeypatch) -> None:
    check_gpu_module = importlib.import_module("sglang_omni.cli.check_gpu")
    report = {
        "schema_version": 3,
        "environment": {
            "logical_device_count": 0,
        },
        "gpus": [],
        "backends": [],
        "warnings": [],
    }
    monkeypatch.setattr(
        check_gpu_module,
        "collect_gpu_diagnostics",
        lambda: report,
    )

    result = CliRunner().invoke(app, ["check-gpu", "--json", "--strict"])

    assert result.exit_code == 1
    assert json.loads(result.stdout) == report


def test_check_gpu_strict_passes_with_gpus_and_no_cuda(monkeypatch) -> None:
    """An Intel host has no CUDA but does list its cards, so strict must not key
    off cuda_available, which is what made a healthy XPU host exit 1.
    """
    check_gpu_module = importlib.import_module("sglang_omni.cli.check_gpu")
    report = {
        "schema_version": 3,
        "environment": {
            "cuda_available": False,
            "logical_device_count": 1,
        },
        "gpus": [{"logical_index": 0}],
        "backends": [],
        "warnings": [],
    }
    monkeypatch.setattr(
        check_gpu_module,
        "collect_gpu_diagnostics",
        lambda: report,
    )

    result = CliRunner().invoke(app, ["check-gpu", "--json", "--strict"])

    assert result.exit_code == 0


def test_check_gpu_does_not_load_serving_entrypoints_in_subprocess() -> None:
    script = """
import importlib
import sys
from typer.testing import CliRunner
from sglang_omni.cli import app

check_gpu_module = importlib.import_module("sglang_omni.cli.check_gpu")
check_gpu_module.collect_gpu_diagnostics = lambda: {"schema_version": 1}
result = CliRunner().invoke(app, ["check-gpu", "--json"])
assert result.exit_code == 0, result.output
assert "sglang_omni.serve.launcher" not in sys.modules
assert "sglang_omni.serve.openai_api" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr or result.stdout
