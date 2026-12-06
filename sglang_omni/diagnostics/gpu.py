# SPDX-License-Identifier: Apache-2.0
"""Model-free GPU and backend diagnostics."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, TypedDict

from sglang_omni.platforms import current_platform
from sglang_omni.utils.gpu_memory import (
    decode_nvml_string,
    format_bytes_gib,
    parse_cuda_visible_devices,
    shutdown_nvml,
    try_import_pynvml,
)

if TYPE_CHECKING:
    from torch._C import _CudaDeviceProperties
else:
    pass


class BackendInfo(TypedDict):
    category: str
    name: str
    distribution: str | None
    version: str | None
    module: str
    installed: bool
    importable: bool
    reason: str | None


class NvmlSystemInfo(TypedDict):
    driver_version: str | None
    cuda_driver_api_version: str | None


class NvmlDeviceInfo(TypedDict):
    physical_index: int
    uuid: str | None
    pci_bus_id: str | None
    name: str | None
    compute_capability: str | None
    total_memory_bytes: int | None
    free_memory_bytes: int | None


class LogicalGpuInfo(TypedDict):
    logical_index: int
    visible_device: int | str
    physical_index: int | None
    uuid: str | None
    pci_bus_id: str | None
    name: str | None
    compute_capability: str | None
    total_memory_bytes: int | None
    free_memory_bytes: int | None


class GpuEnvironmentInfo(NvmlSystemInfo):
    device_type: str
    visible_devices_variable: str
    visible_devices: str | None
    cuda_visible_devices: str | None
    cuda_runtime_version: str | None
    pytorch_version: str | None
    pytorch_accelerator_build_type: str
    pytorch_accelerator_build: str | None
    pytorch_cuda_build: str | None
    cuda_available: bool
    logical_device_count: int


class GpuDiagnosticsReport(TypedDict):
    schema_version: int
    environment: GpuEnvironmentInfo
    gpus: list[LogicalGpuInfo]
    backends: list[BackendInfo]
    warnings: list[str]


VISIBLE_DEVICES_VARIABLES = {
    "musa": "MUSA_VISIBLE_DEVICES",
    "xpu": "ZE_AFFINITY_MASK",
    "npu": "ASCEND_RT_VISIBLE_DEVICES",
}
AMDGPU_DRIVER_VERSION_PATH = Path("/sys/module/amdgpu/version")
ROCM_BACKENDS = (("attention", "aiter", "aiter"),)

_BACKENDS = (
    ("attention", "flash-attn-4", "flash_attn.cute"),
    ("attention", "flashinfer", "flashinfer"),
    ("attention", "triton", "triton"),
    ("attention", "torch-sdpa", "torch.nn.functional"),
    ("gemm", "sgl-deep-gemm", "deep_gemm"),
    ("gemm", "sglang-kernel", "sgl_kernel"),
    ("moe", "quack-kernels", "quack"),
    ("quantization", "torchao", "torchao"),
    (
        "quantization",
        "compressed-tensors",
        "compressed_tensors",
    ),
    ("communication", "nixl", "nixl._api"),
    ("communication", "mooncake", "mooncake.engine"),
)
_IMPORT_PROBE_TIMEOUT_SECONDS = 30.0
_IMPORT_PROBE_CODE = "import importlib, sys; importlib.import_module(sys.argv[1])"


def cuda_version(value: int | None) -> str | None:
    if not value:
        return None
    else:
        pass
    return f"{value // 1000}.{(value % 1000) // 10}"


def normalize_uuid(value: object) -> str | None:
    normalized = str(value or "").strip().lower()
    return normalized.removeprefix("gpu-") or None


def probe_output(*values: str | bytes | None) -> str | None:
    for value in values:
        if value:
            text = (
                value.decode("utf-8", errors="replace")
                if isinstance(value, bytes)
                else value
            ).strip()
            if text:
                return text[-2000:]
            else:
                pass
        else:
            pass
    return None


def module_import_error(module: str) -> str | None:
    try:
        result = subprocess.run(
            [sys.executable, "-c", _IMPORT_PROBE_CODE, module],
            check=False,
            capture_output=True,
            text=True,
            timeout=_IMPORT_PROBE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        detail = probe_output(exc.stderr, exc.stdout)
        reason = f"timed out after {_IMPORT_PROBE_TIMEOUT_SECONDS:g}s"
        return f"{reason}: {detail}" if detail else reason

    if result.returncode == 0:
        return None
    else:
        pass

    reason = (
        f"terminated by signal {-result.returncode}"
        if result.returncode < 0
        else f"exited with code {result.returncode}"
    )
    detail = probe_output(result.stderr, result.stdout)
    return f"{reason}: {detail}" if detail else reason


def distribution_info(module: str) -> tuple[str | None, str | None]:
    package = module.partition(".")[0]
    try:
        distributions = importlib.metadata.packages_distributions().get(package, ())
    except Exception:
        return None, None

    for distribution in sorted(distributions):
        try:
            return distribution, importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            return distribution, None
    return None, None


def backend_inventory() -> list[BackendInfo]:
    backends: list[BackendInfo] = []
    if current_platform.is_rocm():
        include_rocm_backends = True
    elif current_platform.device_type == "cpu":
        loaded_torch = sys.modules.get("torch")
        torch_version = (
            getattr(loaded_torch, "version", None) if loaded_torch is not None else None
        )
        include_rocm_backends = getattr(torch_version, "hip", None) is not None
    else:
        include_rocm_backends = False
    backend_specs = (*ROCM_BACKENDS, *_BACKENDS) if include_rocm_backends else _BACKENDS
    for category, name, module in backend_specs:
        import_error = module_import_error(module)
        distribution, version = distribution_info(module)
        importable = import_error is None
        installed = distribution is not None or importable
        reason = None
        if import_error is not None:
            if distribution is not None:
                reason = (
                    f"Distribution {distribution!r} is installed, but module "
                    f"{module!r} failed to import: {import_error}"
                )
            else:
                reason = f"Module {module!r} failed to import: {import_error}"
        else:
            pass
        backends.append(
            {
                "category": category,
                "name": name,
                "distribution": distribution,
                "version": version,
                "module": module,
                "installed": installed,
                "importable": importable,
                "reason": reason,
            }
        )
    return backends


def cuda_runtime_version() -> str | None:
    try:
        runtime = importlib.import_module("cuda.bindings.runtime")
        status, version = runtime.cudaRuntimeGetVersion()
        return cuda_version(int(version)) if int(status) == 0 else None
    except Exception:
        return None


def nvml_inventory(
    pynvml: ModuleType | None,
) -> tuple[list[NvmlDeviceInfo], NvmlSystemInfo, list[str]]:
    system: NvmlSystemInfo = {
        "driver_version": None,
        "cuda_driver_api_version": None,
    }
    inventory: list[NvmlDeviceInfo] = []
    warnings: list[str] = []
    if pynvml is None:
        return inventory, system, warnings
    else:
        pass

    try:
        pynvml.nvmlInit()
    except Exception as exc:
        return inventory, system, [f"NVML initialization failed: {exc}"]

    try:
        system["driver_version"] = decode_nvml_string(
            pynvml.nvmlSystemGetDriverVersion()
        )
    except Exception as exc:
        warnings.append(f"NVML driver query failed: {exc}")
    try:
        system["cuda_driver_api_version"] = cuda_version(
            int(pynvml.nvmlSystemGetCudaDriverVersion_v2())
        )
    except Exception as exc:
        warnings.append(f"NVML CUDA driver query failed: {exc}")

    try:
        count = int(pynvml.nvmlDeviceGetCount())
    except Exception as exc:
        warnings.append(f"NVML device count query failed: {exc}")
        return inventory, system, warnings

    for physical_index in range(count):
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(physical_index)
        except Exception as exc:
            warnings.append(
                f"NVML device handle query failed for physical_index="
                f"{physical_index}: {exc}"
            )
            continue

        device: NvmlDeviceInfo = {
            "physical_index": physical_index,
            "uuid": None,
            "pci_bus_id": None,
            "name": None,
            "compute_capability": None,
            "total_memory_bytes": None,
            "free_memory_bytes": None,
        }
        try:
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            device["total_memory_bytes"] = int(memory.total)
            device["free_memory_bytes"] = int(memory.free)
        except Exception as exc:
            warnings.append(
                f"NVML memory query failed for physical_index={physical_index}: {exc}"
            )
        try:
            pci = pynvml.nvmlDeviceGetPciInfo(handle)
            device["pci_bus_id"] = decode_nvml_string(pci.busId)
        except Exception as exc:
            warnings.append(
                f"NVML PCI query failed for physical_index={physical_index}: {exc}"
            )
        try:
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            device["compute_capability"] = f"{int(major)}.{int(minor)}"
        except Exception as exc:
            warnings.append(
                f"NVML compute capability query failed for physical_index="
                f"{physical_index}: {exc}"
            )
        try:
            device["uuid"] = decode_nvml_string(pynvml.nvmlDeviceGetUUID(handle))
        except Exception as exc:
            warnings.append(
                f"NVML UUID query failed for physical_index={physical_index}: {exc}"
            )
        try:
            device["name"] = decode_nvml_string(pynvml.nvmlDeviceGetName(handle))
        except Exception as exc:
            warnings.append(
                f"NVML name query failed for physical_index={physical_index}: {exc}"
            )
        inventory.append(device)
    return inventory, system, warnings


def physical_device(
    logical_index: int,
    properties: _CudaDeviceProperties | None,
    visible_devices: list[int | str],
    by_index: dict[int, NvmlDeviceInfo],
    by_uuid: dict[str, NvmlDeviceInfo],
) -> NvmlDeviceInfo | dict[str, None]:
    torch_uuid = normalize_uuid(getattr(properties, "uuid", None))
    if torch_uuid in by_uuid:
        return by_uuid[torch_uuid]
    else:
        pass

    if logical_index < len(visible_devices):
        visible = visible_devices[logical_index]
        if isinstance(visible, int):
            return by_index.get(visible, {})
        else:
            pass
        return by_uuid.get(normalize_uuid(visible), {})
    else:
        pass

    return by_index.get(logical_index, {}) if not visible_devices else {}


def logical_devices(
    torch: ModuleType,
    visible_devices: list[int | str],
    inventory: list[NvmlDeviceInfo],
    warnings: list[str],
) -> list[LogicalGpuInfo]:
    if not torch.cuda.is_available():
        return []
    else:
        pass

    by_index = {device["physical_index"]: device for device in inventory}
    by_uuid = {
        uuid: device
        for device in inventory
        if (uuid := normalize_uuid(device.get("uuid"))) is not None
    }
    devices: list[LogicalGpuInfo] = []
    for logical_index in range(int(torch.cuda.device_count())):
        try:
            properties = torch.cuda.get_device_properties(logical_index)
        except Exception as exc:
            warnings.append(f"PyTorch GPU {logical_index} query failed: {exc}")
            properties = None
        visible_device = (
            visible_devices[logical_index]
            if logical_index < len(visible_devices)
            else logical_index
        )
        physical = physical_device(
            logical_index, properties, visible_devices, by_index, by_uuid
        )
        if (
            isinstance(visible_device, str)
            and visible_device.upper().startswith("MIG-")
            and not physical
        ):
            warnings.append(
                f"CUDA_VISIBLE_DEVICES entry {visible_device!r} is a MIG device; "
                "physical GPU mapping and free memory are unsupported."
            )
        else:
            pass
        torch_cc = (
            f"{properties.major}.{properties.minor}" if properties is not None else None
        )
        devices.append(
            {
                "logical_index": logical_index,
                "visible_device": visible_device,
                "physical_index": physical.get("physical_index"),
                "uuid": physical.get("uuid")
                or str(getattr(properties, "uuid", "") or "")
                or None,
                "pci_bus_id": physical.get("pci_bus_id"),
                "name": physical.get("name") or getattr(properties, "name", None),
                "compute_capability": physical.get("compute_capability") or torch_cc,
                "total_memory_bytes": physical.get("total_memory_bytes")
                or getattr(properties, "total_memory", None),
                "free_memory_bytes": physical.get("free_memory_bytes"),
            }
        )
    return devices


def musa_driver_version(warnings: list[str]) -> str | None:
    """Query the optional MTML driver version and release its library handle."""
    try:
        mtml = importlib.import_module("pymtml")
    except ModuleNotFoundError as exc:
        if exc.name == "pymtml":
            return None
        else:
            raise

    try:
        mtml.mtmlLibraryInit()
    except Exception as exc:
        warnings.append(f"MUSA driver query failed: {exc}")
        return None

    driver_version: str | None = None
    try:
        system = mtml.mtmlLibraryInitSystem()
        driver_version = decode_nvml_string(mtml.mtmlSystemGetDriverVersion(system))
    except Exception as exc:
        warnings.append(f"MUSA driver query failed: {exc}")
    finally:
        try:
            mtml.mtmlLibraryShutDown()
        except Exception as exc:
            warnings.append(f"MUSA driver query cleanup failed: {exc}")
    return driver_version


def accelerator_logical_devices(
    torch: ModuleType,
    device_type: str,
    visible_devices: list[int | str],
    warnings: list[str],
) -> tuple[list[LogicalGpuInfo], str | None]:
    """Enumerate a non-CUDA accelerator through its torch device module.

    Returns the devices and the vendor driver version, which is reported per
    device but pinned host-wide in practice.
    """

    device_module = torch.get_device_module(device_type)
    driver_version = musa_driver_version(warnings) if device_type == "musa" else None
    if not device_module.is_available():
        return [], driver_version
    else:
        pass

    # note (siju): Level Zero admits each masked card once, in ascending order.
    if device_type == "xpu" and all(
        isinstance(entry, int) for entry in visible_devices
    ):
        visible_devices = sorted(set(visible_devices))
    else:
        pass

    devices: list[LogicalGpuInfo] = []
    for logical_index in range(int(device_module.device_count())):
        try:
            properties = device_module.get_device_properties(logical_index)
        except Exception as exc:
            warnings.append(
                f"PyTorch {device_type} {logical_index} query failed: {exc}"
            )
            properties = None
        visible_device = (
            visible_devices[logical_index]
            if logical_index < len(visible_devices)
            else logical_index
        )
        if device_type == "xpu" and properties is not None and driver_version is None:
            driver_version = properties.driver_version
        else:
            pass
        uuid = normalize_uuid(getattr(properties, "uuid", None))
        free_memory_bytes = None
        try:
            free_memory_bytes = device_module.mem_get_info(logical_index)[0]
        except Exception as exc:
            warnings.append(
                f"free memory on {device_type}:{logical_index} is unavailable: {exc}"
            )
        devices.append(
            {
                "logical_index": logical_index,
                "visible_device": visible_device,
                "physical_index": (
                    visible_device if isinstance(visible_device, int) else None
                ),
                "uuid": uuid,
                "pci_bus_id": None,
                "name": getattr(properties, "name", None),
                "compute_capability": None,
                "total_memory_bytes": getattr(properties, "total_memory", None),
                "free_memory_bytes": free_memory_bytes,
            }
        )
    return devices, driver_version


def rocm_visibility_env(
    source_env: Mapping[str, str],
) -> tuple[str, str | None, bool]:
    """Return the active ROCm visibility variable, its raw value, and whether any mask is set."""

    rocr_value = source_env.get("ROCR_VISIBLE_DEVICES")
    hip_value = source_env.get("HIP_VISIBLE_DEVICES")
    cuda_value = source_env.get("CUDA_VISIBLE_DEVICES")

    if hip_value is not None:
        return "HIP_VISIBLE_DEVICES", hip_value, True
    elif cuda_value is not None:
        return "CUDA_VISIBLE_DEVICES", cuda_value, True
    elif rocr_value is not None:
        return "ROCR_VISIBLE_DEVICES", rocr_value, True
    else:
        return "HIP_VISIBLE_DEVICES", None, False


def rocm_runtime_device_count(torch: ModuleType) -> int:
    """Return the HIP runtime device count without relying on PyTorch's AMD SMI env parser."""

    torch_c = getattr(
        torch, "_C", None
    )  # noqa: leading-underscore  # PyTorch upstream C extension module
    get_device_count = getattr(
        torch_c, "_cuda_getDeviceCount", None
    )  # noqa: leading-underscore  # PyTorch upstream C extension runtime count API
    if get_device_count is not None:
        return get_device_count()
    else:
        pass
    if not torch.cuda.is_available():
        return 0
    else:
        pass
    return torch.cuda.device_count()


def rocm_logical_devices(
    torch: ModuleType,
    has_active_mask: bool,
    warnings: list[str],
) -> tuple[list[LogicalGpuInfo], str | None]:
    """Enumerate ROCm GPUs through PyTorch HIP APIs and amdgpu sysfs."""

    driver_version: str | None = None
    try:
        driver_text = AMDGPU_DRIVER_VERSION_PATH.read_text(encoding="utf-8").strip()
        if driver_text:
            driver_version = driver_text
        else:
            pass
    except OSError:
        pass

    device_count = rocm_runtime_device_count(torch)
    if device_count <= 0:
        return [], driver_version
    else:
        pass

    cuda_init = getattr(torch.cuda, "init", None)
    if cuda_init is not None:
        try:
            cuda_init()
        except Exception as exc:
            warnings.append(f"PyTorch ROCm initialization failed: {exc}")
    else:
        pass
    raw_get_device_properties = getattr(
        torch.cuda, "_get_device_properties", None
    )  # noqa: leading-underscore  # PyTorch upstream C++ binding bypassing Python device_count validation

    devices: list[LogicalGpuInfo] = []
    for logical_index in range(device_count):
        try:
            if raw_get_device_properties is not None:
                device_properties = raw_get_device_properties(logical_index)
            else:
                device_properties = torch.cuda.get_device_properties(logical_index)
        except Exception as exc:
            warnings.append(f"PyTorch ROCm GPU {logical_index} query failed: {exc}")
            device_properties = None

        # note (shawnka1zhang): Without host-wide physical inventory (like NVML),
        # masked ROCm processes cannot reliably reconstruct physical ordinals from
        # ROCR/HIP/CUDA strings alone, so report None whenever any mask is active.
        visible_device: int | str = logical_index
        physical_index: int | None = None if has_active_mask else logical_index

        if device_properties is not None:
            device_name: str | None = device_properties.name
            total_memory_bytes: int | None = device_properties.total_memory
            gcn_arch_name = getattr(device_properties, "gcnArchName", None)
            compute_capability = str(gcn_arch_name) if gcn_arch_name else None
            pci_domain_id = getattr(device_properties, "pci_domain_id", None)
            pci_bus_id = getattr(device_properties, "pci_bus_id", None)
            pci_device_id = getattr(device_properties, "pci_device_id", None)
            pci_bus_address = (
                f"{pci_domain_id:04x}:{pci_bus_id:02x}:{pci_device_id:02x}.0"
                if isinstance(pci_domain_id, int)
                and isinstance(pci_bus_id, int)
                and isinstance(pci_device_id, int)
                else None
            )
            device_uuid = normalize_uuid(getattr(device_properties, "uuid", None))
        else:
            device_name = None
            total_memory_bytes = None
            compute_capability = None
            pci_bus_address = None
            device_uuid = None

        free_memory_bytes: int | None = None
        try:
            free_memory_bytes = torch.cuda.mem_get_info(logical_index)[0]
        except Exception as exc:
            warnings.append(
                f"free memory on rocm:{logical_index} is unavailable: {exc}"
            )

        devices.append(
            {
                "logical_index": logical_index,
                "visible_device": visible_device,
                "physical_index": physical_index,
                "uuid": device_uuid,
                "pci_bus_id": pci_bus_address,
                "name": device_name,
                "compute_capability": compute_capability,
                "total_memory_bytes": total_memory_bytes,
                "free_memory_bytes": free_memory_bytes,
            }
        )
    return devices, driver_version


def collect_gpu_diagnostics(
    *,
    env: Mapping[str, str] | None = None,
    torch_module: ModuleType | None = None,
    pynvml_module: ModuleType | None = None,
) -> GpuDiagnosticsReport:
    """Collect diagnostics without loading model configuration or weights."""

    source_env = os.environ if env is None else env
    device_type = current_platform.device_type
    torch = torch_module or importlib.import_module("torch")
    uses_accelerator_device_module = (
        current_platform.is_xpu()
        or current_platform.is_npu()
        or current_platform.is_musa()
    )
    torch_version = torch.version
    # note (shawnka1zhang): SGLang falls back to CPU platform when ROCm masks hide all GPUs, so detect HIP from torch.version.hip as well.
    is_rocm_platform = current_platform.is_rocm() or (
        device_type == "cpu" and getattr(torch_version, "hip", None) is not None
    )
    if is_rocm_platform:
        visible_variable, visible_value, has_active_rocm_mask = rocm_visibility_env(
            source_env
        )
        visible_devices: list[int | str] = []
    else:
        visible_variable = VISIBLE_DEVICES_VARIABLES.get(
            device_type, "CUDA_VISIBLE_DEVICES"
        )
        visible_value = source_env.get(visible_variable)
        visible_devices = parse_cuda_visible_devices(visible_value or "")
        has_active_rocm_mask = False

    if uses_accelerator_device_module:
        warnings: list[str] = []
        devices, driver_version = accelerator_logical_devices(
            torch, device_type, visible_devices, warnings
        )
        system: NvmlSystemInfo = {
            "driver_version": driver_version,
            "cuda_driver_api_version": None,
        }
        detected_cuda_runtime_version = cuda_runtime_version()
    elif is_rocm_platform:
        warnings = []
        devices, driver_version = rocm_logical_devices(
            torch,
            has_active_rocm_mask,
            warnings,
        )
        system = {
            "driver_version": driver_version,
            "cuda_driver_api_version": None,
        }
        detected_cuda_runtime_version = None
    else:
        pynvml = pynvml_module if pynvml_module is not None else try_import_pynvml()
        inventory, system, warnings = nvml_inventory(pynvml)
        try:
            devices = logical_devices(torch, visible_devices, inventory, warnings)
        finally:
            if pynvml is not None:
                shutdown_nvml(pynvml)
            else:
                pass
        detected_cuda_runtime_version = cuda_runtime_version()

    build_device_type = device_type if uses_accelerator_device_module else "cuda"
    if is_rocm_platform:
        build_device_type = "hip"
        accelerator_build = torch_version.hip
    elif current_platform.is_musa():
        accelerator_build = torch_version.musa
    elif build_device_type == "cuda":
        accelerator_build = torch_version.cuda
    else:
        accelerator_build = None
    backends = backend_inventory()
    warnings.extend(
        backend["reason"]
        for backend in backends
        if backend["installed"] and not backend["importable"]
    )
    return {
        "schema_version": 3,
        "environment": {
            "device_type": device_type,
            "visible_devices_variable": visible_variable,
            "visible_devices": visible_value,
            "cuda_visible_devices": source_env.get("CUDA_VISIBLE_DEVICES"),
            **system,
            "cuda_runtime_version": detected_cuda_runtime_version,
            "pytorch_version": getattr(torch, "__version__", None),
            "pytorch_accelerator_build_type": build_device_type,
            "pytorch_accelerator_build": accelerator_build,
            "pytorch_cuda_build": torch_version.cuda,
            "cuda_available": (
                bool(devices) if is_rocm_platform else bool(torch.cuda.is_available())
            ),
            "logical_device_count": len(devices),
        },
        "gpus": devices,
        "backends": backends,
        "warnings": warnings,
    }


def render_gpu_diagnostics(report: GpuDiagnosticsReport) -> str:
    """Render a compact diagnostic summary for terminal output."""

    environment = report["environment"]
    device_type = environment["device_type"]
    build_device_type = environment["pytorch_accelerator_build_type"]
    visible = environment["visible_devices"]
    lines = [
        "SGLang-Omni GPU diagnostics (no model loaded)",
        f"Device type: {device_type}",
        (
            f"{environment['visible_devices_variable']}: "
            f"{visible if visible is not None else '<unset>'}"
        ),
        f"Driver: {environment['driver_version'] or 'unavailable'}",
        (
            "CUDA driver/runtime: "
            f"{environment['cuda_driver_api_version'] or 'unavailable'} / "
            f"{environment['cuda_runtime_version'] or 'unavailable'}"
        ),
        (
            f"PyTorch/{build_device_type.upper()} build: "
            f"{environment['pytorch_version'] or 'unavailable'} / "
            f"{environment['pytorch_accelerator_build'] or 'unavailable'}"
        ),
        "GPUs:",
    ]
    if not report["gpus"]:
        lines.append("  No GPUs are visible to PyTorch.")
    else:
        pass
    for device in report["gpus"]:
        lines.append(
            f"  logical {device['logical_index']} -> physical "
            f"{device['physical_index']} visible={device['visible_device']} "
            f"name={device['name'] or 'unknown'} "
            f"cc={device['compute_capability'] or 'unknown'} "
            f"memory={format_bytes_gib(device['free_memory_bytes'])}/"
            f"{format_bytes_gib(device['total_memory_bytes'])} "
            f"uuid={device['uuid'] or 'unknown'} "
            f"pci={device['pci_bus_id'] or 'unknown'}"
        )

    lines.append("Backends:")
    for backend in report["backends"]:
        status = (
            "available"
            if backend["importable"]
            else (
                "installed, module unavailable"
                if backend["installed"]
                else "not installed"
            )
        )
        lines.append(
            f"  {backend['category']}/{backend['name']}: {status}; "
            f"version={backend['version'] or '-'}"
        )

    if report["warnings"]:
        lines.append("Warnings:")
        lines.extend(f"  {warning}" for warning in report["warnings"])
    else:
        pass
    return "\n".join(lines)
