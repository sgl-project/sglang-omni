# SPDX-License-Identifier: Apache-2.0
"""Resolve the device spec a pipeline stage runs on.

Only the index fallback in resolve_concrete_device and device_guard reach the
accelerator runtime; everything else is string work.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext

import torch

from sglang_omni import platforms


def supports_device_streams(device: torch.device) -> bool:
    """The device types the omni audio paths stage through, which is narrower than
    the ones that have streams: Ascend NPU has them but waits for its own
    measurements."""
    return device.type in {"cuda", "musa", "xpu"}


def has_device_streams(device: torch.device) -> bool:
    """Whether the backend provides streams; each caller chooses whether to use them."""
    return supports_device_streams(device) or device.type == "npu"


def device_guard(device: torch.device) -> AbstractContextManager[None]:
    """Pin the calling thread to device, or do nothing off an accelerator."""
    if has_device_streams(device):
        return torch.get_device_module(device).device(device)
    else:
        return nullcontext()


def with_index(dev_type: str, raw_index: str, index: int | None) -> str:
    if raw_index:
        raise ValueError(
            f"device={f'{dev_type}:{raw_index}'!r} names an index; device can"
            " only name the type"
        )
    else:
        pass
    if dev_type == "cpu" or index is None:
        return dev_type
    else:
        pass
    return f"{dev_type}:{int(index)}"


def resolve_device_spec(device: str | None, index: int | None = None) -> str:
    """Return the concrete device spec for a stage."""
    from sglang_omni.platforms import current_platform

    platform_type = current_platform.device_type

    if device is None:
        return with_index(platform_type, "", index)
    else:
        pass

    dev_type, _, raw_index = str(device).strip().partition(":")
    dev_type = dev_type.lower()
    if dev_type not in ("cpu", platform_type):
        raise ValueError(
            f"device={device!r} names {dev_type!r}, but this host resolved to "
            f"{platform_type!r}. Pass device=None to run on whatever the host "
            f"provides, or 'cpu'/'{platform_type}' explicitly."
        )
    else:
        pass
    return with_index(dev_type, raw_index, index)


def resolve_concrete_device(
    device: str | None, index: int | None = None
) -> torch.device:
    """Resolve device/index to a concrete torch.device with an index.

    Falls back to asking the host which card this process is already on
    when neither the caller nor placement supplied an index, rather than
    assuming 0.
    """
    concrete = torch.device(resolve_device_spec(device, index))
    if concrete.type == "cpu" or concrete.index is not None:
        return concrete
    else:
        pass
    if concrete.type == "mps":
        # note (lennox): Apple exposes one Metal device and torch.mps has no
        # current_device(); see AppleOmniPlatform._validate_device_id.
        return torch.device("mps", 0)
    else:
        pass
    # note (lennox): built from the resolved type directly -- the platform
    # object's get_device is NotImplemented on cpu-only hosts even when a
    # test legitimately pins device_type.
    return torch.device(
        concrete.type, torch.get_device_module(concrete).current_device()
    )


def resolve_native_device_index(device: str | None, gpu_id: int | None) -> int:
    """Return the device index a native SGLang runtime of this stage starts at."""
    concrete_device = resolve_concrete_device(device, gpu_id)
    if concrete_device.index is not None:
        return concrete_device.index
    elif platforms.current_platform.is_cpu():
        # Native picks a rank's CPU bind group by this index, and a stage owns only its own groups.
        return 0
    else:
        raise ValueError(
            "A native SGLang stage requires an indexed accelerator, "
            "or SGLANG_USE_CPU_ENGINE=1 on a CPU host"
        )


__all__ = [
    "device_guard",
    "has_device_streams",
    "resolve_concrete_device",
    "resolve_native_device_index",
    "resolve_device_spec",
    "supports_device_streams",
]
