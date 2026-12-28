"""Read and set the default macOS output volume through CoreAudio."""

from __future__ import annotations

import ctypes
import struct
from functools import lru_cache

COREAUDIO_PATH = "/System/Library/Frameworks/CoreAudio.framework/CoreAudio"
K_AUDIO_OBJECT_SYSTEM_OBJECT = 1
K_AUDIO_OBJECT_UNKNOWN = 0
K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN = 0
K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL = struct.unpack(">I", b"glob")[0]
K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT = struct.unpack(">I", b"outp")[0]
K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE = struct.unpack(">I", b"dOut")[0]
K_AUDIO_HARDWARE_SERVICE_PROPERTY_VIRTUAL_MAIN_VOLUME = struct.unpack(">I", b"vmvc")[0]
K_AUDIO_DEVICE_PROPERTY_MUTE = struct.unpack(">I", b"mute")[0]
NO_ERR = 0


class AudioObjectPropertyAddress(ctypes.Structure):
    _fields_ = [
        ("mSelector", ctypes.c_uint32),
        ("mScope", ctypes.c_uint32),
        ("mElement", ctypes.c_uint32),
    ]


@lru_cache(maxsize=1)
def load_coreaudio() -> ctypes.CDLL:
    library = ctypes.CDLL(COREAUDIO_PATH)
    library.AudioObjectHasProperty.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(AudioObjectPropertyAddress),
    ]
    library.AudioObjectHasProperty.restype = ctypes.c_ubyte
    library.AudioObjectIsPropertySettable.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(AudioObjectPropertyAddress),
        ctypes.POINTER(ctypes.c_ubyte),
    ]
    library.AudioObjectIsPropertySettable.restype = ctypes.c_int32
    library.AudioObjectGetPropertyData.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(AudioObjectPropertyAddress),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
    ]
    library.AudioObjectGetPropertyData.restype = ctypes.c_int32
    library.AudioObjectSetPropertyData.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(AudioObjectPropertyAddress),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    library.AudioObjectSetPropertyData.restype = ctypes.c_int32
    return library


def address(selector: int, scope: int) -> AudioObjectPropertyAddress:
    return AudioObjectPropertyAddress(
        selector, scope, K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN
    )


def default_output_device(library: ctypes.CDLL) -> int:
    prop = address(
        K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
        K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
    )
    device = ctypes.c_uint32(K_AUDIO_OBJECT_UNKNOWN)
    size = ctypes.c_uint32(ctypes.sizeof(device))
    status = library.AudioObjectGetPropertyData(
        K_AUDIO_OBJECT_SYSTEM_OBJECT,
        ctypes.byref(prop),
        0,
        None,
        ctypes.byref(size),
        ctypes.byref(device),
    )
    if status != NO_ERR or device.value == K_AUDIO_OBJECT_UNKNOWN:
        raise RuntimeError(
            f"Could not read the default macOS output device (OSStatus {status})"
        )
    return device.value


def ensure_settable(
    library: ctypes.CDLL, device: int, prop: AudioObjectPropertyAddress, label: str
) -> None:
    if not library.AudioObjectHasProperty(device, ctypes.byref(prop)):
        raise RuntimeError(f"The default macOS output device does not expose {label}")
    settable = ctypes.c_ubyte(0)
    status = library.AudioObjectIsPropertySettable(
        device, ctypes.byref(prop), ctypes.byref(settable)
    )
    if status != NO_ERR or not settable.value:
        raise RuntimeError(f"The default macOS output device does not allow {label}")


def read_scalar(
    library: ctypes.CDLL, device: int, prop: AudioObjectPropertyAddress
) -> float:
    level = ctypes.c_float(0.0)
    size = ctypes.c_uint32(ctypes.sizeof(level))
    status = library.AudioObjectGetPropertyData(
        device,
        ctypes.byref(prop),
        0,
        None,
        ctypes.byref(size),
        ctypes.byref(level),
    )
    if status != NO_ERR:
        raise RuntimeError(f"Could not read macOS output volume (OSStatus {status})")
    return float(level.value)


def write_scalar(
    library: ctypes.CDLL, device: int, prop: AudioObjectPropertyAddress, scalar: float
) -> None:
    level = ctypes.c_float(scalar)
    status = library.AudioObjectSetPropertyData(
        device,
        ctypes.byref(prop),
        0,
        None,
        ctypes.sizeof(level),
        ctypes.byref(level),
    )
    if status != NO_ERR:
        raise RuntimeError(f"Could not set macOS output volume (OSStatus {status})")


def read_mute(
    library: ctypes.CDLL, device: int, prop: AudioObjectPropertyAddress
) -> bool:
    muted = ctypes.c_uint32(0)
    size = ctypes.c_uint32(ctypes.sizeof(muted))
    status = library.AudioObjectGetPropertyData(
        device,
        ctypes.byref(prop),
        0,
        None,
        ctypes.byref(size),
        ctypes.byref(muted),
    )
    if status != NO_ERR:
        raise RuntimeError(f"Could not read macOS system mute (OSStatus {status})")
    return bool(muted.value)


def write_mute(
    library: ctypes.CDLL, device: int, prop: AudioObjectPropertyAddress, muted: bool
) -> None:
    flag = ctypes.c_uint32(1 if muted else 0)
    status = library.AudioObjectSetPropertyData(
        device,
        ctypes.byref(prop),
        0,
        None,
        ctypes.sizeof(flag),
        ctypes.byref(flag),
    )
    if status != NO_ERR:
        raise RuntimeError(f"Could not set macOS system mute (OSStatus {status})")


def read_settings() -> tuple[int, bool]:
    """Read the default macOS output volume percentage and mute state."""
    library = load_coreaudio()
    device = default_output_device(library)
    volume_prop = address(
        K_AUDIO_HARDWARE_SERVICE_PROPERTY_VIRTUAL_MAIN_VOLUME,
        K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
    )
    mute_prop = address(
        K_AUDIO_DEVICE_PROPERTY_MUTE,
        K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
    )
    if not library.AudioObjectHasProperty(device, ctypes.byref(volume_prop)):
        raise RuntimeError("The default macOS output device does not expose volume")
    if not library.AudioObjectHasProperty(device, ctypes.byref(mute_prop)):
        raise RuntimeError("The default macOS output device does not expose mute")
    return (
        round(read_scalar(library, device, volume_prop) * 100),
        read_mute(library, device, mute_prop),
    )


def set_muted(muted: bool) -> bool:
    """Set the default macOS output mute state and return its readback."""
    library = load_coreaudio()
    device = default_output_device(library)
    mute_prop = address(
        K_AUDIO_DEVICE_PROPERTY_MUTE,
        K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
    )
    ensure_settable(library, device, mute_prop, "mute")
    current = read_mute(library, device, mute_prop)
    if current == muted:
        return current
    write_mute(library, device, mute_prop, muted)
    return read_mute(library, device, mute_prop)


def set_volume(percent: int, *, relative: bool = False) -> int:
    """Set or adjust the default macOS output volume and return its reported level."""
    minimum_percent = -100 if relative else 0
    if not minimum_percent <= percent <= 100:
        raise ValueError(
            f"System volume amount must be between {minimum_percent} and 100"
        )
    library = load_coreaudio()
    device = default_output_device(library)
    volume_prop = address(
        K_AUDIO_HARDWARE_SERVICE_PROPERTY_VIRTUAL_MAIN_VOLUME,
        K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
    )
    ensure_settable(library, device, volume_prop, "volume")
    if relative:
        current_percent = round(read_scalar(library, device, volume_prop) * 100)
        percent = min(100, max(0, current_percent + percent))
        if percent == current_percent:
            return current_percent
    write_scalar(library, device, volume_prop, percent / 100)
    return round(read_scalar(library, device, volume_prop) * 100)
