"""Read and set the default Windows output volume through Core Audio."""

from ctypes import POINTER, c_float, c_int, c_void_p
from ctypes.wintypes import DWORD, UINT

import comtypes
from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

MMDEVICE_ENUMERATOR = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
RENDER = 0
CONSOLE = 0


class IAudioEndpointVolume(IUnknown):
    _iid_ = GUID("{5CDF2C82-841E-4546-9722-0CF74078229A}")
    _methods_ = [
        COMMETHOD(
            [], HRESULT, "RegisterControlChangeNotify", ([], c_void_p, "callback")
        ),
        COMMETHOD(
            [], HRESULT, "UnregisterControlChangeNotify", ([], c_void_p, "callback")
        ),
        COMMETHOD([], HRESULT, "GetChannelCount", (["out"], POINTER(UINT), "count")),
        COMMETHOD(
            [],
            HRESULT,
            "SetMasterVolumeLevel",
            ([], c_float, "decibels"),
            ([], POINTER(GUID), "context"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "SetMasterVolumeLevelScalar",
            ([], c_float, "level"),
            ([], POINTER(GUID), "context"),
        ),
        COMMETHOD(
            [], HRESULT, "GetMasterVolumeLevel", (["out"], POINTER(c_float), "decibels")
        ),
        COMMETHOD(
            [],
            HRESULT,
            "GetMasterVolumeLevelScalar",
            (["out"], POINTER(c_float), "level"),
        ),
    ]


class IMMDevice(IUnknown):
    _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
    _methods_ = [
        COMMETHOD(
            [],
            HRESULT,
            "Activate",
            ([], POINTER(GUID), "interface_id"),
            ([], DWORD, "class_context"),
            ([], c_void_p, "activation_parameters"),
            (["out"], POINTER(POINTER(IAudioEndpointVolume)), "interface"),
        ),
    ]


class IMMDeviceEnumerator(IUnknown):
    _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
    _methods_ = [
        COMMETHOD(
            [],
            HRESULT,
            "EnumAudioEndpoints",
            ([], c_int, "flow"),
            ([], DWORD, "state_mask"),
            (["out"], POINTER(POINTER(IUnknown)), "devices"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "GetDefaultAudioEndpoint",
            ([], c_int, "flow"),
            ([], c_int, "role"),
            (["out"], POINTER(POINTER(IMMDevice)), "device"),
        ),
    ]


def set_volume(percent: int, *, relative: bool = False) -> int:
    """Set or adjust the default playback endpoint and return its reported level."""
    minimum_percent = -100 if relative else 0
    if not minimum_percent <= percent <= 100:
        raise ValueError(
            f"System volume amount must be between {minimum_percent} and 100"
        )
    else:
        enumerator = comtypes.CoCreateInstance(MMDEVICE_ENUMERATOR, IMMDeviceEnumerator)
        device = enumerator.GetDefaultAudioEndpoint(RENDER, CONSOLE)
        endpoint = device.Activate(
            IAudioEndpointVolume._iid_, comtypes.CLSCTX_ALL, None
        )
        if relative:
            current_percent = round(endpoint.GetMasterVolumeLevelScalar() * 100)
            percent = min(100, max(0, current_percent + percent))
            if percent == current_percent:
                return current_percent
            else:
                pass
        else:
            pass
        endpoint.SetMasterVolumeLevelScalar(percent / 100, None)
        return round(endpoint.GetMasterVolumeLevelScalar() * 100)
