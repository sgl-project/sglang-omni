# SPDX-License-Identifier: Apache-2.0
"""Stream priorities per platform and the MiniCPM-o duplex decode stream that uses them."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

import sglang_omni.platforms as platforms
from sglang_omni.models.minicpm_o import native_stages
from sglang_omni.models.minicpm_o.components import code2wav
from sglang_omni.models.minicpm_o.components.tts_runtime import MiniCPMOVocoderRuntime
from sglang_omni.models.minicpm_o.config import CODE2WAV_DECODE_STREAM_PRIORITY
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.npu import NPUOmniPlatform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform


class RecordedStream:
    def __init__(
        self, device: torch.device | int | None = None, priority: int = 0
    ) -> None:
        self.device = device
        self.priority = priority

    def wait_stream(self, stream: RecordedStream) -> None:
        pass


def current_recorded_stream(
    device: torch.device | int | None = None,
) -> RecordedStream:
    return RecordedStream(device)


class UnwarmedVocoderRuntime(MiniCPMOVocoderRuntime):
    def warm_up(self, reference_audio: bytes, *, chunk_graph_max_streams: int) -> None:
        pass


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


@pytest.mark.parametrize(
    ("platform", "stream_priority"),
    [
        (XPUOmniPlatform(), 0),
        (CUDAOmniPlatform(), CODE2WAV_DECODE_STREAM_PRIORITY),
    ],
    ids=["xpu", "cuda"],
)
def test_duplex_speech_decode_stream_uses_the_platform_priority(
    platform: OmniPlatform,
    stream_priority: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "assets" / "token2wav").mkdir(parents=True)
    reference_audio_path = tmp_path / "reference.wav"
    reference_audio_path.write_bytes(b"reference")
    device_module = torch.get_device_module(platform.device_type)
    token2wav = MagicMock()
    token2wav.device = torch.device(platform.device_type, 0)
    monkeypatch.setattr(platforms, "current_platform", platform)
    monkeypatch.setattr(code2wav, "current_platform", platform)
    monkeypatch.setattr(code2wav, "Token2Wav", MagicMock(return_value=token2wav))
    monkeypatch.setattr(device_module, "Stream", RecordedStream)
    monkeypatch.setattr(device_module, "current_stream", current_recorded_stream)
    monkeypatch.setattr(device_module, "device", lambda device: nullcontext())
    monkeypatch.setattr(native_stages, "MiniCPMOVocoderRuntime", UnwarmedVocoderRuntime)

    scheduler = native_stages.create_speech_scheduler(
        str(tmp_path),
        gpu_id=0,
        reference_audio=str(reference_audio_path),
        batch_sessions=False,
    )
    codec = scheduler.session_hooks.runtime.code2wav
    try:
        assert codec.decode_stream.priority == stream_priority
    finally:
        codec.close_reference_pool()
