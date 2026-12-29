# SPDX-License-Identifier: Apache-2.0
"""CPU placement tests for the FlashHead stage (no accelerator required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import sglang_omni.platforms
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkRenderer,
    RendererState,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform

# The CPU image carries diffusers, which the FlashHead VAE is loaded through, from its SGLang base; a manual CPU install that left it out skips this file instead of failing collection.
pytest.importorskip("diffusers")

from sglang_omni.models.flashhead import (  # noqa: E402 - diffusers import gate
    renderer as flashhead_renderer,
)

SPEECH_RATE_HZ = 24000
PROFILE_STAGE_GPU = 1


class DeviceRecordingModel:
    def __init__(self, device: torch.device) -> None:
        self.device = device


class WarmUpRecordingRenderer(ChunkRenderer):
    def __init__(
        self,
        model: DeviceRecordingModel,
        picture: Image.Image,
        geometry: ChunkGeometry,
    ) -> None:
        self.model = model
        self.picture = picture
        self.geometry = geometry
        self.idle_picture = b""
        self.states_received: list[RendererState] = []
        self.states_returned: list[RendererState] = []

    def create_state(self) -> RendererState:
        return RendererState()

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[RendererState, list[bytes]]:
        self.states_received.append(state)
        self.states_returned.append(RendererState())
        return self.states_returned[-1], [b""] * self.geometry.chunk_frames


def test_the_stage_builds_its_model_on_cpu_though_its_profile_pins_a_gpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The bundled profile pins the stage to gpu 1, which a CPU host has no id for, so a factory that kept the index or named an accelerator could not build the model at all."""
    monkeypatch.setattr(sglang_omni.platforms, "current_platform", CPUOmniPlatform())
    monkeypatch.setattr(flashhead_renderer, "FlashHeadModel", DeviceRecordingModel)
    monkeypatch.setattr(
        flashhead_renderer, "FlashHeadRenderer", WarmUpRecordingRenderer
    )
    portrait = tmp_path / "portrait.png"
    Image.new("RGB", (640, 480)).save(portrait)

    scheduler = flashhead_renderer.create_scheduler(
        portrait=str(portrait),
        speech_sample_rate_hz=SPEECH_RATE_HZ,
        max_output_lead_ms=2000.0,
        gpu_id=PROFILE_STAGE_GPU,
    )

    renderer = scheduler.session_hooks.renderer
    assert renderer.model.device == torch.device("cpu")
    assert len(renderer.states_received) == 2
    assert renderer.states_received[1] is renderer.states_returned[0]
