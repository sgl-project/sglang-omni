# SPDX-License-Identifier: Apache-2.0
"""Compare the speech stage with Kokoro on a local CPU checkpoint."""

import os
from pathlib import Path

import pytest
import torch

from sglang_omni.models.kokoro.stages import create_synthesis_executor
from sglang_omni.proto.request import OmniRequest, StagePayload


@pytest.mark.skipif(
    not os.getenv("KOKORO_MODEL_PATH"),
    reason="Set KOKORO_MODEL_PATH to a local Kokoro-82M checkpoint",
)
@torch.inference_mode()
def test_kokoro_segment_parity() -> None:
    kokoro = pytest.importorskip("kokoro")
    root = Path(os.environ["KOKORO_MODEL_PATH"])
    assert root.is_dir()
    stage = create_synthesis_executor(str(root), device="cpu")
    repository = "hexgrad/Kokoro-82M"
    model = kokoro.KModel(
        repo_id=repository,
        config=str(root / "config.json"),
        model=str(root / "kokoro-v1_0.pth"),
    ).eval()
    cases = [
        ("af_heart", "Welcome aboard.\nThis is the last stop.", 1.0),
        ("zf_xiaobei", "\u4f60\u597d\uff0c\u4e16\u754c\u3002", 1.25),
    ]
    for voice, text, speed in cases:
        reference = kokoro.KPipeline(
            lang_code=voice[0], model=model, repo_id=repository
        )
        request = OmniRequest(
            inputs=text,
            params={"stream": True},
            metadata={"tts_params": {"voice": voice, "speed": speed}},
        )
        # note (Haoyang Ping): The vocoder samples random phases and noise even in evaluation mode.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            expected = [
                part.audio
                for part in reference(
                    text, voice=str(root / "voices" / f"{voice}.pt"), speed=speed
                )
            ]
            torch.random.default_generator.manual_seed(42)
            stage.synthesize(StagePayload(voice, request, {}))
        assert expected
        for samples in expected:
            message = stage.outbox.get_nowait()
            assert message.data["sample_rate"] == 24000
            assert message.data["audio_waveform"] == samples.numpy().tobytes()
        assert stage.outbox.empty()
