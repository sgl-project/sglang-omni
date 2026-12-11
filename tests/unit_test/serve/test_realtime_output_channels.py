# SPDX-License-Identifier: Apache-2.0
"""A deployment with stereo output audio says so in its grant; a format without channels is mono."""

from sglang_omni.serve.realtime.types import Capabilities


def test_stereo_output_audio_is_granted_with_its_channel_count() -> None:
    stereo = Capabilities(output_sample_rate_hz=32000, output_audio_channels=2)
    assert stereo.to_granted_capabilities()["output_audio_format"] == {
        "type": "audio/pcm",
        "rate": 32000,
        "channels": 2,
    }
    assert Capabilities().to_granted_capabilities()["output_audio_format"] == {
        "type": "audio/pcm",
        "rate": 16000,
    }
