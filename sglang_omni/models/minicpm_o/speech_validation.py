# SPDX-License-Identifier: Apache-2.0
"""Encoding policy for streaming MiniCPM-o speech."""

from sglang_omni.serve.speech_service import SpeechRequestValidator


class MiniCPMOSpeechValidator(SpeechRequestValidator):
    continuous_stream_speed: bool = True
