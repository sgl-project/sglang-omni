# SPDX-License-Identifier: Apache-2.0
"""Encoding and reference validation policy for streaming MiniCPM-o speech."""

from __future__ import annotations

from collections.abc import Hashable

from sglang_omni.models.minicpm_o.routing import (
    CODE2WAV_STAGE,
    extract_code2wav_reference_audio,
    validate_speaker_reference_length,
)
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.speech_errors import bad_request
from sglang_omni.serve.speech_service import (
    PreparedSpeechReferences,
    SpeechRequestValidator,
)
from sglang_omni.utils.audio import load_with_torchaudio


def freeze_typed_value(value: object) -> Hashable:
    if isinstance(value, dict):
        return (
            "dict",
            tuple(
                (key, freeze_typed_value(item)) for key, item in sorted(value.items())
            ),
        )
    elif isinstance(value, list):
        return ("list", tuple(freeze_typed_value(item) for item in value))
    elif isinstance(value, tuple):
        return ("tuple", tuple(freeze_typed_value(item) for item in value))
    else:
        return (type(value).__qualname__, value)


class MiniCPMOSpeechValidator(SpeechRequestValidator):
    continuous_stream_speed: bool = True

    def batch_reference_cache_key(self, request: CreateSpeechRequest) -> Hashable:
        base_key = super().batch_reference_cache_key(request)
        code2wav_params = (request.stage_params or {}).get(CODE2WAV_STAGE)
        stage_ref = (
            (
                freeze_typed_value(code2wav_params.get("ref_audio")),
                freeze_typed_value(code2wav_params.get("prompt_wav")),
            )
            if isinstance(code2wav_params, dict)
            else (None, None)
        )
        return (base_key, stage_ref)

    def prepare_reference_fields(
        self, request: CreateSpeechRequest
    ) -> PreparedSpeechReferences:
        prepared = super().prepare_reference_fields(request)
        effective_ref_audio = prepared.request_updates.get(
            "ref_audio", request.ref_audio
        )
        code2wav_params = (request.stage_params or {}).get(CODE2WAV_STAGE)
        has_stage_ref = isinstance(code2wav_params, dict) and (
            code2wav_params.get("ref_audio") is not None
            or code2wav_params.get("prompt_wav") is not None
        )
        try:
            ref_bytes = extract_code2wav_reference_audio(
                {
                    "stage_params": request.stage_params,
                    "ref_audio": effective_ref_audio,
                }
            )
            if ref_bytes is not None:
                audio, sample_rate = load_with_torchaudio(
                    ref_bytes, source_name="speaker reference"
                )
                validate_speaker_reference_length(audio.shape[-1], sample_rate)
            else:
                pass
        except ValueError as exc:
            param = "stage_params" if has_stage_ref else "ref_audio"
            raise bad_request(str(exc), param=param) from exc
        return prepared
