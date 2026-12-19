# SPDX-License-Identifier: Apache-2.0
"""Validate speech options before dispatch."""

from pydantic import ValidationError

from sglang_omni.models.irodori_tts.config import (
    MAX_SEED_EXCLUSIVE,
    GenerationFactoryArgs,
    StageOptions,
)
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.speech_errors import bad_request
from sglang_omni.serve.speech_service import (
    SpeechRequestUpdates,
    SpeechRequestValidator,
)


class SpeechValidator(SpeechRequestValidator):
    def prepare_generation_updates(
        self, request: CreateSpeechRequest
    ) -> SpeechRequestUpdates:
        if request.stream or request.stream_format == "sse":
            raise bad_request("Irodori-TTS produces whole utterances", param="stream")
        elif request.voice != "default":
            raise bad_request(
                "Use default voice with optional reference audio or instructions",
                param="voice",
            )
        elif request.seed is not None and request.seed >= MAX_SEED_EXCLUSIVE:
            raise bad_request("seed exceeds the generator range", param="seed")
        else:
            pass
        for index, reference in enumerate(request.references or []):
            if reference.text is not None:
                raise bad_request(
                    "Only audio references are supported",
                    param=f"references.{index}.text",
                )
            elif reference.vq_codes is not None:
                raise bad_request(
                    "Only audio references are supported",
                    param=f"references.{index}.vq_codes",
                )
            elif reference.speaker_embedding is not None:
                raise bad_request(
                    "Only audio references are supported",
                    param=f"references.{index}.speaker_embedding",
                )
            else:
                pass
            if reference.data is not None:
                selected_audio: str | None = reference.data
            elif reference.audio_path is not None:
                selected_audio = reference.audio_path
            elif reference.ref_audio is not None:
                selected_audio = reference.ref_audio
            else:
                selected_audio = reference.audio
            if not selected_audio:
                raise bad_request(
                    "Reference entry must provide audio",
                    param=f"references.{index}",
                )
            else:
                pass
        max_num_steps = self.max_speech_generation_steps
        if max_num_steps is None:
            max_num_steps = GenerationFactoryArgs().max_num_steps
        else:
            pass
        try:
            options = StageOptions.model_validate(request.stage_params or {})
            options.generation.validate_step_budget(max_num_steps)
        except ValidationError as exc:
            error = exc.errors()[0]
            field_path = ".".join(map(str, ("stage_params", *error["loc"])))
            raise bad_request(error["msg"], param=field_path) from exc
        except ValueError as exc:
            raise bad_request(
                str(exc), param="stage_params.generation.num_steps"
            ) from exc
        return super().prepare_generation_updates(request)
