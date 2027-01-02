# SPDX-License-Identifier: Apache-2.0
"""Single-stage pipeline for the English and Mandarin voices in Kokoro-82M."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from sglang_omni.config.schema import CustomVoiceConfig, PipelineConfig, StageConfig
from sglang_omni.models.weight_loader import resolve_model_path

PACKAGE = "sglang_omni.models.kokoro"
DEFAULT_VOICE = "af_heart"


def checkpoint_voices(root: Path) -> tuple[str, ...]:
    names = sorted(
        path.stem for path in (root / "voices").glob("[abz][fm]_*.pt") if path.is_file()
    )
    if DEFAULT_VOICE not in names:
        raise FileNotFoundError(f"Kokoro requires voices/{DEFAULT_VOICE}.pt in {root}")
    else:
        return tuple(names)


class KokoroPipelineConfig(PipelineConfig):
    """Kokoro shares one speech model across English and Mandarin frontends."""

    architecture: ClassVar[str] = "KokoroForTextToSpeech"
    requires_model_capabilities: ClassVar[bool] = True
    speech_request_validator_factory: ClassVar[str] = (
        f"{PACKAGE}.request.KokoroSpeechRequestValidator"
    )
    supported_speech_fields: ClassVar[frozenset[str]] = frozenset(
        {
            "model",
            "input",
            "voice",
            "response_format",
            "sample_rate",
            "speed",
            "stream",
            "stream_format",
        }
    )
    stages: list[StageConfig] = [
        StageConfig(
            name="synthesis",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_synthesis_executor",
            gpu=0,
            terminal=True,
        )
    ]

    def resolve_custom_voice_config(self) -> CustomVoiceConfig:
        return CustomVoiceConfig(
            speakers=checkpoint_voices(resolve_model_path(self.model_path)),
            task_type="CustomVoice",
        )


EntryClass = KokoroPipelineConfig
