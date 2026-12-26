# SPDX-License-Identifier: Apache-2.0
"""/v1/realtime on the Sophon-Realtime speech pipeline: native full duplex."""

from __future__ import annotations

import re
from pathlib import Path

from sglang_omni.client.client import Client
from sglang_omni.models.sophon_realtime.config import (
    SophonRealtimeSpeechPipelineConfig,
    checkpoint_subdirectory,
)
from sglang_omni.models.sophon_realtime.duplex import SophonDuplexAdapter
from sglang_omni.models.sophon_realtime.duplex_backend import ClientBackend
from sglang_omni.models.sophon_realtime.duplex_config import UNIT_MS
from sglang_omni.models.sophon_realtime.session_audio import (
    INPUT_SAMPLE_RATE_HZ,
    SPEECH_SAMPLE_RATE_HZ,
)
from sglang_omni.models.sophon_realtime.talker import VOICE_FILE_SUFFIXES
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.types import Capabilities


def voices_of(voices_dir: Path) -> tuple[str, ...]:
    """The voice names a client may ask for: each file in voices/, without the language suffix of x-vectors kept per language."""
    if voices_dir.is_dir():
        return tuple(
            sorted(
                {
                    re.sub(r"_[a-z]{2}$", "", path.stem)
                    for path in voices_dir.iterdir()
                    if path.suffix in VOICE_FILE_SUFFIXES
                }
            )
        )
    else:
        return ()


def build_realtime_deployment(
    client: Client, config: SophonRealtimeSpeechPipelineConfig
) -> RealtimeDeployment:
    """/v1/realtime on the speech pipeline: a native full-duplex session per connection, every unit judged by the model."""
    options = config.duplex
    backend = ClientBackend(client, config.model_path)
    voices = voices_of(
        Path(checkpoint_subdirectory(config.model_path, "voices_subdir", "voices"))
    )
    return RealtimeDeployment(
        Capabilities(
            interaction="native",
            input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
            output_sample_rate_hz=SPEECH_SAMPLE_RATE_HZ,
            output_modalities=("audio", "text"),
            max_granted_modalities=2,
            native_unit_ms=UNIT_MS,
            tail_policy="pad",
            sampling_parameters=("temperature", "top_p"),
            voices=voices,
            supports_truncate=True,
            supports_cancel=True,
        ),
        lambda: SophonDuplexAdapter(backend, options),
        limits=runtime_limits_for_pipeline(config),
        max_connections=options.max_sessions,
    )
