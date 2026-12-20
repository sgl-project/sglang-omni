# SPDX-License-Identifier: Apache-2.0
"""/v1/realtime on the Sophon-Realtime v2 pipeline: a full-duplex v2 session per connection."""

from __future__ import annotations

from pathlib import Path

from sglang_omni.client.client import Client
from sglang_omni.models.sophon_realtime.config import (
    checkpoint_subdirectory,
    vision_subdirectory,
)
from sglang_omni.models.sophon_realtime.talker import VOICE_FILE_SUFFIXES
from sglang_omni.models.sophon_realtime_v2.backend import (
    INPUT_SAMPLE_RATE_HZ,
    SPEECH_SAMPLE_RATE_HZ,
    ClientBrain,
)
from sglang_omni.models.sophon_realtime_v2.config import (
    ENGINE_OPTION_NAMES,
    SophonRealtimeV2PipelineConfig,
)
from sglang_omni.models.sophon_realtime_v2.prompts import SophonV2Prompts
from sglang_omni.models.sophon_realtime_v2.session import SophonV2Session
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.types import Capabilities
from sglang_omni.utils.checkpoint import resolve_checkpoint

# The turn policy listens in 20 ms frames
UNIT_MS = 20


def voices_of(config: SophonRealtimeV2PipelineConfig) -> tuple[str, ...]:
    """The voices a client may ask for: the talker's built-in speakers and the files in voices/."""
    names = {config.duplex.voice}
    voices = Path(checkpoint_subdirectory(config.model_path, "voices_subdir", "voices"))
    if voices.is_dir():
        names |= {
            path.stem for path in voices.iterdir() if path.suffix in VOICE_FILE_SUFFIXES
        }
    else:
        pass
    return tuple(sorted(names))


def build_realtime_deployment(
    client: Client, config: SophonRealtimeV2PipelineConfig
) -> RealtimeDeployment:
    options = config.duplex
    brain = ClientBrain(client, config.model_path)
    prompts = SophonV2Prompts.load(resolve_checkpoint(config.model_path))
    return RealtimeDeployment(
        Capabilities(
            interaction="native",
            input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
            output_sample_rate_hz=SPEECH_SAMPLE_RATE_HZ,
            output_modalities=("audio", "text"),
            max_granted_modalities=2,
            native_unit_ms=UNIT_MS,
            tail_policy="pad",
            input_modalities=(
                ("audio", "image")
                if vision_subdirectory(config.model_path)
                else ("audio",)
            ),
            voices=voices_of(config),
            supports_instruction_updates=True,
            function_names=tuple(options.tool_names),
            supports_cancel=True,
            engine_options=ENGINE_OPTION_NAMES,
        ),
        lambda: SophonV2Session(brain, options, prompts),
        limits=runtime_limits_for_pipeline(config),
        max_connections=options.max_sessions,
    )
