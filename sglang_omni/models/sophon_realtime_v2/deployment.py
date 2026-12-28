# SPDX-License-Identifier: Apache-2.0
"""/v1/realtime on the Sophon-Realtime v2 pipeline: a full-duplex v2 session per connection."""

from __future__ import annotations

from contextlib import aclosing
from functools import partial
from pathlib import Path

import numpy as np

from sglang_omni.client.client import Client
from sglang_omni.models.sophon_realtime.config import (
    checkpoint_subdirectory,
    vision_subdirectory,
)
from sglang_omni.models.sophon_realtime.talker import VOICE_FILE_SUFFIXES
from sglang_omni.models.sophon_realtime_v2.backend import (
    INPUT_SAMPLE_RATE_HZ,
    Brain,
    ClientBrain,
    Conversation,
)
from sglang_omni.models.sophon_realtime_v2.config import (
    SophonRealtimeV2PipelineConfig,
    SophonV2Options,
)
from sglang_omni.models.sophon_realtime_v2.prompts import SophonV2Prompts
from sglang_omni.models.sophon_realtime_v2.session import (
    SophonV2Session,
    question_language,
    session_capabilities,
)
from sglang_omni.platforms import current_platform
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.utils.checkpoint import resolve_checkpoint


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


async def warm_up(brain: Brain, options: SophonV2Options, timeout_s: float) -> None:
    """A turn question, a clause and a spoken sentence, so the first conversation builds none of their kernels."""
    user = np.zeros(2 * INPUT_SAMPLE_RATE_HZ, dtype=np.float32)
    await brain.turn_probabilities(
        user,
        question_language(options.language, "", options.turn_question_language),
        "",
        options.turn_question_version,
    )
    conversation = Conversation(instructions="", thinker_instructions="", user=user)
    async with aclosing(brain.write(conversation, "", "", 16)) as pieces:
        async for _ in pieces:
            pass
    async with aclosing(
        brain.say("Hello, nice to meet you.", options.voice, options.language)
    ) as speech:
        async for _ in speech:
            pass


def build_realtime_deployment(
    client: Client, config: SophonRealtimeV2PipelineConfig
) -> RealtimeDeployment:
    options = config.duplex
    brain = ClientBrain(client, config.model_path)
    prompts = SophonV2Prompts.load(resolve_checkpoint(config.model_path))
    return RealtimeDeployment(
        session_capabilities(
            options, voices_of(config), bool(vision_subdirectory(config.model_path))
        ),
        lambda: SophonV2Session(brain, options, prompts),
        limits=runtime_limits_for_pipeline(config),
        max_connections=options.max_sessions,
        warmup=partial(warm_up, brain, options) if current_platform.is_xpu() else None,
    )
