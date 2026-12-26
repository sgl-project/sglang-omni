# SPDX-License-Identifier: Apache-2.0
"""The two components of a LLaVA-OneVision-2.5 voice session as its graph declares them, with their options and the formats they read and send: one decides when the model looks and speaks, the other speaks."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from sglang_omni.models.llava_onevision2_5.config import (
    LlavaOnevision25SessionPipelineConfig,
)
from sglang_omni.models.llava_onevision2_5.constants import DEFAULT_CONTEXT_LENGTH
from sglang_omni.models.streaming_cascade.base import (
    SPEECH_SAMPLE_RATE_HZ,
    ComponentConfig,
    probe_openai_service,
)
from sglang_omni.models.streaming_cascade.components import COMPONENTS
from sglang_omni.models.streaming_cascade.synthesizers import (
    OpenAISpeechSynthesizerConfig,
)
from sglang_omni.proto.streams import (
    COMMIT,
    IMAGE_FRAME,
    PCM16,
    PCM_F32,
    REPLY_DELIVERED,
    REPLY_SYNTHESIZED,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TEXT_DELTA,
    TRANSCRIPT_FORMAT,
    TURN_DONE,
)

STEP_FORMAT = "frames"
# note (Yanchuan): the modules of the model name these two as well, but importing those loads the engine into a process that only passes text on.
MODEL_EVENT_FORMAT = "llava_onevision.event"
CANCEL_ANSWER_FORMAT = "llava_onevision.cancel_answer"
# note (Yanchuan): the control that the stage of the voice component makes of the end of the audio.
INPUT_ENDED = "input.ended"


class VoiceConfig(ComponentConfig):
    """The model gets a frame every frame_interval_ms, and unless is_proactive it speaks only when it was asked. The pipeline sets the last two options, from the engine and the session options of the model."""

    # note (Yanchuan): there is no option for the instructions, because the model reads them when its session opens and could not follow a later change.
    kind: Literal["llava_onevision_voice"] = "llava_onevision_voice"
    frame_interval_ms: int = Field(default=1000, ge=200, le=10000)
    is_proactive: bool = True
    context_length: int = Field(default=DEFAULT_CONTEXT_LENGTH, gt=0)
    max_answers_per_session: int = Field(
        default=LlavaOnevision25SessionPipelineConfig.model_fields[
            "max_answers_per_session"
        ].default,
        ge=1,
    )


COMPONENTS.register(
    VoiceConfig,
    "sglang_omni.models.llava_onevision2_5.voice.Voice",
    consumes=frozenset(
        {IMAGE_FRAME, PCM16, TRANSCRIPT_FORMAT, SESSION_CONTROL, MODEL_EVENT_FORMAT}
    ),
    produces=frozenset(
        {
            STEP_FORMAT,
            TEXT_DELTA,
            SESSION_CONTROL,
            SESSION_CONTROL_INTERNAL,
            CANCEL_ANSWER_FORMAT,
        }
    ),
    opens_turns=True,
    # note (Yanchuan): the pipeline asks for this route itself and names the node it has to come from.
    optional=frozenset({PCM16}),
    reads_events=frozenset(
        {
            COMMIT,
            REPLY_DELIVERED,
            REPLY_SYNTHESIZED,
            SPEECH_STARTED,
            SPEECH_STOPPED,
            TURN_DONE,
        }
    ),
)


class VoiceSpeakerConfig(OpenAISpeechSynthesizerConfig):
    """The options of openai_speech; only what a failed speech does to the session differs."""

    kind: Literal["llava_onevision_speech"] = "llava_onevision_speech"


COMPONENTS.register(
    VoiceSpeakerConfig,
    "sglang_omni.models.llava_onevision2_5.voice_speaker.VoiceSpeaker",
    consumes=frozenset({TEXT_DELTA, SESSION_CONTROL}),
    produces=frozenset({PCM_F32, SESSION_CONTROL}),
    sample_rate_hz=SPEECH_SAMPLE_RATE_HZ,
    ends_turns=True,
    probe=probe_openai_service,
)
