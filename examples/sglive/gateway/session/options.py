"""The model servers and other launch options that several parts of a session read."""

from __future__ import annotations

from pathlib import Path

from gateway import config
from gateway.config import settings
from gateway.executor.requests import RequestOptions

ROOT = Path(__file__).parents[2]
REPLY_SECONDS = settings.reply_seconds
EXECUTOR_URL = settings.executor_base_url
EXECUTOR_MODEL = settings.executor_model
EXECUTOR_REASONING = settings.executor_reasoning or None
DECISION_URL = settings.decision_base_url or EXECUTOR_URL
DECISION_MODEL = settings.decision_model or EXECUTOR_MODEL
independent_target = (DECISION_URL, DECISION_MODEL) != (EXECUTOR_URL, EXECUTOR_MODEL)
DECISION_REASONING = (
    settings.decision_reasoning
    if settings.decision_reasoning is not None
    else None if independent_target else EXECUTOR_REASONING
)
DECISION_REQUEST_OPTIONS = (
    RequestOptions(
        "EXECUTOR_API_KEY" if DECISION_URL == EXECUTOR_URL else "DECISION_API_KEY",
        config.decision_request_shape,
        native_reasoning_defaults=independent_target,
    )
    if independent_target or config.decision_request_shape is not None
    else None
)
# The screenshot executor can be a different model (for example claude-sonnet-5-5); the text router stays local.
# note (luojiaxuan): in tick style every request goes to the tick policy's server.
if settings.executor_style == "tick":
    VISION_MODEL, VISION_URL = settings.tick_model, settings.tick_base_url
else:
    VISION_MODEL, VISION_URL = settings.vision_model, settings.vision_base_url
VISION_REASONING = settings.vision_reasoning or None
ASR_URL = settings.asr_base_url
ASR_MODEL = settings.asr_model
TTS_BASE_URL = settings.tts_base_url  # empty when voice replies are off
TTS_MODEL = settings.tts_model
TTS_VOICE = settings.tts_voice
TTS_REF_AUDIO = settings.tts_ref_audio
TTS_REF_TEXT = settings.tts_ref_text
FRONT_WS = settings.front_ws  # empty when the front is off
# Rare names that speech recognition tends to mangle; the executor restores them.
VOCABULARY = settings.vocabulary
