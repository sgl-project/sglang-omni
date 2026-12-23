"""The model servers and other launch options that several parts of a session read."""

from __future__ import annotations

from pathlib import Path

from gateway.config import settings

ROOT = Path(__file__).parents[2]
EXECUTOR_URL = settings.executor_base_url
EXECUTOR_MODEL = settings.executor_model
EXECUTOR_REASONING = settings.executor_reasoning or None
# The screenshot executor can be a different model (for example claude-sonnet-5-5); the text router stays local.
VISION_MODEL = settings.vision_model
VISION_URL = settings.vision_base_url
VISION_REASONING = settings.vision_reasoning or None
ASR_URL = settings.asr_base_url
ASR_MODEL = settings.asr_model
FRONT_WS = settings.front_ws  # empty when the front is off
# Rare names that speech recognition tends to mangle; the executor restores them.
VOCABULARY = settings.vocabulary
