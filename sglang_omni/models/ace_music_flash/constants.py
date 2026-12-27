# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checkpoint token ranges, stage limits, and sampling defaults."""

MODEL_ARCHITECTURE = "AceMusicFlashForConditionalGeneration"

MUSIC_TOKEN_RATE_HZ = 25
MUSIC_TOKEN_VOCAB_SIZE = 32_768
EOS_TOKEN_ID = 248_044
THINK_START_TOKEN_ID = 248_068
THINK_END_TOKEN_ID = 248_069
MUSIC_TOKEN_START = 248_077
MUSIC_TOKEN_END = MUSIC_TOKEN_START + MUSIC_TOKEN_VOCAB_SIZE - 1

MAX_DURATION_SECONDS = 600
MAX_CODE_NEW_TOKENS = MAX_DURATION_SECONDS * MUSIC_TOKEN_RATE_HZ
MAX_MODEL_OUTPUT_TOKENS = 24_576
MAX_PROMPT_CHARS = 4_096

STAGE_TOKEN_LIMITS: dict[str, int] = {"plan": 1024, "abc": 8192}

SAMPLING_DEFAULTS: dict[str, dict[str, float | int]] = {
    "plan": {
        "temperature": 1.0,
        "top_k": 30,
        "top_p": 0.9,
        "penalty": 1.0,
        "window": 0,
    },
    "abc": {
        "temperature": 0.7,
        "top_k": 30,
        "top_p": 0.9,
        "penalty": 1.005,
        "window": 100,
    },
    "music": {
        "temperature": 1.0,
        "top_k": 100,
        "top_p": 0.95,
        "penalty": 1.2,
        "window": 50,
    },
}
