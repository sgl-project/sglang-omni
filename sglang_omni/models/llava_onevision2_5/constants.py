# SPDX-License-Identifier: Apache-2.0
"""What the pipeline configurations and every stage of LLaVA-OneVision-2.5 agree on, without importing a stage or a library."""

from __future__ import annotations

from dataclasses import dataclass

ARCHITECTURE = "LlavaOnevision2_5ForConditionalGeneration"
DEFAULT_CONTEXT_LENGTH = 32768
PREPROCESSING_STAGE = "preprocessing"
VISION_ENCODER_STAGE = "vision_encoder"
THINKER_STAGE = "thinker"
DECODE_STAGE = "decode"
INVALID_REQUEST_PREFIX = "Invalid LLaVA-OneVision-2.5 request:"


def engine_input_limit(context_length: int) -> int:
    """The longest prompt the engine accepts in a context of this length."""
    # note (Yanchuan): the scheduler keeps one position back from the context and one more for the prompt, and SGLang refuses a prompt that reaches what is left.
    return context_length - 3


@dataclass(kw_only=True)
class ResolvedInputLimit:
    """The longest prompt that the engine of one pipeline really accepts, once it is built. Its preprocessing holds the same object if both share a process, and a copy that stays empty if not."""

    token_count: int | None = None
