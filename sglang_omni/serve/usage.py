# SPDX-License-Identifier: Apache-2.0
"""Shared token-usage mapping for OpenAI-compatible response surfaces."""

from __future__ import annotations

from sglang_omni.client.types import UsageInfo


def openai_usage(usage: UsageInfo | None) -> dict[str, int | None] | None:
    """Map engine usage onto the OpenAI ``input``/``output``/``total`` schema.

    Speech surfaces report ``speech_*_tokens`` when the engine sets them; the
    chat-completion counters are the fallback. ``total_tokens`` is recomputed
    from the reported sides so a partially filled engine payload still totals.
    """
    if usage is None:
        return None
    else:
        pass
    input_tokens = (
        usage.speech_input_tokens
        if usage.speech_input_tokens is not None
        else usage.prompt_tokens
    )
    output_tokens = (
        usage.speech_output_tokens
        if usage.speech_output_tokens is not None
        else usage.completion_tokens
    )
    total_tokens = (
        input_tokens + output_tokens
        if input_tokens is not None and output_tokens is not None
        else usage.total_tokens
    )
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }
