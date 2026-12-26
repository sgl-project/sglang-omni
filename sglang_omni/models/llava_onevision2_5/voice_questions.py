# SPDX-License-Identifier: Apache-2.0
"""What of a transcript a LLaVA-OneVision-2.5 session can take as a question."""

from __future__ import annotations

import json
import logging
import re
from bisect import bisect_right
from itertools import accumulate

logger = logging.getLogger(__name__)

WORDLESS = re.compile(
    r"(?:[\W_]|\b(?:ah+|erm?|h+m+|m+h+m+|mm+|oh+|u+[hm]+)\b|[嗯呃啊哦唔额])*",
    re.IGNORECASE,
)


def read_question(transcript: str, max_bytes: int) -> str | None:
    """The question in a transcript, cut to max_bytes of its JSON text, or None without a word in it."""
    # note (Yanchuan): the model ends a session over a text with one of its reserved tokens, and every one of them starts with this sign.
    question = transcript.replace("<", " ").strip()
    stored_lengths = accumulate(
        len(json.dumps(character, ensure_ascii=False).encode()) - 2
        for character in question
    )
    kept_length = bisect_right(list(stored_lengths), max_bytes)
    if WORDLESS.fullmatch(question):
        return None
    elif kept_length < len(question):
        logger.warning(
            f"A question of {len(question)} characters is cut after {kept_length}, the most the model takes"
        )
        return question[:kept_length]
    else:
        return question
