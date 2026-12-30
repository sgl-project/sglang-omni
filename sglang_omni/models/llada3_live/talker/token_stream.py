# SPDX-License-Identifier: Apache-2.0
"""Incremental ordinary BPE for streamed Talker input."""

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from tokenizers import Tokenizer


def ordinary_tokenizer(path: Path) -> Tokenizer:
    # note (SolarisAdams): A literal ChatML marker in speech must never become a codec control ID.
    spec = json.loads(path.read_text())
    spec.update(
        added_tokens=[],
        normalizer=None,
        post_processor=None,
        truncation=None,
        padding=None,
    )
    return Tokenizer.from_str(json.dumps(spec))


def speech_tokens(
    tokenizer: Tokenizer, fragments: Iterable[str]
) -> Iterator[list[int]]:
    """Start immediately, keep a mergeable suffix and flush it on idle or end."""
    pending = ""
    started = False
    for fragment in fragments:
        pending += fragment.replace("#3", "，").replace("#4", "。")
        if not pending:
            continue
        else:
            ids = tokenizer.encode(pending, add_special_tokens=False).ids
        if tokenizer.decode(ids) != pending:
            raise ValueError("Talker tokenizer changed the speech text")
        else:
            end = len(ids) - 1 if fragment else len(ids)
        # note (SolarisAdams): A character can span several byte tokens. Commit only complete characters.
        while end and not pending.startswith(tokenizer.decode(ids[:end])):
            end -= 1
        if not end and not started:
            end = len(ids)
        elif not end:
            continue
        else:
            pass
        prefix = ids[:end]
        pending = pending[len(tokenizer.decode(prefix)) :]
        started = True
        yield prefix
    if pending:
        yield tokenizer.encode(pending, add_special_tokens=False).ids
    else:
        pass
