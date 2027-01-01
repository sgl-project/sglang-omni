# SPDX-License-Identifier: Apache-2.0
"""Check the released tokenizer pair without executing checkpoint model code."""

import os
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from sglang_omni.models.llada3_live.talker.checkpoint import Checkpoint
from sglang_omni.models.llada3_live.talker.token_stream import (
    ordinary_tokenizer,
    speech_tokens,
)


@pytest.fixture(scope="module")
def root() -> Path:
    path = os.getenv("LLADA3_LIVE_MODEL_PATH")
    if not path:
        pytest.skip("Set LLADA3_LIVE_MODEL_PATH to the checkout of the model weights")
    else:
        return Path(path)


@pytest.fixture(scope="module")
def tokenizers(root: Path) -> tuple[Tokenizer, Tokenizer]:
    return Tokenizer.from_file(
        str(root / "thinker" / "tokenizer.json")
    ), ordinary_tokenizer(root / "talker" / "tokenizer.json")


@pytest.mark.parametrize(
    "text",
    [
        "There is no interference,sort of.",
        "请检查这句话的末尾有没有漏字、重复或发音不清。",
        "你好，hello world! 这里有两个  spaces。",
        "嗯嗯嗯，听到了，听到了，听到了。",
        "编号 12345678901234567890 和 https://example.org/a/b?c=1",
        "看这两种水果，🍎和🍊，还有一个咖啡杯☕。",
    ],
)
def test_five_token_input(tokenizers: tuple[Tokenizer, Tokenizer], text: str) -> None:
    thinker, talker = tokenizers
    ids = thinker.encode(text, add_special_tokens=False).ids
    emitted = ""
    fragments = []
    for end in range(5, len(ids) + 5, 5):
        prefix = thinker.decode(ids[:end], skip_special_tokens=False).rstrip("\ufffd")
        assert prefix.startswith(emitted)
        fragments.append(prefix[len(emitted) :])
        emitted = prefix
    assert emitted == text
    speech = [
        token
        for group in speech_tokens(talker, filter(bool, fragments))
        for token in group
    ]
    assert talker.decode(speech) == text
    if text.startswith("There"):
        assert speech == talker.encode(text).ids
    else:
        pass


def test_talker_weight_namespaces(root: Path) -> None:
    checkpoint = Checkpoint(root / "talker")
    for prefix in ("model.", "mtp.", "feedback.", "speech_decoder."):
        assert any(name.startswith(prefix) for name in checkpoint.weights)
