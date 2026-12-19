# SPDX-License-Identifier: Apache-2.0
"""Spoken text normalization, Unigram splitting and checkpoint budgets."""

import json
import logging
from pathlib import Path
from shutil import copyfile

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from sglang_omni.models.irodori_tts.checkpoint import read_header
from sglang_omni.models.irodori_tts.text import (
    RareTokenSplitter,
    SpeechTokenizer,
    normalize_text,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("「『日😊！？』」", "日😊!?"),
        ("「日」「本」", "「日」「本」"),
        ("「「日」", "「「日」"),
        ("（Ａ　Ｂ〜………。）", "ABー……。"),
        (r"日[n]\[n\]―♥●…", "日♡○…"),
    ],
)
def test_normalization(text: str, expected: str) -> None:
    assert normalize_text(text) == expected


@pytest.fixture(scope="module")
def tokenizer(snapshot: Path) -> SpeechTokenizer:
    config, _ = read_header(snapshot)
    return SpeechTokenizer(
        snapshot / "tokenizer", config.max_text_len, config.max_caption_len
    )


def test_split_only_spoken_tokens(tokenizer: SpeechTokenizer) -> None:
    """At the score threshold, split four characters but retain three and exceptions."""
    assert tokenizer.encode("「浦和レッズ😊」", " 浦和レッズ ") == (
        [1, 10, 11, 12, 7],
        [1, 9],
    )
    assert tokenizer.encode("日本語学", "日本語学") == ([1, 22, 24], [1, 23])
    assert tokenizer.encode("心筋梗塞ありがとう", " ") == ([1, 16, 19], [])


def test_forced_split_with_missing_piece(tokenizer: SpeechTokenizer) -> None:
    """The vocabulary has セブン and イレブン but only individual characters for 市場."""
    assert tokenizer.encode("セブンイレブン楽天市場", "") == (
        [1, 14, 15, 26, 27, 28],
        [],
    )


def test_budgets_after_splitting_and_bos(
    tokenizer: SpeechTokenizer, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        assert tokenizer.encode("日" * 7, "語" * 4) == ([1] + [4] * 7, [1] + [6] * 4)
    assert "Token indices sequence length is longer" not in caplog.text
    with pytest.raises(ValueError, match="input exceeds the 8-token.*9 tokens"):
        tokenizer.encode("浦和レッズ" + "日" * 5, "")
    with pytest.raises(ValueError, match="instructions exceed the 5-token.*6 tokens"):
        tokenizer.encode("日", "語" * 5)


def test_incompatible_tokenizers(snapshot: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires a Unigram tokenizer"):
        RareTokenSplitter(Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")))
    source = snapshot / "tokenizer"
    copyfile(source / "tokenizer.json", tmp_path / "tokenizer.json")
    config = json.loads((source / "tokenizer_config.json").read_text())
    config["bos_token"] = None
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="bos_token_id"):
        SpeechTokenizer(tmp_path, 8, 5)
