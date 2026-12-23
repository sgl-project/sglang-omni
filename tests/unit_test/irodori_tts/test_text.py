# SPDX-License-Identifier: Apache-2.0
"""Irodori-TTS text normalization keeps control tags and yields the transcript without them."""

from __future__ import annotations

from sglang_omni.models.irodori_tts.text import (
    normalize_text,
    split_text,
    untagged_text,
)


def test_normalization_keeps_tags_and_untagged_text_drops_them() -> None:
    text = normalize_text(
        "[soft breathy giggle]そんなこと、<whisper>誰にも言わないでね</whisper>。"
    )
    assert "[soft breathy giggle]" in text
    assert "<whisper>" in text and "</whisper>" in text
    untagged = untagged_text(text)
    assert untagged is not None
    assert "[" not in untagged and "<" not in untagged
    assert "誰にも言わないでね" in untagged


def test_text_without_tags_has_no_untagged_variant() -> None:
    assert untagged_text(normalize_text("今日はとても良い天気ですね。")) is None


def test_split_text_packs_sentences_and_keeps_quotes_and_scoped_tags_whole() -> None:
    text = "[calm]今日は晴れ。「明日は雨だ!」と彼は言った。<whisper>これは秘密、誰にも言わないで。</whisper>本当に?"
    assert split_text(text, 100) == [text]
    assert split_text(text, 13) == [
        "[calm]今日は晴れ。",
        "「明日は雨だ!」と彼は言った。",
        "<whisper>これは秘密、誰にも言わないで。</whisper>",
        "本当に?",
    ]
    assert split_text("今日は晴れ。今日は晴れ。今日は晴れ。", 10) == [
        "今日は晴れ。今日は晴れ。",
        "今日は晴れ。",
    ]


def test_split_text_falls_back_to_clauses_then_the_limit() -> None:
    assert split_text("あいうえお、かきくけこ、さしすせそ。", 10) == [
        "あいうえお、かきくけこ、",
        "さしすせそ。",
    ]
    assert split_text("あいうえおかきくけこさしすせそ。", 5) == [
        "あいうえお",
        "かきくけこ",
        "さしすせそ。",
    ]
