# SPDX-License-Identifier: Apache-2.0
"""Request text preparation and the asset-backed frontend against recorded expected outputs."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
import torch

from sglang_omni.models.gpt_sovits.frontend.english import CMU_DICTIONARY_FILE
from sglang_omni.models.gpt_sovits.frontend.g2pw import G2PWPredictor
from sglang_omni.models.gpt_sovits.frontend.language_split import SpanLanguage
from sglang_omni.models.gpt_sovits.frontend.symbols import SYMBOLS
from sglang_omni.models.gpt_sovits.frontend.text_frontend import (
    FrontendLanguage,
    TextFrontend,
    split_sentences,
)
from sglang_omni.models.gpt_sovits.frontend.tone_sandhi import (
    TaggedWord,
    merge_for_tone_sandhi,
)

# note (XXXXRT666): language, normalized text, phone symbols, word-to-phone counts.
SegmentOutput = tuple[SpanLanguage, str, list[str], list[int] | None]

MIXED_TEXT = "这个API的latency大约是200毫秒，throughput可以达到每秒1000个requests。"
MIXED_TEXT_SEGMENTS: list[SegmentOutput] = [
    ("zh", "这个", ["zh", "e4", "g", "e5"], [2, 2]),
    ("en", "A P I", ["EY1", "P", "IY1", "AY1"], None),
    ("zh", "的", ["d", "e5"], [2]),
    ("en", "latency", ["L", "EY1", "T", "AH0", "N", "S", "IY0"], None),
    (
        "zh",
        "大约是二百毫秒,",
        ["d", "a4", "y", "ve1", "sh", "ir4", "EE", "er4"]
        + ["b", "ai3", "h", "ao2", "m", "iao3", ","],
        [2, 2, 2, 2, 2, 2, 2, 1],
    ),
    ("en", "throughput", ["TH", "R", "UW1", "P", "UH2", "T"], None),
    (
        "zh",
        "可以达到每秒一千个",
        ["k", "e2", "y", "i3", "d", "a2", "d", "ao4", "m"]
        + ["ei2", "m", "iao3", "y", "i4", "q", "ian1", "g", "e5"],
        [2, 2, 2, 2, 2, 2, 2, 2, 2],
    ),
    ("en", "requests.", ["R", "IH0", "K", "W", "EH1", "S", "T", "S", "."], None),
]


@pytest.mark.parametrize(
    "text,language,expected",
    [
        ("你好", "zh", "。你好。"),
        ("Hi there", "en", "Hi there."),
        ("今天天气很好，我们去散步吧", "zh", "今天天气很好，我们去散步吧。"),
        ("Wait!!! What?? Really...", "en", "Wait! What? Really."),
        ("真的吗？？？太好了！！", "zh", "。真的吗？？？太好了！！"),
        ("第一行很长的句子\n\n\n第二行", "zh", "第一行很长的句子。 第二行。"),
        ("一\n二\n三\n四\n五\n六", "zh", "。一。 二。 三。 四。 五。 六。"),
        ("，你好", "zh", "，你好。"),
        ("Hello world", "zh", "Hello world。"),
    ],
)
def test_target_text_is_cleaned_into_one_segment(
    text: str, language: FrontendLanguage, expected: str
) -> None:
    """Line breaks used to be dropped, joining short lines into one clause without a pause."""
    assert TextFrontend.prepare_target_text(text, language) == expected


@pytest.mark.parametrize(
    "text,message",
    [
        ("", "empty"),
        ("\n\n", "empty"),
        ("。。。", "nothing to speak"),
        ("你" * 510, "longer than 510"),
    ],
)
def test_target_text_without_speech_or_over_the_limit_is_rejected(
    text: str, message: str
) -> None:
    """Text with nothing to speak would synthesize silence, and longer text would overflow the Chinese BERT."""
    with pytest.raises(ValueError, match=message):
        TextFrontend.prepare_target_text(text, "zh")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("你好", "你好。"),
        ("你好！", "你好！"),
        ("\n你好\n", "你好。"),
        ("好的…", "好的…"),
    ],
)
def test_prompt_text_is_closed_with_a_full_stop(text: str, expected: str) -> None:
    assert TextFrontend.prepare_prompt_text(text) == expected


def test_an_empty_prompt_is_rejected() -> None:
    with pytest.raises(ValueError, match="Prompt text is empty"):
        TextFrontend.prepare_prompt_text("\n")


@pytest.fixture(scope="module")
def g2pw_inputs() -> list[list[str]]:
    return []


@pytest.fixture(scope="module")
def text_frontend(g2pw_inputs: list[list[str]]) -> TextFrontend:
    """A CPU frontend on the converted checkpoint in GPT_SOVITS_CHECKPOINT_DIR; skipped when absent."""
    configured_directory = os.environ.get("GPT_SOVITS_CHECKPOINT_DIR")
    if configured_directory is None:
        pytest.skip("GPT_SOVITS_CHECKPOINT_DIR is not set")
    else:
        pass
    checkpoint_directory = Path(configured_directory).expanduser()
    if not (checkpoint_directory / "frontend" / CMU_DICTIONARY_FILE).is_file():
        pytest.skip(f"no converted frontend assets in {checkpoint_directory}")
    else:
        pass

    class RecordingG2PW(G2PWPredictor):
        def predict(self, sentences: list[str]) -> list[list[str | None]]:
            g2pw_inputs.append(sentences)
            return super().predict(sentences)

    g2pw = RecordingG2PW.from_directory(
        checkpoint_directory / "g2pw", device=torch.device("cpu"), dtype=torch.float32
    )
    return TextFrontend(asset_dir=checkpoint_directory / "frontend", g2pw=g2pw)


def test_repeated_words_merge_only_at_third_tone_junctions() -> None:
    """A repeated word may merge with its neighbour in one sentence and stand alone in another."""
    dictionary_finals: dict[str, list[str]] = {}
    first = [TaggedWord("你", "r"), TaggedWord("好", "a")]
    second = [TaggedWord("他", "r"), TaggedWord("好", "a")]
    assert merge_for_tone_sandhi(first, dictionary_finals) == [TaggedWord("你好", "r")]
    assert merge_for_tone_sandhi(second, dictionary_finals) == second
    assert merge_for_tone_sandhi(first, dictionary_finals) == [TaggedWord("你好", "r")]


def test_repeated_text_keeps_distinct_predicted_readings(
    text_frontend: TextFrontend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated clauses can share phones only when their pronunciation agrees."""
    chinese = text_frontend.chinese_grapheme_to_phoneme

    def predict(sentences: list[str]) -> list[list[str | None]]:
        assert sentences == ["重,"] * 3
        return [["zhong4", ","], ["chong2", ","], ["zhong4", ","]]

    monkeypatch.setattr(chinese.g2pw, "predict", predict)
    assert chinese.to_phones_batch(["重,重,", "重,"]) == [
        ["zh", "ong4", ",", "ch", "ong2", ","],
        ["zh", "ong4", ","],
    ]


def test_batch_preserves_contexts_and_retries_only_short_sentences(
    text_frontend: TextFrontend, g2pw_inputs: list[list[str]]
) -> None:
    texts = ["银行行长说，马上出发。", "你好", "Hi", "我用API开发软件。", "你好"]
    expected = [text_frontend.process(text, "zh") for text in texts]
    first_call = len(g2pw_inputs)
    results = text_frontend.process_batch(texts, "zh")
    assert results == expected
    assert results[1].segments[0].word_to_phone_counts == [1, 2, 2]
    assert g2pw_inputs[first_call:] == [
        ["银行行长说,", "马上出发.", ".", "你好", "我用", "开发软件.", ".", "你好"]
    ]


def test_english_batch_skips_g2pw(
    text_frontend: TextFrontend, g2pw_inputs: list[list[str]]
) -> None:
    texts = ["Hi", "A small example."]
    first_call = len(g2pw_inputs)
    assert text_frontend.process_batch(texts, "en") == [
        text_frontend.process(text, "en") for text in texts
    ]
    assert len(g2pw_inputs) == first_call


@pytest.mark.parametrize(
    "text,language,expected_segments",
    [
        pytest.param(MIXED_TEXT, "zh", MIXED_TEXT_SEGMENTS, id="zh-mixed"),
        pytest.param(
            "这件衣服的价格是299元。",
            "zh",
            [
                (
                    "zh",
                    "这件衣服的价格是二百九十九元.",
                    ["zh", "e4", "j", "ian4", "y", "i1", "f", "u5", "d", "e5"]
                    + ["j", "ia4", "g", "e2", "sh", "ir4", "EE", "er4", "b", "ai3"]
                    + ["j", "iu3", "sh", "ir2", "j", "iu3", "y", "van2", "."],
                    [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1],
                )
            ],
            id="a-number-keeps-its-unit",
        ),
        pytest.param(
            "这台电脑售价¥6999。",
            "zh",
            [
                (
                    "zh",
                    "这台电脑售价六千九百九十九元.",
                    ["zh", "e4", "t", "ai2", "d", "ian4", "n", "ao3", "sh", "ou4"]
                    + ["j", "ia4", "l", "iu4", "q", "ian1", "j", "iu3", "b", "ai3"]
                    + ["j", "iu3", "sh", "ir2", "j", "iu3", "y", "van2", "."],
                    [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1],
                )
            ],
            id="a-price-after-a-currency-sign-stays-chinese",
        ),
        pytest.param(
            "喂，Hello",
            "zh",
            [
                ("zh", "喂,", ["w", "ei4", ","], [2, 1]),
                ("en", "Hello", ["HH", "AH0", "L", "OW1"], None),
            ],
            id="a-comma-before-english-is-kept",
        ),
        pytest.param(
            "Café au lait很好喝",
            "zh",
            [
                (
                    "en",
                    "Cafe au lait",
                    ["K", "AH0", "F", "EY1", "OW1", "L", "EY1"],
                    None,
                ),
                ("zh", "很好喝", ["h", "en2", "h", "ao3", "h", "e1"], [2, 2, 2]),
            ],
            id="accented-latin-words-are-read",
        ),
        pytest.param(
            "你好・世界",
            "zh",
            [
                (
                    "zh",
                    "你好世界",
                    ["n", "i2", "h", "ao3", "sh", "ir4", "j", "ie4"],
                    [2, 2, 2, 2],
                )
            ],
            id="katakana-middle-dot-is-allowed",
        ),
    ],
)
def test_frontend_reads_text_into_language_segments(
    text_frontend: TextFrontend,
    text: str,
    language: FrontendLanguage,
    expected_segments: list[SegmentOutput],
) -> None:
    result = text_frontend.process(text, language)
    assert [
        (
            segment.language,
            segment.normalized_text,
            [SYMBOLS[phone_id] for phone_id in segment.phone_ids],
            segment.word_to_phone_counts,
        )
        for segment in result.segments
    ] == expected_segments


@pytest.mark.parametrize("text", ["你好こんにちは", "你好안녕"])
def test_frontend_rejects_japanese_and_korean_text(
    text_frontend: TextFrontend, text: str
) -> None:
    with pytest.raises(ValueError, match="Japanese and Korean"):
        text_frontend.process(text, "zh")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("先听，别急。再说！\n\n第三句？", ["先听，别急。再说！", "第三句？"]),
        ("Dr. Green paid 3.50. Really?! Yes.", ["Dr. Green paid 3.50. Really?! Yes."]),
        (
            "请找Dr. Green，他在这儿。我们稍后再来。",
            ["请找Dr. Green，他在这儿。", "我们稍后再来。"],
        ),
        (
            "打开 example.org 试试。版本 1.2.3 已更新！",
            ["打开 example.org 试试。", "版本 1.2.3 已更新！"],
        ),
        (
            "她轻声说“早安！今天真好！”然后她就离开了。",
            ["她轻声说“早安！今天真好！”", "然后她就离开了。"],
        ),
        ("第一行\r\n？？？\n第二行\r第三行", ["第一行", "第二行", "第三行"]),
        (
            "早！好呀。今天准备去哪里？傍晚我们去公园。",
            ["早！好呀。今天准备去哪里？", "傍晚我们去公园。"],
        ),
        ("今天出门记得带伞。好。", ["今天出门记得带伞。好。"]),
        (
            "The train leaves at noon. Please arrive on time.",
            ["The train leaves at noon.", "Please arrive on time."],
        ),
        (
            "你好，今天的天气很好；下午出去散步吧。",
            ["你好，今天的天气很好；下午出去散步吧。"],
        ),
        ("甲" * 24 + "，" + "乙" * 24 + "。", ["甲" * 24 + "，" + "乙" * 24 + "。"]),
        ("甲" * 24 + "，" + "乙" * 25 + "。", ["甲" * 24 + "，", "乙" * 25 + "。"]),
        ("甲" * 24 + "；" + "乙" * 25 + "。", ["甲" * 24 + "；", "乙" * 25 + "。"]),
        ("甲" * 47 + "，好了。", ["甲" * 47 + "，好了。"]),
        ("甲" * 49 + "。", ["甲" * 49 + "。"]),
        (
            "甲" * 24 + "1,200.50" + "乙" * 24 + "。",
            ["甲" * 24 + "1,200.50" + "乙" * 24 + "。"],
        ),
        (
            "甲" * 24 + "“今天，明天”" + "乙" * 24 + "。",
            ["甲" * 24 + "“今天，明天”" + "乙" * 24 + "。"],
        ),
        (
            "甲" * 13 + "，" + "乙" * 13 + "；" + "丙" * 13 + "，" + "丁" * 13 + "。",
            ["甲" * 13 + "，" + "乙" * 13 + "；", "丙" * 13 + "，" + "丁" * 13 + "。"],
        ),
        (
            "Every morning we take a long walk around the park by the river while the streets are still quiet, then we go home and cook breakfast together before leaving for the office.",
            [
                "Every morning we take a long walk around the park by the river while the streets are still quiet, then we go home and cook breakfast together before leaving for the office."
            ],
        ),
        (
            "Every morning we take a long walk around the park by the river while the streets are still quiet, then we go home and cook breakfast together before leaving for the new office.",
            [
                "Every morning we take a long walk around the park by the river while the streets are still quiet,",
                "then we go home and cook breakfast together before leaving for the new office.",
            ],
        ),
        ("甲" * 24 + "，" + "乙" * 23 + "OK。", ["甲" * 24 + "，", "乙" * 23 + "OK。"]),
        ("甲" * 45 + "。All right.", ["甲" * 45 + "。All right."]),
        ("甲" * 44 + "。Yes we can.", ["甲" * 44 + "。", "Yes we can."]),
        ("Yes we can. Let's go home now.", ["Yes we can. Let's go home now."]),
    ],
)
def test_sentences_keep_clauses_and_numbers_together(
    text: str, expected: list[str]
) -> None:
    assert split_sentences(text) == expected


def test_document_limit_counts_punctuation_and_internal_whitespace() -> None:
    sentence = "沿着河岸慢慢走回家。"
    document = sentence * 1000
    assert split_sentences("  " + document + "\n") == [sentence] * 1000
    with pytest.raises(ValueError, match="longer than 10000"):
        split_sentences(sentence + "\n" + document[len(sentence) :])


def test_long_unpunctuated_text_keeps_every_character_and_fits_each_row() -> None:
    document = "沿着小河慢慢向前散步" * 1000
    sentences = split_sentences(document)
    assert "".join(sentences) == document
    for sentence in sentences:
        assert TextFrontend.prepare_target_text(sentence, "zh") == sentence + "。"


def test_long_english_passages_keep_whole_words() -> None:
    document = " ".join(["We walked along the quiet river"] * 180)
    sentences = split_sentences(document)
    assert " ".join(sentences) == document
    for sentence in sentences:
        assert len(TextFrontend.prepare_target_text(sentence, "en")) <= 510


@pytest.mark.parametrize(
    "document",
    [
        "a. " * 3300,
        "." * 9999 + "a",
        '"a." ' * 2000,
        "! " * 4999 + "a",
        "“" * 9999 + "a",
    ],
    ids=[
        "dotted_abbreviations",
        "long_dot_run",
        "many_quoted_sentences",
        "many_wordless_exclamations",
        "unclosed_asymmetric_quotes",
    ],
)
def test_split_sentences_handles_adversarial_punctuation_in_linear_time(
    document: str,
) -> None:
    max_elapsed_seconds = 0.25

    abbreviation_sentences = split_sentences("U.S.A. is big. e.g. Dr. Lee arrived.")
    start_seconds = time.perf_counter()
    split_result = split_sentences(document)
    elapsed_seconds = time.perf_counter() - start_seconds

    assert abbreviation_sentences == ["U.S.A. is big.", "e.g. Dr. Lee arrived."]
    assert "".join(part.replace(" ", "") for part in split_result) == document.replace(
        " ", ""
    )
    assert (
        elapsed_seconds < max_elapsed_seconds
    ), f"split_sentences took {elapsed_seconds:.3f}s on {len(document)} chars"
