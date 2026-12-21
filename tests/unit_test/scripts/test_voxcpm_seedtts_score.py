# SPDX-License-Identifier: Apache-2.0
"""Seed-TTS-Eval transcript normalization checks."""

import pytest

from scripts.voxcpm_seedtts_score import utterance_error_rate


def test_seedtts_english_retains_apostrophes() -> None:
    assert utterance_error_rate("It's raining!", "it's RAINING", "en") == 0
    assert utterance_error_rate("It's raining!", "its raining", "en") == 0.5


def test_seedtts_chinese_only_converts_hypothesis_script() -> None:
    pytest.importorskip("zhconv")
    pytest.importorskip("funasr")
    assert utterance_error_rate("产品经理。", "產品經理！", "zh") == 0
    assert utterance_error_rate("高效", "高校", "zh") == 0.5
    assert utterance_error_rate("一米", "1米", "zh") == 0.5
