# SPDX-License-Identifier: Apache-2.0
"""Index-Echo alignment checks with the optional dubbing frontend installed."""

import re
from unittest.mock import Mock

import pytest
import torch

projection = pytest.importorskip("sglang_omni.models.index_translate.projection")
dubbing = pytest.importorskip("sglang_omni.models.index_translate.dubbing")


@pytest.mark.parametrize(
    ("raw", "spoken"),
    [("0", "영"), ("70km", "칠십km"), ("100km", "일백km"), ("10,100", "일만일백")],
)
def test_korean_bridge_uses_trained_numerals(raw: str, spoken: str) -> None:
    assert re.sub(r"(\d[\d,]*)\s*", projection.korean_number, raw) == spoken


@pytest.mark.parametrize(
    ("language", "text", "spoken"),
    [
        ("zh", "【活动】 请到 A 区，", "活动请到A区。"),
        (
            "en",
            "<|timestamp|> [00:12] The train (01:32:45.2) leaves.",
            "The train leaves.",
        ),
        ("es", "(01:45) El vuelo sale a las ocho.", "El vuelo sale a las ocho."),
        ("ja", "【活動】", "【活動】"),
    ],
)
def test_spoken_text_uses_each_language_frontend(
    language: str, text: str, spoken: str
) -> None:
    bridge = object.__new__(projection.SpeechProjection)
    bridge.number_reader = Mock()
    assert bridge.normalize(text, language) == spoken


def test_unrecognized_number_does_not_send_an_empty_tag_to_wetext() -> None:
    bridge = object.__new__(projection.SpeechProjection)
    normalizer = Mock()
    normalizer.tag.return_value = ""
    bridge.normalizers = {"en": normalizer}
    bridge.number_reader = Mock()
    bridge.number_reader.number_to_words.return_value = "forty-four"
    assert bridge.normalize("Call +44.", "en") == "Call +forty-four."
    normalizer.verbalize.assert_not_called()


def test_bridge_character_alignment() -> None:
    assert projection.original_positions("五十三歳", "53歳", "ja") == [0, 1, 2, 2, 3]
    assert projection.original_positions("오십삼세", "53세", "ko") == [0, 0, 1, 2, 3]
    assert projection.overlapping([(0, 2), (2, 3), (7, 9)], (1, 4)) == [0, 1]
    assert projection.overlapping([(0, 2), (2, 3), (7, 9)], (5, 6)) == [2]


def test_dubbing_replay_routes_only_the_alignment_pass() -> None:
    target = dubbing.DubTarget(
        reference=b"audio",
        transcript="source",
        translation="target",
        normalized="target",
        language="en",
        input_ids=[5, 6],
        audio_start=0,
        audio_embeddings=torch.zeros(1, 3),
        spans=[(0, 6)],
    )
    payload = dubbing.StagePayload("clip", dubbing.OmniRequest(inputs={}), target)
    assert dubbing.next_stage("clip", payload) == "translate"
    payload.data = {"target_embeddings": torch.zeros((1, 3))}
    assert dubbing.next_stage("clip", payload) == "preprocessing"
