# SPDX-License-Identifier: Apache-2.0
"""Delivery priority, legacy label compatibility and deterministic peer ties."""

import itertools

import pytest

from sglang_omni.models.llada3_live.duplex_live.duplex_protocol import ATTRIBUTES
from sglang_omni.models.llada3_live.duplex_live.talker_instruct import (
    DIALECTS,
    EMOTIONS,
    STYLES,
    select_instruct,
)


def test_no_attributes_select_an_empty_instruct() -> None:
    assert select_instruct(None) == select_instruct([]) == ""


@pytest.mark.parametrize("attribute", ATTRIBUTES)
def test_single_attribute_maps_to_its_instruct(attribute: str) -> None:
    expected = {**DIALECTS, **STYLES}.get(attribute, attribute)
    assert select_instruct([attribute]) == expected


@pytest.mark.parametrize(
    "group",
    [list(DIALECTS.values()), list(EMOTIONS), list(STYLES.values())],
    ids=["dialects", "emotions", "styles"],
)
def test_first_attribute_wins_within_a_group(group: list[str]) -> None:
    for left, right in itertools.permutations(group, 2):
        assert select_instruct([left, right]) == left


def test_dialect_precedes_emotion_which_precedes_style() -> None:
    for dialect, emotion, style in itertools.product(DIALECTS, EMOTIONS, STYLES):
        for ordering in itertools.permutations([dialect, emotion, style]):
            original = list(ordering)
            assert select_instruct(original) == DIALECTS[dialect]
            # Preserve the complete Thinker trace.
            assert original == list(ordering)
        assert select_instruct([style, emotion]) == emotion


def test_repeated_attributes_do_not_change_priority() -> None:
    assert select_instruct(["喜悦", "喜悦", "粤语", "音量大"]) == "粤语"


def test_unknown_attribute_is_rejected() -> None:
    with pytest.raises(ValueError):
        select_instruct(["unsupported"])
