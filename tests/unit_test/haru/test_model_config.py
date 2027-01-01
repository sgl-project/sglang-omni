# SPDX-License-Identifier: Apache-2.0
"""Test which Haru config.json files the loader accepts and which it refuses."""

import pytest
from pydantic import ValidationError

from sglang_omni.models.haru.model_config import HaruConfig


@pytest.mark.parametrize("fields", [{}, {"model_type": "haru"}])
def test_a_haru_config_loads_with_or_without_its_model_type(fields: dict) -> None:
    config = HaruConfig.model_validate(
        {"lm": {"hidden_size": 2560, "vocab_size": 248320}, **fields}
    )
    assert config.codec.frame_samples == config.frame_samples == 3200


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"model_type": "other"}, "model_type"),
        ({"codec": {"ratios": [8, 5, 5, 4, 2]}}, "codec ratios"),
    ],
)
def test_another_model_or_a_mismatched_codec_frame_is_refused(
    fields: dict, error: str
) -> None:
    with pytest.raises(ValidationError, match=error):
        HaruConfig.model_validate(
            {"lm": {"hidden_size": 2560, "vocab_size": 248320}, **fields}
        )
