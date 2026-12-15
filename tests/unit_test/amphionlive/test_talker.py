# SPDX-License-Identifier: Apache-2.0
"""Contract tests for AmphionLive Talker trimming, numeral streaming, and startup guards."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.amphionlive.config import DEFAULT_VOICE
from sglang_omni.models.amphionlive.json_fields import JsonObject
from sglang_omni.models.amphionlive.talker_numerals import (
    spoken_number_words,
    stable_text_length,
)
from sglang_omni.models.amphionlive.talker_session import SpeechAdapter
from sglang_omni.models.amphionlive.talker_utils import (
    AUDIO_GEN_START_TOKEN,
    DOTS_SAMPLE_RATE_HZ,
    TEXT_COND_END_TOKEN,
    LeadSilenceTrimmer,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import SessionIdentity


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$1.5", "one dollar and fifty cents"),
        ("The 1.5th percentile", "The one point five percentile"),
        ("A组10010.02件", "A组一万零一十点零二件"),
    ],
)
def test_spoken_number_words_and_streaming_stability(text: str, expected: str) -> None:
    """Streaming numeral normalization must preserve fractional digits and source offsets."""
    assert spoken_number_words(text)[0] == expected
    source_start = 0
    spoken = ""
    for end in range(1, len(text) + 1):
        stable = stable_text_length(text[:end], finished=end == len(text))
        suffix, source_ends = spoken_number_words(
            text[:stable], source_start=source_start
        )
        spoken += suffix
        if source_ends:
            source_start = source_ends[-1]
        else:
            pass
    assert spoken == expected and source_start == len(text)


def test_lead_silence_trimmer_budget_and_preroll() -> None:
    budget_samples = int(DOTS_SAMPLE_RATE_HZ * 160 / 1000)
    trimmer = LeadSilenceTrimmer(
        budget_samples=budget_samples, sample_rate_hz=DOTS_SAMPLE_RATE_HZ
    )
    silent_patch = torch.zeros(int(DOTS_SAMPLE_RATE_HZ * 0.16), dtype=torch.float32)
    assert trimmer.trim(silent_patch) is None
    untrimmed = trimmer.trim(silent_patch)
    assert untrimmed is not None and torch.equal(untrimmed, silent_patch)

    trimmer_partial = LeadSilenceTrimmer(
        budget_samples=budget_samples, sample_rate_hz=DOTS_SAMPLE_RATE_HZ
    )
    onset_patch = torch.zeros(int(DOTS_SAMPLE_RATE_HZ * 0.16), dtype=torch.float32)
    onset_patch[3000:] = 0.2
    trimmed = trimmer_partial.trim(onset_patch)
    assert trimmed is not None
    assert torch.equal(trimmed[:960], torch.zeros(960))
    assert torch.equal(trimmed[960:], onset_patch[3000:])


@pytest.mark.parametrize(
    "session_parameters",
    [
        {"decode": {"eos_threshold": -0.01}},
        {"eos_threshold": 1.01},
        {"decode": {"eos_threshold": float("nan")}},
        {"decode": "invalid"},
    ],
)
def test_invalid_threshold_rejected_before_session_open(
    session_parameters: JsonObject,
) -> None:
    tokenizer = Mock()
    tokenizer.get_vocab.return_value = {
        TEXT_COND_END_TOKEN: 1,
        AUDIO_GEN_START_TOKEN: 2,
    }
    voices = Mock()
    adapter = SpeechAdapter(
        Mock(),
        tokenizer,
        voices,
        (),
        should_spell_numbers=True,
        default_voice=DEFAULT_VOICE,
        eos_threshold=0.5,
        ode_steps=10,
    )
    with pytest.raises(ValueError, match="eos_threshold|decode"):
        adapter.open(
            SessionIdentity("invalid"), OmniRequest(None, params=session_parameters)
        )
    voices.get_speaker_embedding.assert_not_called()
