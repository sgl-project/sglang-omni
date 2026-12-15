# SPDX-License-Identifier: Apache-2.0
"""Contract tests for AmphionLive Talker trimming, numeral streaming, and startup guards."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.amphionlive.config import DEFAULT_VOICE
from sglang_omni.models.amphionlive.json_fields import JsonObject
from sglang_omni.models.amphionlive.native_talker import (
    AmphionLiveVoiceCache,
    NativeDotsTalkerBackend,
)
from sglang_omni.models.amphionlive.talker import TalkerHooks
from sglang_omni.models.amphionlive.talker_async import AsyncTalkerBackend
from sglang_omni.models.amphionlive.talker_utils import (
    DOTS_SAMPLE_RATE_HZ,
    LeadSilenceTrimmer,
    spoken_number_words,
    stable_text_length,
)
from sglang_omni.models.dots_tts.codec import DotsReferenceEncoder
from sglang_omni.models.dots_tts.vocoder_slot_pool import DotsVocoderSlotPool
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import SessionIdentity


class MissingVoicesReferenceEncoder(DotsReferenceEncoder):
    """Minimal typed DotsReferenceEncoder stub for empty-voices warmup test."""

    def __init__(self) -> None:
        pass


class EmptyVocoderSlotPool(DotsVocoderSlotPool):
    """Minimal typed vocoder pool stub for empty-voices warmup test."""

    def __init__(self) -> None:
        self.graph_runner = None
        self.incremental = None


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
    assert trimmer.trimmed_samples == silent_patch.numel()

    trimmer_partial = LeadSilenceTrimmer(
        budget_samples=budget_samples, sample_rate_hz=DOTS_SAMPLE_RATE_HZ
    )
    onset_patch = torch.zeros(int(DOTS_SAMPLE_RATE_HZ * 0.16), dtype=torch.float32)
    onset_patch[3000:] = 0.2
    trimmed = trimmer_partial.trim(onset_patch)
    assert trimmed is not None
    assert trimmed.numel() == onset_patch.numel() - (3000 - DOTS_SAMPLE_RATE_HZ // 50)


def test_native_dots_warmup_skips_missing_default_voice(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Warmup must not crash when voices/ is empty."""
    empty_voices_dir = tmp_path / "voices"
    empty_voices_dir.mkdir()
    backend = object.__new__(NativeDotsTalkerBackend)
    backend.default_voice = "serena"
    backend.enable_cuda_graph = False
    backend.device = torch.device("cpu")
    backend.voice_cache = AmphionLiveVoiceCache(
        MissingVoicesReferenceEncoder(),
        voices_dir=empty_voices_dir,
    )
    backend.vocoder_pool = EmptyVocoderSlotPool()
    with caplog.at_level(logging.WARNING):
        backend.warmup()
    assert "skipping default speaker warmup" in caplog.text


@pytest.mark.parametrize(
    "params",
    [
        {"decode": {"eos_threshold": -0.01}},
        {"eos_threshold": 1.01},
        {"decode": {"eos_threshold": float("nan")}},
        {"decode": "invalid"},
    ],
)
def test_invalid_threshold_rejected_before_session_open(params: JsonObject) -> None:
    backend = Mock(spec=AsyncTalkerBackend)
    with pytest.raises(ValueError, match="eos_threshold|decode"):
        TalkerHooks(backend, default_voice=DEFAULT_VOICE).open(
            SessionIdentity("invalid"), OmniRequest(None, params=params)
        )
    backend.open_session.assert_not_called()
