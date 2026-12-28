# SPDX-License-Identifier: Apache-2.0
"""Intel CPU execution of the AuK and AuK-Flash stages."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from transformers import WhisperFeatureExtractor

from sglang_omni.models.auk import constants as C
from sglang_omni.models.auk.reference_encode import AuKConditionEncoder

HIDDEN_SIZE = 16
MEL_BINS = 80


class MelProcessor:
    def __init__(self) -> None:
        self.feature_extractor = WhisperFeatureExtractor(feature_size=MEL_BINS)

    def apply_chat_template(self, messages: list[str], **kwargs: bool) -> list[str]:
        return messages

    def __call__(
        self, text: list[str], audio: list[np.ndarray], **kwargs: bool | str
    ) -> dict[str, torch.Tensor]:
        features = self.feature_extractor(
            audio, sampling_rate=C.QWEN_AUDIO_SAMPLE_RATE, return_tensors="pt"
        )
        return {
            "input_features": features["input_features"],
            "attention_mask": torch.ones(len(text), 4, dtype=torch.long),
        }


def test_reference_mel_stays_float32_while_the_thinker_runs_in_bf16() -> None:
    encoder = AuKConditionEncoder.__new__(AuKConditionEncoder)
    encoder.device = torch.device("cpu")
    encoder.processor = MelProcessor()
    projection = torch.nn.Linear(MEL_BINS, HIDDEN_SIZE)
    mels: list[torch.Tensor] = []

    def thinker(
        input_features: torch.Tensor, attention_mask: torch.Tensor, **kwargs: bool
    ) -> SimpleNamespace:
        mels.append(input_features)
        hidden_states = projection(input_features[..., :4].transpose(1, 2))
        return SimpleNamespace(hidden_states=(hidden_states, hidden_states))

    encoder.model = thinker
    waveform = np.random.default_rng(0).standard_normal(1600).astype(np.float32)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        [(hidden_states, text_mask)] = encoder.encode_batch(["edit"], [waveform])

    expected = encoder.processor(["edit"], [waveform])["input_features"]
    torch.testing.assert_close(mels[0], expected, rtol=0, atol=0)
    assert hidden_states.dtype == torch.bfloat16
    assert hidden_states.shape == (2, 4, HIDDEN_SIZE)
    assert text_mask.all()
