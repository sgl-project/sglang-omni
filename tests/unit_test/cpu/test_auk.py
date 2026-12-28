# SPDX-License-Identifier: Apache-2.0
"""Intel CPU execution of the AuK and AuK-Flash stages."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import WhisperFeatureExtractor

from sglang_omni.models.auk import config as config_module
from sglang_omni.models.auk import constants as C
from sglang_omni.models.auk.config import (
    CPU_MAX_INTRAOP_THREADS,
    AuKPipelineConfig,
)
from sglang_omni.models.auk.reference_encode import AuKConditionEncoder
from sglang_omni.models.auk.vae import UpSample1d
from sglang_omni.utils import cpu as cpu_utils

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


@pytest.mark.parametrize(("ratio", "batch"), [(2, 1), (2, 3), (3, 2)])
def test_upsampling_matches_the_grouped_transposed_convolution(
    ratio: int, batch: int
) -> None:
    channels = 5
    upsample = UpSample1d(ratio, 6 * ratio)
    signal = torch.randn(
        batch, channels, 40, generator=torch.Generator().manual_seed(0)
    )

    grouped = ratio * F.conv_transpose1d(
        F.pad(signal, (upsample.pad, upsample.pad), mode="replicate"),
        upsample.filter.expand(channels, -1, -1),
        stride=ratio,
        groups=channels,
    )

    torch.testing.assert_close(
        upsample(signal), grouped[..., upsample.pad_left : -upsample.pad_right]
    )


@pytest.mark.parametrize(
    ("is_cpu", "cpu_count", "written", "expected"),
    [
        (True, 512, {}, str(CPU_MAX_INTRAOP_THREADS)),
        (True, 8, {}, "8"),
        (True, 512, {"OMP_NUM_THREADS": "96"}, "96"),
        (False, 512, {}, None),
    ],
    ids=["capped", "small-host", "written", "accelerator"],
)
def test_only_cpu_bounds_the_pipeline_omp_threads(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    cpu_count: int,
    written: dict[str, str],
    expected: str | None,
) -> None:
    monkeypatch.setattr(config_module.current_platform, "is_cpu", lambda: is_cpu)
    monkeypatch.setattr(cpu_utils, "effective_cpu_count", lambda: cpu_count)
    config = AuKPipelineConfig(model_path="AuK", env_defaults=written)

    assert config.resolved_env_defaults().get("OMP_NUM_THREADS") == expected
    assert config.env_defaults == written
