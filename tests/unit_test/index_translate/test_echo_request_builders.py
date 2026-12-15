# SPDX-License-Identifier: Apache-2.0
"""Index-Echo request validation tests."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang_omni.models.index_translate.audio import AUDIO_PAD, IM_END
from sglang_omni.models.index_translate.echo import request_builders
from sglang_omni.models.index_translate.echo.request_builders import (
    IndexEchoRequestBuilder,
)
from sglang_omni.preprocessing.transcription import PreparedAudio
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.utils.audio import audio_fingerprint


class EchoTokenizer:
    eos_token_id = 2
    audio_pad_id = 3
    im_end_id = 4

    def convert_tokens_to_ids(self, token: str) -> int:
        return {AUDIO_PAD: self.audio_pad_id, IM_END: self.im_end_id}.get(token, 1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1] + [self.audio_pad_id] * text.count(AUDIO_PAD) + [self.im_end_id]

    def __len__(self) -> int:
        return 32

    def decode(self, token_ids: list[int], **kwargs: object) -> str:
        del token_ids, kwargs
        return "ok"


class EchoFeatureExtractor:
    def __call__(
        self,
        waveform: object,
        **kwargs: object,
    ) -> SimpleNamespace:
        del waveform, kwargs
        return SimpleNamespace(
            input_features=torch.zeros(1, 8, 100),
            attention_mask=torch.ones(1, 100, dtype=torch.long),
        )


def echo_builder(monkeypatch: pytest.MonkeyPatch) -> IndexEchoRequestBuilder:
    waveform = np.zeros(8000, dtype=np.float32)
    prepared = PreparedAudio(
        waveform=waveform,
        sample_rate=16000,
        duration_s=0.5,
        fingerprint=audio_fingerprint(waveform),
    )

    def fake_prepare_audio(
        payload: StagePayload,
        *,
        source_name: str,
        target_sample_rate: int,
        max_duration_s: float | None,
    ) -> PreparedAudio:
        del payload, source_name, target_sample_rate, max_duration_s
        return prepared

    monkeypatch.setattr(request_builders, "prepare_audio", fake_prepare_audio)
    return IndexEchoRequestBuilder(
        tokenizer=EchoTokenizer(),
        feature_extractor=EchoFeatureExtractor(),
        max_new_tokens=8,
        context_length=8192,
    )


def echo_payload(params: dict[str, object]) -> StagePayload:
    return StagePayload(
        request_id="echo-request",
        request=OmniRequest(inputs={"audio_path": "unused"}, params=params),
        data=None,
    )


@pytest.mark.parametrize("target_language", ["en", "ja", "es"])
def test_echo_supported_target_languages(
    monkeypatch: pytest.MonkeyPatch,
    target_language: str,
) -> None:
    request = echo_builder(monkeypatch)(
        echo_payload({"target_language": target_language})
    )
    assert request.target_language == target_language


@pytest.mark.parametrize("target_language", ["zh", "ar", "ko", "pt"])
def test_echo_rejects_unreleased_target_languages(
    monkeypatch: pytest.MonkeyPatch,
    target_language: str,
) -> None:
    with pytest.raises(ValueError, match="Index-Echo request rejected"):
        echo_builder(monkeypatch)(echo_payload({"target_language": target_language}))


def test_echo_request_forwards_sampling_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = echo_builder(monkeypatch)(
        echo_payload(
            {
                "target_language": "en",
                "temperature": 0.6,
                "top_p": 0.9,
                "top_k": 5,
                "repetition_penalty": 1.1,
                "seed": 3,
            }
        )
    )
    sampling = request.req.sampling_params
    assert sampling is not None
    assert sampling.temperature == 0.6
    assert sampling.top_p == 0.9
    assert sampling.top_k == 5
    assert sampling.repetition_penalty == 1.1
    assert sampling.sampling_seed == 3
    assert request.top_p == 0.9
    assert request.top_k == 5
    assert request.repetition_penalty == 1.1
