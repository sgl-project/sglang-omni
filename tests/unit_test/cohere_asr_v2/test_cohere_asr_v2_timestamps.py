# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    CohereAsrFeatureExtractor,
)

from sglang_omni.models.cohere_asr_v2.request_builders import (
    make_cohere_asr_v2_scheduler_adapters,
)
from sglang_omni.models.cohere_asr_v2.timestamps import (
    CohereAsrV2TimestampAligner,
    is_chinese_or_japanese_script,
)
from sglang_omni.proto import OmniRequest, StagePayload


class StubTokenizer:
    def __init__(self):
        self.backend_tokenizer = SimpleNamespace(
            normalizer=SimpleNamespace(normalize_str=lambda text: text)
        )

    def tokenize(self, text):
        return list(text)

    def convert_tokens_to_string(self, pieces):
        return "".join(pieces).replace("▁", "")

    def convert_tokens_to_ids(self, token):
        return 0 if token == "▁" else 1

    def encode(self, text, add_special_tokens=False):
        return {"hello": [1], "world": [2]}.get(text, [])


def test_ctc_word_timestamps():
    aligner = CohereAsrV2TimestampAligner(
        tokenizer=StubTokenizer(),
        alignment_tokenizer=StubTokenizer(),
        sampling_rate=16000,
        hop_length=160,
        subsampling_factor=2,
    )
    logits = torch.full((1, 2, 3), -10.0)
    logits[0, 0, 1] = 10.0
    logits[0, 1, 2] = 10.0

    words = aligner.align(
        text="hello world",
        language="en",
        word_timestamp_logits=logits,
        attention_mask=torch.ones(1, 4, dtype=torch.bool),
    )

    assert words == [
        {"word": "hello", "start": 0.0, "end": 0.02},
        {"word": "world", "start": 0.02, "end": 0.04},
    ]


def test_chinese_japanese_script_detection():
    assert is_chinese_or_japanese_script("你好")
    assert not is_chinese_or_japanese_script("hello")


def test_word_timestamps_require_alignment_tokenizer_and_head():
    tokenizer = StubTokenizer()
    tokenizer.eos_token_id = 0
    tokenizer.get_vocab = lambda: {}
    request_builder, _ = make_cohere_asr_v2_scheduler_adapters(
        tokenizer=tokenizer,
        feature_extractor=CohereAsrFeatureExtractor(),
        hf_config=SimpleNamespace(
            pad_token_id=0,
            vocab_size=8,
            encoder_config=SimpleNamespace(
                subsampling_factor=2,
                subsampling_conv_kernel_size=3,
                subsampling_conv_stride=2,
            ),
        ),
        model=SimpleNamespace(alignment_head=None),
        decoder_max_length=32,
        audio_encoder_service=None,
    )
    payload = StagePayload(
        request_id="request",
        request=OmniRequest(inputs={}, params={"return_word_timestamps": True}),
        data={},
    )
    with pytest.raises(ValueError, match="alignment tokenizer and head"):
        request_builder(payload)
