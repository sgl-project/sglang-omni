# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch

from sglang_omni.models.cohere_asr_v2.timestamps import (
    CohereAsrV2TimestampAligner,
    is_chinese_or_japanese_script,
)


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
