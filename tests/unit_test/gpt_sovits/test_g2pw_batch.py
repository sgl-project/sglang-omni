# SPDX-License-Identifier: Apache-2.0
"""G2PW bounds padded input size while preserving each character's context."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from opencc import OpenCC
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from tokenizers.processors import BertProcessing
from transformers import BertConfig

from sglang_omni.models.gpt_sovits.frontend import g2pw
from sglang_omni.models.gpt_sovits.frontend.g2pw import G2PWPredictor
from sglang_omni.models.gpt_sovits.frontend.g2pw_model import G2PWModel


def test_g2pw_limits_padding_and_restores_repeated_contexts() -> None:
    characters = "甲乙丙丁戊己庚辛"
    vocabulary = ["[PAD]", "[CLS]", "[SEP]", *characters]
    token_ids = {token: index for index, token in enumerate(vocabulary)}
    tokenizer = Tokenizer(WordLevel(token_ids))
    tokenizer.pre_tokenizer = Split("", behavior="isolated")
    tokenizer.post_processor = BertProcessing(("[SEP]", 2), ("[CLS]", 1))
    config = BertConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=8,
        vocab_size=len(vocabulary),
        num_characters=len(vocabulary),
        num_pronunciation_labels=len(vocabulary),
        num_part_of_speech_tags=2,
    )
    model = G2PWModel(config).eval()
    # note (XXXXRT666): one allowed label per character makes the random model's output deterministic.
    predictor = G2PWPredictor(
        model=model,
        tokenizer=tokenizer,
        simplified_to_traditional=OpenCC("s2tw"),
        polyphonic_characters=frozenset(characters),
        monophonic_pinyins={},
        character_ids=token_ids,
        character_label_masks=torch.eye(len(vocabulary), dtype=torch.bool),
        label_pinyins=vocabulary,
        device=torch.device("cpu"),
    )
    calls = []
    handle = model.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(kwargs), with_kwargs=True
    )
    try:
        sentences = ["甲", "乙", "丙", "丁", "戊己庚辛甲乙", "乙", "丁"]
        assert predictor.predict(sentences) == [list(text) for text in sentences]
        assert [tuple(call["input_ids"].shape) for call in calls] == [(4, 8), (1, 3)]
        for call in calls:
            tokens = call["input_ids"]
            assert torch.equal(call["attention_mask"], tokens != 0)
            assert torch.equal(
                tokens[call["text_indices"], call["query_token_positions"]],
                call["query_character_ids"],
            )
        calls.clear()
        predictor.predict(list(characters))
        assert [tuple(call["input_ids"].shape) for call in calls] == [(8, 3)]
        with pytest.raises(ValueError, match="exceeds the G2PW limit of 8"):
            predictor.predict(["甲", characters])
    finally:
        handle.remove()

    with patch.object(
        g2pw, "lookup_dictionary_pinyins", wraps=g2pw.lookup_dictionary_pinyins
    ) as lookup:
        assert predictor.predict(["银行,", "行走.", "银行,", "!", "甲"]) == [
            ["yin2", "hang2", ","],
            ["xing2", "zou3", "."],
            ["yin2", "hang2", ","],
            ["!"],
            ["甲"],
        ]
        assert [call.args[0] for call in lookup.call_args_list] == ["银行,", "行走."]
