# SPDX-License-Identifier: Apache-2.0
"""Chinese targets keep separate attention contexts while sharing one BERT forward."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from transformers import BertConfig, BertModel

from sglang_omni.models.gpt_sovits.encoders.bert import ChineseBertEncoder
from sglang_omni.models.gpt_sovits.encoders.bert_graph import (
    GRAPH_CONTEXT_TOKENS,
    FastBertEncoder,
    bert_hidden_states,
    capture_bert_graphs,
)
from sglang_omni.models.gpt_sovits.frontend.text_frontend import TextSegment


def chinese_segment(text: str, counts: list[int]) -> TextSegment:
    return TextSegment(
        language="zh",
        normalized_text=text,
        phone_ids=[1] * sum(counts),
        word_to_phone_counts=counts,
    )


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="NVIDIA CUDA graph frontend required",
)
@torch.no_grad()
def test_bert_graph_masks_padding_and_keeps_prior_outputs() -> None:
    torch.manual_seed(11)
    config = BertConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=128,
        vocab_size=32,
    )
    model = BertModel(config, add_pooling_layer=False).to("cuda", torch.float16).eval()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = capture_bert_graphs(model, stream, torch.cuda.graph_pool_handle())
    results = []
    with torch.cuda.stream(stream):
        for rows, tokens in (
            (4, 64),
            (2, 9),
            (1, 19),
            (3, 26),
            (8, 25),
            (9, 7),
            (1, 65),
        ):
            ids = torch.randint(1, 32, (rows, tokens), device="cuda")
            valid = (
                torch.arange(tokens, device="cuda")
                >= torch.arange(rows, device="cuda")[:, None] % 3
            )
            mask = valid if rows > 1 else None
            expected = model(input_ids=ids, attention_mask=mask).last_hidden_state
            with patch.object(model, "forward", wraps=model.forward) as forward:
                actual = bert_hidden_states(model, graphs, ids, mask)
                assert forward.called == (tokens > GRAPH_CONTEXT_TOKENS or rows > 8)
            results.append((actual, expected, valid))
        for actual, expected, valid in results:
            torch.testing.assert_close(
                actual[valid], expected[valid], atol=0.004, rtol=0.004
            )


@pytest.fixture
def encoder() -> ChineseBertEncoder:
    config = BertConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        vocab_size=16,
        max_position_embeddings=8,
    )
    model = BertModel(config, add_pooling_layer=False).eval()
    tokenizer = Mock()
    tokenizer.encode.side_effect = lambda text: SimpleNamespace(
        ids=[1, *range(3, 3 + len(text)), 2]
    )
    return ChineseBertEncoder(
        tokenizer=tokenizer, model=model, device=torch.device("cpu")
    )


@pytest.mark.parametrize(
    "dtype,packed",
    [
        (torch.float16, False),
        (torch.bfloat16, False),
        (torch.float32, False),
        (torch.float16, True),
    ],
)
@torch.no_grad()
def test_phone_features_preserve_bert_dtype(
    encoder: ChineseBertEncoder, dtype: torch.dtype, packed: bool
) -> None:
    """Expanding characters and inserting English zeros used to promote half precision to float32."""
    encoder.model.to(dtype)
    chinese = chinese_segment("好。", [2, 1])
    english = TextSegment(
        language="en", normalized_text="hi", phone_ids=[7, 8], word_to_phone_counts=None
    )
    ids = encoder.tokenizer.encode(chinese.normalized_text).ids
    hidden = encoder.model(input_ids=torch.tensor([ids])).last_hidden_state[0]
    if packed:
        encoder.fast_encoder = Mock(spec=FastBertEncoder)
        encoder.fast_encoder.encode_packed.return_value = (hidden, [0])
    else:
        pass
    repeated = hidden[[1, 1, 2]].T
    zeros = torch.zeros(encoder.model.config.hidden_size, 2, dtype=dtype)
    for spans, expected in (
        ([chinese], repeated),
        ([english], zeros),
        ([english, chinese], torch.cat([zeros, repeated], dim=1)),
    ):
        torch.testing.assert_close(
            encoder.phone_features(spans), expected, atol=0, rtol=0
        )


def test_bert_batches_unequal_chinese_spans_and_skips_english(
    encoder: ChineseBertEncoder,
) -> None:
    short = chinese_segment("你好", [2, 2])
    long = chinese_segment("今天天气。", [2, 2, 2, 2, 1])
    english = TextSegment(
        language="en", normalized_text="hi", phone_ids=[7, 8], word_to_phone_counts=None
    )
    spans = [short, english, long]
    expected = torch.cat([encoder.phone_features([s]) for s in spans], dim=1)
    calls = []
    handle = encoder.model.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(kwargs), with_kwargs=True
    )
    try:
        output = encoder.phone_features(spans)
        english_only = encoder.phone_features([english])
    finally:
        handle.remove()
    assert len(calls) == 1
    assert calls[0]["attention_mask"].tolist() == [[True] * 4 + [False] * 3, [True] * 7]
    torch.testing.assert_close(output, expected)
    assert not english_only.any()
    assert not output[:, 4:6].any()
    with pytest.raises(ValueError, match="exceeds the BERT limit of 8"):
        encoder.phone_features([short, chinese_segment("一二三四五六七", [2] * 7)])


def test_bert_bounds_padded_batches_and_restores_span_order(
    encoder: ChineseBertEncoder,
) -> None:
    short = chinese_segment("好", [2])
    medium = chinese_segment("你好吗", [2, 2, 2])
    long = chinese_segment("新年快乐呀。", [2, 2, 2, 2, 2, 1])
    english = TextSegment(
        language="en", normalized_text="hi", phone_ids=[7, 8], word_to_phone_counts=None
    )
    spans = [short, medium, english, short, long] + [short] * 8
    expected = torch.cat([encoder.phone_features([s]) for s in spans], dim=1)
    calls = []
    handle = encoder.model.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(kwargs), with_kwargs=True
    )
    try:
        output = encoder.phone_features(spans)
    finally:
        handle.remove()
    assert [call["input_ids"].shape for call in calls] == [(4, 8), (8, 3)]
    assert calls[0]["attention_mask"].sum(dim=1).tolist() == [8, 5, 3, 3]
    assert calls[1]["attention_mask"] is None
    torch.testing.assert_close(output, expected)


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="NVIDIA SM80+ CUDA required for FastBertEncoder",
)
@torch.no_grad()
def test_fast_bert_encoder_matches_hf_across_graph_and_varlen() -> None:
    """FastBertEncoder matches eager HF BertModel on both captured packed graphs and eager varlen batches."""
    torch.manual_seed(17)
    config = BertConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=256,
        vocab_size=64,
        max_position_embeddings=128,
    )
    model = BertModel(config, add_pooling_layer=False).to("cuda", torch.float16).eval()
    fast_encoder = FastBertEncoder(model)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    fast_encoder.capture_graphs(stream, torch.cuda.graph_pool_handle())

    with torch.cuda.stream(stream):
        for lengths in (
            [11],
            [7, 19, 13],
            [5 + (index * 7) % 30 for index in range(36)],
            [72, 19],
        ):
            token_rows = [
                torch.randint(1, 64, (length,)).tolist() for length in lengths
            ]
            width = max(lengths)
            padded = torch.tensor(
                [row + [0] * (width - len(row)) for row in token_rows],
                dtype=torch.int64,
                device="cuda",
            )
            mask = (
                torch.arange(width, device="cuda")
                < torch.tensor(lengths, device="cuda")[:, None]
            )
            expected = model(input_ids=padded, attention_mask=mask).last_hidden_state
            flat_actual, row_offsets = fast_encoder.encode_packed(token_rows)
            for row, (length, offset) in enumerate(
                zip(lengths, row_offsets, strict=True)
            ):
                torch.testing.assert_close(
                    flat_actual[offset : offset + length],
                    expected[row, :length],
                    atol=0.01,
                    rtol=0.01,
                )
